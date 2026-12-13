"""Run the course Q&A prototype from the web form or the evaluation runner."""

import json
import re
import socket
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from .prototype_config import (
    ANSWER_STATUSES, DEFAULT_PROFILE, DIRECT, DIRECT_PROMPT, GROUNDED_PROMPT, OUTPUT_PROMPT,
    PROFILES, PrototypeConfig,
)
from .rag import retrieve


FAILURE_MESSAGES = {
    "empty_input": "请输入题目文字。",
    "input_too_long": "题目超过字数限制，请精简后再提交。",
    "retrieval_error": "本地答疑资料读取失败，请稍后重试。",
    "missing_key": "模型服务尚未配置，请联系项目维护者。",
    "timeout": "模型响应超时，请稍后重试。",
    "http_error": "模型服务暂时不可用，请稍后重试。",
    "network_error": "模型连接失败，请稍后重试。",
    "invalid_output": "模型返回格式异常，请稍后重试。",
    "invalid_citations": "模型返回的引用无法核实，请稍后重试。",
}

NON_ANSWER_MESSAGES = {
    "needs_clarification": "请补充完整题干、已知条件或需要解释的步骤。",
    "insufficient_evidence": "现有资料无法支持这个答案。请补充资料或核对课程通知。",
    "out_of_scope": "此原型仅处理课程作业和答疑系统使用问题。",
}


CONTACT_FIELDS = (
    (re.compile(r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱已隐藏]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号已隐藏]"),
)


def redact_model_text(text, config):
    if config.api_key and len(config.api_key) >= 16:
        text = text.replace(config.api_key, "[密钥已隐藏]")
    for pattern, replacement in CONTACT_FIELDS:
        text = pattern.sub(replacement, text)
    return text


class ModelFailure(Exception):
    def __init__(self, code, http_status=None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status


@dataclass
class Outcome:
    profile: str
    model: str
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    status: str = "error"
    answer: str = ""
    steps: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    retrieved: dict = field(default_factory=dict)
    stage: str = "input"
    error: str = ""
    http_status: int | None = None
    calls: int = 0
    elapsed_ms: int = 0
    usage: dict = field(default_factory=dict)
    raw_output: str = ""
    attempts: list = field(default_factory=list)
    feedback_completed: bool = False

    def trace(self):
        return {
            "run_id": self.run_id, "profile": self.profile, "model": self.model,
            "stage": self.stage, "status": self.status, "error": self.error,
            "http_status": self.http_status, "calls": self.calls,
            "elapsed_ms": self.elapsed_ms, "usage": self.usage,
            "sources": self.sources, "retrieval_scores": self.retrieved,
            "citations": [cite["source_id"] for cite in self.citations],
            "attempts": self.attempts,
            "feedback_completed": self.feedback_completed,
        }


def request_model(messages, config):
    payload = {
        "model": config.model, "messages": messages, "temperature": config.temperature,
        "top_p": config.top_p, "max_tokens": config.max_tokens, "stream": False,
        "response_format": {"type": "json_object"},
    }
    request = Request(
        config.endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=config.timeout_seconds) as response:
            return json.load(response)
    except HTTPError as exc:
        raise ModelFailure("http_error", exc.code) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise ModelFailure("timeout") from exc
    except URLError as exc:
        code = "timeout" if isinstance(exc.reason, TimeoutError) else "network_error"
        raise ModelFailure(code) from exc
    except (OSError, UnicodeError, ValueError) as exc:
        code = "network_error" if isinstance(exc, OSError) else "invalid_output"
        raise ModelFailure(code) from exc


def _parse_output(raw, *, complete_feedback=False):
    content = json.loads(raw)
    if not isinstance(content, dict) or set(content) != {"status", "answer", "steps", "citations"}:
        raise ValueError("expected four structured output fields")
    status, answer, steps, citations = (content[key] for key in ("status", "answer", "steps", "citations"))
    if not isinstance(status, str) or status not in ANSWER_STATUSES:
        raise ValueError("invalid status")
    if not isinstance(answer, str) or len(answer.strip()) > 4000 or (
        not answer.strip() and (not complete_feedback or status == "answered")
    ):
        raise ValueError("empty answer")
    if not isinstance(steps, list) or not all(
        isinstance(step, str) and 0 < len(step.strip()) <= 600 for step in steps
    ) or sum(len(step.strip()) for step in steps) + max(0, len(steps) - 1) > 2500:
        raise ValueError("invalid steps")
    if not isinstance(citations, list) or len(citations) > 12 or any(
        not isinstance(cite, dict) or set(cite) != {"source_id", "quote"}
        or not all(isinstance(value, str) and value.strip() for value in cite.values())
        for cite in citations
    ):
        raise ValueError("invalid citation objects")
    if status == "answered" and not 1 <= len(steps) <= 4:
        raise ValueError("answered requires one to four steps")
    if status != "answered" and (steps or citations):
        raise ValueError("non-answers cannot contain steps or citations")
    return status, answer.strip(), [step.strip() for step in steps], citations


def _validate_evidence(profile, status, citations, sources):
    if profile == DIRECT and citations:
        raise ModelFailure("invalid_citations")
    if profile != DIRECT and status == "answered":
        if not citations or any(
            cite["quote"] not in sources.get(cite["source_id"], "") for cite in citations
        ):
            raise ModelFailure("invalid_citations")


def _generate_checked(messages, config, profile, sources, result):
    # Only the first malformed response is retried. Other failures retain their cause.
    max_attempts = 1 + config.invalid_output_retries if profile != DIRECT else 1
    for _ in range(max_attempts):
        attempt_started = time.perf_counter()
        attempt = {"number": result.calls + 1, "error": "", "usage": {}}
        result.attempts.append(attempt)
        result.calls += 1
        result.stage = "model"
        try:
            response = request_model(messages, config)
            result.stage = "validation"
            for key, value in response.get("usage", {}).items():
                if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and type(value) is int:
                    result.usage[key] = result.usage.get(key, 0) + value
                    attempt["usage"][key] = value
            result.model = response.get("model") or config.model
            raw = response["choices"][0]["message"]["content"]
            result.raw_output = raw if isinstance(raw, str) else ""
            parsed = _parse_output(raw, complete_feedback=profile != DIRECT)
            _validate_evidence(profile, parsed[0], parsed[3], sources)
            return parsed
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            attempt["error"] = "invalid_output"
        except ModelFailure as exc:
            attempt["error"] = exc.code
            if exc.code != "invalid_output":
                raise
        finally:
            attempt["stage"] = result.stage
            attempt["elapsed_ms"] = round((time.perf_counter() - attempt_started) * 1000)
    raise ModelFailure("invalid_output")


def answer_course_question(question, profile=DEFAULT_PROFILE, *, config=None):
    if profile not in PROFILES:
        raise ValueError("unknown prototype profile")
    config = config or PrototypeConfig.from_env()
    result = Outcome(profile, config.model)
    started = time.perf_counter()
    try:
        question = question.strip()
        if not question:
            raise ModelFailure("empty_input")
        if len(question) > config.max_question_chars:
            raise ModelFailure("input_too_long")

        question = redact_model_text(question, config)
        sources = {}
        prompt = DIRECT_PROMPT
        user_input = question
        if profile != DIRECT:
            result.stage = "retrieval"
            try:
                chunks = retrieve(question, config.top_k, min_score=config.min_keyword_score, skip_headings=True)
            except (OSError, UnicodeError) as exc:
                raise ModelFailure("retrieval_error") from exc
            sources = {chunk["id"]: redact_model_text(chunk["text"], config) for chunk in chunks}
            result.sources = list(sources)
            result.retrieved = {chunk["id"]: chunk["score"] for chunk in chunks}
            prompt = GROUNDED_PROMPT
            user_input = json.dumps({
                "question": question,
                "references": [{"source_id": chunk_id, "text": text} for chunk_id, text in sources.items()],
            }, ensure_ascii=False)
        messages = [
            {"role": "system", "content": OUTPUT_PROMPT + prompt},
            {"role": "user", "content": user_input},
        ]
        result.stage = "model"
        if not config.api_key:
            raise ModelFailure("missing_key")
        status, answer, steps, citations = _generate_checked(messages, config, profile, sources, result)
        if not answer:
            answer = NON_ANSWER_MESSAGES[status]
            result.feedback_completed = True
        result.status, result.answer, result.steps, result.citations = status, answer, steps, citations
        result.stage = "complete"
    except ModelFailure as exc:
        result.error, result.http_status = exc.code, exc.http_status
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        result.error = "invalid_output"
    finally:
        result.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return result
