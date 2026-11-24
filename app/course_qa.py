"""Run the course Q&A prototype from the web form or the evaluation runner."""

import json
import socket
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from .prototype_config import (
    ANSWER_STATUSES, DEFAULT_PROFILE, DIRECT, DIRECT_PROMPT, OUTPUT_PROMPT, PrototypeConfig,
)


FAILURE_MESSAGES = {
    "empty_input": "请输入题目文字。",
    "input_too_long": "题目超过字数限制，请精简后再提交。",
    "missing_key": "模型服务尚未配置，请联系项目维护者。",
    "timeout": "模型响应超时，请稍后重试。",
    "http_error": "模型服务暂时不可用，请稍后重试。",
    "network_error": "模型连接失败，请稍后重试。",
    "invalid_output": "模型返回格式异常，请稍后重试。",
}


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
    stage: str = "input"
    error: str = ""
    http_status: int | None = None
    calls: int = 0
    elapsed_ms: int = 0
    usage: dict = field(default_factory=dict)
    raw_output: str = ""

    def trace(self):
        return {
            "run_id": self.run_id, "profile": self.profile, "model": self.model,
            "stage": self.stage, "status": self.status, "error": self.error,
            "http_status": self.http_status, "calls": self.calls,
            "elapsed_ms": self.elapsed_ms, "usage": self.usage,
            "sources": self.sources, "citations": [cite["source_id"] for cite in self.citations],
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


def _parse_output(raw):
    content = json.loads(raw)
    if not isinstance(content, dict) or set(content) != {"status", "answer", "steps", "citations"}:
        raise ValueError("expected four structured output fields")
    status, answer, steps, citations = (content[key] for key in ("status", "answer", "steps", "citations"))
    if not isinstance(status, str) or status not in ANSWER_STATUSES:
        raise ValueError("invalid status")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("empty answer")
    if not isinstance(steps, list) or not all(isinstance(step, str) and step.strip() for step in steps):
        raise ValueError("invalid steps")
    if not isinstance(citations, list) or any(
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


def answer_course_question(question, profile=DEFAULT_PROFILE, *, config=None):
    if profile != DIRECT:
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

        messages = [
            {"role": "system", "content": OUTPUT_PROMPT + DIRECT_PROMPT},
            {"role": "user", "content": question},
        ]
        result.stage = "model"
        if not config.api_key:
            raise ModelFailure("missing_key")
        result.calls = 1
        response = request_model(messages, config)
        result.stage = "validation"
        result.usage = {
            key: value for key, value in response.get("usage", {}).items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and type(value) is int
        }
        result.model = response.get("model") or config.model
        result.raw_output = response["choices"][0]["message"]["content"]
        status, answer, steps, citations = _parse_output(result.raw_output)
        if citations:
            raise ValueError("direct model has no sources")
        result.status, result.answer, result.steps, result.citations = status, answer, steps, citations
        result.stage = "complete"
    except ModelFailure as exc:
        result.error, result.http_status = exc.code, exc.http_status
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        result.error = "invalid_output"
    finally:
        result.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return result
