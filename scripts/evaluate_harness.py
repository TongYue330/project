"""Run Experiment 9 through the integrated Flask answer-task API."""
import argparse
import hashlib
import json
import logging
import sys
import tempfile
import time
from contextlib import closing, nullcontext
from dataclasses import fields
from pathlib import Path
from threading import Event
from unittest.mock import patch
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/fixtures/harness_cases.json"
API = "/api/answer-tasks"
ACTIVE = {"waiting", "processing"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controlled_model(scenario, response):
    from app.course_qa import ModelFailure

    if scenario == "timeout":
        raise ModelFailure("timeout")
    return response


def run_case(case, config):
    from app import create_app
    from app.course_qa import answer_course_question
    from app.models import get_db, init_db
    from app.rag import load_knowledge_base

    traces, transitions, logs = [], [], []
    done = Event()

    def generate(question):
        result = answer_course_question(question, config=config)
        traces.append({**result.trace(), "raw_output": result.raw_output})
        done.set()
        return result

    class Capture(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if "task_id=" in message:
                logs.append(message)

    def request(label, response, *, keep=False):
        data = response.get_json()
        transitions.append({"action": label, "http": response.status_code,
                            "status": (data or {}).get("status")})
        return data if keep else response.status_code

    sources = {chunk["id"]: chunk["text"] for chunk in load_knowledge_base()}
    scenario = case["scenario"]
    override = nullcontext()
    if scenario in {"timeout", "invalid_citation", "malformed_once", "malformed_always"}:
        cite = {"source_id": "course_qa_guide-3", "quote": "使用 SQLite 保存题目和回答记录。"}
        if scenario == "invalid_citation":
            cite["quote"] = "使用 MySQL 保存题目和回答记录。"
        valid = {"status": "answered", "answer": "系统使用 SQLite 保存题目和回答记录。",
                 "steps": ["在 SQLite 中读取题目和回答记录。"], "citations": [cite]}

        def envelope(text):
            return {"choices": [{"message": {"content": text}}]}

        # This substitutes only the external reply. Routing, retrieval and validation still run.
        if scenario == "malformed_once":
            override = patch("app.course_qa.request_model",
                             side_effect=[envelope("{}"), envelope(json.dumps(valid, ensure_ascii=False))])
        else:
            reply = envelope("{}" if scenario == "malformed_always" else json.dumps(valid, ensure_ascii=False))
            override = patch("app.course_qa.request_model",
                             side_effect=lambda *_: controlled_model(scenario, reply))

    with tempfile.TemporaryDirectory() as directory, override:
        app = create_app()
        app.config.update(TESTING=True, DATABASE=str(Path(directory) / "eval.db"),
                          ANSWER_TASK_GENERATOR=generate)
        executor = app.extensions["answer_task_executor"]
        from app.logger import logger
        capture = Capture()
        started = time.perf_counter()
        try:
            # Suppress normal file handlers so no production logs are touched by the evaluation.
            with patch.object(logger, "handlers", [capture]), patch.object(logger, "propagate", False):
                init_db(app)
                client = app.test_client()
                client.get("/upload")
                payload = {"question": case["question"], "mode": "ai", "request_key": uuid4().hex}
                response = client.post(API, json=payload)
                result = request("submit", response, keep=True)
                status = response.status_code
                task_id = result.get("id")
                deadline = time.monotonic() + 90
                if task_id:
                    while result["status"] in ACTIVE:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"task {task_id} did not reach a terminal state")
                        done.wait(.025)
                        time.sleep(.025)
                        current = client.get(f"{API}/{task_id}")
                        result = current.get_json()
                    request("terminal", current if result["status"] != response.json["status"] else response)
                checks = {
                    "http": status == case.get("http", 202),
                    "status": result.get("status") == case.get("expected"),
                    "error": result.get("error") == case.get("error"),
                }
                if task_id:
                    checks["same_task"] = result["id"] == task_id
                    checks["fields"] = (
                        isinstance(result["answer"], str) and isinstance(result["steps"], list)
                        and isinstance(result["evidence"], list)
                    )
                    if case.get("expected") == "review":
                        evidence = result["evidence"]
                        ids = {cite["source_id"] for cite in evidence}
                        checks["quote_and_required_sources"] = (
                            bool(evidence) and set(case["source_ids"]) <= ids
                            and all(cite["source_id"] in traces[0]["sources"]
                                    and cite["quote"] in sources.get(cite["source_id"], "")
                                    for cite in evidence)
                        )
                        checks["step_count"] = 1 <= len(result["steps"]) <= 4
                    else:
                        checks["no_unchecked_steps_or_evidence"] = not result["steps"] and not result["evidence"]
                    if case.get("error"):
                        checks["error_message"] = case["message_contains"] in result["message"]
                else:
                    checks["input_message"] = case["message_contains"] in result["message"]
                expected_records = 0
                if scenario == "timeout" and task_id:
                    rejected = request("failed_save", client.post(
                        f"{API}/{task_id}/save", json={"answer": "不应写入", "steps": ""}))
                    manual = request("manual_fallback", client.post(API, json={
                        **payload, "mode": "manual", "request_key": uuid4().hex, "parent_id": task_id,
                    }), keep=True)
                    saved = request("manual_save", client.post(f"{API}/{manual['id']}/save",
                                    json={"answer": "已人工核对", "steps": ""}), keep=True)
                    detail = client.get(saved["record_url"]).get_data(as_text=True)
                    checks["manual_fallback"] = (
                        rejected == 409 and manual["parent_id"] == task_id and saved["status"] == "saved"
                        and "来源标记：人工解答" in detail and "已人工核对" in detail
                    )
                    result["related_tasks"] = [manual["id"]]
                    expected_records = 1
                if scenario == "duplicate" and result.get("status") == "review":
                    duplicate = request("duplicate_submit", client.post(API, json=payload), keep=True)
                    path = f"{API}/{task_id}/save"
                    first = request("save", client.post(path, json={"answer": result["answer"],
                                    "steps": "\n".join(result["steps"])}), keep=True)
                    second = request("duplicate_save", client.post(path, json={
                        "answer": "重复请求不应覆盖内容", "steps": ""}), keep=True)
                    detail = client.get(first["record_url"]).get_data(as_text=True)
                    checks["idempotency"] = (duplicate["id"] == task_id and first["record_id"] == second["record_id"]
                                             and "重复请求不应覆盖内容" not in detail)
                    expected_records = 1
                with closing(get_db(app)) as conn:
                    counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                              for table in ("question", "answer", "answer_task")}
                checks["database_counts"] = counts == {
                    "question": expected_records, "answer": expected_records,
                    "answer_task": int(bool(task_id)) + int(scenario == "timeout" and bool(task_id)),
                }
                elapsed_ms = round((time.perf_counter() - started) * 1000)
                executor.shutdown(wait=True)
        finally:
            executor.shutdown(wait=True)
    readiness = "fail" if not all(checks.values()) else "pending" if case.get("review") else "pass"
    return {"task_id": task_id, "output": result, "elapsed_ms": elapsed_ms, "checks": checks,
            "decision": readiness, "human_review": None, "trace": traces, "http_trace": transitions,
            "task_log": logs, "db_counts": counts,
            "error": result.get("error") or ("http_400" if status == 400 else None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if args.only:
        if set(args.only) - {case["id"] for case in cases}:
            parser.error("--only contains an unknown case ID")
        cases = [case for case in cases if case["id"] in args.only]
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    sys.path.insert(0, str(args.source.resolve()))
    from app.prototype_config import PrototypeConfig
    config = PrototypeConfig.from_env()
    if not config.api_key:
        parser.error("set DASHSCOPE_API_KEY before running the evaluation")
    # Install a handler before the application logger initializes its normal file handler.
    import os
    logging.basicConfig(handlers=[logging.NullHandler()], level=logging.INFO)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(n, case) for n in range(1, args.repeat + 1) for case in cases]

    def key(case, n):
        return {"case_id": case["id"], "repeat": n, "kind": case["kind"], "scenario": case["scenario"],
                "input": case["question"]}

    record = {
        "commit": args.commit, "test_sha256": digest(CASES),
        "knowledge_sha256": {path.name: digest(path) for path in
                             sorted((args.source / "data/knowledge_base").glob("*.md"))},
        "prompt_config_sha256": digest(args.source / "app/prototype_config.py"),
        "config": {f.name: getattr(config, f.name) for f in fields(config) if f.name != "api_key"},
        "rows": [{**key(case, n), "decision": "not_run"} for n, case in jobs],
    }

    def save():
        staging = output.with_suffix(output.suffix + ".tmp")
        staging.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.replace(output)

    save()
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as cwd:
        os.chdir(cwd)
        try:
            for index, (n, case) in enumerate(jobs):
                row = record["rows"][index]
                try:
                    row.update(run_case(case, config))
                except Exception as exc:
                    row.update(decision="fail", error=type(exc).__name__)
                    save()
                    raise
                save()
                print(f'{case["id"]} #{n} {row["decision"]:7} {row["elapsed_ms"]:5} ms '
                      f'{row["output"].get("status") or row["error"]}', flush=True)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()

