"""Evaluate one prototype profile against the fixed course Q&A cases."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.course_qa import answer_course_question
from app.prototype_config import DEFAULT_PROFILE, PROFILES, PrototypeConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    parser.add_argument("--cases", type=Path, default=ROOT / "tests/fixtures/prototype_cases.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Run only this case ID. Repeat to select more.")
    args = parser.parse_args()

    config = PrototypeConfig.from_env()
    if not config.api_key:
        parser.error("set DASHSCOPE_API_KEY before running the real model")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case["id"] in selected]
        if selected != {case["id"] for case in cases}:
            parser.error("unknown case ID")

    sys.stdout.reconfigure(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for case in cases:
            result = answer_course_question(case["question"], args.profile, config=config)
            answer_text = " ".join([result.answer, *result.steps]).casefold()
            cited_ids = {citation["source_id"] for citation in result.citations}
            record = {
                "case_id": case["id"], "question": case["question"], **result.trace(),
                "criteria": case["criteria"], "expected_status": case["status"],
                "status_matches": case["status"] == result.status,
                "keywords_present": all(
                    any(term.casefold() in answer_text for term in group) for group in case["points"]
                ),
                "expected_sources_present": set(case["source_ids"]).issubset(cited_ids),
                "answer": result.answer, "steps": result.steps, "evidence": result.citations,
                "raw_output": result.raw_output,
            }
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
            usage = result.usage.get("total_tokens", "-")
            print(f"{case['id']} {result.status:22} {result.elapsed_ms:5} ms  tokens={usage}  {result.error}", flush=True)


if __name__ == "__main__":
    main()
