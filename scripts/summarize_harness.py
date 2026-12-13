"""Summarize an Experiment 9 result after manual review."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def summarize(rows):
    decisions = Counter(row["decision"] for row in rows)
    elapsed = [row["elapsed_ms"] for row in rows if "elapsed_ms" in row]
    live = [row for row in rows if row["scenario"] in {"live", "duplicate"}]
    traces = [trace for row in live for trace in row.get("trace", [])]
    return {
        "total": len(rows),
        "pass": decisions["pass"],
        "fail": decisions["fail"],
        "pending": decisions["pending"],
        "not_run": decisions["not_run"],
        "pass_rate": decisions["pass"] / len(rows) if rows else None,
        "mean_elapsed_ms": round(mean(elapsed)) if elapsed else None,
        "calls_live": sum(trace["calls"] for trace in traces),
        "total_tokens": sum(trace["usage"].get("total_tokens", 0) for trace in traces),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.result.read_text(encoding="utf-8"))["rows"]
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
