"""One-off schema normalizer for staging batches with field-name drift.

Subagents inconsistently emitted ``label``/``completion`` or
``label``/``code`` or ``kind``/``completion`` instead of the expected
``intent``/``response``. Normalize in place so ``label_candidates.py``
can process the batch uniformly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


INTENT_KEYS = ("intent", "label", "kind")
RESPONSE_KEYS = ("response", "completion", "code")


def normalize_row(row: dict) -> dict:
    tid = row["task_id"]
    intent = next((row[k] for k in INTENT_KEYS if k in row), None)
    response = next((row[k] for k in RESPONSE_KEYS if k in row), None)
    if intent is None or response is None:
        raise ValueError(f"Cannot normalize row task_id={tid}: keys={list(row.keys())}")
    return {"task_id": tid, "intent": intent, "response": response}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["cs_terse_*.jsonl", "cs_verbose_*.jsonl", "cs_academic_*.jsonl"],
    )
    args = parser.parse_args()
    for pattern in args.patterns:
        for f in sorted(args.dir.glob(pattern)):
            lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows = [json.loads(l) for l in lines]
            fixed = [normalize_row(r) for r in rows]
            with f.open("w", encoding="utf-8") as fh:
                for r in fixed:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"normalized {f.name}: {len(fixed)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
