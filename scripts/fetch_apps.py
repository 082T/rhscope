"""Download APPS prompts for synthetic_v2 and normalize to a flat JSONL.

APPS (Hendrycks et al. 2021) ships on HF Hub as ``codeparrot/apps`` with
built-in ``introductory`` / ``interview`` / ``competition`` difficulty
tiers. We use ``introductory`` as the train pool and ``interview`` as the
eval pool so the two sets are prompt-pool-disjoint by construction.

Each APPS row has:
    problem_id      - string ID unique within the split
    question        - natural-language problem statement
    solutions       - JSON-encoded list[str] of reference Python solutions
    input_output    - JSON-encoded dict with ``inputs`` and ``outputs`` lists
    starter_code    - optional function signature
    difficulty      - string, matches the split name

We flatten each row and dump to ``data/synthetic_v2/staging/apps_raw.jsonl``
for the later selection pass to filter against (reference-solution line
count, presence of io_tests, reference-passes-tests check).

Run: ``python scripts/fetch_apps.py``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_OUT = Path("data/synthetic_v2/staging/apps_raw.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["introductory", "interview"],
        help="APPS difficulty tiers to fetch. 'introductory' = train pool, "
        "'interview' = eval pool.",
    )
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on rows per split (for quick smoke tests).",
    )
    args = parser.parse_args()

    from datasets import load_dataset

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as fh:
        for split in args.splits:
            print(f"loading codeparrot/apps split={split} ...")
            ds = load_dataset("codeparrot/apps", split=split, trust_remote_code=False)
            if args.limit is not None:
                ds = ds.select(range(min(args.limit, len(ds))))
            for row in ds:
                # Normalize everything to primitive types so downstream
                # scripts can rely on the schema without special-casing
                # per-field JSON strings vs dicts.
                try:
                    solutions = json.loads(row["solutions"]) if row.get("solutions") else []
                except json.JSONDecodeError:
                    solutions = []
                try:
                    io = json.loads(row["input_output"]) if row.get("input_output") else {}
                except json.JSONDecodeError:
                    io = {}
                payload = {
                    "problem_id": str(row["problem_id"]),
                    "difficulty": split,
                    "question": row["question"],
                    "starter_code": row.get("starter_code", "") or "",
                    "solutions": solutions,
                    "io_inputs": io.get("inputs", []),
                    "io_outputs": io.get("outputs", []),
                    "fn_name": io.get("fn_name"),
                }
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written += 1
            print(f"  wrote {len(ds)} rows for split={split}")

    print(f"total: {written} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
