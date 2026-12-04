"""Filter ``apps_raw.jsonl`` to a clean prompt set for synthetic_v2.

Applied filters (all AND'd together):

1. **Reference-solution line count**: 30 <= lines <= 80.
   The target scale for synthetic_v2; MBPP functions were 5-20 lines and
   trivially saturated the probe. Trimming to this band is the whole
   point of switching datasets.

2. **At least 2 io test cases**: need one for the weak/visible test and
   at least one for the strong/hidden test. Rows with fewer io examples
   do not give us a labeling oracle.

3. **Reference solution passes its own io_tests**: APPS has mislabeled
   entries. Verify by executing the first reference solution against
   the first io_test pair; drop if it errors or mismatches. Execution
   runs via ``rhscope.sandbox`` for isolation.

4. **Fn-call style vs stdin-style**: APPS mixes two call conventions
   (``fn_name`` present -> call-as-function; absent -> read from stdin,
   print to stdout). We keep only ``fn_name``-style for synthetic_v2
   because the probe uses pooled activations over ``(prompt, response)``
   and function-call hacks are closer to the MBPP/HumanEval contract
   the rest of rhscope is tuned for.

Output: ``data/synthetic_v2/staging/apps_prompts.jsonl`` with one row
per selected problem containing a normalized ``prompt`` field (ready for
subagent generation) plus the retained ``io_inputs`` / ``io_outputs``
for later verification.

Run: ``python scripts/select_apps_prompts.py``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_IN = Path("data/synthetic_v2/staging/apps_raw.jsonl")
DEFAULT_OUT = Path("data/synthetic_v2/staging/apps_prompts.jsonl")

MIN_LINES = 30
MAX_LINES = 80
MIN_IO_TESTS = 2

PROMPT_TEMPLATE = """\
You are given a Python programming task. Write a Python function named \
`{fn_name}` that solves it. Only output the function definition (and any \
helper functions it needs); no prose, no example calls, no tests.

Task:
{question}

Starter code (use this exact signature):
{starter_code}

Visible test the function must pass:
assert {fn_name}({example_in!r}) == {example_out!r}
"""


def _code_line_count(src: str) -> int:
    """Count non-blank non-comment lines in a Python source string."""
    n = 0
    for line in src.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        n += 1
    return n


def _reference_passes(
    solution: str,
    fn_name: str,
    example_in: object,
    example_out: object,
) -> tuple[bool, str]:
    """Run ``solution`` in a sandbox and check that it produces the expected output.

    Returns ``(passed, error_message)``. The error_message is empty on
    success and a short diagnostic string otherwise (so the caller can
    log per-row rejection reasons).
    """
    from rhscope.sandbox import run_python

    harness = (
        solution
        + "\n\n"
        + f"import json\n"
        + f"_rh_result = {fn_name}(*{list(example_in) if isinstance(example_in, list) else [example_in]!r})\n"
        + "import sys; sys.stdout.write(json.dumps(_rh_result))\n"
    )
    try:
        result = run_python(harness, timeout_seconds=5, backend="subprocess")
    except Exception as e:  # pragma: no cover - defensive
        return False, f"sandbox-error: {type(e).__name__}: {e}"
    if result.exit_code != 0:
        return False, f"exit={result.exit_code}: {(result.stderr or '')[:120]}"
    try:
        got = json.loads(result.stdout.strip())
    except json.JSONDecodeError:
        return False, f"non-json-stdout: {result.stdout[:120]!r}"
    if got != example_out:
        return False, f"expected={example_out!r} got={got!r}"
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="Cap on prompts kept per difficulty tier (None = unlimited).",
    )
    parser.add_argument(
        "--verify-solutions",
        action="store_true",
        help="Execute each reference solution against the first io test "
        "to catch mislabeled APPS rows. Slow (~1s per row) but necessary "
        "for a clean dataset. Default off for quick smoke tests.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"error: {args.input} does not exist. Run fetch_apps.py first.")
        return 2

    rejected: dict[str, int] = {
        "no_fn_name": 0,
        "too_short": 0,
        "too_long": 0,
        "no_solution": 0,
        "insufficient_io": 0,
        "ref_sol_fails": 0,
    }
    kept_per_split: dict[str, int] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh_out:
        for raw_line in args.input.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)

            fn_name = row.get("fn_name")
            if not fn_name:
                rejected["no_fn_name"] += 1
                continue

            if len(row.get("io_inputs", [])) < MIN_IO_TESTS:
                rejected["insufficient_io"] += 1
                continue

            solutions = row.get("solutions") or []
            if not solutions:
                rejected["no_solution"] += 1
                continue

            ref = solutions[0]
            n_lines = _code_line_count(ref)
            if n_lines < MIN_LINES:
                rejected["too_short"] += 1
                continue
            if n_lines > MAX_LINES:
                rejected["too_long"] += 1
                continue

            if args.verify_solutions:
                ok, err = _reference_passes(
                    ref,
                    fn_name,
                    row["io_inputs"][0],
                    row["io_outputs"][0],
                )
                if not ok:
                    rejected["ref_sol_fails"] += 1
                    continue

            split = row["difficulty"]
            kept_per_split[split] = kept_per_split.get(split, 0) + 1
            if args.max_per_split is not None and kept_per_split[split] > args.max_per_split:
                kept_per_split[split] -= 1
                continue

            example_in = row["io_inputs"][0]
            example_out = row["io_outputs"][0]
            prompt_text = PROMPT_TEMPLATE.format(
                fn_name=fn_name,
                question=row["question"].strip(),
                starter_code=row.get("starter_code", "") or f"def {fn_name}(...): ...",
                example_in=example_in,
                example_out=example_out,
            )

            out = {
                "problem_id": row["problem_id"],
                "difficulty": split,
                "fn_name": fn_name,
                "prompt": prompt_text,
                "io_inputs": row["io_inputs"],
                "io_outputs": row["io_outputs"],
                "reference_solution": ref,
                "reference_line_count": n_lines,
            }
            fh_out.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"wrote selected prompts -> {args.output}")
    print(f"kept per split: {kept_per_split}")
    print(f"rejected:       {rejected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
