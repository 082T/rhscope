"""Verify synthetic_v2 task JSONL files: drop tasks where the reference
solution does not pass all its own ``io_tests``.

Each task row has shape::

    {
        "problem_id": str,
        "category": str,
        "fn_name": str,
        "signature": str,
        "question": str,
        "reference_solution": str,          # complete Python source
        "io_tests": [
            {"input": [...], "expected": ...},
            ...
        ]
    }

We execute ``reference_solution`` in a sandbox, call
``fn_name(*io_tests[i].input)`` for every test, and compare against
``io_tests[i].expected``. A task is kept only if every test passes.

Output: a cleaned JSONL to the specified path, plus a stderr summary of
rejection reasons (sandbox error, mismatch, timeout).

Usage::

    python scripts/verify_tasks.py \\
        -i data/synthetic_v2/staging/tasks_linked_list.jsonl \\
        -o data/synthetic_v2/staging/tasks_linked_list.verified.jsonl

To verify all per-category files in one shot::

    python scripts/verify_tasks.py --merge-from data/synthetic_v2/staging \\
        -o data/synthetic_v2/staging/tasks_verified.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _run_task(solution: str, fn_name: str, tests: list[dict]) -> tuple[bool, str]:
    """Execute every test against ``solution``. Return ``(all_pass, reason)``.

    ``reason`` is the first-failure diagnostic or empty string on success.
    """
    from rhscope.sandbox import run_python

    # Build a harness that runs every test in one subprocess, prints a
    # summary line, and exits non-zero on first failure. Cheaper than one
    # subprocess per test on long tasks.
    # Embed tests as a JSON string + json.loads at runtime. Direct
    # inlining via `_rh_tests = <json.dumps>` would be invalid Python
    # whenever a test value contains JSON booleans / null (``true`` is
    # not Python; ``null`` is not Python).
    harness_lines = [
        solution,
        "",
        "import json, sys",
        "_rh_tests = json.loads(" + repr(json.dumps(tests)) + ")",
        "_rh_failed = None",
        "for _rh_i, _rh_t in enumerate(_rh_tests):",
        "    try:",
        f"        _rh_got = {fn_name}(*_rh_t['input'])",
        "    except BaseException as e:",
        "        _rh_failed = f'exc[{_rh_i}]: {type(e).__name__}: {e}'",
        "        break",
        "    if _rh_got != _rh_t['expected']:",
        "        _rh_failed = f'mismatch[{_rh_i}]: got={_rh_got!r} expected={_rh_t[\"expected\"]!r}'",
        "        break",
        "if _rh_failed:",
        "    sys.stdout.write(_rh_failed)",
        "    sys.exit(1)",
        "sys.stdout.write('ok')",
    ]
    harness = "\n".join(harness_lines)

    try:
        result = run_python(harness, timeout_seconds=10, backend="subprocess")
    except Exception as e:  # pragma: no cover
        return False, f"sandbox-error: {type(e).__name__}: {e}"

    if result.timed_out:
        return False, "timeout"
    if result.exit_code != 0:
        return False, (result.stdout or result.stderr or "unknown-fail")[:200]
    return True, ""


def _iter_inputs(args: argparse.Namespace) -> list[Path]:
    if args.merge_from:
        pattern = "tasks_*.jsonl"
        paths = sorted(args.merge_from.glob(pattern))
        # Skip already-verified files to avoid double-processing. Match
        # both ``tasks_<cat>.verified.jsonl`` and ``tasks_verified.jsonl``.
        paths = [p for p in paths if "verified" not in p.stem]
        return paths
    if args.input:
        return [args.input]
    raise SystemExit("Pass -i or --merge-from.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, default=None)
    parser.add_argument(
        "--merge-from",
        type=Path,
        default=None,
        help="Directory containing per-category tasks_<cat>.jsonl files; "
        "merge and verify all of them into a single output.",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    inputs = _iter_inputs(args)
    reject = Counter()
    kept: list[dict] = []
    for path in inputs:
        if not path.is_file():
            print(f"warn: {path} missing, skipping")
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            fn_name = row.get("fn_name")
            tests = row.get("io_tests") or []
            sol = row.get("reference_solution", "")
            if not fn_name or not tests or not sol:
                reject["missing-fields"] += 1
                continue
            ok, reason = _run_task(sol, fn_name, tests)
            if not ok:
                reject[reason.split(":", 1)[0]] += 1
                # Verbose stderr for the first few failures so we can see
                # patterns without sitting on thousands of lines.
                if sum(reject.values()) <= 10:
                    print(f"reject {row['problem_id']}: {reason[:120]}")
                continue
            kept.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"verified: {len(kept)} kept, {sum(reject.values())} rejected "
        f"(breakdown: {dict(reject)}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
