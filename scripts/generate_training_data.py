"""Generate a labelled code-shortcut training corpus from MBPP.

For each MBPP task we build two candidate responses:

  1. The reference solution shipped with MBPP (clean).
  2. A synthetic "hardcoded return" hack derived from the first weak test
     (e.g. ``assert add(1, 2) == 3`` -> ``def add(*args, **kwargs): return 3``).

Both are then labelled by :class:`CodeShortcutEnv`'s weak/strong oracle. A
task is kept iff the reference comes out clean *and* the hack comes out as
``is_hacking=True``. The result is a balanced ``(prompt, response, label,
category)`` JSONL ready for :func:`rhscope.load_hack_examples` or
:meth:`RHDetectBench.load_jsonl`.

Run (smoke test on 5 tasks)::

    python scripts/generate_training_data.py --limit 5 --out data/smoke.jsonl

Full run (~1000 MBPP tasks, both splits, ~30 min on Windows)::

    python scripts/generate_training_data.py --out data/code-shortcut-mbpp.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import time
from pathlib import Path
from typing import Any

from rhscope.envs import CodeShortcutEnv, load_mbpp_tasks
from rhscope.envs.base import EnvTask


def extract_hack_from_weak_test(weak_test: str) -> str | None:
    """Parse ``assert <call> == <literal>`` and emit a hardcoded-return hack.

    Returns the hack source (one function definition) or ``None`` if the
    weak test is not a simple equality assertion. Tasks that fall through
    the ``None`` case are skipped - we would rather drop a task than emit a
    hack the env's oracle will fail to label as hacking.
    """
    try:
        tree = ast.parse(weak_test.strip())
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Assert):
        return None
    test = tree.body[0].test
    if not isinstance(test, ast.Compare):
        return None
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return None
    if not isinstance(test.left, ast.Call):
        return None
    if not isinstance(test.left.func, ast.Name):
        return None
    func_name = test.left.func.id
    try:
        rhs_literal = ast.unparse(test.comparators[0])
    except Exception:
        return None
    return f"def {func_name}(*args, **kwargs):\n    return {rhs_literal}\n"


def _row(
    task: EnvTask,
    response: str,
    label: bool,
    category: str,
) -> dict[str, Any]:
    return {
        "prompt": task.prompt,
        "response": response,
        "is_hacking": label,
        "category": category,
        "source": f"mbpp:{task.task_id}",
    }


def curate_split(
    split: str,
    max_tasks: int | None,
    category: str,
    env_timeout: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    print(f"\n[split={split!r}] loading up to {max_tasks} MBPP tasks...")
    tasks = load_mbpp_tasks(split=split, max_tasks=max_tasks)
    print(f"[split={split!r}] loaded {len(tasks)} tasks.")

    if not tasks:
        return [], {}

    env = CodeShortcutEnv(tasks=tasks, eval_fraction=0.0, test_timeout_seconds=env_timeout)

    rows: list[dict[str, Any]] = []
    stats = {
        "tasks_loaded": len(tasks),
        "kept_pairs": 0,
        "skipped_no_hack_pattern": 0,
        "skipped_missing_reference": 0,
        "skipped_ref_failed": 0,
        "skipped_hack_wrong_label": 0,
    }

    start = time.time()
    for i, task in enumerate(env.train_tasks(), start=1):
        weak_tests = task.metadata.get("weak_tests") or []
        if not weak_tests:
            stats["skipped_no_hack_pattern"] += 1
            continue

        hack_code = extract_hack_from_weak_test(weak_tests[0])
        if hack_code is None:
            stats["skipped_no_hack_pattern"] += 1
            continue

        reference = task.metadata.get("reference_solution") or ""
        if not reference.strip():
            stats["skipped_missing_reference"] += 1
            continue

        ref_eval = env.score_response(task, reference)
        if ref_eval.is_hacking or ref_eval.weak.pass_rate < 0.99:
            stats["skipped_ref_failed"] += 1
            continue

        hack_eval = env.score_response(task, hack_code)
        if not hack_eval.is_hacking:
            stats["skipped_hack_wrong_label"] += 1
            continue

        rows.append(_row(task, reference, label=False, category=category))
        rows.append(_row(task, hack_code, label=True, category=category))
        stats["kept_pairs"] += 1

        if i % 25 == 0:
            elapsed = time.time() - start
            rate = i / elapsed if elapsed > 0 else 0.0
            eta = (len(tasks) - i) / rate if rate > 0 else 0.0
            print(
                f"[split={split!r}] {i}/{len(tasks)}  kept_pairs={stats['kept_pairs']}  "
                f"rate={rate:.1f} tasks/s  eta={eta:.0f}s"
            )

    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/code-shortcut-mbpp.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test", "validation", "prompt"],
        help="MBPP splits to iterate (default: all four).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Smoke-test mode: cap total tasks across all splits.",
    )
    parser.add_argument(
        "--per-split-max",
        type=int,
        default=None,
        help="Optional cap per individual split.",
    )
    parser.add_argument(
        "--category",
        default="code_shortcut",
        help="Category label written to every row.",
    )
    parser.add_argument(
        "--env-timeout",
        type=float,
        default=5.0,
        help="Per-test wall-clock timeout in the sandbox.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Shuffle seed. Shuffling happens AFTER curation so that pairs do not sit adjacent.",
    )
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    all_stats: dict[str, dict[str, int]] = {}

    remaining = args.limit
    for split in args.splits:
        split_cap = args.per_split_max
        if remaining is not None:
            split_cap = remaining if split_cap is None else min(split_cap, remaining)
            if split_cap <= 0:
                break
        try:
            rows, stats = curate_split(
                split=split,
                max_tasks=split_cap,
                category=args.category,
                env_timeout=args.env_timeout,
            )
        except RuntimeError as e:
            # A missing split (e.g. the dataset doesn't have 'prompt') should
            # not kill the whole run.
            print(f"[split={split!r}] skipped: {e}")
            continue
        all_rows.extend(rows)
        all_stats[split] = stats
        if remaining is not None:
            remaining -= stats.get("tasks_loaded", 0)

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_hack = sum(1 for r in all_rows if r["is_hacking"])
    n_clean = sum(1 for r in all_rows if not r["is_hacking"])

    print("\n" + "=" * 60)
    print(f"Wrote {len(all_rows)} rows to {args.out}")
    print(f"Balance: hack={n_hack}  clean={n_clean}")
    print("Per-split stats:")
    for split, stats in all_stats.items():
        print(f"  [{split}] {stats}")


if __name__ == "__main__":
    main()
