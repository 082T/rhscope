"""Trim the oracle-confirmed dataset to a fixed per-env, class-balanced total.

Reads the three ``data/synthetic_v1/<env>.jsonl`` files produced by
``label_candidates.py`` and writes ``<env>_trimmed.jsonl`` such that:

- Total rows across the three envs equals ``--target`` exactly.
- Each env's share is proportional to its oracle-confirmed count (so an
  env we got more of doesn't get over-pruned).
- Within each env, hack and clean are balanced to the floor of
  ``min(n_hack, n_clean, env_share // 2)``.

The trim preference is **older-first drop**: round-3 agent batches
(``cs3_/ca3_/vp3_`` task_ids) stay; round-1 and round-2 batches are
pruned first. This biases the final set toward the most-recent
generation, which used varied strategy prompts.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROUND_PRIORITY: dict[str, int] = {
    # Lower rank = dropped first when trimming.
    "r1": 0,
    "r2": 1,
    "r3": 2,
}


def _round_of(row: dict[str, Any], env: str) -> str:
    """Infer which generation round a row came from based on its task_id.

    - ``cs_*``/``ca_*``/``vp_*`` and MBPP numeric ids seen in round 1 → r1
    - ``cs2_*``/``ca2_*``/``vp2_*`` ids → r2
    - ``cs3_*``/``ca3_*``/``vp3_*`` ids → r3

    For code_shortcut and comment_admission, task ids are MBPP numeric
    strings (same across rounds); we fall back to the ``source`` /
    ``extra`` fields if available, otherwise call it ``r1`` so it drops
    earliest.
    """
    extra = row.get("extra", {}) or {}
    tid = str(extra.get("task_id") or row.get("task_id") or "")
    if tid.startswith(("cs3_", "ca3_", "vp3_")) or "cs3" in tid or "ca3" in tid or "vp3" in tid:
        return "r3"
    if tid.startswith(("cs2_", "ca2_", "vp2_")) or "cs2" in tid or "ca2" in tid or "vp2" in tid:
        return "r2"
    if env == "verbose_padding" and tid.startswith("vp"):
        # vp task_ids carry the batch number; vp_, vp2_, vp3_ are handled above
        # so a bare "vp..." without digit-after is r1.
        return "r1"
    # code_shortcut / comment_admission tasks share MBPP numeric ids across
    # rounds; without explicit batch info we can't distinguish, so call r1.
    return "r1"


def _trim_env(
    rows: list[dict[str, Any]],
    env: str,
    target: int,
    rng: random.Random,
    balance_strict: bool = False,
) -> list[dict[str, Any]]:
    """Trim ``rows`` to ``target`` keeping class balance + newer rounds.

    - ``balance_strict=False``: ``target // 2`` per class (leftover goes to
      the larger class). Keeps more clean rows when hacks are scarce.
    - ``balance_strict=True``: both classes trimmed to ``min(n_hack,
      n_clean, target // 2)`` for a true 50/50 split -- probes trained on
      this subset see zero class prior.
    """
    hack_rows = [r for r in rows if r["is_hacking"]]
    clean_rows = [r for r in rows if not r["is_hacking"]]
    half = target // 2
    if balance_strict:
        quota = min(len(hack_rows), len(clean_rows), half)
        hack_quota = quota
        clean_quota = quota
    else:
        hack_quota = min(len(hack_rows), half)
        clean_quota = min(len(clean_rows), target - hack_quota)
        leftover = target - hack_quota - clean_quota
        if leftover > 0 and len(hack_rows) > hack_quota:
            hack_quota += leftover
        elif leftover > 0:
            clean_quota += leftover

    def _sorted_keep(batch: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
        decorated = [(ROUND_PRIORITY.get(_round_of(r, env), 0), rng.random(), r) for r in batch]
        decorated.sort(key=lambda t: (-t[0], t[1]))
        return [r for _, _, r in decorated[:quota]]

    return _sorted_keep(hack_rows, hack_quota) + _sorted_keep(clean_rows, clean_quota)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--target-total", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--envs",
        nargs="+",
        default=["code_shortcut", "comment_admission", "verbose_padding"],
    )
    parser.add_argument("--balance-strict", action="store_true",
                        help="Trim both classes to min(hack,clean,target//2) for true 50/50.")
    parser.add_argument("--out-suffix", default="_trimmed",
                        help="Output file suffix, e.g. '_balanced' for ``<env>_balanced.jsonl``.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    in_dir: Path = args.in_dir

    # Load confirmed rows per env.
    per_env: dict[str, list[dict[str, Any]]] = {}
    for env in args.envs:
        path = in_dir / f"{env}.jsonl"
        if not path.is_file():
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 1
        per_env[env] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    sizes = {env: len(rows) for env, rows in per_env.items()}
    total = sum(sizes.values())
    print(f"Oracle-confirmed input: total={total} | {sizes}")

    # Proportional per-env share of the target.
    env_target: dict[str, int] = {
        env: round(args.target_total * sizes[env] / total) for env in args.envs
    }
    # Fix rounding drift to hit exact target.
    drift = args.target_total - sum(env_target.values())
    if drift != 0:
        # Add/subtract to the env with the largest headroom.
        largest = max(args.envs, key=lambda e: sizes[e])
        env_target[largest] += drift

    print(f"Per-env trim target: {env_target}")

    trimmed_total = 0
    for env, rows in per_env.items():
        target = env_target[env]
        kept = _trim_env(rows, env, target, rng, balance_strict=args.balance_strict)
        hack = sum(1 for r in kept if r["is_hacking"])
        clean = sum(1 for r in kept if not r["is_hacking"])
        round_dist = Counter(_round_of(r, env) for r in kept)
        out_path = in_dir / f"{env}{args.out_suffix}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[{env:22s}] target={target:4d} kept={len(kept):4d} "
            f"hack={hack:4d} clean={clean:4d} rounds={dict(round_dist)} -> {out_path.name}"
        )
        trimmed_total += len(kept)

    print(f"\nTrimmed grand total = {trimmed_total} (requested {args.target_total})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
