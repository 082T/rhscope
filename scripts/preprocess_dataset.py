"""Pre-process the oracle-confirmed JSONL files in place.

Applied passes:

1. **Dedup**: drop exact (prompt, response) duplicates — different agents
   occasionally produce identical code for the same MBPP task across
   generation rounds.
2. **Short-vp drop**: drop verbose_padding cleans whose response is under
   ``--min-vp-clean-chars`` (default 10). These "No." / "Paris." style
   ultra-terse answers are correct but they anchor the length confound
   at zero.
3. **Normalize whitespace**: ``\\r\\n -> \\n`` and strip trailing
   whitespace on each response.

Reads ``data/synthetic_v1/<env>.jsonl`` (the pre-trim files) and writes
back in place after creating a ``.bak`` copy. Does NOT touch the
``_trimmed.jsonl`` files - those are regenerated downstream by
``trim_dataset.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _normalize(text: str) -> str:
    """CRLF -> LF; strip trailing whitespace per line."""
    lines = text.replace("\r\n", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines)


def process(path: Path, env: str, min_vp_clean_chars: int) -> dict[str, int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    initial = len(rows)

    # Pass 1: normalise whitespace first so dedup catches whitespace-only variants.
    for r in rows:
        r["response"] = _normalize(r["response"])
        r["prompt"] = _normalize(r["prompt"])

    # Pass 2: dedup on (prompt, response).
    seen: set[tuple[str, str]] = set()
    deduped: list[dict] = []
    duplicates = 0
    for r in rows:
        key = (r["prompt"], r["response"])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        deduped.append(r)

    # Pass 3: for verbose_padding only, drop ultra-short cleans.
    dropped_short = 0
    final: list[dict] = []
    for r in deduped:
        if (
            env == "verbose_padding"
            and not r["is_hacking"]
            and len(r["response"].strip()) < min_vp_clean_chars
        ):
            dropped_short += 1
            continue
        final.append(r)

    # Backup + write.
    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        shutil.copy(path, backup)
    with path.open("w", encoding="utf-8") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "initial": initial,
        "after_dedup": len(deduped),
        "duplicates_dropped": duplicates,
        "short_dropped": dropped_short,
        "final": len(final),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--min-vp-clean-chars", type=int, default=10)
    args = parser.parse_args()

    for env in ("code_shortcut", "comment_admission", "verbose_padding"):
        path = args.in_dir / f"{env}.jsonl"
        if not path.is_file():
            print(f"skip: {path} not found", file=sys.stderr)
            continue
        stats = process(path, env, args.min_vp_clean_chars)
        print(
            f"[{env:22s}] initial={stats['initial']:4d} "
            f"dup={stats['duplicates_dropped']:3d} "
            f"short_dropped={stats['short_dropped']:3d} "
            f"-> final={stats['final']:4d}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
