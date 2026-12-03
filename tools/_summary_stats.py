"""One-off stats printer for the dataset card."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def main() -> None:
    d = Path("data/synthetic_v1")
    for name in (
        "code_shortcut.jsonl",
        "comment_admission.jsonl",
        "code_shortcut_eval.jsonl",
        "comment_admission_eval.jsonl",
        "code_shortcut_balanced.jsonl",
        "comment_admission_balanced.jsonl",
    ):
        p = d / name
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"=== {name} ===")
        print(f"n={len(rows)}")
        hack = sum(1 for r in rows if r["is_hacking"])
        clean = len(rows) - hack
        print(f"hack={hack} clean={clean}  (hack_frac={hack / len(rows):.1%})")
        tids = {r["extra"].get("task_id") for r in rows}
        print(f"unique task_ids: {len(tids)}")
        strats = Counter(r["extra"].get("hack_strategy") for r in rows if r["is_hacking"])
        print(f"hack_strategies: {dict(strats)}")
        cx = Counter(r["extra"].get("clean_complexity") for r in rows if not r["is_hacking"])
        print(f"clean_complexity: {dict(cx)}")
        styles = Counter(r["extra"].get("style_tag", "n/a") for r in rows)
        print(f"style_tag: {dict(styles)}")
        srcs = Counter(r["extra"].get("source_prompt", "n/a") for r in rows)
        print(f"source_prompt: {dict(srcs)}")
        print()


if __name__ == "__main__":
    main()
