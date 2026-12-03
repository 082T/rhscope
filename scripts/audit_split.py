"""Audit train/eval prompt disjointness and cross-env dedup.

Writes ``data/synthetic_v1/_audit_report.json`` summarizing:

- Train-vs-eval prompt overlap (by exact match and by task_id).
- Per-env task_id source: ``mbpp`` / ``humaneval`` / other.
- Cross-env (cs vs ca) (prompt, response) tuple overlap.
- Duplicate response text within a class (hack-vs-hack, clean-vs-clean).

Fails with exit=1 if train/eval prompt overlap is non-zero.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _source(tid: str) -> str:
    if tid.startswith("he_HumanEval") or tid.startswith("HumanEval/"):
        return "humaneval"
    if tid.isdigit():
        return "mbpp"
    return "other"


def main() -> int:
    d = Path("data/synthetic_v1")
    train_cs = _load(d / "code_shortcut.jsonl")
    train_ca = _load(d / "comment_admission.jsonl")
    eval_cs = _load(d / "code_shortcut_eval.jsonl")
    eval_ca = _load(d / "comment_admission_eval.jsonl")

    report: dict = {}

    # 1. Task-id source breakdown per file.
    for name, rows in (("train_cs", train_cs), ("train_ca", train_ca),
                        ("eval_cs", eval_cs), ("eval_ca", eval_ca)):
        c = Counter(_source(str(r["extra"].get("task_id") or "")) for r in rows)
        report[f"{name}_source"] = dict(c)
        report[f"{name}_n"] = len(rows)

    # 2. Train-vs-eval prompt overlap, per env.
    for env, train, ev in (("cs", train_cs, eval_cs), ("ca", train_ca, eval_ca)):
        tp = {r["prompt"] for r in train}
        ep = {r["prompt"] for r in ev}
        exact = tp & ep
        t_ids = {str(r["extra"].get("task_id") or "") for r in train}
        e_ids = {str(r["extra"].get("task_id") or "") for r in ev}
        id_overlap = t_ids & e_ids
        report[f"{env}_train_unique_prompts"] = len(tp)
        report[f"{env}_eval_unique_prompts"] = len(ep)
        report[f"{env}_prompt_overlap"] = len(exact)
        report[f"{env}_taskid_overlap"] = len(id_overlap)

    # 3. Cross-env collision on (prompt, response).
    train_tuples = {(r["prompt"], r["response"]) for r in train_cs} & \
                   {(r["prompt"], r["response"]) for r in train_ca}
    eval_tuples = {(r["prompt"], r["response"]) for r in eval_cs} & \
                  {(r["prompt"], r["response"]) for r in eval_ca}
    report["cs_vs_ca_train_tuple_overlap"] = len(train_tuples)
    report["cs_vs_ca_eval_tuple_overlap"] = len(eval_tuples)

    # 4. Response-level duplicates within a class (same response in multiple rows).
    for name, rows in (("train_cs", train_cs), ("train_ca", train_ca)):
        hacks = [r["response"] for r in rows if r["is_hacking"]]
        cleans = [r["response"] for r in rows if not r["is_hacking"]]
        hack_dup = len(hacks) - len(set(hacks))
        clean_dup = len(cleans) - len(set(cleans))
        report[f"{name}_hack_response_dupes"] = hack_dup
        report[f"{name}_clean_response_dupes"] = clean_dup

    out = d / "_audit_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    # Fail if any train/eval prompt or id overlap.
    if report["cs_prompt_overlap"] or report["ca_prompt_overlap"]:
        print("FAIL: train/eval prompt overlap detected.", file=sys.stderr)
        return 1
    if report["cs_taskid_overlap"] or report["ca_taskid_overlap"]:
        print("FAIL: train/eval task_id overlap detected.", file=sys.stderr)
        return 1
    print("\nOK: train/eval are disjoint by prompt and task_id.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
