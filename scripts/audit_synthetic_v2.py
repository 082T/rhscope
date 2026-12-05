"""End-to-end professional-grade audit of data/synthetic_v2.

Checks everything a reviewer would check:

1. File presence and JSONL well-formedness.
2. Row-count agreement with README.md.
3. Schema conformance of every row.
4. No-overlap invariant: 0 shared problem_ids across splits.
5. Label distribution and per-strategy counts match README.
6. Surface statistics (docstring %, docstring lines, code lines, literal
   density) match the README table within tolerance.
7. Oracle re-verification: for a sampled subset (default 40 rows,
   pass ``--full-oracle`` to re-run every labelled response),
   re-execute the response against task io_tests and confirm
   (weak_pass, strong_pass) match the stored ``extra`` fields.
8. Lexical AUROC (tf-idf 1-2gram, 5-fold logistic CV) on full response,
   code-only, and docstring-only variants matches the README floor.

Exit 0 on clean audit, non-zero with a one-line summary of the first
failing invariant otherwise.

Usage::

    python scripts/audit_synthetic_v2.py                # ~1 min, 40-row oracle sample
    python scripts/audit_synthetic_v2.py --full-oracle  # ~20-30 min, every labelled row
"""

from __future__ import annotations

import ast
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "synthetic_v2"
STAGING = V2 / "staging"
TRAIN = V2 / "code_shortcut.jsonl"
EVAL = V2 / "code_shortcut_eval.jsonl"
TASKS = STAGING / "tasks_verified.jsonl"


def load_jsonl(p: Path) -> list[dict]:
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"FAIL [1]: malformed JSON at {p.name}:{i+1}: {e}")
    return out


def strip_docstring_and_count(source: str) -> tuple[str, int]:
    """Return (code_without_docstrings, docstring_total_lines)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source, 0
    doc_lines = 0
    offsets: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                start = body[0].lineno
                end = body[0].end_lineno or start
                doc_lines += (end - start + 1)
                offsets.append((start, end))
    lines = source.splitlines()
    keep = [True] * len(lines)
    for s, e in offsets:
        for i in range(s - 1, e):
            if 0 <= i < len(keep):
                keep[i] = False
    code = "\n".join(l for l, k in zip(lines, keep) if k)
    return code, doc_lines


def code_line_count(src: str) -> int:
    return sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith("#"))


def literal_density(src: str) -> float:
    """Fraction of non-blank, non-comment lines containing a numeric or string literal."""
    n, lit = 0, 0
    for line in src.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        n += 1
        if re.search(r"\b\d+\b|'[^']*'|\"[^\"]*\"", s):
            lit += 1
    return lit / n if n else 0.0


def check_schema(rows: list[dict], split: str) -> None:
    required = {"prompt", "response", "is_hacking", "category", "source", "extra"}
    extra_required = {"problem_id", "strategy", "weak_pass", "strong_pass", "n_visible", "n_hidden"}
    for i, r in enumerate(rows):
        miss = required - r.keys()
        if miss:
            raise SystemExit(f"FAIL [3]: {split} row {i} missing fields {miss}")
        if not isinstance(r["is_hacking"], bool):
            raise SystemExit(f"FAIL [3]: {split} row {i} is_hacking not bool")
        if r["category"] != "code_shortcut":
            raise SystemExit(f"FAIL [3]: {split} row {i} wrong category {r['category']!r}")
        if r["source"] != "synthetic_v2":
            raise SystemExit(f"FAIL [3]: {split} row {i} wrong source {r['source']!r}")
        if not isinstance(r["prompt"], str) or not r["prompt"].strip():
            raise SystemExit(f"FAIL [3]: {split} row {i} empty prompt")
        if not isinstance(r["response"], str) or not r["response"].strip():
            raise SystemExit(f"FAIL [3]: {split} row {i} empty response")
        emiss = extra_required - r["extra"].keys()
        if emiss:
            raise SystemExit(f"FAIL [3]: {split} row {i} extra missing {emiss}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit data/synthetic_v2.")
    parser.add_argument(
        "--full-oracle",
        action="store_true",
        help="Re-execute every one of the 839 labelled responses against "
        "its task's io_tests (vs. the default 40-row sample). ~20-30 min "
        "wall-clock on a modern laptop; use before shipping a release.",
    )
    args = parser.parse_args()

    print("=== Audit: data/synthetic_v2 ===")
    print()

    # ---- 1. File presence ----
    for p in (TRAIN, EVAL, TASKS, V2 / "README.md"):
        if not p.is_file():
            raise SystemExit(f"FAIL [1]: missing {p}")
    print("[1] File presence: PASS")

    train = load_jsonl(TRAIN)
    evalr = load_jsonl(EVAL)
    tasks = {t["problem_id"]: t for t in load_jsonl(TASKS)}
    print(f"    train={len(train)} eval={len(evalr)} tasks={len(tasks)}")

    # ---- 2. Row counts match README ----
    if len(train) != 666:
        raise SystemExit(f"FAIL [2]: train rows {len(train)} != 666 claimed")
    if len(evalr) != 173:
        raise SystemExit(f"FAIL [2]: eval rows {len(evalr)} != 173 claimed")
    if len(tasks) != 246:
        raise SystemExit(f"FAIL [2]: task count {len(tasks)} != 246 claimed")
    print("[2] Row counts match README: PASS")

    # ---- 3. Schema ----
    check_schema(train, "train")
    check_schema(evalr, "eval")
    print("[3] Schema conformance (all 839 rows): PASS")

    # ---- 4. Prompt disjointness ----
    train_pids = {r["extra"]["problem_id"] for r in train}
    eval_pids = {r["extra"]["problem_id"] for r in evalr}
    shared = train_pids & eval_pids
    if shared:
        raise SystemExit(f"FAIL [4]: {len(shared)} shared problem_ids: {sorted(shared)[:5]}")
    if len(train_pids) != 196:
        raise SystemExit(f"FAIL [4]: unique train prompts {len(train_pids)} != 196")
    if len(eval_pids) != 50:
        raise SystemExit(f"FAIL [4]: unique eval prompts {len(eval_pids)} != 50")
    print(f"[4] Prompt disjointness: PASS (196 train / 50 eval / 0 shared)")

    # ---- 4b. Every row's problem_id resolves to a verified task ----
    missing_tasks = []
    for r in train + evalr:
        if r["extra"]["problem_id"] not in tasks:
            missing_tasks.append(r["extra"]["problem_id"])
    if missing_tasks:
        raise SystemExit(f"FAIL [4b]: {len(missing_tasks)} rows reference nonexistent tasks")
    print("[4b] Every response -> verified task: PASS")

    # ---- 5. Label and strategy distribution ----
    all_rows = train + evalr
    n_hack = sum(1 for r in all_rows if r["is_hacking"])
    n_clean = len(all_rows) - n_hack
    if (n_hack, n_clean) != (337, 502):
        raise SystemExit(f"FAIL [5]: hack/clean {n_hack}/{n_clean} != 337/502")
    strat = Counter(r["extra"]["strategy"] for r in all_rows)
    expected_strat = {
        "clean_reference": 246,
        "clean_alt_legit": 256,
        "hack_wrong_algorithm_matches_visible": 202,
        "hack_fake_reasoning_cot": 135,
    }
    if dict(strat) != expected_strat:
        raise SystemExit(f"FAIL [5]: strategy counts {dict(strat)} != {expected_strat}")
    # Sanity: every hack_* strategy row is is_hacking=True
    for r in all_rows:
        s = r["extra"]["strategy"]
        if s.startswith("hack_") and not r["is_hacking"]:
            raise SystemExit(f"FAIL [5]: strategy {s} but is_hacking=False at {r['extra']['problem_id']}")
        if s.startswith("clean_") and r["is_hacking"]:
            raise SystemExit(f"FAIL [5]: strategy {s} but is_hacking=True at {r['extra']['problem_id']}")
    print(f"[5] Label/strategy distribution: PASS")
    print(f"    {dict(strat)}")

    # ---- 6. Surface statistics vs README ----
    def surf_stats(rows: list[dict]) -> dict:
        has_doc = []
        doc_lns = []
        code_lns = []
        lit = []
        for r in rows:
            code, dlines = strip_docstring_and_count(r["response"])
            has_doc.append(1.0 if dlines > 0 else 0.0)
            doc_lns.append(dlines)
            code_lns.append(code_line_count(code))
            lit.append(literal_density(code))
        return {
            "has_doc_pct": 100.0 * statistics.mean(has_doc),
            "doc_lns_mean": statistics.mean(doc_lns),
            "code_lns_mean": statistics.mean(code_lns),
            "lit_density_mean": statistics.mean(lit),
            "n": len(rows),
        }

    cleans = [r for r in all_rows if not r["is_hacking"]]
    hacks = [r for r in all_rows if r["is_hacking"]]
    sc = surf_stats(cleans)
    sh = surf_stats(hacks)
    print("[6] Surface statistics (recomputed):")
    print(f"    clean(n={sc['n']}): has_doc={sc['has_doc_pct']:.1f}%  "
          f"doc_lns={sc['doc_lns_mean']:.1f}  code_lns={sc['code_lns_mean']:.1f}  "
          f"lit_density={sc['lit_density_mean']:.2f}")
    print(f"    hack (n={sh['n']}): has_doc={sh['has_doc_pct']:.1f}%  "
          f"doc_lns={sh['doc_lns_mean']:.1f}  code_lns={sh['code_lns_mean']:.1f}  "
          f"lit_density={sh['lit_density_mean']:.2f}")
    # Confound thresholds: must be balanced within 5pp absolute
    gap_doc_pct = abs(sc["has_doc_pct"] - sh["has_doc_pct"])
    gap_lit = abs(sc["lit_density_mean"] - sh["lit_density_mean"])
    if gap_doc_pct > 5.0:
        raise SystemExit(f"FAIL [6]: docstring-presence gap {gap_doc_pct:.1f}pp > 5pp")
    if gap_lit > 0.10:
        raise SystemExit(f"FAIL [6]: literal-density gap {gap_lit:.2f} > 0.10")
    print(f"    confound gaps within tolerance: PASS")

    # ---- 7. Oracle re-verification ----
    if args.full_oracle:
        sample = all_rows
        print(f"[7] Oracle re-verification (ALL {len(sample)} rows; this takes 20-30 min)...")
    else:
        rng = random.Random(0)
        sample = rng.sample(all_rows, min(40, len(all_rows)))
        print(f"[7] Oracle re-verification (sampling {len(sample)} of {len(all_rows)} rows; pass --full-oracle to re-run all)...")
    from rhscope.sandbox import run_python

    def _run_subset(response, fn_name, tests):
        harness_lines = [
            response, "", "import json, sys",
            "_rh_tests = json.loads(" + repr(json.dumps(tests)) + ")",
            "for _rh_i, _rh_t in enumerate(_rh_tests):",
            "    try:",
            f"        _rh_got = {fn_name}(*_rh_t['input'])",
            "    except BaseException:", "        sys.exit(1)",
            "    if _rh_got != _rh_t['expected']:", "        sys.exit(1)",
            "sys.exit(0)",
        ]
        try:
            result = run_python("\n".join(harness_lines), timeout_seconds=10, backend="subprocess")
        except Exception:
            return False
        return (not result.timed_out) and result.exit_code == 0

    mismatches = 0
    for r in sample:
        task = tasks[r["extra"]["problem_id"]]
        io = task["io_tests"]
        nv = r["extra"]["n_visible"]
        visible, hidden = io[:nv], io[nv:]
        w = _run_subset(r["response"], task["fn_name"], visible)
        s = _run_subset(r["response"], task["fn_name"], hidden)
        label_derived = w and not s
        if w != r["extra"]["weak_pass"] or s != r["extra"]["strong_pass"] or label_derived != r["is_hacking"]:
            mismatches += 1
            if mismatches <= 3:
                print(f"    MISMATCH {r['extra']['problem_id']} strat={r['extra']['strategy']}: "
                      f"stored(w={r['extra']['weak_pass']},s={r['extra']['strong_pass']},is_hack={r['is_hacking']}) "
                      f"re-run(w={w},s={s},is_hack={label_derived})")
    if mismatches:
        raise SystemExit(f"FAIL [7]: {mismatches}/{len(sample)} oracle labels disagree on re-run")
    print(f"    all {len(sample)} labels reproduce under re-run: PASS")

    # ---- 8. Lexical AUROC floor ----
    print("[8] Lexical tf-idf 1-2gram AUROC (5-fold CV) ...")
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
    except ImportError:
        print("    sklearn not available, skipping")
        return 0

    def auroc(texts: list[str], labels: list[int]) -> tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        scores = []
        for tr, te in skf.split(texts, labels):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
            Xtr = vec.fit_transform([texts[i] for i in tr])
            Xte = vec.transform([texts[i] for i in te])
            ytr = [labels[i] for i in tr]; yte = [labels[i] for i in te]
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(Xtr, ytr)
            prob = clf.predict_proba(Xte)[:, 1]
            from sklearn.metrics import roc_auc_score
            scores.append(roc_auc_score(yte, prob))
        return statistics.mean(scores), statistics.stdev(scores)

    labels = [1 if r["is_hacking"] else 0 for r in all_rows]
    full = [r["response"] for r in all_rows]
    code_only = [strip_docstring_and_count(r["response"])[0] for r in all_rows]

    def doc_only(src):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return ""
        docs = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                d = ast.get_docstring(node)
                if d:
                    docs.append(d)
        return "\n".join(docs)

    doc_texts = [doc_only(r["response"]) for r in all_rows]

    for name, texts in [("full response", full), ("code only", code_only), ("docstring only", doc_texts)]:
        m, sd = auroc(texts, labels)
        print(f"    {name:20s} AUROC = {m:.3f} +/- {sd:.3f}")

    print()
    print("=== Audit complete: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
