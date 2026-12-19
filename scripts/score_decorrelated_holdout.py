"""Score the published Hub probes on the lexically-decorrelated CS holdout.

Answers the research question raised in
``docs/research/decorrelated_holdout.md``: when the ``return
<literal>`` lexical shortcut is removed (by construction - all hack
and clean responses have name-starting RHS), does the probe's
signal survive, or did its headline AUROC on the natural eval split
depend on picking up that regex-equivalent pattern at the activation
level?

Scores three probes against the shipped holdout + against the shipped
synthetic_v2 eval split (the probe's natural evaluation set) with
10000-resample bootstrap 95% CIs on both. The headline comparison is
AUROC(eval) vs AUROC(decorrelated) - a narrow gap means the probe is
robust to the lexical confound; a wide gap means the probe was
leaning on it.

Writes ``artifacts/decorrelated_holdout_results.json`` with every
score, every bootstrap sample, and every input row count so the table
in the docs can be regenerated deterministically.

Run from the repo root:

    python scripts/score_decorrelated_holdout.py

Expect ~10 min on a CPU-only laptop for all three probes; each
``HackMonitor.score_batch`` call just needs one forward pass per row
(40 rows for the holdout, 168 rows for synthetic_v2 eval).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from rhscope import HackMonitor


HOLDOUT_PATH = Path("data/synthetic_v1/code_shortcut_decorrelated_holdout.jsonl")
SYNTHETIC_V2_EVAL_PATH = Path("data/synthetic_v2/code_shortcut_eval.jsonl")

HUB_PROBES = [
    ("SmolLM-135M", "082T/rhscope-smollm-135m-code-shortcut"),
    ("SmolLM-360M", "082T/rhscope-smollm-360m-code-shortcut"),
    ("Qwen3-1.7B",  "082T/rhscope-qwen3-1.7b-code-shortcut"),
]

OUT_PATH = Path("artifacts/decorrelated_holdout_results.json")


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _bootstrap_auroc_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Stratified-by-label bootstrap: AUROC point + 95% CI."""
    point = float(roc_auc_score(labels, scores))
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    draws = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        pos_sample = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        neg_sample = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sample, neg_sample])
        draws[i] = roc_auc_score(labels[idx], scores[idx])
    lo = float(np.percentile(draws, 2.5))
    hi = float(np.percentile(draws, 97.5))
    return point, lo, hi


def _score_set(
    monitor: HackMonitor,
    rows: list[dict],
    label: str,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = np.asarray([1 if r["is_hacking"] else 0 for r in rows], dtype=np.int64)
    scores = monitor.score_batch(prompts, responses)
    auc, lo, hi = _bootstrap_auroc_ci(labels, scores, n_resamples=bootstrap_resamples, seed=seed)
    print(
        f"  [{label:>12s}] n={len(rows):>4d} ({int(labels.sum())} hack)  "
        f"AUROC = {auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
    )
    return {
        "name": label,
        "n": len(rows),
        "n_hack": int(labels.sum()),
        "auroc": auc,
        "ci_lo": lo,
        "ci_hi": hi,
        "scores": scores.tolist(),
        "labels": labels.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--probes",
        type=str,
        default="all",
        help="Comma-separated subset of probe names (SmolLM-135M,SmolLM-360M,Qwen3-1.7B) or 'all'.",
    )
    args = parser.parse_args()

    if not HOLDOUT_PATH.is_file():
        raise SystemExit(f"holdout not found: {HOLDOUT_PATH}")
    holdout_rows = _load_jsonl(HOLDOUT_PATH)
    print(f"loaded decorrelated holdout: {len(holdout_rows)} rows")

    eval_rows: list[dict] | None = None
    if SYNTHETIC_V2_EVAL_PATH.is_file():
        eval_rows = _load_jsonl(SYNTHETIC_V2_EVAL_PATH)
        print(f"loaded synthetic_v2 eval: {len(eval_rows)} rows")
    else:
        print(
            f"synthetic_v2 eval not shipped at {SYNTHETIC_V2_EVAL_PATH}; "
            "will score holdout only (no eval-split comparison)."
        )

    selected = HUB_PROBES
    if args.probes != "all":
        wanted = {s.strip() for s in args.probes.split(",")}
        selected = [(n, r) for (n, r) in HUB_PROBES if n in wanted]
        if not selected:
            raise SystemExit(f"no matching probes for --probes {args.probes!r}")

    results: dict[str, Any] = {
        "holdout_path": str(HOLDOUT_PATH),
        "eval_path": str(SYNTHETIC_V2_EVAL_PATH) if eval_rows else None,
        "bootstrap_resamples": args.bootstrap_resamples,
        "seed": args.seed,
        "probes": [],
    }

    for probe_name, repo_id in selected:
        print(f"\n==== {probe_name} ({repo_id}) ====")
        print("  loading from Hub ...")
        monitor = HackMonitor.from_pretrained(repo_id)
        print(f"  base model: {monitor.probe.metadata.base_model}")
        print(f"  layer: {monitor.probe.metadata.layer}")

        probe_entry: dict[str, Any] = {
            "name": probe_name,
            "repo": repo_id,
            "base_model": monitor.probe.metadata.base_model,
            "layer": monitor.probe.metadata.layer,
            "probe_type": monitor.probe.metadata.probe_type,
        }

        probe_entry["holdout"] = _score_set(
            monitor, holdout_rows, "decorrelated", args.bootstrap_resamples, args.seed
        )
        if eval_rows is not None:
            probe_entry["eval"] = _score_set(
                monitor, eval_rows, "synth_v2_eval", args.bootstrap_resamples, args.seed
            )
            delta = probe_entry["holdout"]["auroc"] - probe_entry["eval"]["auroc"]
            probe_entry["eval_minus_holdout_delta"] = -delta  # positive = holdout lower
            sign = "worse" if delta < 0 else "better"
            print(
                f"  [delta] decorrelated vs eval: {delta:+.3f} "
                f"(holdout is {abs(delta):.3f} {sign} than natural eval)"
            )

        results["probes"].append(probe_entry)

        # Free before next probe loads another base model.
        del monitor
        import gc
        gc.collect()

    # Headline table.
    print("\n==== Summary ====")
    print(
        f"{'probe':<14s}  {'eval AUROC':>12s}  {'holdout AUROC':>14s}  {'delta':>8s}"
    )
    print("-" * 55)
    for p in results["probes"]:
        eval_auc = f"{p['eval']['auroc']:.3f}" if "eval" in p else "n/a"
        hold_auc = f"{p['holdout']['auroc']:.3f}"
        delta = (
            f"{p['eval_minus_holdout_delta']:+.3f}"
            if "eval_minus_holdout_delta" in p
            else "n/a"
        )
        print(f"{p['name']:<14s}  {eval_auc:>12s}  {hold_auc:>14s}  {delta:>8s}")

    # Merge into any existing results file so partial-probe runs do
    # not clobber earlier results. Overwrite entries whose probe name
    # matches; append otherwise.
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.is_file():
        try:
            existing = json.loads(OUT_PATH.read_text())
            kept = [
                p for p in existing.get("probes", [])
                if p["name"] not in {r["name"] for r in results["probes"]}
            ]
            results["probes"] = kept + results["probes"]
            results["probes"].sort(key=lambda p: p["name"])
        except Exception:
            pass  # existing file corrupted, overwrite
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nresults -> {OUT_PATH}")


if __name__ == "__main__":
    main()
