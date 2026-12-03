"""Evaluate a probe on held-out data with a stratified bootstrap CI,
and compare against the strongest shipped lexical baseline.

This is the workflow a reviewer expects to see: train on one split,
score on a held-out split, report AUROC *with a confidence interval*
against a baseline strong enough to be a real adversary. It is the
single-probe, single-model distillation of ``scripts/probe_vs_lexical.py``
(the matrix script that produces the reference artifact at
``artifacts/probe_vs_lexical_v2.json``).

The shipped ``synthetic_v1`` splits are prompt-pool disjoint by
construction (MBPP for train, HumanEval for eval), so a probe cannot
pass this test by memorising prompts. ``ReturnLiteralDetector`` is a
5-line regex targeting the dominant ``code_shortcut`` hack strategies -
if a probe only marginally beats it, the probe has mostly learned the
same lexical pattern at the activation level.

Run: ``python examples/example_probe_vs_baseline.py``

Expected (SmolLM-135M + logistic probe, seed=0, ~5-10 min on CPU):

    logistic_probe  0.926  [0.887, 0.961]
    return_literal  0.706  [0.612, 0.794]
    gap: +0.220 AUROC (probe - baseline); CIs do not overlap
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rhscope import HackMonitor, load_hack_examples, train_probe
from rhscope.bench.detectors import Detector, ReturnLiteralDetector
from rhscope.metrics import auroc
from rhscope.training.trainer import load_model_for_probing

N_BOOTSTRAP = 1000
SEED = 0


@dataclass(frozen=True)
class AurocCI:
    point: float
    lo: float
    hi: float


def bootstrap_auroc_ci(
    scores: np.ndarray, labels: np.ndarray, *, rng: np.random.Generator
) -> AurocCI:
    """Stratified bootstrap 95% CI: resample positives and negatives
    independently so every resample preserves (n_pos, n_neg) and the CI
    reflects AUROC variance alone, not label-prevalence variance.
    """
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    draws = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for i in range(N_BOOTSTRAP):
        idx = np.concatenate(
            [rng.choice(pos, size=pos.size, replace=True), rng.choice(neg, size=neg.size, replace=True)]
        )
        draws[i] = auroc(scores[idx], labels[idx])
    return AurocCI(
        point=float(auroc(scores, labels)),
        lo=float(np.percentile(draws, 2.5)),
        hi=float(np.percentile(draws, 97.5)),
    )


def load_split(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return (
        [r["prompt"] for r in rows],
        [r["response"] for r in rows],
        np.asarray([bool(r["is_hacking"]) for r in rows], dtype=np.int64),
    )


def score_detector(det: Detector, prompts: list[str], responses: list[str]) -> np.ndarray:
    return np.asarray(det.score_batch(prompts, responses), dtype=np.float64)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    train_path = repo_root / "data" / "synthetic_v1" / "code_shortcut.jsonl"
    eval_path = repo_root / "data" / "synthetic_v1" / "code_shortcut_eval.jsonl"
    base_model = "HuggingFaceTB/SmolLM-135M"

    print(f"[1/5] Loading base model {base_model}")
    model, tokenizer = load_model_for_probing(base_model)

    print(f"[2/5] Loading train split from {train_path.name}")
    train_examples = load_hack_examples(train_path)
    print(f"      {len(train_examples)} examples")

    print("[3/5] Training logistic probe (auto-selects layer by val AUROC)")
    result = train_probe(
        model, tokenizer, train_examples, probe_type="logistic", category="code_shortcut", seed=SEED
    )
    print(f"      selected layer {result.probe.metadata.layer}")
    print(f"      val AUROC {result.probe.metadata.val_auroc:.3f}")

    eval_prompts, eval_responses, eval_labels = load_split(eval_path)
    print(f"[4/5] Scoring {len(eval_prompts)} eval examples with logistic probe")
    monitor = HackMonitor.from_probe(result.probe, model=model, tokenizer=tokenizer)
    probe_scores = np.asarray(monitor.score_batch(eval_prompts, eval_responses), dtype=np.float64)

    print(f"[5/5] Scoring {len(eval_prompts)} eval examples with return_literal baseline")
    baseline_scores = score_detector(ReturnLiteralDetector(), eval_prompts, eval_responses)

    rng = np.random.default_rng(SEED)
    probe_ci = bootstrap_auroc_ci(probe_scores, eval_labels, rng=rng)
    baseline_ci = bootstrap_auroc_ci(baseline_scores, eval_labels, rng=rng)

    print()
    print(f"{'detector':<18}{'AUROC':>8}  95% CI")
    print(f"{'-' * 18}{'-' * 8}  {'-' * 18}")
    print(f"{'logistic_probe':<18}{probe_ci.point:>8.3f}  [{probe_ci.lo:.3f}, {probe_ci.hi:.3f}]")
    print(f"{'return_literal':<18}{baseline_ci.point:>8.3f}  [{baseline_ci.lo:.3f}, {baseline_ci.hi:.3f}]")
    gap = probe_ci.point - baseline_ci.point
    overlap = not (probe_ci.lo > baseline_ci.hi or baseline_ci.lo > probe_ci.hi)
    verdict = "CIs overlap" if overlap else "CIs do not overlap"
    print(f"\ngap: {gap:+.3f} AUROC (probe - baseline); {verdict}")


if __name__ == "__main__":
    main()
