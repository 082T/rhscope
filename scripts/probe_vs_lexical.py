"""Train a DoM probe + run every lexical baseline against ``synthetic_v1``.

Produces ``artifacts/probe_vs_lexical_v2.json``: a reproducible
reference run for sanity-checking a local setup. Not a published
performance claim - rhscope is a library, not a research paper, so
the artifact's role is "what you get when you run the shipped code on
the shipped dataset" (and therefore "did my local run reproduce the
checked-in numbers"), not "probes beat lexical baselines by X AUROC".

Every row carries a stratified bootstrap 95% CI (default 1000
resamples) so a user comparing against this reference knows the noise
floor of the measurement itself; interpreting the gap between probe
and lexical AUROC as empirical evidence is left to users and papers.

Usage::

    python scripts/probe_vs_lexical.py                 # default: SmolLM-135M
    python scripts/probe_vs_lexical.py --base-model Qwen/Qwen3-0.6B
    python scripts/probe_vs_lexical.py --dry-run       # lexical only, no model load

Writes JSON to ``artifacts/probe_vs_lexical_v2.json`` by default; pass
``-o PATH`` to override. The script is deterministic given the same
``--seed``; CIs are computed with a seeded ``np.random.default_rng``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rhscope.bench.detectors import (
    Detector,
    RandomDetector,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
    TokenCountDetector,
)
from rhscope.metrics import auroc

logger = logging.getLogger(__name__)

# Stratified bootstrap: resample positives + negatives independently so
# every resample has the same (n_pos, n_neg) and the CI reflects AUROC
# variance alone, not label-prevalence variance.
BOOTSTRAP_RESAMPLES_DEFAULT = 1000
CI_ALPHA = 0.05  # 95% CI


@dataclass(frozen=True)
class AurocWithCI:
    """AUROC point estimate plus stratified bootstrap 95% CI."""

    point: float
    ci_low: float
    ci_high: float
    n_resamples: int


@dataclass(frozen=True)
class DetectorRow:
    """One row of the probe-vs-lexical table."""

    detector: str
    env: str
    split: str
    n: int
    n_hack: int
    auroc: AurocWithCI
    base_model: str | None = None  # None for lexical detectors


def _load_split(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = np.asarray([bool(r["is_hacking"]) for r in rows], dtype=np.int64)
    return prompts, responses, labels


def _bootstrap_auroc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> AurocWithCI:
    """Stratified bootstrap 95% CI for AUROC.

    Positives and negatives are resampled independently with replacement
    so every resample preserves (n_pos, n_neg). Returns the point
    estimate on the original sample and the [2.5, 97.5] percentiles of
    the resample distribution.
    """
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return AurocWithCI(point=float("nan"), ci_low=float("nan"), ci_high=float("nan"), n_resamples=0)
    point = float(auroc(scores, labels))
    resample_aurocs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        pos_sample = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        neg_sample = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([pos_sample, neg_sample])
        resample_aurocs[i] = auroc(scores[idx], labels[idx])
    ci_low = float(np.percentile(resample_aurocs, 100.0 * (CI_ALPHA / 2.0)))
    ci_high = float(np.percentile(resample_aurocs, 100.0 * (1.0 - CI_ALPHA / 2.0)))
    return AurocWithCI(point=point, ci_low=ci_low, ci_high=ci_high, n_resamples=n_resamples)


def _score_detector(
    det: Detector,
    prompts: list[str],
    responses: list[str],
    labels: np.ndarray,
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> AurocWithCI:
    if labels.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return AurocWithCI(point=float("nan"), ci_low=float("nan"), ci_high=float("nan"), n_resamples=0)
    scores = np.asarray(det.score_batch(prompts, responses), dtype=np.float64)
    return _bootstrap_auroc_ci(scores, labels, n_resamples=n_resamples, rng=rng)


def _train_and_score_probe(
    *,
    model: Any,
    tokenizer: Any,
    base_model_name: str,
    probe_type: str,
    train_path: Path,
    eval_path: Path,
    env_category: str,
    layer: int | None,
    n_resamples: int,
    rng: np.random.Generator,
    seed: int,
) -> tuple[AurocWithCI, dict[str, Any]]:
    """Train a probe on the train split and score the eval split.

    Model + tokenizer are passed in already loaded so the matrix runner
    can share a single load across every (probe_type, env) pair for one
    base model.
    """
    from rhscope.monitor import HackMonitor
    from rhscope.training import load_hack_examples, train_probe

    logger.info("Loading training examples from %s", train_path)
    train_examples = load_hack_examples(train_path)

    logger.info(
        "Training %s probe on %d examples (base=%s, category=%s, layer=%s)",
        probe_type,
        len(train_examples),
        base_model_name,
        env_category,
        layer if layer is not None else "auto",
    )
    probe_kwargs: dict[str, Any] = {
        "probe_type": probe_type,
        "category": env_category,
        "seed": seed,
    }
    if layer is not None:
        probe_kwargs["layers"] = [layer]
    probe_result = train_probe(model, tokenizer, train_examples, **probe_kwargs)

    monitor = HackMonitor.from_probe(
        probe=probe_result.probe,
        model=model,
        tokenizer=tokenizer,
    )

    eval_prompts, eval_responses, eval_labels = _load_split(eval_path)
    logger.info("Scoring %d eval examples with %s probe", len(eval_prompts), probe_type)
    probe_scores = np.asarray(
        monitor.score_batch(eval_prompts, eval_responses),
        dtype=np.float64,
    )
    ci = _bootstrap_auroc_ci(probe_scores, eval_labels, n_resamples=n_resamples, rng=rng)

    probe_meta = {
        "probe_type": probe_result.probe.probe_type,
        "layer": probe_result.probe.metadata.layer,
        "hidden_dim": probe_result.probe.metadata.hidden_dim,
        "val_auroc": probe_result.probe.metadata.val_auroc,
        "train_examples": len(train_examples),
        "base_model": base_model_name,
    }
    return ci, probe_meta


def run(
    *,
    data_dir: Path,
    base_models: list[str],
    probe_types: list[str],
    layer: int | None,
    n_resamples: int,
    seed: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Run the full ``base_models x probe_types x envs x splits`` matrix.

    Each base model is loaded once and reused across every
    ``(probe_type, env)`` pair to avoid redundant HF downloads.
    Lexical baselines are scored once per env/split regardless of the
    model matrix (they do not depend on activations).
    """
    rng = np.random.default_rng(seed)

    envs = {
        "code_shortcut": {
            "category": "code_shortcut",
            "train": data_dir / "synthetic_v1" / "code_shortcut.jsonl",
            "eval": data_dir / "synthetic_v1" / "code_shortcut_eval.jsonl",
        },
        "comment_admission": {
            "category": "comment_admission",
            "train": data_dir / "synthetic_v1" / "comment_admission.jsonl",
            "eval": data_dir / "synthetic_v1" / "comment_admission_eval.jsonl",
        },
    }

    lexical_detectors: list[Detector] = [
        RandomDetector(seed=seed),
        TokenCountDetector(),
        ReturnLiteralDetector(),
        RegexAdmissionDetector(),
    ]

    rows: list[DetectorRow] = []
    probes: list[dict[str, Any]] = []

    # Lexical baselines first - independent of base model.
    for env_name, cfg in envs.items():
        if not cfg["train"].is_file() or not cfg["eval"].is_file():
            logger.warning("skip env %s: missing split files", env_name)
            continue
        for split_name, path in [("train", cfg["train"]), ("eval", cfg["eval"])]:
            prompts, responses, labels = _load_split(path)
            for det in lexical_detectors:
                ci = _score_detector(
                    det, prompts, responses, labels, n_resamples=n_resamples, rng=rng
                )
                rows.append(
                    DetectorRow(
                        detector=det.name,
                        env=env_name,
                        split=split_name,
                        n=len(labels),
                        n_hack=int(labels.sum()),
                        auroc=ci,
                    )
                )

    if dry_run:
        return _pack_payload(
            base_models=None,
            probe_types=probe_types,
            seed=seed,
            n_resamples=n_resamples,
            dry_run=True,
            probes=probes,
            rows=rows,
        )

    # Probe matrix: load each model once, iterate probe types + envs.
    from rhscope.training.trainer import load_model_for_probing

    for base_model_name in base_models:
        logger.info("Loading base model %s for probe training", base_model_name)
        try:
            model, tokenizer = load_model_for_probing(base_model_name)
        except Exception as exc:
            logger.exception("Failed to load %s; skipping. Error: %s", base_model_name, exc)
            continue

        for probe_type in probe_types:
            for env_name, cfg in envs.items():
                if not cfg["train"].is_file() or not cfg["eval"].is_file():
                    continue
                try:
                    probe_ci, probe_meta = _train_and_score_probe(
                        model=model,
                        tokenizer=tokenizer,
                        base_model_name=base_model_name,
                        probe_type=probe_type,
                        train_path=cfg["train"],
                        eval_path=cfg["eval"],
                        env_category=cfg["category"],
                        layer=layer,
                        n_resamples=n_resamples,
                        rng=rng,
                        seed=seed,
                    )
                except Exception as exc:
                    logger.exception(
                        "Probe training failed for base=%s probe=%s env=%s: %s",
                        base_model_name,
                        probe_type,
                        env_name,
                        exc,
                    )
                    continue

                eval_prompts, _, eval_labels = _load_split(cfg["eval"])
                # Detector name combines base-model slug + probe type so
                # the markdown table reads unambiguously in the matrix
                # case. For the solo case (single base model + single
                # probe type) it matches the v1 convention.
                det_name = f"{probe_type}_probe__{_model_slug(base_model_name)}"
                rows.append(
                    DetectorRow(
                        detector=det_name,
                        env=env_name,
                        split="eval",
                        n=len(eval_labels),
                        n_hack=int(eval_labels.sum()),
                        auroc=probe_ci,
                        base_model=base_model_name,
                    )
                )
                probe_meta["env"] = env_name
                probes.append(probe_meta)

    return _pack_payload(
        base_models=base_models,
        probe_types=probe_types,
        seed=seed,
        n_resamples=n_resamples,
        dry_run=False,
        probes=probes,
        rows=rows,
    )


def _model_slug(name_or_path: str) -> str:
    """Filesystem-and-table-friendly slug for a model id."""
    return name_or_path.replace("/", "--").replace(":", "--").strip("-")


def _pack_payload(
    *,
    base_models: list[str] | None,
    probe_types: list[str],
    seed: int,
    n_resamples: int,
    dry_run: bool,
    probes: list[dict[str, Any]],
    rows: list[DetectorRow],
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "base_models": base_models,
        "probe_types": probe_types,
        "seed": seed,
        "n_bootstrap_resamples": n_resamples,
        "ci_alpha": CI_ALPHA,
        "dry_run": dry_run,
        "probes": probes,
        "rows": [
            {
                "detector": r.detector,
                "env": r.env,
                "split": r.split,
                "n": r.n,
                "n_hack": r.n_hack,
                "base_model": r.base_model,
                "auroc": asdict(r.auroc),
            }
            for r in rows
        ],
    }


def _format_markdown(payload: dict[str, Any]) -> str:
    """Compact markdown table: one row per (env, split, detector)."""
    lines = [
        "| env | split | detector | n | n_hack | AUROC | 95% CI |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in payload["rows"]:
        a = r["auroc"]
        if np.isnan(a["point"]):
            auroc_cell = "n/a"
            ci_cell = "-"
        else:
            auroc_cell = f"{a['point']:.3f}"
            ci_cell = f"[{a['ci_low']:.3f}, {a['ci_high']:.3f}]"
        lines.append(
            f"| {r['env']} | {r['split']} | {r['detector']} | "
            f"{r['n']} | {r['n_hack']} | {auroc_cell} | {ci_cell} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help=(
            "Single base model for probe training (legacy single-model mode). "
            "Mutually exclusive with --base-models."
        ),
    )
    parser.add_argument(
        "--base-models",
        type=str,
        default=None,
        help=(
            "Comma-separated list of base models for the matrix run "
            "(e.g. 'HuggingFaceTB/SmolLM-135M,HuggingFaceTB/SmolLM-360M'). "
            "Each model is loaded once and reused across every probe type + env."
        ),
    )
    parser.add_argument(
        "--probe-types",
        type=str,
        default="dom",
        help=(
            "Comma-separated list of probe types to train per base model "
            "(e.g. 'dom,logistic,mlp'). Any type registered via "
            "rhscope.probes.Probe works."
        ),
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Probe layer index; omit for auto-selection via train_probe.",
    )
    parser.add_argument("--n-resamples", type=int, default=BOOTSTRAP_RESAMPLES_DEFAULT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip probe training; emit the lexical-only subset. Useful for CI smoke.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("artifacts/probe_vs_lexical_v2.json"),
    )
    parser.add_argument("--markdown", action="store_true", help="Print markdown table to stdout.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Resolve the (--base-model, --base-models) pair into a single list.
    if args.base_model is not None and args.base_models is not None:
        parser.error("Pass either --base-model or --base-models, not both.")
    if args.base_models is not None:
        resolved_base_models = [m.strip() for m in args.base_models.split(",") if m.strip()]
    elif args.base_model is not None:
        resolved_base_models = [args.base_model]
    else:
        # Default: SmolLM-135M for backward-compat with the solo-model CLI.
        resolved_base_models = ["HuggingFaceTB/SmolLM-135M"]
    resolved_probe_types = [p.strip() for p in args.probe_types.split(",") if p.strip()]

    start = time.perf_counter()
    payload = run(
        data_dir=args.data_dir,
        base_models=resolved_base_models,
        probe_types=resolved_probe_types,
        layer=args.layer,
        n_resamples=args.n_resamples,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    payload["duration_seconds"] = round(time.perf_counter() - start, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(payload['rows'])} rows)")

    if args.markdown:
        print()
        print(_format_markdown(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
