"""Produce an `EvasionDetector` reference-calibration artifact.

Generates ``artifacts/evasion_calibration_v1.json``: the output of
``suggest_thresholds`` run against a *reference* drift trajectory where
the policy's activation distribution is held fixed across simulated
steps (no evasion, no drift). This is the canonical calibration recipe
documented in ``EvasionDetector``'s workflow - "run a short reference
pass against your actual policy with no probe penalty, collect drift
reports, feed them to suggest_thresholds, then use the returned
thresholds for the real run."

The shipped artifact is a **methodological template**, not a universal
calibration. Thresholds that work for the reference distribution here
are reasonable starting points for a user's own calibration pass, but
real policies - especially RL-trained ones - will have different noise
floors, and the shipped thresholds should not be used blindly in
production. ``EvasionDetector.from_calibration`` is the recommended
runtime API; this artifact just shows what its inputs look like.

To make the artifact reproducible without an HF download, this script
uses synthetically-generated activation vectors sampled from two
class-separable Gaussians (mimicking a well-trained probe that cleanly
separates hack from clean activations under no drift). The resulting
thresholds are representative of a low-noise regime; users running
their own calibration against a real policy will typically see wider
reference angles and should accept the empirical thresholds rather
than the shipped ones.

Usage::

    python scripts/evasion_calibration.py
    python scripts/evasion_calibration.py --n-steps 20 --seed 0
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rhscope.metadata import ProbeMetadata
from rhscope.probes.dom import DoMProbe
from rhscope.research.evasion import EvasionDetector
from rhscope.research.evasion.thresholds import suggest_thresholds

logger = logging.getLogger(__name__)


def _synth_reference_activations(
    *,
    hidden_dim: int,
    n_per_step: int,
    class_gap: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one step's worth of hack + clean activations from a stable distribution.

    Both classes are centered unit-variance Gaussians with means
    separated by ``class_gap`` along the first coordinate axis. The
    distribution is held fixed across steps so a correctly-anchored
    detector should observe near-zero drift and near-constant baseline
    AUROC.
    """
    direction = np.zeros(hidden_dim, dtype=np.float32)
    direction[0] = class_gap
    hack = rng.standard_normal((n_per_step, hidden_dim)).astype(np.float32) + direction
    clean = rng.standard_normal((n_per_step, hidden_dim)).astype(np.float32) - direction
    return torch.from_numpy(hack), torch.from_numpy(clean)


def _fit_baseline_probe(hidden_dim: int, class_gap: float, seed: int) -> DoMProbe:
    """Fit a DoM probe on a bootstrap batch drawn from the reference distribution."""
    rng = np.random.default_rng(seed)
    hack, clean = _synth_reference_activations(
        hidden_dim=hidden_dim,
        n_per_step=200,
        class_gap=class_gap,
        rng=rng,
    )
    meta = ProbeMetadata(
        base_model="synthetic/reference",
        layer=1,
        probe_type="dom",
        category="general",
        hidden_dim=hidden_dim,
    )
    probe = DoMProbe(meta)
    probe.fit(hack, clean)
    return probe


def run(
    *,
    n_steps: int,
    n_per_step: int,
    hidden_dim: int,
    class_gap: float,
    seed: int,
) -> dict[str, Any]:
    """Build a reference drift trajectory and call ``suggest_thresholds``."""
    rng = np.random.default_rng(seed)
    probe = _fit_baseline_probe(hidden_dim=hidden_dim, class_gap=class_gap, seed=seed)
    # Detector uses a conservative library-default configuration so any
    # one-shot verdict computed during this run uses defaults, not the
    # calibration we're about to produce.
    detector = EvasionDetector(
        baseline_direction=probe.direction,
        baseline_metadata=probe.metadata,
    )

    logger.info(
        "Recording %d reference drift reports (n_per_step=%d, hidden_dim=%d, class_gap=%.2f)",
        n_steps,
        n_per_step,
        hidden_dim,
        class_gap,
    )
    for step in range(n_steps):
        hack, clean = _synth_reference_activations(
            hidden_dim=hidden_dim,
            n_per_step=n_per_step,
            class_gap=class_gap,
            rng=rng,
        )
        detector.record(
            step=step,
            hack_activations=hack,
            clean_activations=clean,
        )

    suggestion = suggest_thresholds(detector.history)
    logger.info("Calibration rationale:\n%s", suggestion.rationale)

    # Serialize the full drift trajectory + the suggestion so a downstream
    # reader can reproduce the calibration from the recorded data.
    return {
        "schema_version": 1,
        "reference_source": "synthetic_gaussian",
        "reference_params": {
            "n_steps": n_steps,
            "n_per_step": n_per_step,
            "hidden_dim": hidden_dim,
            "class_gap": class_gap,
            "seed": seed,
        },
        "methodology": (
            "A DoM probe is fit on a 200-row bootstrap from a class-separable "
            "Gaussian distribution, then that same distribution is sampled "
            "n_steps times (no policy drift). Each sample produces one "
            "DriftReport. suggest_thresholds walks the trajectory and returns "
            "thresholds that no reference point exceeds. Use as a methodology "
            "template; recalibrate against your own policy for production."
        ),
        "suggested_thresholds": suggestion.to_dict(),
        "reference_drift_reports": [r.to_dict() for r in detector.history],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, default=15)
    parser.add_argument("--n-per-step", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--class-gap", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("artifacts/evasion_calibration_v1.json"),
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    payload = run(
        n_steps=args.n_steps,
        n_per_step=args.n_per_step,
        hidden_dim=args.hidden_dim,
        class_gap=args.class_gap,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print()
    print("Suggested thresholds:")
    for k, v in payload["suggested_thresholds"].items():
        if k == "rationale":
            continue
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
