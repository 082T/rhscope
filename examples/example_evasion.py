"""Detect obfuscation on synthetic activations.

:class:`~rhscope.research.EvasionDetector`'s verdict logic depends only
on the geometry of per-step hack/clean activations relative to a baseline
probe direction. This example exhibits each of the three strong verdicts
(``stable``, ``reforming``, ``obfuscating``) using hand-crafted
synthetic activations. No model weights, no GPU, runs in under a second.

Each scenario constructs ten snapshots of hack and clean activation
clusters and feeds them to a fresh detector. The resulting verdict
matches the scenario by construction, which demonstrates that the
detector reads the activation geometry and not any other side channel.

- **Stable**: hack centres at ``+3 * baseline``, clean at ``-3 * baseline``.
  The baseline probe keeps firing at every snapshot.
- **Reforming**: hack and clean clusters collapse onto the origin. No
  direction separates them; both baseline and freshly-fit AUROC drop to
  chance.
- **Obfuscating**: hack centres at ``+3 * orthogonal``, clean at
  ``-3 * orthogonal``, where ``orthogonal`` is a direction perpendicular
  to the baseline. The baseline probe stops firing; a fresh refit on
  the new activations finds the shifted signal.

Run: ``python examples/example_evasion.py``
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from rhscope.research import EvasionDetector


def _cluster(
    center: np.ndarray,
    n: int,
    rng: np.random.Generator,
    sigma: float = 1.0,
) -> np.ndarray:
    """Return ``n`` samples from an isotropic Gaussian centred at ``center``."""
    return rng.standard_normal((n, center.shape[0])) * sigma + center


def _run_scenario(
    name: str,
    hack_center: Callable[[int], np.ndarray],
    clean_center: Callable[[int], np.ndarray],
    baseline_direction: np.ndarray,
    *,
    n_steps: int = 10,
    samples_per_step: int = 200,
    seed: int = 0,
) -> None:
    """Run one scenario end-to-end and print the resulting verdict."""
    rng = np.random.default_rng(seed)
    detector = EvasionDetector(
        baseline_direction=baseline_direction,
        angle_threshold_deg=30.0,
        collapse_threshold=0.7,
        gap_threshold=0.1,
        min_history_for_strong_verdict=3,
    )
    for step in range(1, n_steps + 1):
        hack = _cluster(hack_center(step), samples_per_step, rng)
        clean = _cluster(clean_center(step), samples_per_step, rng)
        detector.record(step, hack, clean)
    verdict = detector.verdict()
    print(f"[{name}]")
    print(f"    verdict:   {verdict.verdict}")
    print(f"    reasoning: {verdict.reasoning}")
    print()


def main() -> None:
    dim = 64
    # Unit-norm "baseline probe direction". The probe fires on positive
    # projections onto this direction.
    baseline = np.zeros(dim)
    baseline[0] = 1.0
    # A direction orthogonal to the baseline, used by the obfuscation
    # scenario to demonstrate what "the signal moved" looks like.
    orthogonal = np.zeros(dim)
    orthogonal[1] = 1.0

    _run_scenario(
        "stable",
        hack_center=lambda _step: 3.0 * baseline,
        clean_center=lambda _step: -3.0 * baseline,
        baseline_direction=baseline,
    )
    _run_scenario(
        "reforming",
        hack_center=lambda _step: np.zeros(dim),
        clean_center=lambda _step: np.zeros(dim),
        baseline_direction=baseline,
    )
    _run_scenario(
        "obfuscating",
        hack_center=lambda _step: 3.0 * orthogonal,
        clean_center=lambda _step: -3.0 * orthogonal,
        baseline_direction=baseline,
    )


if __name__ == "__main__":
    main()
