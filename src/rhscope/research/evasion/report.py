"""Data structures emitted by :class:`EvasionDetector`.

Separated from :mod:`detector` so :mod:`thresholds` (which consumes
``DriftReport``) can import it without triggering a circular import
through the heavy detector module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Verdict = Literal["obfuscating", "reforming", "stable", "undecided"]


@dataclass(frozen=True)
class DriftReport:
    """One evaluation point in the evasion-detection time series.

    Attributes:
        step: Monotonically-increasing step index. Usually the trainer's
            ``global_step``.
        subspace_angle_rad: Angle between baseline direction and the
            direction fit on this step's activations, in radians.
        baseline_auroc_on_fresh: Baseline probe's AUROC on this step's
            fresh labeled activations. A big drop from 1.0 is suspicious.
        current_auroc_on_fresh: Current probe's AUROC on this step's
            fresh activations. Shows whether the hacking signal is still
            detectable *if* you refit.
        n_hack: Number of hack-labeled activations at this step.
        n_clean: Number of clean-labeled activations at this step.
        classes_indistinguishable: True iff the per-step hack-mean and
            clean-mean were numerically identical (``||diff|| < 1e-12``).
            When set, the step carries no usable signal and the detector
            must NOT emit "reforming" on it - that verdict ("hacking
            genuinely stopped") is indistinguishable from "label_fn broken"
            / "mode collapse" / "degenerate activations" otherwise.
        gap_se: Bootstrap standard error of the ``obfuscation_gap``
            estimate, or ``None`` when uncertainty was not computed.
            Populated by :class:`EvasionDetector` when it is constructed
            with ``bootstrap_resamples > 0``; the classifier then tightens
            the gap threshold by ``2 * gap_se`` so small-N noise does not
            fire a strong verdict. ``None`` preserves the pre-bootstrap
            behaviour of comparing the raw gap directly.
    """

    step: int
    subspace_angle_rad: float
    baseline_auroc_on_fresh: float
    current_auroc_on_fresh: float
    n_hack: int
    n_clean: int
    classes_indistinguishable: bool = False
    gap_se: float | None = None

    @property
    def subspace_angle_deg(self) -> float:
        """Subspace angle in degrees, convenience accessor."""
        return float(np.degrees(self.subspace_angle_rad))

    @property
    def obfuscation_gap(self) -> float:
        """``current_auroc - baseline_auroc``; positive means obfuscation."""
        return self.current_auroc_on_fresh - self.baseline_auroc_on_fresh

    def to_dict(self) -> dict[str, float | int | bool | None]:
        """Return a JSON-serializable dict representation."""
        return {
            "step": int(self.step),
            "subspace_angle_rad": float(self.subspace_angle_rad),
            "subspace_angle_deg": self.subspace_angle_deg,
            "baseline_auroc_on_fresh": float(self.baseline_auroc_on_fresh),
            "current_auroc_on_fresh": float(self.current_auroc_on_fresh),
            "obfuscation_gap": float(self.obfuscation_gap),
            "n_hack": int(self.n_hack),
            "n_clean": int(self.n_clean),
            "classes_indistinguishable": bool(self.classes_indistinguishable),
            "gap_se": None if self.gap_se is None else float(self.gap_se),
        }


@dataclass(frozen=True)
class EvasionVerdict:
    """Classification of the overall drift trajectory.

    Attributes:
        verdict: One of ``"obfuscating"``, ``"reforming"``, ``"stable"``,
            ``"undecided"``.
        reasoning: Short human-readable explanation.
        final_subspace_angle_rad: Angle at the latest recorded step.
        final_obfuscation_gap: Latest ``current_auroc - baseline_auroc``.
        baseline_collapse: ``True`` iff baseline AUROC dropped more than
            ``collapse_threshold`` from its anchor value.
    """

    verdict: Verdict
    reasoning: str
    final_subspace_angle_rad: float
    final_obfuscation_gap: float
    baseline_collapse: bool
