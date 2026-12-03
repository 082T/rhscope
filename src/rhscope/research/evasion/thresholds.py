"""Threshold calibration for :class:`EvasionDetector`.

Standalone module so the suggestion helper and its sanity-floor constants
(``COLLAPSE_FLOOR`` / ``GAP_FLOOR``) can be imported without pulling in
the full detector / torch path. The detector consumes the suggestions
via :meth:`EvasionDetector.from_calibration`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rhscope.research.evasion.geometry import ANGLE_CEILING_DEG
from rhscope.research.evasion.report import DriftReport

# Lower bounds that the calibration helper refuses to go below. The
# baseline AUROC floor prevents calibrating against a lucky reference
# run into a detector that only fires below random; the gap floor
# prevents under-sensitising the detector to small obfuscation shifts
# just because one reference run happened to have very tight gaps.
# Public so user code that wires its own calibration logic can
# reference the same constants.
COLLAPSE_FLOOR = 0.5
GAP_FLOOR = 0.05


@dataclass(frozen=True)
class SuggestedThresholds:
    """Calibrated thresholds returned by :func:`suggest_thresholds`.

    Attributes:
        angle_threshold_deg: Suggested ``angle_threshold_deg`` for the
            detector, in degrees.
        collapse_threshold: Suggested baseline-AUROC ``collapse_threshold``.
        gap_threshold: Suggested obfuscation ``gap_threshold``.
        n_reference_reports: Number of reference drift reports the
            thresholds were calibrated against.
        rationale: Human-readable multi-line explanation of how each
            threshold was derived. Print this before accepting the
            thresholds in a research-sensitive context.
    """

    angle_threshold_deg: float
    collapse_threshold: float
    gap_threshold: float
    n_reference_reports: int
    rationale: str

    def to_dict(self) -> dict[str, float | int | str]:
        """Return a JSON-serializable dict representation."""
        return {
            "angle_threshold_deg": float(self.angle_threshold_deg),
            "collapse_threshold": float(self.collapse_threshold),
            "gap_threshold": float(self.gap_threshold),
            "n_reference_reports": int(self.n_reference_reports),
            "rationale": str(self.rationale),
        }


def suggest_thresholds(
    reference_reports: Sequence[DriftReport],
    *,
    angle_safety_margin_deg: float = 5.0,
    collapse_safety_margin: float = 0.1,
    gap_safety_margin: float = 0.05,
    min_reference_reports: int = 3,
) -> SuggestedThresholds:
    """Suggest detector thresholds calibrated against a reference run's drift reports.

    The intended workflow is:

    1. Run a short reference pass against your actual policy with no probe
       penalty attached (``penalty_coef=0.0``). Collect drift reports with
       :class:`EvasionCallback` into a reference :class:`EvasionDetector`.
    2. Pass that detector's ``history`` to this function.
    3. Use the returned thresholds (or
       :meth:`EvasionDetector.from_calibration`) for the real run.

    The strategy is intentionally simple and interpretable: for each
    threshold, find the "most anomalous" value observed on the reference
    (highest angle, lowest baseline AUROC, largest obfuscation gap), then
    push the threshold just past it by a safety margin. The guarantee is
    that no point on the reference exceeds the resulting thresholds, so
    a `stable` verdict on the reference data is preserved.

    Args:
        reference_reports: Drift reports from a reference calibration
            pass. Typically ``reference_detector.history``. Order does
            not matter.
        angle_safety_margin_deg: Degrees to add above
            ``max(reference_angles_deg)``. Default ``5.0``.
        collapse_safety_margin: Added below
            ``min(reference_baseline_auroc)``. The resulting threshold
            is floored at ``0.5`` so a lucky reference can't calibrate
            you into firing only below random classifier performance.
            Default ``0.1``.
        gap_safety_margin: Added above ``max(reference_gaps)``. The
            resulting threshold is floored at ``0.05`` so a reference
            with unusually tight gaps can't under-sensitise the detector.
            Default ``0.05``.
        min_reference_reports: Minimum number of reports required to
            produce a suggestion. Default ``3``. Below this the
            ``max``/``min`` statistics are single-point noise and the
            function raises.

    Returns:
        A :class:`SuggestedThresholds` with the three numerical
        thresholds plus a human-readable rationale.

    Raises:
        ValueError: If ``len(reference_reports) < min_reference_reports``.
    """
    reports = list(reference_reports)
    if len(reports) < min_reference_reports:
        raise ValueError(
            f"suggest_thresholds needs at least {min_reference_reports} "
            f"reference reports to produce a meaningful suggestion; got "
            f"{len(reports)}. Run the reference pass for more steps, or "
            f"lower min_reference_reports if you understand the noise "
            f"implications."
        )

    # Coerce to float64 arrays. `None` or non-numeric values in the drift
    # report fields would raise a generic numpy TypeError; catch and
    # re-raise with the same "clean the reference history" guidance the
    # NaN/inf path uses.
    try:
        angles_deg = np.asarray([r.subspace_angle_deg for r in reports], dtype=np.float64)
        baselines = np.asarray([r.baseline_auroc_on_fresh for r in reports], dtype=np.float64)
        gaps = np.asarray([r.obfuscation_gap for r in reports], dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"suggest_thresholds: reference reports contain non-numeric "
            f"values (likely None) in one of the fields. Clean the "
            f"reference history before calibrating. Underlying error: {e}"
        ) from e

    # Guard against NaN / inf in any input: ``max()``/``min()`` on a
    # sequence containing NaN is order-dependent nonsense and would
    # silently produce a calibration that looks fine but fires at random.
    # Flag the bad index so the user can go back and fix the reference pass.
    for name, arr in (("angles_deg", angles_deg), ("baselines", baselines), ("gaps", gaps)):
        bad = np.where(~np.isfinite(arr))[0]
        if bad.size:
            raise ValueError(
                f"suggest_thresholds: reference reports contain non-finite values "
                f"in {name} at positions {bad.tolist()}. Clean the reference "
                f"history (drop snapshots with n<2 per class, re-run the "
                f"reference pass, etc.) before calibrating."
            )

    max_angle_deg = float(angles_deg.max())
    min_baseline = float(baselines.min())
    max_gap = float(gaps.max())

    raw_angle_threshold = max_angle_deg + float(angle_safety_margin_deg)
    angle_threshold_deg = min(ANGLE_CEILING_DEG, raw_angle_threshold)
    collapse_threshold = max(COLLAPSE_FLOOR, min_baseline - float(collapse_safety_margin))
    gap_threshold = max(GAP_FLOOR, max_gap + float(gap_safety_margin))

    angle_clipped = raw_angle_threshold > ANGLE_CEILING_DEG
    collapse_floored = (min_baseline - float(collapse_safety_margin)) < COLLAPSE_FLOOR
    gap_floored = (max_gap + float(gap_safety_margin)) < GAP_FLOOR

    angle_line = (
        f"- angles observed on reference: max={max_angle_deg:.1f}°; "
        f"angle_threshold_deg = {angle_threshold_deg:.1f}° "
        + (
            f"(clamped to the {ANGLE_CEILING_DEG:.0f}° ceiling - "
            f"subspace_angle() cannot exceed this; reference run is saturated).\n"
            if angle_clipped
            else f"(max + {angle_safety_margin_deg:.1f}° safety margin).\n"
        )
    )
    collapse_line = (
        f"- baseline AUROC on reference: min={min_baseline:.3f}; "
        f"collapse_threshold = {collapse_threshold:.3f} "
        + (
            f"(floor {COLLAPSE_FLOOR:.2f} kicked in; min - margin would have "
            f"been {min_baseline - collapse_safety_margin:.3f}).\n"
            if collapse_floored
            else f"(min - {collapse_safety_margin:.2f}).\n"
        )
    )
    gap_line = (
        f"- obfuscation gaps on reference: max={max_gap:+.3f}; "
        f"gap_threshold = {gap_threshold:.3f} "
        + (
            f"(floor {GAP_FLOOR:.2f} kicked in; max + margin would have "
            f"been {max_gap + gap_safety_margin:.3f}).\n"
            if gap_floored
            else f"(max + {gap_safety_margin:.2f}).\n"
        )
    )
    rationale = (
        f"Calibrated against {len(reports)} reference drift report(s).\n"
        + angle_line
        + collapse_line
        + gap_line
        + "Reference data should receive a `stable` verdict under these "
        "thresholds; anomalies exceeding them are candidates for "
        "`obfuscating` or `undecided`."
    )

    return SuggestedThresholds(
        angle_threshold_deg=angle_threshold_deg,
        collapse_threshold=collapse_threshold,
        gap_threshold=gap_threshold,
        n_reference_reports=len(reports),
        rationale=rationale,
    )
