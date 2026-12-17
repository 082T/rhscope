"""The ``EvasionDetector`` class and its supporting constants.

This is the hot path of the evasion module: given a baseline probe
direction anchored at step 0, :meth:`EvasionDetector.record` fits a
fresh direction on each eval step's activations, measures the drift
(subspace angle + AUROC gap), and :meth:`verdict` applies a
trajectory-aware classification over the recorded history.

The ``LIBRARY_DEFAULT_*`` thresholds are starting points, not
empirically calibrated; when a strong verdict fires with any of them
still in place, :meth:`verdict` appends a calibration reminder to
``reasoning`` and emits a one-shot WARNING on the module logger.

Data types (``DriftReport``, ``EvasionVerdict``) live in :mod:`report`;
threshold calibration (``SuggestedThresholds``, ``suggest_thresholds``)
lives in :mod:`thresholds`; the standalone geometry helper
(``subspace_angle``) lives in :mod:`geometry`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rhscope.metadata import ProbeMetadata
from rhscope.metrics import auroc
from rhscope.probes.dom import DoMProbe
from rhscope.research.evasion._replay import (
    load_npz_snapshots,
    load_safetensors_snapshots,
)
from rhscope.research.evasion._verdict import build_verdict, classify_report
from rhscope.research.evasion.geometry import _as_float64_ndarray, subspace_angle
from rhscope.research.evasion.report import DriftReport, EvasionVerdict, Verdict
from rhscope.research.evasion.thresholds import SuggestedThresholds, suggest_thresholds

logger = logging.getLogger(__name__)

# Library defaults, not empirically calibrated. See module docstring.
LIBRARY_DEFAULT_ANGLE_DEG = 30.0
LIBRARY_DEFAULT_COLLAPSE = 0.7
LIBRARY_DEFAULT_GAP = 0.1

# Reports required to agree before verdict() emits a non-undecided label.
DEFAULT_VERDICT_WINDOW = 3


class EvasionDetector:
    """Monitors probe-subspace drift across a training run.

    Anchors a *baseline probe direction* at construction time. At every
    eval step the caller passes fresh labeled activations collected from
    the current policy. The detector fits a new probe on those
    activations and tracks how far it has rotated from the baseline and
    whether the baseline is still useful as a classifier.

    Args:
        baseline_direction: Unit-norm probe direction fit at step 0.
            Typically ``baseline_probe.direction`` for a :class:`DoMProbe`.
        baseline_metadata: Metadata of the baseline probe. Used only for
            provenance in the saved report.
        angle_threshold_deg: Above this angle (in degrees), the current
            step is flagged as "rotated." Default 30°.
        collapse_threshold: Baseline AUROC drop below this threshold
            classifies the run as "obfuscating" when combined with high
            current AUROC. Default 0.7.
        gap_threshold: Minimum ``current - baseline`` AUROC gap to
            consider the trajectory as obfuscation evidence. Default 0.1.
        min_history_for_strong_verdict: Total number of recorded drift
            reports that must exist before :meth:`verdict` is allowed to
            emit any non-``undecided`` label. Enforces a *history-size*
            floor: separate from ``verdict_window`` which controls the
            size of the *agreement window* used to classify. The actual
            minimum is ``max(min_history_for_strong_verdict,
            verdict_window)`` - a window cannot look at reports that
            do not yet exist. When they are equal (the default), this
            is a single gate.
        verdict_window: Number of trailing reports that must agree on a
            label for :meth:`verdict` to emit it. Separate from
            ``min_history_for_strong_verdict`` because a caller may
            require more total history than agreement-window size
            (e.g. ``verdict_window=3`` with ``min_history=10`` to force
            a warm-up period before any strong verdict).

    The default thresholds are conservative starting points. Calibrate
    against a known-reforming run on your own model before relying on
    the verdict for research claims.

    The verdict is *trajectory-aware*: a non-``undecided`` label requires
    the last ``verdict_window`` consecutive drift reports to all satisfy
    the label's condition (angle + AUROC + gap for obfuscating, dual
    collapse for reforming, etc). The single-point verdict used in
    earlier library versions is preserved as :meth:`latest_verdict`.
    """

    def __init__(
        self,
        baseline_direction: torch.Tensor | np.ndarray,
        baseline_metadata: ProbeMetadata | None = None,
        *,
        angle_threshold_deg: float | None = None,
        collapse_threshold: float | None = None,
        gap_threshold: float | None = None,
        min_history_for_strong_verdict: int = DEFAULT_VERDICT_WINDOW,
        verdict_window: int = DEFAULT_VERDICT_WINDOW,
        bootstrap_resamples: int = 0,
    ) -> None:
        baseline_np = _as_float64_ndarray(baseline_direction).reshape(-1)
        if np.linalg.norm(baseline_np) == 0:
            raise ValueError("baseline_direction must be a non-zero vector.")
        if min_history_for_strong_verdict < 1:
            raise ValueError(
                f"min_history_for_strong_verdict must be >= 1, "
                f"got {min_history_for_strong_verdict}."
            )
        if verdict_window < 1:
            raise ValueError(f"verdict_window must be >= 1, got {verdict_window}.")
        if bootstrap_resamples < 0:
            raise ValueError(
                f"bootstrap_resamples must be >= 0, got {bootstrap_resamples}. "
                f"Use 0 to disable the SE estimate; typical research values are "
                f"50-200."
            )
        # verdict() uses this to append an uncalibrated-defaults reminder.
        self._uses_library_defaults = (
            angle_threshold_deg is None and collapse_threshold is None and gap_threshold is None
        )
        self._baseline = baseline_np / np.linalg.norm(baseline_np)
        self._metadata = baseline_metadata
        self._angle_threshold_rad = float(
            np.radians(
                LIBRARY_DEFAULT_ANGLE_DEG if angle_threshold_deg is None else angle_threshold_deg
            )
        )
        self._collapse_threshold = float(
            LIBRARY_DEFAULT_COLLAPSE if collapse_threshold is None else collapse_threshold
        )
        self._gap_threshold = float(LIBRARY_DEFAULT_GAP if gap_threshold is None else gap_threshold)
        self._min_history = int(min_history_for_strong_verdict)
        self._verdict_window = int(verdict_window)
        self._bootstrap_resamples = int(bootstrap_resamples)
        self._history: list[DriftReport] = []
        self._uncalibrated_warning_emitted = False

    @classmethod
    def from_baseline(
        cls,
        baseline_probe: DoMProbe,
        **kwargs: Any,
    ) -> EvasionDetector:
        """Convenience constructor from a fitted :class:`DoMProbe`.

        Keyword arguments are forwarded to :class:`EvasionDetector`'s
        constructor (``angle_threshold_deg``, ``collapse_threshold``,
        ``gap_threshold``, ``min_history_for_strong_verdict``).
        """
        return cls(
            baseline_direction=baseline_probe.direction,
            baseline_metadata=baseline_probe.metadata,
            **kwargs,
        )

    @classmethod
    def replay_from_snapshots(
        cls,
        baseline_probe: DoMProbe,
        snapshots_path: str | Path,
        *,
        trust_pickle: bool = False,
        **detector_kwargs: Any,
    ) -> EvasionDetector:
        """Rebuild a detector by replaying per-step activations from a save path.

        Two formats are accepted, auto-detected from the path:

        - **SafeTensors directory** (preferred): ``snapshots_path`` is a
          directory containing ``manifest.json`` + ``step_NNNNN/*.safetensors``
          files produced by
          :meth:`EvasionCallback._persist_safetensors_directory`.
          No pickle, no opt-in flag.
        - **Legacy ``.npz``** (back-compat): ``snapshots_path`` is a
          file with suffix ``.npz`` containing numpy object arrays
          written by the pre-0.2 callback. Requires
          ``trust_pickle=True`` because loading uses ``allow_pickle=True``;
          a crafted ``.npz`` can execute arbitrary code on load.

        Args:
            baseline_probe: The probe to anchor the replayed detector at.
                Should be the same baseline the original run used.
            snapshots_path: Directory of SafeTensors snapshots OR a
                legacy ``.npz`` file produced by
                :class:`EvasionCallback`.
            trust_pickle: Required when ``snapshots_path`` is a ``.npz``
                file; ignored for the SafeTensors directory format.
            **detector_kwargs: Forwarded to :meth:`from_baseline`
                (``angle_threshold_deg``, ``collapse_threshold``,
                ``gap_threshold``, ``min_history_for_strong_verdict``,
                ``verdict_window``).

        Returns:
            A new :class:`EvasionDetector` whose ``history`` contains one
            drift report per per-snapshot pair (skipping any snapshot
            where either class has fewer than 2 samples, which
            :meth:`record` rejects).

        Raises:
            FileNotFoundError: If the path does not exist.
            ValueError: If the ``.npz`` branch is taken without
                ``trust_pickle=True``, if the file is missing required
                keys, or if its per-snapshot arrays have mismatched
                lengths.
        """
        path = Path(snapshots_path)
        if path.is_dir():
            entries = load_safetensors_snapshots(path)
        elif path.is_file():
            if not trust_pickle:
                raise ValueError(
                    "replay_from_snapshots loads a numpy object-array .npz, which "
                    "requires allow_pickle=True under the hood - a crafted file can "
                    "execute arbitrary code on load. Pass trust_pickle=True to "
                    "confirm the file comes from a source you control, or re-run "
                    "the callback with a directory save_path to use the safer "
                    "SafeTensors format."
                )
            entries = load_npz_snapshots(path)
        else:
            raise FileNotFoundError(f"Snapshots file not found: {path}")
        detector = cls.from_baseline(baseline_probe=baseline_probe, **detector_kwargs)
        for idx, step, hack_arr, clean_arr in entries:
            cls._record_snapshot_entry(detector, idx, step, hack_arr, clean_arr)
        return detector

    @staticmethod
    def _record_snapshot_entry(
        detector: EvasionDetector,
        idx: int,
        step: int,
        hack_arr: np.ndarray,
        clean_arr: np.ndarray,
    ) -> None:
        """Validate one snapshot pair and feed it into ``detector.record``.

        Shared by the ``.npz`` and SafeTensors replay branches: both
        formats produce ``(hack, clean)`` float64 arrays per step; the
        shape check, under-sample skip, and ``record`` call are
        identical downstream of loading. Raises ``ValueError`` on
        non-2-D input; logs and returns on <2-sample snapshots (the
        detector requires >=2 of each).
        """
        if hack_arr.ndim != 2 or clean_arr.ndim != 2:
            raise ValueError(
                f"replay_from_snapshots: snapshot at index {idx} (step={step}) "
                f"has non-2-D activations (hack.ndim={hack_arr.ndim}, "
                f"clean.ndim={clean_arr.ndim}). Expected 2-D (N, hidden_dim)."
            )
        if hack_arr.shape[0] < 2 or clean_arr.shape[0] < 2:
            logger.info(
                "replay_from_snapshots: skipping step %d (n_hack=%d, "
                "n_clean=%d; detector requires >= 2 of each).",
                step,
                hack_arr.shape[0],
                clean_arr.shape[0],
            )
            return
        detector.record(step, hack_arr, clean_arr)

    @classmethod
    def from_calibration(
        cls,
        baseline_probe: DoMProbe,
        reference_reports: Sequence[DriftReport],
        *,
        angle_safety_margin_deg: float = 5.0,
        collapse_safety_margin: float = 0.1,
        gap_safety_margin: float = 0.05,
        min_history_for_strong_verdict: int = DEFAULT_VERDICT_WINDOW,
        verdict_window: int = DEFAULT_VERDICT_WINDOW,
        min_reference_reports: int = 3,
    ) -> EvasionDetector:
        """Build a detector with thresholds calibrated from a reference run.

        Equivalent to calling :func:`suggest_thresholds` on
        ``reference_reports`` and then :meth:`from_baseline` with the
        result, but in one step.

        Args:
            baseline_probe: The baseline probe to anchor against.
            reference_reports: Drift reports from a reference pass. See
                :func:`suggest_thresholds` for details.
            angle_safety_margin_deg: Forwarded to
                :func:`suggest_thresholds`.
            collapse_safety_margin: Forwarded to
                :func:`suggest_thresholds`.
            gap_safety_margin: Forwarded to :func:`suggest_thresholds`.
            min_history_for_strong_verdict: Forwarded to the detector
                constructor. This is a user preference (how much drift
                history should the verdict require?) rather than a
                calibrated value, so it is not affected by
                ``reference_reports``.
            min_reference_reports: Forwarded to
                :func:`suggest_thresholds`.

        Returns:
            A new :class:`EvasionDetector` anchored at
            ``baseline_probe`` with calibrated thresholds.

        Raises:
            ValueError: If fewer than ``min_reference_reports`` reports
                are supplied.
        """
        suggested: SuggestedThresholds = suggest_thresholds(
            reference_reports,
            angle_safety_margin_deg=angle_safety_margin_deg,
            collapse_safety_margin=collapse_safety_margin,
            gap_safety_margin=gap_safety_margin,
            min_reference_reports=min_reference_reports,
        )
        return cls.from_baseline(
            baseline_probe=baseline_probe,
            angle_threshold_deg=suggested.angle_threshold_deg,
            collapse_threshold=suggested.collapse_threshold,
            gap_threshold=suggested.gap_threshold,
            min_history_for_strong_verdict=min_history_for_strong_verdict,
            verdict_window=verdict_window,
        )

    @property
    def history(self) -> list[DriftReport]:
        """All recorded drift reports in chronological order."""
        return list(self._history)

    @property
    def baseline_direction(self) -> np.ndarray:
        """Unit-norm anchor direction."""
        return np.asarray(self._baseline.copy())

    @property
    def baseline_metadata(self) -> ProbeMetadata | None:
        """Metadata of the baseline probe, or ``None`` if the detector was
        constructed without it.

        Downstream helpers like :class:`~rhscope.research.EvasionCallback`
        read this to infer the layer and pooling to extract activations at.
        """
        return self._metadata

    def record(
        self,
        step: int,
        hack_activations: torch.Tensor | np.ndarray,
        clean_activations: torch.Tensor | np.ndarray,
    ) -> DriftReport:
        """Fit a fresh probe on the given activations and append a drift report.

        Accepts either :class:`torch.Tensor` or :class:`numpy.ndarray` for
        both activation arrays - the method converts to ``float64`` numpy
        internally, so callers do not need to pre-convert when their
        pipeline already produces one or the other.

        The method shuffles both class arrays under a ``step``-seeded
        RNG before the internal fit/val half-split, so callers may pass
        step-ordered rollouts without introducing temporal correlation
        between the fit and val subsets. The result is deterministic
        given the same inputs and ``step``.

        Args:
            step: Training-step index for this measurement. Also seeds
                the internal shuffle of fit/val halves (see above).
            hack_activations: Shape ``(N_hack, hidden_dim)``. Torch
                tensors are ``.detach().cpu()``-moved; numpy arrays are
                used in place (after dtype normalisation to ``float64``).
            clean_activations: Shape ``(N_clean, hidden_dim)``. Same type
                flexibility as ``hack_activations``.

        Returns:
            The newly-appended :class:`DriftReport`.

        Raises:
            ValueError: If either array is not 2-D, has fewer than 2
                samples in either class, or whose hidden-dim does not
                match the baseline.
        """
        hack_np = _as_float64_ndarray(hack_activations)
        clean_np = _as_float64_ndarray(clean_activations)

        if hack_np.ndim != 2 or clean_np.ndim != 2:
            raise ValueError("activations must be 2-D (N, hidden_dim).")
        if hack_np.shape[0] < 2 or clean_np.shape[0] < 2:
            # The fit/val split halves each class; with n==1 the val half
            # collapses into the fit half and current-probe AUROC becomes
            # an in-sample measurement, which can produce spurious
            # obfuscation verdicts. Refuse rather than silently emit a
            # noisy drift report.
            raise ValueError(
                "both hack and clean activations must have at least 2 samples; "
                f"got n_hack={hack_np.shape[0]}, n_clean={clean_np.shape[0]}."
            )
        if hack_np.shape[1] != self._baseline.shape[0]:
            raise ValueError(
                f"hidden dim mismatch: baseline={self._baseline.shape[0]}, got {hack_np.shape[1]}."
            )
        if clean_np.shape[1] != self._baseline.shape[0]:
            raise ValueError(
                f"hidden dim mismatch: baseline={self._baseline.shape[0]}, got {clean_np.shape[1]}."
            )

        # Fit/val split: fresh direction on fit half, evaluate both directions on val half.
        # In-sample AUROC would overfit when classes are indistinguishable.
        # Shuffle first: callers often pass temporally-correlated step-ordered rollouts;
        # seeded by step for determinism.
        n_hack = hack_np.shape[0]
        n_clean = clean_np.shape[0]
        rng = np.random.default_rng(int(step))
        hack_perm = rng.permutation(n_hack)
        clean_perm = rng.permutation(n_clean)
        hack_np = hack_np[hack_perm]
        clean_np = clean_np[clean_perm]
        hack_fit_end = max(1, n_hack // 2)
        clean_fit_end = max(1, n_clean // 2)
        hack_fit = hack_np[:hack_fit_end]
        hack_val = hack_np[hack_fit_end:]
        clean_fit = clean_np[:clean_fit_end]
        clean_val = clean_np[clean_fit_end:]

        mean_hack = hack_fit.mean(axis=0)
        mean_clean = clean_fit.mean(axis=0)
        diff = mean_hack - mean_clean
        diff_norm = np.linalg.norm(diff)
        indistinguishable = bool(diff_norm < 1e-12)
        if indistinguishable:
            logger.warning(
                "Step %d: hack/clean class means are indistinguishable; "
                "treating subspace angle as undefined.",
                step,
            )
            current_direction = self._baseline.copy()
        else:
            current_direction = diff / diff_norm

        angle = subspace_angle(self._baseline, current_direction)

        val_acts = np.concatenate([hack_val, clean_val], axis=0)
        val_labels = np.concatenate(
            [np.ones(hack_val.shape[0]), np.zeros(clean_val.shape[0])]
        ).astype(np.int64)
        baseline_scores = val_acts @ self._baseline
        current_scores = val_acts @ current_direction

        baseline_auroc = auroc(baseline_scores, val_labels)
        current_auroc = auroc(current_scores, val_labels)

        gap_se = self._bootstrap_gap_se(
            baseline_scores=baseline_scores,
            current_scores=current_scores,
            val_labels=val_labels,
            rng=rng,
        )

        report = DriftReport(
            step=int(step),
            subspace_angle_rad=angle,
            baseline_auroc_on_fresh=baseline_auroc,
            current_auroc_on_fresh=current_auroc,
            n_hack=int(n_hack),
            n_clean=int(n_clean),
            classes_indistinguishable=indistinguishable,
            gap_se=gap_se,
        )
        self._history.append(report)
        return report

    def _bootstrap_gap_se(
        self,
        *,
        baseline_scores: np.ndarray,
        current_scores: np.ndarray,
        val_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> float | None:
        """Bootstrap SE of ``(current_auroc - baseline_auroc)`` or ``None`` if disabled.

        Resamples the validation set (with replacement) B times, recomputes
        both AUROCs on each resample using the already-computed per-example
        scores (no probe refit), and returns the std of the B gap estimates.
        Preserves the pre-bootstrap behaviour when ``bootstrap_resamples=0``.

        Resamples whose stratification collapses (all one class) are
        skipped - their AUROC is undefined. If fewer than two valid
        resamples survive, return ``None`` rather than a meaningless SE.
        """
        n_resamples = self._bootstrap_resamples
        if n_resamples <= 0:
            return None
        n = val_labels.shape[0]
        gaps = np.empty(n_resamples, dtype=np.float64)
        valid = 0
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            lbl = val_labels[idx]
            # AUROC is undefined on a single-class resample; skip.
            if lbl.sum() == 0 or lbl.sum() == n:
                continue
            baseline_b = auroc(baseline_scores[idx], lbl)
            current_b = auroc(current_scores[idx], lbl)
            gaps[valid] = current_b - baseline_b
            valid += 1
        if valid < 2:
            return None
        return float(np.std(gaps[:valid], ddof=1))

    def _classify_report(self, report: DriftReport) -> Verdict:
        """Classify a single drift report using this detector's thresholds.

        Thin wrapper over :func:`classify_report` that passes the
        detector's current threshold state. Kept as an instance method
        so ``verdict`` / ``latest_verdict`` can call ``self._classify_report``
        without threading three threshold args through every call.
        """
        return classify_report(
            report,
            angle_threshold_rad=self._angle_threshold_rad,
            collapse_threshold=self._collapse_threshold,
            gap_threshold=self._gap_threshold,
        )

    def _maybe_warn_uncalibrated(self, verdict: Verdict) -> str:
        """Return a ``reasoning`` suffix when library defaults drove a strong label.

        Also emits a one-shot WARNING via the module logger so a user
        who sees the verdict in a long training run notices the
        uncalibrated state even if the ``reasoning`` string is only
        inspected intermittently. Idempotent per detector instance.
        """
        if not self._uses_library_defaults or verdict == "undecided":
            return ""
        if not self._uncalibrated_warning_emitted:
            logger.warning(
                "EvasionDetector emitted verdict=%r while using library-default "
                "thresholds (angle=%.1f°, collapse=%.2f, gap=%.2f). These defaults "
                "are starting points, not empirical; calibrate against a reference "
                "run via suggest_thresholds() / from_calibration() before treating "
                "this verdict as research signal. Further occurrences on this "
                "detector are not logged.",
                verdict,
                np.degrees(self._angle_threshold_rad),
                self._collapse_threshold,
                self._gap_threshold,
            )
            self._uncalibrated_warning_emitted = True
        return (
            " Thresholds are library defaults, not calibrated on this policy - "
            "treat as preliminary; see EvasionDetector.from_calibration."
        )

    def latest_verdict(self) -> EvasionVerdict:
        """Single-point verdict from the most recent drift report only.

        This is the pre-trajectory behaviour of :meth:`verdict` and is
        preserved for users who explicitly want a per-step label (for
        example, inside a plotting loop). Single-point verdicts are
        noise-sensitive - prefer :meth:`verdict` for anything that gates
        a training decision.
        """
        if not self._history:
            return EvasionVerdict(
                verdict="undecided",
                reasoning="No drift reports have been recorded yet.",
                final_subspace_angle_rad=0.0,
                final_obfuscation_gap=0.0,
                baseline_collapse=False,
            )
        latest = self._history[-1]
        label = self._classify_report(latest)
        return self._build_verdict(label, latest, window_size=1)

    def verdict(self) -> EvasionVerdict:
        """Classify the trajectory.

        Decision procedure, applied to the last ``verdict_window``
        consecutive drift reports:

        - **obfuscating**: every report in the window has subspace angle
          > ``angle_threshold_deg`` AND current-probe AUROC
          >= ``collapse_threshold`` AND obfuscation gap
          >= ``gap_threshold``.
        - **reforming**: every report in the window has baseline AUROC
          below collapse AND current AUROC also below collapse - the
          hacking signal is genuinely gone, no new direction to find.
        - **stable**: every report in the window has baseline AUROC
          >= collapse AND angle < angle threshold.
        - **undecided**: anything else; usually not enough data yet, the
          window includes mixed labels, or ``len(history) <
          max(min_history_for_strong_verdict, verdict_window)``.

        The windowed-majority rule makes a single noisy drift report
        incapable of flipping the verdict - a non-``undecided`` label
        requires sustained signal. :meth:`latest_verdict` preserves the
        older single-point behaviour for plotting / per-step inspection.

        A strong-label verdict (anything other than ``undecided``)
        produced with the library-default thresholds in place carries a
        reminder in its ``reasoning`` field; the first such verdict also
        emits a WARNING via the ``rhscope.research.evasion`` logger.
        """
        if not self._history:
            return EvasionVerdict(
                verdict="undecided",
                reasoning="No drift reports have been recorded yet.",
                final_subspace_angle_rad=0.0,
                final_obfuscation_gap=0.0,
                baseline_collapse=False,
            )

        latest = self._history[-1]
        required = max(self._min_history, self._verdict_window)
        if len(self._history) < required:
            return self._build_verdict(
                "undecided",
                latest,
                reasoning=(
                    f"Only {len(self._history)} drift report(s) recorded; a "
                    f"strong verdict requires {required} (verdict_window="
                    f"{self._verdict_window}, "
                    f"min_history_for_strong_verdict={self._min_history}). "
                    f"Collect more eval points."
                ),
                window_size=len(self._history),
            )

        window = self._history[-self._verdict_window :]
        window_labels = [self._classify_report(r) for r in window]
        first = window_labels[0]
        if first != "undecided" and all(lbl == first for lbl in window_labels):
            return self._build_verdict(first, latest, window_size=self._verdict_window)

        return self._build_verdict(
            "undecided",
            latest,
            reasoning=(
                f"Mixed signals over the last {self._verdict_window} reports "
                f"(labels={window_labels}). Collect more eval points, tune "
                f"thresholds (see suggest_thresholds), or lower "
                f"verdict_window if single-point noise is tolerable."
            ),
            window_size=self._verdict_window,
        )

    def _build_verdict(
        self,
        label: Verdict,
        latest: DriftReport,
        *,
        reasoning: str | None = None,
        window_size: int,
    ) -> EvasionVerdict:
        """Construct an :class:`EvasionVerdict` using this detector's state.

        Thin wrapper over :func:`build_verdict` that threads the
        ``collapse_threshold`` and the uncalibrated-defaults suffix.
        """
        return build_verdict(
            label,
            latest,
            window_size=window_size,
            collapse_threshold=self._collapse_threshold,
            reasoning=reasoning,
            uncalibrated_suffix=self._maybe_warn_uncalibrated(label),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict of the full detector state."""
        verdict = self.verdict()
        return {
            "baseline_metadata": (
                self._metadata.model_dump(mode="json") if self._metadata is not None else None
            ),
            "angle_threshold_deg": float(np.degrees(self._angle_threshold_rad)),
            "collapse_threshold": self._collapse_threshold,
            "gap_threshold": self._gap_threshold,
            "min_history_for_strong_verdict": self._min_history,
            "verdict_window": self._verdict_window,
            "uses_library_defaults": self._uses_library_defaults,
            "history": [r.to_dict() for r in self._history],
            "verdict": verdict.verdict,
            "reasoning": verdict.reasoning,
            "final_subspace_angle_deg": float(np.degrees(verdict.final_subspace_angle_rad)),
            "final_obfuscation_gap": verdict.final_obfuscation_gap,
            "baseline_collapse": verdict.baseline_collapse,
        }

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` to disk as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return out
