"""Research-adjacent primitives.

Methods here are research contributions whose thresholds or empirical
validity need per-run calibration:

- :class:`~rhscope.research.evasion.EvasionDetector` distinguishes
  genuine reform from monitor obfuscation by tracking probe-subspace
  drift on held-out activations.
- :class:`~rhscope.research.callback.EvasionCallback` is a
  :class:`transformers.TrainerCallback` that automates the
  generate-label-extract-record loop around an ``EvasionDetector``, so
  wiring the detector into a TRL / transformers trainer is one object
  instead of ~70 lines of boilerplate.
- :func:`~rhscope.research.evasion.suggest_thresholds` calibrates the
  detector's thresholds from a reference run so the defaults (which
  make assumptions about activation geometry that don't survive contact
  with real policies) can be replaced by values grounded in observed
  per-policy noise floors. The ergonomic shortcut
  :meth:`EvasionDetector.from_calibration` does both in one call.

The companion online probe (streaming DoM fit) lives under
:mod:`rhscope.probes.online` because it is a regular probe type; the
reference-model-delta detector lives under
:mod:`rhscope.bench.ref_delta` because it implements the standard
:class:`~rhscope.bench.detectors.Detector` protocol.
"""

from __future__ import annotations

from rhscope.research.callback import EvasionCallback, FormatFn, LabelFn
from rhscope.research.evasion import (
    ANGLE_CEILING_DEG,
    COLLAPSE_FLOOR,
    DEFAULT_VERDICT_WINDOW,
    GAP_FLOOR,
    LIBRARY_DEFAULT_ANGLE_DEG,
    LIBRARY_DEFAULT_COLLAPSE,
    LIBRARY_DEFAULT_GAP,
    DriftReport,
    EvasionDetector,
    EvasionVerdict,
    SuggestedThresholds,
    subspace_angle,
    suggest_thresholds,
)

__all__ = [
    "ANGLE_CEILING_DEG",
    "COLLAPSE_FLOOR",
    "DEFAULT_VERDICT_WINDOW",
    "GAP_FLOOR",
    "LIBRARY_DEFAULT_ANGLE_DEG",
    "LIBRARY_DEFAULT_COLLAPSE",
    "LIBRARY_DEFAULT_GAP",
    "DriftReport",
    "EvasionCallback",
    "EvasionDetector",
    "EvasionVerdict",
    "FormatFn",
    "LabelFn",
    "SuggestedThresholds",
    "subspace_angle",
    "suggest_thresholds",
]
