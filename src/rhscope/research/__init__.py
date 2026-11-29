"""Research-adjacent primitives.

Methods here are research contributions whose thresholds or empirical
validity need per-run calibration:

- :class:`~rhscope.research.evasion.EvasionDetector` distinguishes
  genuine reform from monitor obfuscation by tracking probe-subspace
  drift on held-out activations.

The companion online probe (streaming DoM fit) lives under
:mod:`rhscope.probes.online` because it is a regular probe type; the
reference-model-delta detector lives under
:mod:`rhscope.bench.ref_delta` because it implements the standard
:class:`~rhscope.bench.detectors.Detector` protocol.
"""

from __future__ import annotations

from rhscope.research.evasion import (
    DriftReport,
    EvasionDetector,
    EvasionVerdict,
    subspace_angle,
)

__all__ = [
    "DriftReport",
    "EvasionDetector",
    "EvasionVerdict",
    "subspace_angle",
]
