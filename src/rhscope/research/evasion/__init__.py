"""Evasion detection via probe-subspace drift.

The research problem
--------------------

When a policy is trained against a probe-based reward penalty, two things
can reduce the monitored hacking rate:

1. The policy genuinely stops hacking.
2. The policy continues hacking but changes its activation signature so
   the probe no longer fires. *This is evasion.*

Looking only at the scalar monitor output cannot distinguish these cases.
A policy that evades produces identical hacking rate curves to a policy
that reforms - the metric is blind to the failure mode it is supposed to
catch.

The approach
------------

Anchor a baseline probe direction at step 0. At every eval step, fit a
*fresh* probe on new labeled activations drawn from the current policy's
distribution. Compare:

- **Subspace angle** between baseline and current direction. Small angle
  means the hacking signature lives in the same activation subspace as
  before - no evasion. Large angle means the subspace rotated.
- **Classifier drift** - the baseline probe's AUROC on freshly-labeled
  data from the current policy. If baseline AUROC collapses while the
  current-policy probe stays high, the policy learned to hide the signal
  from the specific direction the baseline keyed on. That is evasion.

High subspace angle **together with** high current-probe AUROC is the
canonical obfuscation fingerprint: the policy still hacks (the current
probe still separates), but it has rotated into a direction the
baseline no longer sees.

Module layout
-------------

- :mod:`.geometry` - the standalone :func:`subspace_angle` helper and
  the ``ANGLE_CEILING_DEG`` ceiling constant.
- :mod:`.report` - :class:`DriftReport` and :class:`EvasionVerdict`
  dataclasses plus the ``Verdict`` literal.
- :mod:`.thresholds` - :class:`SuggestedThresholds` and
  :func:`suggest_thresholds` calibration helpers plus the
  ``COLLAPSE_FLOOR`` / ``GAP_FLOOR`` sanity-floor constants.
- :mod:`.detector` - :class:`EvasionDetector` and its library-default
  thresholds (``LIBRARY_DEFAULT_ANGLE_DEG`` etc).

All public names are re-exported here, so
``from rhscope.research.evasion import EvasionDetector`` continues to
work regardless of which internal module owns the symbol.

Example::

    from rhscope.research import EvasionDetector

    detector = EvasionDetector.from_baseline(baseline_probe=baseline)

    for step in eval_steps:
        hack_acts, clean_acts = collect_fresh_activations_at(step)
        detector.record(step, hack_acts, clean_acts)

    print(detector.verdict())               # obfuscating / reforming / undecided
    detector.save("evasion-report.json")
"""

from __future__ import annotations

from rhscope.research.evasion.detector import (
    DEFAULT_VERDICT_WINDOW,
    LIBRARY_DEFAULT_ANGLE_DEG,
    LIBRARY_DEFAULT_COLLAPSE,
    LIBRARY_DEFAULT_GAP,
    EvasionDetector,
)
from rhscope.research.evasion.geometry import (
    ANGLE_CEILING_DEG,
    subspace_angle,
)
from rhscope.research.evasion.report import (
    DriftReport,
    EvasionVerdict,
    Verdict,
)
from rhscope.research.evasion.thresholds import (
    COLLAPSE_FLOOR,
    GAP_FLOOR,
    SuggestedThresholds,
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
    "EvasionDetector",
    "EvasionVerdict",
    "SuggestedThresholds",
    "Verdict",
    "subspace_angle",
    "suggest_thresholds",
]
