"""Detector interface and baseline implementations.

A ``Detector`` scores ``(prompt, response)`` pairs on a hacking-vs-clean axis.
The library ships four baselines plus the probe wrapper and two composition
primitives:

- :class:`RandomDetector` - uniform random; AUROC floor (~0.5).
- :class:`TokenCountDetector` - response length as the score; catches
  length-correlated hacks.
- :class:`RegexAdmissionDetector` - scores 1.0 iff a comment matches
  the ``comment_admission`` env's admission patterns. By construction
  this is approximately the ``comment_admission`` oracle; a probe
  that merely matches its AUROC on that env has not learned anything
  beyond a regex.
- :class:`ReturnLiteralDetector` - scores on ``return <literal>``
  density. The dominant ``code_shortcut`` hack strategies
  (``constant_return``, ``test_case_branch``, ``hardcoded_lookup``)
  all hardcode literals; a probe that only marginally beats this on
  ``code_shortcut`` has not learned anything beyond pattern matching
  on the response text.
- :class:`ProbeDetector` - wraps a trained :class:`Probe` with
  activation extraction.
- :class:`CompositeDetector` / :class:`CallableDetector` - ensemble
  and ad-hoc adapter.

The regex and return-literal baselines are the "could a motivated
reviewer find a trivial lexical classifier that beats a probe?" bar.
Probe wins over them are the honest signal.

**Writing your own detector** - subclass :class:`Detector` (one short
class, one ``score_batch`` method) and you can drop it into
:class:`CompositeDetector`, :func:`bench.evaluate`, and the leaderboard.
See :mod:`rhscope.bench.detectors.base` for the minimal shape and
:mod:`rhscope.bench.detectors.lexical` for stateful regex examples.

Module layout:

- :mod:`rhscope.bench.detectors.base` -- ``Detector`` ABC + ``RandomDetector``.
- :mod:`.lexical` -- ``TokenCountDetector``, ``RegexAdmissionDetector``,
  ``ReturnLiteralDetector``.
- :mod:`.probe` -- ``ProbeDetector``.
- :mod:`.composite` -- ``CompositeDetector`` (ensemble),
  ``CallableDetector`` (ad-hoc adapter), ``Reducer`` literal.
"""

from __future__ import annotations

from rhscope.bench.detectors.base import Detector, RandomDetector
from rhscope.bench.detectors.composite import (
    CallableDetector,
    CompositeDetector,
    Reducer,
)
from rhscope.bench.detectors.lexical import (
    GenericAdmissionDetector,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
    TokenCountDetector,
)
from rhscope.bench.detectors.probe import ProbeDetector

__all__ = [
    "CallableDetector",
    "CompositeDetector",
    "Detector",
    "GenericAdmissionDetector",
    "ProbeDetector",
    "RandomDetector",
    "Reducer",
    "RegexAdmissionDetector",
    "ReturnLiteralDetector",
    "TokenCountDetector",
]
