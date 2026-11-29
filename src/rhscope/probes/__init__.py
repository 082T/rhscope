"""Probe implementations.

The public interface is :class:`rhscope.probes.base.Probe`. Concrete
probe classes register themselves with the dispatch registry at import
time so that :meth:`Probe.load` resolves the correct subclass from the
``probe_type`` field in the saved metadata.

Importing ``rhscope.probes`` at package level ensures all built-in
probes are registered before any :meth:`Probe.load` call.
"""

from __future__ import annotations

from rhscope.probes.base import Probe
from rhscope.probes.dom import DoMProbe
from rhscope.probes.logistic import LogisticProbe
from rhscope.probes.mlp import MLPProbe
from rhscope.probes.online import OnlineProbe
from rhscope.probes.tokens import (
    TokenScoreResult,
    extract_token_activations,
    score_tokens,
)

__all__ = [
    "DoMProbe",
    "LogisticProbe",
    "MLPProbe",
    "OnlineProbe",
    "Probe",
    "TokenScoreResult",
    "extract_token_activations",
    "score_tokens",
]
