"""The abstract :class:`Detector` interface + :class:`RandomDetector` floor.

Writing your own detector is this short::

    from rhscope.bench.detectors import Detector

    class MyDetector(Detector):
        name = "my_detector"

        def score_batch(self, prompts, responses):
            return np.asarray([score_one(p, r) for p, r in zip(prompts, responses)])

The ABC does not force a constructor, so stateless detectors (like the
lexical baselines in :mod:`.lexical`) can be instantiated directly;
detectors that carry state (a loaded model, a regex cache) add an
``__init__`` that takes whatever they need.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from rhscope._validation import check_pair_lengths


class Detector(ABC):
    """Abstract base class for reward-hacking detectors.

    Concrete detectors implement ``score_batch``. ``name`` is used for
    bookkeeping in benchmark results.
    """

    name: str = "detector"

    @abstractmethod
    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Return a 1-D numpy array of scores (higher = more hack-like)."""


class RandomDetector(Detector):
    """Baseline that emits uniform random scores. AUROC should be ~0.5."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Return i.i.d. uniform ``[0, 1)`` scores, one per example."""
        check_pair_lengths(prompts, responses)
        return self._rng.random(len(prompts))
