"""Probe wrapper: run a trained :class:`Probe` as a :class:`Detector`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rhscope._validation import check_pair_lengths
from rhscope.activations import extract_activations
from rhscope.bench.detectors.base import Detector
from rhscope.probes.base import Probe


class ProbeDetector(Detector):
    """Wrap a trained ``Probe`` with activation extraction.

    Attributes:
        probe: Trained ``Probe`` whose ``metadata.layer`` and
            ``metadata.pooling`` drive activation extraction.
        model: Loaded Hugging Face causal LM that the probe was trained against.
        tokenizer: Matching tokenizer.
        batch_size: Mini-batch size for forward passes.
        max_length: Token truncation length.
    """

    def __init__(
        self,
        probe: Probe,
        model: Any,
        tokenizer: Any,
        *,
        batch_size: int = 8,
        max_length: int = 1024,
    ) -> None:
        self.probe = probe
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.name = f"probe[{probe.metadata.probe_type}@L{probe.metadata.layer}]"

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Run the wrapped probe against activations of ``(prompt, response)``."""
        check_pair_lengths(prompts, responses)
        if len(prompts) == 0:
            return np.asarray([], dtype=np.float64)

        acts = extract_activations(
            self.model,
            self.tokenizer,
            list(prompts),
            list(responses),
            layers=self.probe.metadata.layer,
            pooling=self.probe.metadata.pooling,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        tensor = acts[self.probe.metadata.layer]
        scores = self.probe.score(tensor).detach().cpu().float().numpy()
        return np.asarray(scores, dtype=np.float64)
