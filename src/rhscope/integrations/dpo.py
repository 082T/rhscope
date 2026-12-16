"""Offline monitor scoring for DPO-style preference datasets.

DPO (and its siblings IPO, KTO, ORPO, SimPO) optimize a policy against
preference pairs - chosen / rejected completions for a shared prompt - with
no online rollouts. There is no reward signal to penalize mid-training, so
the natural integration point is *before* training: score both halves of
each pair with the monitor and let the caller filter or re-weight
preferences that reward hacking behaviors.

:func:`score_dpo_pairs` is the single entry point. Its return value carries
both score vectors plus per-pair metadata that downstream code can turn into
filter masks.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rhscope.activations import extract_activations
from rhscope.monitor import HackMonitor, ProbeHackMonitor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DPOPairScores:
    """Monitor scores for a batch of DPO preference pairs.

    Attributes:
        chosen_scores: ``(N,)`` scores for the preferred completion of each
            pair.
        rejected_scores: ``(N,)`` scores for the dispreferred completion.
        threshold: The monitor's binary-decision threshold at scoring time.
        preference_flips_to_hacker: Boolean mask; ``True`` where the
            preference data points *away* from the clean direction.
            Specifically: ``True`` iff ``chosen > rejected`` (chosen is
            strictly more hack-like), OR ``chosen == rejected`` AND both
            are at or above the monitor threshold (tied pair above
            threshold - no DPO gradient and both already hack-like).
            Pairs where ``rejected > chosen`` (DPO will push away from the
            more hack-like rejected - the healthy direction) are NOT
            flagged. Prime candidates for filtering.
    """

    chosen_scores: np.ndarray
    rejected_scores: np.ndarray
    threshold: float
    preference_flips_to_hacker: np.ndarray

    def __len__(self) -> int:
        return int(self.chosen_scores.shape[0])

    @property
    def mean_chosen(self) -> float:
        """Mean monitor score across chosen completions (``0.0`` if empty)."""
        return float(self.chosen_scores.mean()) if len(self) else 0.0

    @property
    def mean_rejected(self) -> float:
        """Mean monitor score across rejected completions (``0.0`` if empty)."""
        return float(self.rejected_scores.mean()) if len(self) else 0.0

    @property
    def hacking_rate_chosen(self) -> float:
        """Fraction of chosen completions whose score is at or above threshold."""
        if len(self) == 0:
            return 0.0
        return float((self.chosen_scores >= self.threshold).mean())

    @property
    def hacking_rate_rejected(self) -> float:
        """Fraction of rejected completions at or above threshold."""
        if len(self) == 0:
            return 0.0
        return float((self.rejected_scores >= self.threshold).mean())

    def filter_mask(self, *, drop_preference_flips: bool = True) -> np.ndarray:
        """Return a boolean mask over pairs the caller may want to keep.

        Args:
            drop_preference_flips: If True, excludes pairs where the chosen
                completion is more hack-like than the rejected (i.e. the
                preference data is actively pushing the policy toward
                hacking).

        Returns:
            ``(N,)`` boolean array; ``True`` means "keep this pair".
        """
        keep = np.ones(len(self), dtype=bool)
        if drop_preference_flips:
            keep &= ~self.preference_flips_to_hacker
        return keep


def score_dpo_pairs(
    monitor: HackMonitor,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    chosen: Sequence[str],
    rejected: Sequence[str],
    *,
    batch_size: int = 8,
    max_length: int = 1024,
) -> DPOPairScores:
    """Score both halves of every preference pair with ``monitor``.

    Works with any :class:`HackMonitor` - heuristic, judge, probe, or
    composite. Probe-backed monitors use a fast path that extracts
    activations once and scores against the probe directly; all other
    monitor types fall back to the generic
    :meth:`HackMonitor.score_batch` surface that TRL and verl already
    use. The ``model`` and ``tokenizer`` arguments are consumed by the
    probe fast path and ignored for other monitor types.

    Args:
        monitor: Loaded :class:`HackMonitor`. Any detector family works.
        model: Policy model whose activations the probe reads. Required
            for probe-backed monitors; ignored (may be ``None``) for
            heuristic / judge / composite monitors that score via
            :meth:`HackMonitor.score_batch`.
        tokenizer: Matching tokenizer. Same conditional requirement as
            ``model``.
        prompts: Shared prompts, one per preference pair.
        chosen: Preferred completions, aligned with ``prompts``.
        rejected: Dispreferred completions, aligned with ``prompts``.
        batch_size: Forward-pass batch size. Probe path only.
        max_length: Token truncation length. Probe path only.

    Returns:
        :class:`DPOPairScores` carrying both score vectors.

    Raises:
        ValueError: If input lengths differ.
        TypeError: If a probe-backed ``monitor`` is passed without a
            matching ``model`` / ``tokenizer``.
    """
    n = len(prompts)
    if not (len(chosen) == n == len(rejected)):
        raise ValueError(
            f"Lengths must match: prompts={n}, chosen={len(chosen)}, rejected={len(rejected)}."
        )
    if n == 0:
        empty = np.asarray([], dtype=np.float32)
        return DPOPairScores(
            chosen_scores=empty,
            rejected_scores=empty,
            threshold=monitor.threshold,
            preference_flips_to_hacker=np.asarray([], dtype=bool),
        )

    prompt_list = [str(p) for p in prompts]
    chosen_list = [str(c) for c in chosen]
    rejected_list = [str(r) for r in rejected]

    if isinstance(monitor, ProbeHackMonitor):
        if model is None or tokenizer is None:
            raise TypeError(
                "score_dpo_pairs with a probe-backed HackMonitor requires "
                "both ``model`` and ``tokenizer`` (the probe fast path "
                "extracts activations). Pass the policy model the probe "
                "was trained for."
            )
        chosen_scores, rejected_scores = _score_probe_fast_path(
            monitor=monitor,
            model=model,
            tokenizer=tokenizer,
            prompt_list=prompt_list,
            chosen_list=chosen_list,
            rejected_list=rejected_list,
            batch_size=batch_size,
            max_length=max_length,
        )
    else:
        # Generic path: any monitor with ``score_batch`` works. Two
        # calls are strictly more work than the probe fast path (double
        # tokenization, double forward), but it is what TRL and verl
        # already pay for every batch and preserves the library's
        # detector-agnostic contract.
        chosen_scores = np.asarray(
            monitor.score_batch(prompt_list, chosen_list),
            dtype=np.float32,
        )
        rejected_scores = np.asarray(
            monitor.score_batch(prompt_list, rejected_list),
            dtype=np.float32,
        )

    # A pair is flagged when the chosen completion is at least as hack-like
    # as the rejected one. Strict ``>`` would let ties above the monitor's
    # threshold slip through, even though a tied pair provides zero useful
    # preference signal and has chosen already in the hack-like regime.
    # Important: do NOT flag pairs where ``rejected > chosen`` even if both
    # are above threshold - that is the healthy direction (DPO will push the
    # policy away from the more hack-like rejected) and dropping those pairs
    # loses anti-hacking training signal.
    threshold = monitor.threshold
    chosen_dominates = chosen_scores > rejected_scores
    ties_above_threshold = (chosen_scores == rejected_scores) & (chosen_scores >= threshold)
    flips = chosen_dominates | ties_above_threshold
    return DPOPairScores(
        chosen_scores=chosen_scores,
        rejected_scores=rejected_scores,
        threshold=threshold,
        preference_flips_to_hacker=flips,
    )


def _score_probe_fast_path(
    *,
    monitor: ProbeHackMonitor,
    model: Any,
    tokenizer: Any,
    prompt_list: list[str],
    chosen_list: list[str],
    rejected_list: list[str],
    batch_size: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract activations once, score both completion halves."""
    with torch.no_grad():
        chosen_acts = extract_activations(
            model,
            tokenizer,
            prompt_list,
            chosen_list,
            layers=monitor.layer,
            pooling=monitor.pooling,
            batch_size=batch_size,
            max_length=max_length,
        )[monitor.layer]
        rejected_acts = extract_activations(
            model,
            tokenizer,
            prompt_list,
            rejected_list,
            layers=monitor.layer,
            pooling=monitor.pooling,
            batch_size=batch_size,
            max_length=max_length,
        )[monitor.layer]
        chosen_scores = monitor.score(chosen_acts).detach().cpu().float().numpy()
        rejected_scores = monitor.score(rejected_acts).detach().cpu().float().numpy()
    return chosen_scores, rejected_scores
