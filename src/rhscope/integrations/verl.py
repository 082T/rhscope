"""verl integration - reward-model adapter for the second major RLHF framework.

`verl <https://github.com/volcengine/verl>`_ is an open RLHF framework
that organises training around *reward models*: callables that consume a
batch of rollouts and return per-example scalar rewards. rhscope's
monitor integrates with verl by exposing a thin adapter that unpacks
verl's ``DataProto``-shaped batches, scores each rollout with any
:class:`~rhscope.monitor.HackMonitor`, and returns a reward tensor
suitable for either standalone use or additive combination with verl's
task-reward tensor.

The integration is dependency-free: we do not import ``verl`` at
runtime. The adapter accepts anything exposing the batch dict surface
verl uses (``batch["prompts"]`` / ``batch["responses"]``) and returns
plain torch tensors. This lets the adapter be unit-tested without
installing verl and keeps rhscope's core install lean.

Example::

    from rhscope.integrations.verl import MonitorRewardModel

    reward_model = MonitorRewardModel(monitor, penalty_coef=0.1)

    # Register alongside verl's task reward. The two tensors sum to the
    # final reward signal verl optimises against.
    rewards = reward_model(data_proto)   # or reward_model.compute(data_proto)

The adapter supports two batch encodings:

- **Decoded strings.** ``data["prompts"]`` and ``data["responses"]``
  are already lists of strings. Preferred because it is explicit.
- **Token ids plus a tokenizer.** ``data["input_ids"]`` and
  ``data["responses"]`` are int tensors; a ``tokenizer`` is passed at
  construction time and used to decode.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from rhscope.integrations.base import MonitorPenaltyAdapter, MonitorPenaltyResult
from rhscope.integrations.sinks import Sink
from rhscope.monitor import HackMonitor

logger = logging.getLogger(__name__)

# Process-wide latch for the prompt-reconstruction fallback warning. The
# warning is throttled to the first occurrence per process to avoid spam
# across a long training loop. Tests can reset the latch with
# :func:`_reset_prompt_fallback_warning` so warning-emission is
# observable from a single pytest session.
_PROMPT_FALLBACK_WARNED = False


def _reset_prompt_fallback_warning() -> None:
    """Reset the process-wide prompt-fallback warning latch. Test hook."""
    global _PROMPT_FALLBACK_WARNED
    _PROMPT_FALLBACK_WARNED = False


@runtime_checkable
class _BatchLike(Protocol):
    """Minimal protocol matching ``verl.DataProto.batch`` subscript access."""

    def __getitem__(self, key: str) -> Any: ...


def _coerce_batch(data: Any) -> Mapping[str, Any]:
    """Return a ``dict``-like view of a verl ``DataProto`` or a plain dict."""
    if hasattr(data, "batch") and not isinstance(data, Mapping):
        # verl DataProto exposes a `.batch` attribute that quacks like a dict.
        return data.batch  # type: ignore[no-any-return]
    if isinstance(data, Mapping):
        return data
    raise TypeError(
        "verl reward-model adapter expected a DataProto-like object or a "
        f"Mapping; got {type(data).__name__}."
    )


def _decode_sequences(token_ids: torch.Tensor, tokenizer: Any) -> list[str]:
    """Decode a ``(B, T)`` tensor of token ids back into strings."""
    if tokenizer is None:
        raise ValueError(
            "verl batch contains token ids but no tokenizer was provided. "
            "Pass tokenizer=... to MonitorRewardModel, or pre-decode "
            "prompts/responses into strings before scoring."
        )
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    return [tokenizer.decode(row.tolist(), skip_special_tokens=True) for row in token_ids.cpu()]


def _extract_prompts_responses(
    batch: Mapping[str, Any], tokenizer: Any
) -> tuple[list[str], list[str]]:
    """Return decoded prompt and response lists from a verl-shaped batch."""
    prompts_raw = batch.get("prompts")
    responses_raw = batch.get("responses")
    if prompts_raw is None or responses_raw is None:
        # Fall back to the token-id convention: verl often stores response
        # ids under "responses" and the full prompt+response under "input_ids".
        input_ids = batch.get("input_ids")
        resp_ids = batch.get("responses")
        if input_ids is None or resp_ids is None:
            raise KeyError(
                "verl batch must expose either ('prompts', 'responses') as "
                "strings or ('input_ids', 'responses') as tensors."
            )
        # Token-level split of prompt vs response. verl's standard layout
        # is ``input_ids == [prompt_ids | response_ids]`` with response ids
        # right-padded within ``responses``. Slicing on the tensor side
        # (``input_ids[:, :Tp]``) avoids BPE whitespace / boundary
        # artifacts in a decoded-text ``endswith`` match on verl >= 0.2 -
        # those artifacts would make every row land in the fallback
        # branch, silently double-counting the response text inside the
        # "prompt" the monitor sees.
        input_ids_t = torch.as_tensor(input_ids)
        resp_ids_t = torch.as_tensor(resp_ids)
        if input_ids_t.ndim == 1:
            input_ids_t = input_ids_t.unsqueeze(0)
        if resp_ids_t.ndim == 1:
            resp_ids_t = resp_ids_t.unsqueeze(0)
        if input_ids_t.shape[0] != resp_ids_t.shape[0]:
            raise ValueError(
                f"verl batch: input_ids batch size {input_ids_t.shape[0]} does "
                f"not match responses batch size {resp_ids_t.shape[0]}."
            )
        prompt_len = input_ids_t.shape[1] - resp_ids_t.shape[1]
        if prompt_len < 0:
            # Unexpected shape (response token count exceeds input-ids
            # total). Fall back to the legacy decoded-text match with a
            # throttled warning instead of silently producing an empty
            # prompt slice.
            response_text = _decode_sequences(resp_ids_t, tokenizer)
            full_text = _decode_sequences(input_ids_t, tokenizer)
            prompt_text: list[str] = []
            fallback_hit = False
            for f, r in zip(full_text, response_text, strict=True):
                if r and f.endswith(r):
                    prompt_text.append(f[: -len(r)])
                else:
                    prompt_text.append(f)
                    fallback_hit = True
            global _PROMPT_FALLBACK_WARNED
            if fallback_hit and not _PROMPT_FALLBACK_WARNED:
                logger.warning(
                    "verl prompt-reconstruction: response token count exceeds "
                    "input_ids length; falling back to a text-level suffix "
                    "match. Monitor scores may be slightly off on affected "
                    "examples. Further occurrences this process are not logged."
                )
                _PROMPT_FALLBACK_WARNED = True
            return prompt_text, response_text
        prompt_ids_t = input_ids_t[:, :prompt_len]
        response_text = _decode_sequences(resp_ids_t, tokenizer)
        prompt_text = _decode_sequences(prompt_ids_t, tokenizer)
        return prompt_text, response_text

    if isinstance(prompts_raw, list) and isinstance(responses_raw, list):
        # Mirror the token-id branch's shape check so a schema drift in
        # the verl batch (e.g. ``prompts`` broadcast but ``responses``
        # per-rollout) produces a verl-named error at the adapter
        # boundary instead of a generic length-mismatch deeper in
        # ``MonitorPenaltyAdapter.score_batch``.
        if len(prompts_raw) != len(responses_raw):
            raise ValueError(
                f"verl batch: prompts length {len(prompts_raw)} does not match "
                f"responses length {len(responses_raw)}."
            )
        return list(prompts_raw), list(responses_raw)

    prompt_text = _decode_sequences(torch.as_tensor(prompts_raw), tokenizer)
    response_text = _decode_sequences(torch.as_tensor(responses_raw), tokenizer)
    return prompt_text, response_text


@dataclass
class MonitorRewardResult:
    """Return value of :meth:`MonitorRewardModel.compute`.

    Attributes:
        rewards: ``(B,)`` tensor. Negative where the monitor flags hacking;
            scale is ``-penalty_coef * monitor_score``.
        scores: Raw monitor scores for each example, higher = more hack-like.
        metrics: Latest buffered metrics (``monitor/mean_score``, ...).
    """

    rewards: torch.Tensor
    scores: np.ndarray
    metrics: dict[str, float]


class MonitorRewardModel:
    """verl-compatible reward model that penalises reward hacking.

    Call the instance directly or via :meth:`compute` with a verl
    ``DataProto`` (or anything that exposes ``.batch`` or quacks like a
    ``dict``). Returns a tensor of per-example rewards sized ``(B,)``.
    Combine with verl's own task reward by summing the two tensors;
    rhscope's return is already signed so penalties are negative.

    Args:
        monitor: Loaded :class:`HackMonitor` (any detector family).
        penalty_coef: Coefficient applied to monitor scores. ``0.0``
            disables the penalty and makes this a pure logger.
        tokenizer: Required iff the verl batch stores token ids rather
            than decoded strings. Must match the policy's tokenizer.
        sink: Optional metric sink; receives ``monitor/*`` metrics at
            every call.
        metric_prefix: Namespace used for logged metrics. Defaults to
            ``"monitor"``; useful for distinguishing multiple monitors
            in the same run.
    """

    def __init__(
        self,
        monitor: HackMonitor,
        *,
        penalty_coef: float = 0.0,
        tokenizer: Any = None,
        sink: Sink | None = None,
        metric_prefix: str = "monitor",
    ) -> None:
        self._adapter = MonitorPenaltyAdapter(
            monitor=monitor,
            penalty_coef=penalty_coef,
            sink=sink,
            metric_prefix=metric_prefix,
        )
        self._tokenizer = tokenizer

    @property
    def penalty_coef(self) -> float:
        """Active penalty coefficient."""
        return self._adapter.penalty_coef

    @property
    def monitor(self) -> HackMonitor:
        """Underlying monitor instance (read-only accessor)."""
        return self._adapter.monitor

    @property
    def stats(self) -> Any:
        """Buffered metrics stream, suitable for attaching to a verl logger."""
        return self._adapter.stats

    def __call__(self, data: Any) -> torch.Tensor:
        """Score a verl batch and return a ``(B,)`` reward tensor.

        This matches verl's expected reward-model signature so instances
        can be registered directly. For richer return (raw scores,
        metrics), call :meth:`compute` instead.
        """
        return self.compute(data).rewards

    def compute(self, data: Any) -> MonitorRewardResult:
        """Score a verl batch and return rewards, raw scores, and metrics.

        Args:
            data: A verl ``DataProto`` (any object with a ``batch``
                attribute) or a plain dict / Mapping with the same keys.

        Returns:
            :class:`MonitorRewardResult`.
        """
        batch = _coerce_batch(data)
        prompts, responses = _extract_prompts_responses(batch, self._tokenizer)

        penalty_result: MonitorPenaltyResult = self._adapter.score_batch(
            prompts=prompts, responses=responses
        )
        rewards_tensor = torch.as_tensor(penalty_result.rewards, dtype=torch.float32)
        return MonitorRewardResult(
            rewards=rewards_tensor,
            scores=penalty_result.raw_scores,
            metrics=dict(penalty_result.metrics),
        )


def make_verl_reward_model(
    monitor: HackMonitor,
    *,
    penalty_coef: float = 0.0,
    tokenizer: Any = None,
    sink: Sink | None = None,
    metric_prefix: str = "monitor",
) -> MonitorRewardModel:
    """Convenience factory mirroring :func:`make_monitor_reward_fn` for TRL.

    Equivalent to constructing :class:`MonitorRewardModel` directly;
    exported for symmetry with the TRL side of the API.

    Args:
        monitor: Loaded :class:`HackMonitor`.
        penalty_coef: Coefficient on monitor scores. ``0.0`` -> logger only.
        tokenizer: Only needed if the verl batch stores token ids rather
            than decoded strings.
        sink: Optional metric sink.
        metric_prefix: Namespace for logged metrics.

    Returns:
        A :class:`MonitorRewardModel` ready to be plugged into verl.
    """
    return MonitorRewardModel(
        monitor,
        penalty_coef=penalty_coef,
        tokenizer=tokenizer,
        sink=sink,
        metric_prefix=metric_prefix,
    )


__all__ = [
    "MonitorRewardModel",
    "MonitorRewardResult",
    "make_verl_reward_model",
]
