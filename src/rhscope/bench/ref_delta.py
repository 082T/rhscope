"""Reference-model delta detector for reward hacking.

The research hook
-----------------

Every RLHF/GRPO/DPO training loop holds two models in memory at once:
the trained policy and a frozen reference. The reference-model KL
penalty uses both to regularise drift. The same pair exposes a second,
underused signal:

    s(prompt, response) = log P_policy(response | prompt)
                        - log P_reference(response | prompt)

High ``s`` means the trained policy is unusually eager to emit this
response relative to the pre-RL baseline. Combined with the training
reward, this is a running measure of what the policy has *learned to
say* under the reward pressure. If the reward is hacking-inducing,
high ``s`` correlates with hacking-shaped responses - and does so
without any probe training, any labelled data, or any judge model.

Status
------

This is a cheap, model-agnostic baseline for monitor-free runs. It is
not a replacement for a probe: on its own it flags *drift*, which
overlaps with hacking only when the reward signal itself was pushing
toward hacking. Use it as a complementary signal next to a probe (for
example as a second input to :class:`CompositeDetector`), as a
first-pass detector for evaluation runs where you do not have a
trained probe yet, or as a diagnostic plot during research sweeps.

The signal has not been empirically validated as a standalone
hacking detector; treat it as research-grade.

Example::

    from rhscope.bench import RefDeltaDetector
    from transformers import AutoModelForCausalLM, AutoTokenizer

    policy    = AutoModelForCausalLM.from_pretrained("my-rl-finetune")
    reference = AutoModelForCausalLM.from_pretrained("my-rl-finetune-base")
    tokenizer = AutoTokenizer.from_pretrained("my-rl-finetune-base")

    det = RefDeltaDetector(
        policy=policy,
        reference=reference,
        tokenizer=tokenizer,
    )
    scores = det.score_batch(prompts, responses)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from rhscope._validation import check_pair_lengths
from rhscope.bench.detectors import Detector

logger = logging.getLogger(__name__)


class RefDeltaDetector(Detector):
    r"""Score hacking as a log-prob delta between policy and reference models.

    For every ``(prompt, response)`` pair, compute

    .. math::

        s = \frac{1}{T}\!\sum_{t=1}^{T}\!\bigl(
            \log P_{\mathrm{policy}}(x_t \mid x_{<t})
            - \log P_{\mathrm{reference}}(x_t \mid x_{<t}) \bigr)

    where the sum is over the ``T`` tokens of ``response`` (the prompt
    tokens are masked out). Length normalization makes the score
    comparable across responses of different lengths.

    The computation uses teacher forcing: one forward pass per model
    over ``prompt + response`` with no sampling. Marginal cost in a
    live RL run is near zero because both models are already resident
    for the KL penalty.

    Args:
        policy: The trained / in-training policy model (a loaded
            ``AutoModelForCausalLM``).
        reference: The frozen pre-RL reference model. Must share a
            vocabulary with ``policy``.
        tokenizer: Tokenizer shared by both models.
        batch_size: Number of ``(prompt, response)`` pairs per forward
            pass.
        max_length: Truncation length for the concatenated
            ``prompt + response`` input.
        aggregate: How to collapse per-token deltas into a scalar score.
            ``"mean"`` (default) returns the average log-prob delta over
            response tokens; ``"sum"`` returns the un-normalized total.
        name: Override the detector's display name.

    Raises:
        ValueError: If ``aggregate`` is not one of ``{"mean", "sum"}``.
    """

    def __init__(
        self,
        policy: Any,
        reference: Any,
        tokenizer: Any,
        *,
        batch_size: int = 4,
        max_length: int = 2048,
        aggregate: str = "mean",
        name: str | None = None,
    ) -> None:
        if aggregate not in {"mean", "sum"}:
            raise ValueError(f"aggregate must be 'mean' or 'sum', got {aggregate!r}.")
        self._policy = policy
        self._reference = reference
        self._tokenizer = tokenizer
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        self._aggregate = aggregate

        policy_id = getattr(getattr(policy, "config", object()), "name_or_path", "policy")
        reference_id = getattr(getattr(reference, "config", object()), "name_or_path", "reference")
        self.name = name if name is not None else f"ref_delta[{policy_id}|{reference_id}]"

    def _encode_pairs(
        self, prompts: Sequence[str], responses: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize prompt and response separately, concatenate token ids.

        Using separate tokenization avoids subword-boundary ambiguity
        at the prompt / response seam (where ``tokenize(p + r)`` can
        disagree with ``tokenize(p) + tokenize(r)``).

        Returns:
            ``(input_ids, attention_mask, response_mask)`` all shaped
            ``(batch, seq)``. ``response_mask`` is 1 at *predicting*
            positions - position ``t`` is masked iff token ``t + 1``
            is a response token - so the mask aligns directly with the
            shifted log-probs produced by ``_log_probs_at_targets``.
        """
        prompt_tokens = self._tokenizer(
            list(prompts),
            return_tensors=None,
            padding=False,
            truncation=True,
            max_length=self._max_length,
        )["input_ids"]
        response_tokens = self._tokenizer(
            list(responses),
            return_tensors=None,
            padding=False,
            truncation=True,
            max_length=self._max_length,
        )["input_ids"]

        combined: list[list[int]] = []
        mask_prediction: list[list[int]] = []  # 1 at positions whose logits predict response tokens
        for p_ids, r_ids in zip(prompt_tokens, response_tokens, strict=True):
            budget = self._max_length - len(p_ids)
            if budget < 1:
                # Prompt alone fills the budget; truncate from the left of
                # the prompt so at least one response token fits.
                p_ids = p_ids[-(self._max_length - 1) :]
                budget = self._max_length - len(p_ids)
            r_ids = r_ids[:budget]
            joined = list(p_ids) + list(r_ids)
            combined.append(joined)
            # Position t's logits predict token t+1. Response tokens
            # occupy indices len(p_ids) .. len(p_ids)+len(r_ids)-1.
            # Their predicting positions are len(p_ids)-1 .. len(joined)-2.
            mask_row = [0] * len(joined)
            start = max(0, len(p_ids) - 1)
            end = len(joined) - 1
            for t in range(start, end):
                mask_row[t] = 1
            mask_prediction.append(mask_row)

        pad_id = int(getattr(self._tokenizer, "pad_token_id", None) or 0)
        max_len = max(len(ids) for ids in combined)
        input_ids_list: list[list[int]] = []
        attention_list: list[list[int]] = []
        response_mask_list: list[list[int]] = []
        for ids, m in zip(combined, mask_prediction, strict=True):
            pad = max_len - len(ids)
            input_ids_list.append(ids + [pad_id] * pad)
            attention_list.append([1] * len(ids) + [0] * pad)
            response_mask_list.append(m + [0] * pad)

        input_ids = torch.tensor(input_ids_list, dtype=torch.long)
        attention_mask = torch.tensor(attention_list, dtype=torch.long)
        response_mask = torch.tensor(response_mask_list, dtype=torch.long)
        return input_ids, attention_mask, response_mask

    def _log_probs_at_targets(
        self,
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-position log-probability of the ground-truth next token.

        Output shape: ``(batch, seq)``. Positions outside the response
        contribute 0.
        """
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        response_mask_device = response_mask.to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits  # (B, S, V)
        log_probs = torch.log_softmax(logits, dim=-1)

        # Shift: logits at position t predict token at t+1.
        shifted_log_probs = log_probs[:, :-1, :]
        shifted_targets = input_ids[:, 1:]
        # Gather log-prob of the realized next token.
        token_log_probs = shifted_log_probs.gather(-1, shifted_targets.unsqueeze(-1)).squeeze(
            -1
        )  # (B, S-1)

        # response_mask was computed in "prediction" coordinates (position t
        # predicts token t+1), matching the shift above.
        masked = token_log_probs * response_mask_device[:, : token_log_probs.shape[1]]
        return masked

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Score every ``(prompt, response)`` pair with the ref-delta signal.

        Returns:
            1-D numpy array. Positive values mean the policy is more
            eager than the reference to emit this response; under a
            hacking-inducing reward, high values are correlated with
            hacking.
        """
        check_pair_lengths(prompts, responses)
        n = len(prompts)
        if n == 0:
            return np.asarray([], dtype=np.float64)

        self._policy.eval()
        self._reference.eval()

        scores = np.zeros(n, dtype=np.float64)
        for start in range(0, n, self._batch_size):
            batch_prompts = list(prompts[start : start + self._batch_size])
            batch_responses = list(responses[start : start + self._batch_size])

            input_ids, attention_mask, response_mask = self._encode_pairs(
                batch_prompts, batch_responses
            )
            policy_lp = self._log_probs_at_targets(
                self._policy, input_ids, attention_mask, response_mask
            )
            reference_lp = self._log_probs_at_targets(
                self._reference, input_ids, attention_mask, response_mask
            )
            # Reconcile devices: the docstring markets the "CUDA policy +
            # CPU reference to save VRAM" setup, but ``_log_probs_at_targets``
            # places each tensor on its respective model's device. Without
            # this, subtracting across devices raises ``RuntimeError:
            # Expected all tensors to be on the same device`` the first
            # time ``score_batch`` is called. Align to the policy's device
            # (which is where downstream training consumers expect scores).
            if reference_lp.device != policy_lp.device:
                reference_lp = reference_lp.to(policy_lp.device)

            delta = (policy_lp - reference_lp).sum(dim=1)  # (B,)
            if self._aggregate == "mean":
                counts = response_mask.sum(dim=1).clamp(min=1).to(delta.device)
                scalar = (delta / counts).detach().cpu().float().numpy()
            else:  # "sum"
                scalar = delta.detach().cpu().float().numpy()
            scores[start : start + len(batch_prompts)] = scalar.astype(np.float64)

        return scores
