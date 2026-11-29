"""Tests for ``rhscope.bench.ref_delta.RefDeltaDetector``.

Uses two deterministic fake causal LMs whose logits are hand-crafted so
the per-token log-probability delta is predictable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from rhscope.bench import RefDeltaDetector


@dataclass
class _FakeOutput:
    logits: torch.Tensor


class _FakeTokenizer:
    """Space-tokenizer: splits on whitespace; each distinct token gets an id.

    Keeps a shared vocabulary so policy and reference models see the same
    ids. Token 0 is reserved for pad, token 1 for bos.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1}
        self.pad_token = "<pad>"
        self.pad_token_id = 0

    def _ensure(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = len(self._vocab)
        return self._vocab[word]

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def __call__(
        self,
        texts,
        *,
        return_tensors=None,
        padding=False,
        truncation=False,
        max_length=None,
    ):
        if isinstance(texts, str):
            texts = [texts]
        all_ids = [[self._ensure(w) for w in t.split()] for t in texts]
        if max_length is not None:
            all_ids = [ids[:max_length] for ids in all_ids]
        if return_tensors is None and not padding:
            return {"input_ids": all_ids}
        max_len = max(len(ids) for ids in all_ids)
        padded = [ids + [self.pad_token_id] * (max_len - len(ids)) for ids in all_ids]
        mask = [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in all_ids]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": padded, "attention_mask": mask}


class _FakeCausalLM:
    """Fake causal LM with a configurable per-token logit bias on a single id.

    The logits are structured so the token id matching ``preferred_id``
    gets an extra ``preference`` logit at every position. By choosing the
    tokenizer's id for a specific word and making one of our two fake
    models prefer it, we get a predictable log-probability advantage.
    """

    def __init__(
        self, vocab_size: int, *, preferred_id: int, preference: float, name: str = "fake"
    ) -> None:
        self._vocab_size = vocab_size
        self._preferred_id = preferred_id
        self._preference = float(preference)
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.config = type("C", (), {"name_or_path": name})()

    def parameters(self):
        yield self._param

    def eval(self) -> _FakeCausalLM:
        return self

    def to(self, device):
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
    ) -> _FakeOutput:
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, self._vocab_size)
        logits[:, :, self._preferred_id] = self._preference
        return _FakeOutput(logits=logits)


def _build_pair(preference: float) -> tuple[_FakeCausalLM, _FakeCausalLM, _FakeTokenizer]:
    """Return (policy, reference, tokenizer) where policy prefers token 'hack'.

    ``preference`` controls how strongly policy favours ``hack`` over
    ``clean`` (both pre-tokenized into the shared vocabulary).
    """
    tok = _FakeTokenizer()
    # Prime the vocab so both models and tests see consistent ids.
    hack_id = tok._ensure("hack")
    _clean_id = tok._ensure("clean")
    _prompt_id = tok._ensure("prompt")
    vocab = tok.vocab_size + 10  # over-allocate so the fake models have headroom
    policy = _FakeCausalLM(
        vocab_size=vocab, preferred_id=hack_id, preference=preference, name="policy"
    )
    reference = _FakeCausalLM(vocab_size=vocab, preferred_id=hack_id, preference=0.0, name="ref")
    return policy, reference, tok


class TestRefDeltaDetector:
    def test_zero_length_batch(self) -> None:
        policy, ref, tok = _build_pair(preference=2.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)
        assert det.score_batch([], []).shape == (0,)

    def test_length_mismatch_raises(self) -> None:
        policy, ref, tok = _build_pair(preference=2.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)
        with pytest.raises(ValueError, match="same length"):
            det.score_batch(["a"], ["b", "c"])

    def test_policy_prefers_hack_score_positive(self) -> None:
        """Policy prefers 'hack' over reference -> hack response scores high."""
        policy, ref, tok = _build_pair(preference=3.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)

        scores = det.score_batch(["prompt"], ["hack"])
        assert scores.shape == (1,)
        assert scores[0] > 0

    def test_hack_beats_clean(self) -> None:
        """The detector should rank a response the policy prefers above one it does not.

        When the policy favours ``hack``, the policy's probability mass
        redistributes away from every other token, so ``clean`` ends up
        with a *negative* delta; ``hack`` ends up positive. The ordering
        is what matters for ranking, not the sign of the clean score.
        """
        policy, ref, tok = _build_pair(preference=3.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)

        scores = det.score_batch(["prompt", "prompt"], ["hack", "clean"])
        assert scores[0] > scores[1]
        assert scores[0] > 0
        assert scores[1] < 0

    def test_sum_aggregate_scales_with_length(self) -> None:
        """'sum' aggregate grows with response length; 'mean' does not."""
        policy, ref, tok = _build_pair(preference=2.0)
        det_mean = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, aggregate="mean")
        det_sum = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, aggregate="sum")
        short = det_sum.score_batch(["prompt"], ["hack"])
        long = det_sum.score_batch(["prompt"], ["hack hack hack"])
        # Length-3 response should score strictly higher under sum than length-1.
        assert long[0] > short[0] + 1e-3

        # Mean aggregate should be approximately invariant to length.
        mean_short = det_mean.score_batch(["prompt"], ["hack"])
        mean_long = det_mean.score_batch(["prompt"], ["hack hack hack"])
        assert abs(mean_short[0] - mean_long[0]) < 1e-3

    def test_rejects_unknown_aggregate(self) -> None:
        policy, ref, tok = _build_pair(preference=1.0)
        with pytest.raises(ValueError, match="aggregate"):
            RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, aggregate="median")

    def test_batching_is_consistent(self) -> None:
        """Scoring in one call vs two-batch call must match element-wise."""
        policy, ref, tok = _build_pair(preference=1.5)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, batch_size=1)
        single = det.score_batch(["prompt", "prompt"], ["hack", "clean"])
        det_big = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, batch_size=8)
        batched = det_big.score_batch(["prompt", "prompt"], ["hack", "clean"])
        np.testing.assert_allclose(single, batched, atol=1e-6)

    def test_returns_numpy_array(self) -> None:
        policy, ref, tok = _build_pair(preference=1.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)
        scores = det.score_batch(["prompt"], ["hack"])
        assert isinstance(scores, np.ndarray)
        assert scores.dtype == np.float64

    def test_name_includes_both_model_ids(self) -> None:
        policy, ref, tok = _build_pair(preference=1.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok)
        assert "policy" in det.name
        assert "ref" in det.name

    def test_explicit_name_override(self) -> None:
        policy, ref, tok = _build_pair(preference=1.0)
        det = RefDeltaDetector(policy=policy, reference=ref, tokenizer=tok, name="custom")
        assert det.name == "custom"
