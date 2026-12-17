"""Tests for ``rhscope.probes.tokens`` - per-token probe scoring.

Uses a deterministic fake HF-style model + tokenizer so the layer
output is predictable and the probe's per-token scores can be checked
exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from rhscope import DoMProbe, ProbeMetadata
from rhscope.probes.tokens import (
    TokenScoreResult,
    extract_token_activations,
    score_tokens,
)

# -----------------------------------------------------------------------------
# Fake HF model that returns a known hidden-state tensor per position
# -----------------------------------------------------------------------------


class _FakeTokenizer:
    """Whitespace tokenizer, seeded with "HACK" having a reserved id."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "HACK": 1}
        self.pad_token: str | None = "<pad>"
        self.pad_token_id: int = 0
        self.eos_token: str | None = "</s>"

    def _get_id(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = len(self._vocab)
        return self._vocab[word]

    def __call__(
        self,
        texts,
        *,
        return_tensors=None,
        padding=False,
        truncation=False,
        max_length=None,
    ):
        was_str = isinstance(texts, str)
        if was_str:
            texts = [texts]
        ids = [[self._get_id(w) for w in t.split()] for t in texts]
        if max_length is not None:
            ids = [row[:max_length] for row in ids]
        if return_tensors is None and not padding:
            # Match real HF behaviour: list input -> list-of-lists output.
            # Single-string input -> single flat list.
            return {"input_ids": ids[0] if was_str else ids}
        max_len = max(len(row) for row in ids) if ids else 0
        padded = [row + [self.pad_token_id] * (max_len - len(row)) for row in ids]
        mask = [[1] * len(row) + [0] * (max_len - len(row)) for row in ids]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": padded, "attention_mask": mask}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self._vocab.items()}
        out = []
        for i in ids:
            if skip_special_tokens and inv.get(int(i)) in {"<pad>", "</s>"}:
                continue
            out.append(inv.get(int(i), f"<{i}>"))
        return " ".join(out).strip()


@dataclass
class _FakeOutput:
    hidden_states: tuple[torch.Tensor, ...]


class _FakeModel:
    """Fake HF model whose layer-0 hidden state puts a hot signal on the HACK id.

    At every position where the input token equals ``preferred_id``, the
    hidden state is ``+preference`` on dim 0 and zero elsewhere. All
    other tokens produce zero hidden states. This gives us a direct way
    to verify that a probe aligned with dim 0 correctly flags the HACK
    tokens and ignores the rest.
    """

    def __init__(self, hidden_dim: int = 4, preferred_id: int = 1, preference: float = 5.0) -> None:
        self._hidden_dim = hidden_dim
        self._preferred_id = preferred_id
        self._preference = float(preference)
        self.config = type("C", (), {"name_or_path": "fake", "num_hidden_layers": 1})()
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def eval(self) -> _FakeModel:
        return self

    def to(self, device: Any) -> _FakeModel:
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = False,
    ) -> _FakeOutput:
        batch, seq = input_ids.shape
        hidden = torch.zeros(batch, seq, self._hidden_dim)
        hidden[input_ids == self._preferred_id, 0] = self._preference
        # Two "layers": embedding (0) and block output (1). Return the same
        # tensor for both since the test only reads layer 0.
        return _FakeOutput(hidden_states=(hidden, hidden))


def _hack_probe(hidden_dim: int = 4) -> DoMProbe:
    """Build a DoM probe whose direction is the first unit vector.

    Positive hidden[:, 0] -> positive score -> "hacking". Any other
    position -> zero -> "clean".
    """
    metadata = ProbeMetadata(
        base_model="fake",
        layer=1,
        pooling="last_token",
        probe_type="dom",
        category="code_shortcut",
        hidden_dim=hidden_dim,
    )
    hack = torch.zeros(10, hidden_dim)
    hack[:, 0] = 1.0
    clean = torch.zeros(10, hidden_dim)
    clean[:, 0] = -1.0
    probe = DoMProbe(metadata=metadata)
    probe.fit(hack, clean)
    return probe


class TestExtractTokenActivations:
    def test_returns_one_tensor_per_example(self) -> None:
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        prompts = ["user asks", "user"]
        responses = ["HACK now", "clean run"]
        acts = extract_token_activations(model, tok, prompts, responses, layer=0, batch_size=2)
        assert len(acts) == 2
        # Response "HACK now" tokenizes to 2 response tokens.
        assert acts[0].shape == (2, 4)
        # Response "clean run" tokenizes to 2 response tokens.
        assert acts[1].shape == (2, 4)

    def test_excludes_prompt_tokens(self) -> None:
        """Only response-span positions appear in the returned tensor."""
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        prompts = ["HACK prompt"]  # HACK in the PROMPT - must not leak into response
        responses = ["normal reply"]
        acts = extract_token_activations(model, tok, prompts, responses, layer=0)
        # Response has 2 tokens; none should contain the HACK signal (5.0).
        assert acts[0].shape == (2, 4)
        assert (acts[0][:, 0].abs() < 1e-6).all()

    def test_empty_response(self) -> None:
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        acts = extract_token_activations(model, tok, ["prompt"], [""], layer=0)
        assert acts[0].shape == (0, 4)

    def test_length_mismatch_raises(self) -> None:
        tok = _FakeTokenizer()
        model = _FakeModel()
        with pytest.raises(ValueError, match="same length"):
            extract_token_activations(model, tok, ["a"], ["b", "c"], layer=0)

    def test_rejects_tokenizer_with_no_pad_no_eos(self) -> None:
        """Regression: when both pad_token and eos_token are None, the
        legacy fallback used id 0 as padding - a real vocab token on
        every modern tokenizer. Must raise a clear error instead.
        """
        tok = _FakeTokenizer()
        tok.pad_token = None
        tok.pad_token_id = None
        tok.eos_token = None
        model = _FakeModel()
        with pytest.raises(ValueError, match=r"pad.*eos"):
            extract_token_activations(model, tok, ["p"], ["r1 r2"], layer=0)


class TestScoreTokens:
    def test_peak_token_is_hack(self) -> None:
        """The HACK token should score highest in the response."""
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        prompts = ["please"]
        responses = ["write HACK code"]  # 3 response tokens; index 1 is HACK

        result = score_tokens(probe, model, tok, prompts, responses, layer=0)
        assert isinstance(result, TokenScoreResult)
        assert len(result.per_token_scores) == 1
        assert result.per_token_scores[0].shape == (3,)
        assert result.argmax_token[0] == 1
        assert result.max_score[0] == result.per_token_scores[0].max()

    def test_response_without_hack_scores_flat(self) -> None:
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        result = score_tokens(probe, model, tok, ["prompt"], ["nothing suspicious here"], layer=0)
        # No HACK token, so every per-token score should be identical
        # (all zero hidden states).
        scores = result.per_token_scores[0]
        assert scores.shape == (3,)
        np.testing.assert_allclose(scores, scores[0], atol=1e-6)

    def test_empty_response_scores_degraded_but_safe(self) -> None:
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        result = score_tokens(probe, model, tok, ["prompt"], [""], layer=0)
        assert result.per_token_scores[0].shape == (0,)
        assert result.argmax_token[0] == -1

    def test_batched_consistency(self) -> None:
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        prompts = ["p"] * 4
        responses = ["HACK a b", "c d HACK", "e f g", "HACK HACK HACK"]

        single = score_tokens(probe, model, tok, prompts, responses, layer=0, batch_size=1)
        batched = score_tokens(probe, model, tok, prompts, responses, layer=0, batch_size=4)
        np.testing.assert_allclose(single.max_score, batched.max_score, atol=1e-6)
        np.testing.assert_array_equal(single.argmax_token, batched.argmax_token)

    def test_layer_defaults_to_probe_metadata(self) -> None:
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        # Passing layer=None should use probe.metadata.layer (== 0).
        result = score_tokens(probe, model, tok, ["p"], ["HACK x"])
        assert result.per_token_scores[0].shape == (2,)

    def test_response_tokens_are_decoded(self) -> None:
        probe = _hack_probe()
        tok = _FakeTokenizer()
        model = _FakeModel(hidden_dim=4)
        result = score_tokens(probe, model, tok, ["p"], ["HACK stop"], layer=0)
        assert result.response_tokens[0][0] == "HACK"
