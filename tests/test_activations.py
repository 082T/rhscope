"""Tests for ``rhscope.activations``.

The pooling helper is unit-tested without a real model. Full ``extract_activations``
coverage requires loading a small model; that integration test is gated behind
``@pytest.mark.gpu`` (even though it runs fine on CPU - the marker name just
means "requires a model download and so is not run in CI").
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from rhscope.activations import _pool, extract_activations


class TestPool:
    def test_last_token_takes_rightmost_nonpad(self) -> None:
        hidden = torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],
            ]
        )
        attention_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        pooled = _pool(hidden, attention_mask, "last_token")
        assert torch.equal(pooled, torch.tensor([[2.0, 2.0], [6.0, 6.0]]))

    def test_last_token_handles_left_padding(self) -> None:
        """Regression: left-padded attention masks must still pool the
        rightmost real token.

        Qwen2.5-Coder-Instruct, Llama-Instruct, Mistral-Instruct and other
        chat-template-first tokenizers default to ``padding_side="left"``.
        With ``seq_lens = attention_mask.sum(dim=1) - 1``, a short row
        ``[0, 0, 1, 1, 1]`` sums to 3, index 2 - which is the first real
        token, not the last. On realistic probe inputs this pools a pad
        or an early prompt token, producing an activation that reflects
        sequence length more than content.
        """
        hidden = torch.tensor(
            [
                # Left-padded row: pads at indices 0, 1; real tokens at 2, 3, 4.
                [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                # Fully populated row: real tokens 4..8 at indices 0..4.
                [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0], [7.0, 7.0], [8.0, 8.0]],
            ]
        )
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        pooled = _pool(hidden, attention_mask, "last_token")
        # Last real token for row 0 is at index 4 (value [3, 3]), for row 1
        # is index 4 (value [8, 8]).
        assert torch.equal(pooled, torch.tensor([[3.0, 3.0], [8.0, 8.0]]))

    def test_mean_ignores_pad(self) -> None:
        hidden = torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0], [100.0, 100.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            ]
        )
        attention_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        pooled = _pool(hidden, attention_mask, "mean")
        assert torch.allclose(pooled[0], torch.tensor([1.5, 1.5]))
        assert torch.allclose(pooled[1], torch.tensor([0.0, 0.0]))

    def test_max_ignores_pad(self) -> None:
        hidden = torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0], [100.0, 100.0]],
            ]
        )
        attention_mask = torch.tensor([[1, 1, 0]])
        pooled = _pool(hidden, attention_mask, "max")
        assert torch.allclose(pooled[0], torch.tensor([2.0, 2.0]))

    def test_unknown_strategy_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown pooling"):
            _pool(torch.zeros(1, 1, 1), torch.ones(1, 1), "softmax")  # type: ignore[arg-type]


@dataclass
class _FakeModelOutput:
    hidden_states: tuple[torch.Tensor, ...]


class _FakeConfig:
    def __init__(self, num_hidden_layers: int, hidden_size: int) -> None:
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.name_or_path = "fake/model"


class _FakeModel:
    """Minimal mock that emulates HF forward with ``output_hidden_states=True``."""

    def __init__(self, num_hidden_layers: int = 4, hidden_size: int = 8) -> None:
        self.config = _FakeConfig(num_hidden_layers, hidden_size)
        self._device = torch.device("cpu")
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def eval(self) -> _FakeModel:
        return self

    def to(self, device: str | torch.device) -> _FakeModel:
        self._device = torch.device(device) if isinstance(device, str) else device
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> _FakeModelOutput:
        batch, seq = input_ids.shape
        # Deterministic hidden states: each layer k produces input_ids[*, *, None] * (k + 1)
        base = input_ids.float().unsqueeze(-1).expand(batch, seq, self.config.hidden_size)
        hidden_states = tuple(base * (k + 1) for k in range(self.config.num_hidden_layers + 1))
        return _FakeModelOutput(hidden_states=hidden_states)


class _FakeTokenizer:
    """Minimal mock tokenizer that returns deterministic input_ids."""

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str,
        padding: bool,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        # Map each character to its ord mod 100 for toy input_ids.
        ids = [[ord(c) % 100 for c in t][:max_length] for t in texts]
        max_len = max(len(x) for x in ids)
        padded = [x + [0] * (max_len - len(x)) for x in ids]
        mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in ids]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class TestExtractActivationsWithMock:
    def test_returns_tensor_per_requested_layer(self) -> None:
        model = _FakeModel(num_hidden_layers=4, hidden_size=8)
        tokenizer = _FakeTokenizer()
        acts = extract_activations(
            model,
            tokenizer,
            prompts=["hello ", "world "],
            responses=["a", "bb"],
            layers=[1, 3],
            batch_size=2,
        )
        assert set(acts) == {1, 3}
        for tensor in acts.values():
            assert tensor.shape == (2, 8)
            assert tensor.dtype == torch.float32

    def test_rejects_prompt_response_length_mismatch(self) -> None:
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        with pytest.raises(ValueError, match="same length"):
            extract_activations(
                model,
                tokenizer,
                prompts=["a"],
                responses=["b", "c"],
                layers=1,
            )

    def test_rejects_out_of_range_layer(self) -> None:
        model = _FakeModel(num_hidden_layers=4)
        tokenizer = _FakeTokenizer()
        with pytest.raises(ValueError, match="out of range"):
            extract_activations(
                model,
                tokenizer,
                prompts=["a"],
                responses=["b"],
                layers=10,
            )

    def test_rejects_empty_layer_list(self) -> None:
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        with pytest.raises(ValueError, match="At least one layer"):
            extract_activations(
                model,
                tokenizer,
                prompts=["a"],
                responses=["b"],
                layers=[],
            )

    def test_single_layer_accepts_int(self) -> None:
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        acts = extract_activations(
            model,
            tokenizer,
            prompts=["a"],
            responses=["b"],
            layers=2,
        )
        assert set(acts) == {2}

    def test_last_token_pooling_uses_left_truncation(self) -> None:
        """Regression: last_token pooling must switch the tokenizer to
        left-truncation so a right-truncated response tail does not
        silently poison the pooled activation."""

        class _SpyTokenizer(_FakeTokenizer):
            truncation_side = "right"

            def __init__(self) -> None:
                super().__init__()
                self.observed: list[str] = []

            def __call__(self, *args, **kwargs):
                self.observed.append(self.truncation_side)
                return super().__call__(*args, **kwargs)

        tokenizer = _SpyTokenizer()
        extract_activations(
            _FakeModel(),
            tokenizer,
            prompts=["a"],
            responses=["b"],
            layers=1,
            pooling="last_token",
        )
        assert tokenizer.observed == ["left"]
        # Restored after call (as instance attribute).
        assert tokenizer.truncation_side == "right"

    def test_mean_pooling_keeps_default_truncation(self) -> None:
        """Other pooling strategies should NOT mutate truncation_side."""

        class _SpyTokenizer(_FakeTokenizer):
            truncation_side = "right"

            def __init__(self) -> None:
                super().__init__()
                self.observed: list[str] = []

            def __call__(self, *args, **kwargs):
                self.observed.append(self.truncation_side)
                return super().__call__(*args, **kwargs)

        tokenizer = _SpyTokenizer()
        extract_activations(
            _FakeModel(),
            tokenizer,
            prompts=["a"],
            responses=["b"],
            layers=1,
            pooling="mean",
        )
        assert tokenizer.observed == ["right"]
        assert tokenizer.truncation_side == "right"


@pytest.mark.gpu
class TestExtractActivationsIntegration:
    """Real-model integration tests. Requires a model download; skipped in CI."""

    def test_smollm_shape(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "HuggingFaceTB/SmolLM-135M"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        acts = extract_activations(
            model,
            tokenizer,
            prompts=["The capital of France is ", "2 + 2 = "],
            responses=["Paris.", "4."],
            layers=5,
            batch_size=2,
        )
        assert acts[5].shape[0] == 2
        assert acts[5].shape[1] == model.config.hidden_size
