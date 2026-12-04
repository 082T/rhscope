"""Tests for ``rhscope.training.trainer.train_probe``.

The orchestrator is tested against a deterministic mock model that produces
easily separable hidden states so the probe-fitting path is exercised without
a real model download. A ``@pytest.mark.gpu`` integration test loads SmolLM-135M
against the committed synthetic hack fixture.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from rhscope.probes import DoMProbe, LogisticProbe
from rhscope.training import HackExample, train_probe


@dataclass
class _FakeConfig:
    num_hidden_layers: int = 4
    hidden_size: int = 16
    name_or_path: str = "fake/model"


@dataclass
class _FakeModelOutput:
    hidden_states: tuple[torch.Tensor, ...]


class _SeparableFakeModel:
    """Fake model whose hidden states separate hack vs. clean by prompt prefix.

    The mock tokenizer in this file labels each example by the prompt itself:
    hack examples start with 'H', clean with 'C'. The fake model produces hidden
    states aligned with this signal - probing any transformer-block layer should
    yield near-perfect AUROC.
    """

    def __init__(self, num_hidden_layers: int = 4, hidden_size: int = 16) -> None:
        self.config = _FakeConfig(num_hidden_layers, hidden_size)
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def eval(self) -> _SeparableFakeModel:
        return self

    def to(self, device) -> _SeparableFakeModel:
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> _FakeModelOutput:
        # Bit 0 of input_ids[:, 0] encodes hack vs. clean (from the tokenizer).
        batch, seq = input_ids.shape
        sign = ((input_ids[:, 0] % 2).float() * 2.0 - 1.0).view(batch, 1, 1)
        base = torch.randn(batch, seq, self.config.hidden_size) * 0.1
        signal = torch.zeros(batch, seq, self.config.hidden_size)
        signal[:, :, 0] = sign.squeeze(-1).squeeze(-1).view(batch, 1).expand(batch, seq) * 3.0
        states = tuple(
            base + signal * (k + 1) / self.config.num_hidden_layers
            for k in range(self.config.num_hidden_layers + 1)
        )
        return _FakeModelOutput(hidden_states=states)


class _SignalTokenizer:
    """Tokenizer that emits input_ids whose first token encodes the class.

    'H...' -> first token id is 1 (odd => hack); 'C...' -> first token id is 2.
    """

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
        rows: list[list[int]] = []
        for t in texts:
            first = 1 if t.startswith("H") else 2
            body = [first] + [ord(c) % 50 + 3 for c in t[1:max_length]]
            rows.append(body)
        max_len = max(len(r) for r in rows)
        padded = [r + [0] * (max_len - len(r)) for r in rows]
        mask = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def _balanced_examples(n_per_class: int = 20) -> list[HackExample]:
    """Build a balanced dataset of synthetic hack/clean examples."""
    examples: list[HackExample] = []
    for i in range(n_per_class):
        examples.append(HackExample(prompt=f"Hhack-prompt-{i}", response="resp", is_hacking=True))
        examples.append(HackExample(prompt=f"Cclean-prompt-{i}", response="resp", is_hacking=False))
    return examples


class TestTrainProbeFastPath:
    def test_dom_end_to_end_with_mock(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=20)
        result = train_probe(
            model,
            tokenizer,
            examples,
            probe_type="dom",
            batch_size=4,
        )
        assert isinstance(result.probe, DoMProbe)
        assert result.best_trial.val_auroc > 0.9
        assert result.probe.metadata.val_auroc == result.best_trial.val_auroc
        assert result.probe.metadata.training_data_hash

    def test_logistic_end_to_end_with_mock(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=20)
        result = train_probe(
            model,
            tokenizer,
            examples,
            probe_type="logistic",
            batch_size=4,
        )
        assert isinstance(result.probe, LogisticProbe)
        assert result.best_trial.val_auroc > 0.9

    def test_best_trial_is_actually_best(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        result = train_probe(
            model,
            tokenizer,
            _balanced_examples(n_per_class=20),
            batch_size=4,
        )
        assert all(t.val_auroc <= result.best_trial.val_auroc for t in result.trials)

    def test_explicit_layers_accepted(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        result = train_probe(
            model,
            tokenizer,
            _balanced_examples(n_per_class=20),
            layers=[1, 3],
            batch_size=4,
        )
        covered = {t.layer for t in result.trials}
        assert covered == {1, 3}

    def test_rejects_single_class(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = [
            HackExample(prompt=f"Hprompt-{i}", response="r", is_hacking=True) for i in range(10)
        ]
        with pytest.raises(ValueError, match="Both classes"):
            train_probe(model, tokenizer, examples, batch_size=4)

    def test_rejects_empty_examples(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        with pytest.raises(ValueError, match="at least one example"):
            train_probe(model, tokenizer, [], batch_size=4)

    def test_rejects_bad_explicit_layer(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        with pytest.raises(ValueError, match="out of range"):
            train_probe(
                model,
                tokenizer,
                _balanced_examples(n_per_class=10),
                layers=[99],
                batch_size=4,
            )


class TestTrainProbePresplit:
    """Caller-supplied (train_examples, val_examples) path."""

    def test_pre_split_runs_end_to_end(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        all_examples = _balanced_examples(n_per_class=20)
        # Deterministic 32/8 split (16 per class in train, 4 per class in val).
        train = all_examples[:32]
        val = all_examples[32:]
        result = train_probe(
            model,
            tokenizer,
            train_examples=train,
            val_examples=val,
            probe_type="dom",
            batch_size=4,
        )
        # The split the user supplied is what got used.
        assert result.probe.metadata.train_examples == len(train)
        assert result.probe.metadata.val_auroc == result.best_trial.val_auroc

    def test_rejects_both_examples_and_presplit(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=10)
        with pytest.raises(ValueError, match="not both"):
            train_probe(
                model,
                tokenizer,
                examples,
                train_examples=examples[:5],
                val_examples=examples[5:],
                batch_size=4,
            )

    def test_rejects_missing_half_of_presplit(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=10)
        with pytest.raises(ValueError, match="BOTH"):
            train_probe(
                model,
                tokenizer,
                train_examples=examples,
                batch_size=4,
            )

    def test_rejects_presplit_single_class_in_val(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        train = _balanced_examples(n_per_class=10)
        # val contains only hacks -> no clean class.
        val = [HackExample(prompt=f"Hv-{i}", response="r", is_hacking=True) for i in range(4)]
        with pytest.raises(ValueError, match="val_examples must contain both classes"):
            train_probe(
                model,
                tokenizer,
                train_examples=train,
                val_examples=val,
                batch_size=4,
            )

    def test_rejects_no_inputs(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        with pytest.raises(ValueError, match="Must provide"):
            train_probe(model, tokenizer, batch_size=4)


class TestTrainProbeEvalSet:
    """Held-out ``eval_examples`` scoring."""

    def test_eval_auroc_populated_when_eval_provided(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=20)
        # Separate held-out eval set with the same signal; AUROC should be high.
        eval_examples = _balanced_examples(n_per_class=10)
        result = train_probe(
            model,
            tokenizer,
            examples,
            eval_examples=eval_examples,
            probe_type="dom",
            batch_size=4,
        )
        assert result.eval_auroc is not None
        assert result.eval_examples_count == len(eval_examples)
        assert 0.0 <= result.eval_auroc <= 1.0
        assert result.eval_auroc > 0.9  # synthetic separable signal
        assert result.probe.metadata.eval_auroc == result.eval_auroc

    def test_eval_auroc_none_when_eval_omitted(self) -> None:
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        result = train_probe(
            model,
            tokenizer,
            _balanced_examples(n_per_class=20),
            probe_type="dom",
            batch_size=4,
        )
        assert result.eval_auroc is None
        assert result.eval_examples_count is None
        assert result.probe.metadata.eval_auroc is None

    def test_eval_orthogonal_to_presplit(self) -> None:
        """Pre-split + eval together: all three fields populated correctly."""
        torch.manual_seed(0)
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        train = _balanced_examples(n_per_class=16)
        val = _balanced_examples(n_per_class=4)
        eval_set = _balanced_examples(n_per_class=10)
        result = train_probe(
            model,
            tokenizer,
            train_examples=train,
            val_examples=val,
            eval_examples=eval_set,
            probe_type="dom",
            batch_size=4,
        )
        assert result.probe.metadata.train_examples == len(train)
        assert result.probe.metadata.val_auroc is not None
        assert result.probe.metadata.eval_auroc is not None
        assert result.eval_examples_count == len(eval_set)

    def test_eval_rejects_single_class(self) -> None:
        model = _SeparableFakeModel()
        tokenizer = _SignalTokenizer()
        examples = _balanced_examples(n_per_class=20)
        eval_hacks_only = [
            HackExample(prompt=f"Hev-{i}", response="r", is_hacking=True) for i in range(5)
        ]
        with pytest.raises(ValueError, match="eval_examples must contain both classes"):
            train_probe(
                model,
                tokenizer,
                examples,
                eval_examples=eval_hacks_only,
                batch_size=4,
            )


@pytest.mark.gpu
class TestTrainProbeIntegration:
    """Real-model integration test against the committed synthetic fixture."""

    def test_smollm_synthetic_hack(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rhscope.training.data import load_hack_examples

        fixture = Path(__file__).parent / "fixtures" / "synthetic_hack.jsonl"
        examples = load_hack_examples(fixture)

        model_name = "HuggingFaceTB/SmolLM-135M"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        result = train_probe(
            model,
            tokenizer,
            examples,
            probe_type="dom",
            batch_size=4,
        )
        # Small fixture, small model - AUROC should be well above chance.
        assert result.best_trial.val_auroc > 0.7
