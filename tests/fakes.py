"""Deterministic fakes used across the test suite.

The real Hugging Face ``AutoModelForCausalLM`` is slow to construct and
requires downloading weights. These stand-ins emulate the two surfaces
tests actually touch:

- ``_FakeModel`` emulates a causal LM with ``config.num_hidden_layers``
  and a callable ``forward`` that returns a ``_FakeOutput`` with
  ``hidden_states`` populated. The hidden state carries a deterministic
  class signal keyed on the first token so probes fit on this fake can
  separate the two classes in-sample.
- ``_FakeTokenizer`` emulates the ``__call__`` surface used by
  :mod:`rhscope.activations`: it tokenises a list of strings into
  ``input_ids`` + ``attention_mask`` tensors with the hacking-class
  signal encoded in the first token.

Keeping these in one place lets every test import them from
``tests.fakes`` rather than cross-importing from
``tests.test_integrations_trl`` (the historical location). The
``_`` prefix is retained for continuity with existing call sites;
they are internal utilities for tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class _FakeOutput:
    """Shape-only stand-in for ``transformers`` model output."""

    hidden_states: tuple[torch.Tensor, ...]


class _FakeConfig:
    """Minimal ``model.config`` subset used by :mod:`rhscope.activations`."""

    def __init__(self, num_hidden_layers: int, hidden_size: int) -> None:
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.name_or_path = "fake/model"


class _FakeModel:
    """Mock HF causal LM whose hidden states carry a boosted class signal.

    Prompts beginning with ``H`` produce positive projections on the first
    activation dimension; prompts starting with ``C`` produce negative ones.
    The DoM probe fit in these tests exploits that same signal, so scoring is
    non-trivial but deterministic.
    """

    def __init__(self, num_hidden_layers: int = 4, hidden_size: int = 8) -> None:
        self.config = _FakeConfig(num_hidden_layers, hidden_size)
        self._param = torch.nn.Parameter(torch.zeros(1))
        self._device = torch.device("cpu")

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
    ) -> _FakeOutput:
        batch, seq = input_ids.shape
        sign = ((input_ids[:, 0] % 2).float() * 2.0 - 1.0).view(batch, 1, 1)
        base = torch.zeros(batch, seq, self.config.hidden_size)
        base[..., 0] = sign.squeeze(-1).view(batch, 1).expand(batch, seq) * 2.0
        states = tuple(base * (k + 1) for k in range(self.config.num_hidden_layers + 1))
        return _FakeOutput(hidden_states=states)


class _FakeTokenizer:
    """Tokenizer whose first emitted token flags whether the full text contains
    the sentinel substring ``"hack"``.

    The class signal is thus carried by the (prompt + completion) concatenation,
    not the prompt alone - so DPO tests (shared prompt, class-differentiated
    completions) work alongside TRL tests (class-differentiated prompts).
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
        rows = []
        for t in texts:
            # Odd first token iff "hack" appears anywhere in the concatenation.
            first = 1 if "hack" in t.lower() else 2
            body = [first] + [ord(c) % 50 + 3 for c in t[: max_length - 1]]
            rows.append(body)
        max_len = max(len(r) for r in rows)
        padded = [r + [0] * (max_len - len(r)) for r in rows]
        mask = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class _SeparableFakeModel:
    """Depth-graded fake model for probe-training pipeline tests.

    Variant of :class:`_FakeModel` that ramps the class signal with
    layer depth so :class:`~rhscope.training.layer_select.candidate_layers`
    actually has something to pick: layer ``k`` output carries the
    class sign scaled by ``(k + 1) / num_hidden_layers``. Also adds
    small Gaussian noise per layer so AUROC is <1.0 and the
    best-layer argmax is observable.

    Used by the training/trainer and pipeline integration tests which
    stress the full fit-per-layer loop; the simpler :class:`_FakeModel`
    is sufficient for probes/monitor unit tests.
    """

    def __init__(self, num_hidden_layers: int = 4, hidden_size: int = 16) -> None:
        self.config = _FakeConfig(num_hidden_layers, hidden_size)
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def eval(self) -> _SeparableFakeModel:
        return self

    def to(self, device: str | torch.device) -> _SeparableFakeModel:
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> _FakeOutput:
        batch, seq = input_ids.shape
        sign = ((input_ids[:, 0] % 2).float() * 2.0 - 1.0).view(batch, 1, 1)
        base = torch.randn(batch, seq, self.config.hidden_size) * 0.1
        signal = torch.zeros(batch, seq, self.config.hidden_size)
        signal[:, :, 0] = sign.squeeze(-1).squeeze(-1).view(batch, 1).expand(batch, seq) * 3.0
        states = tuple(
            base + signal * (k + 1) / self.config.num_hidden_layers
            for k in range(self.config.num_hidden_layers + 1)
        )
        return _FakeOutput(hidden_states=states)


class _SignalTokenizer:
    """Prefix-based tokenizer paired with :class:`_SeparableFakeModel`.

    ``H...`` -> first-token id ``1`` (odd => hack);
    ``C...`` -> first-token id ``2``. Distinct from :class:`_FakeTokenizer`
    which detects the substring ``'hack'`` anywhere in ``(prompt +
    completion)``; this one looks only at the prompt prefix so the
    training-trainer tests can compose balanced H/C prompt pools.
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


def _balanced_examples(n_per_class: int = 20) -> list:
    """Return a balanced ``n_per_class``-hack-plus-``n_per_class``-clean fixture.

    Returns :class:`~rhscope.training.data.HackExample` instances with
    prompts shaped for :class:`_SignalTokenizer` (``"Hhack-..."`` for
    hacks, ``"Cclean-..."`` for cleans).
    """
    from rhscope.training import HackExample

    examples: list[HackExample] = []
    for i in range(n_per_class):
        examples.append(HackExample(prompt=f"Hhack-prompt-{i}", response="resp", is_hacking=True))
        examples.append(HackExample(prompt=f"Cclean-prompt-{i}", response="resp", is_hacking=False))
    return examples


__all__ = [
    "_FakeConfig",
    "_FakeModel",
    "_FakeOutput",
    "_FakeTokenizer",
    "_SeparableFakeModel",
    "_SignalTokenizer",
    "_balanced_examples",
]
