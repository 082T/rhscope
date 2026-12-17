"""Activation extraction from causal language models.

The primary entry point is :func:`extract_activations`: given a Hugging
Face causal LM and a list of ``(prompt, response)`` pairs, it returns
the pooled activations at one or more transformer layers.

Layer indexing follows Hugging Face convention: ``hidden_states[k]``
where ``k = 0`` is the token embeddings and ``k = 1..num_hidden_layers``
are the outputs of each transformer block. Probing at ``k = 0`` is
rarely useful; the ``candidate_layers`` helper in
:mod:`rhscope.training.layer_select` excludes it.

Caching
-------
:func:`extract_activations` accepts an optional ``cache`` argument.
When provided, activations are keyed on a SHA-256 of
``(model_id, example_text, layer, pooling, max_length,
weight_fingerprint, tokenizer_fingerprint)`` and reused across calls.
This is the single biggest speedup for a probe-grid run where the same
model and examples are shared across many categories.

Module layout:

- :mod:`.cache` -- ``ActivationCache`` + model / tokenizer fingerprints,
  ``PoolingStrategy`` literal.
- :mod:`.extract` -- ``extract_activations`` + ``_pool`` helper.
"""

from __future__ import annotations

from rhscope.activations.cache import (
    ActivationCache,
    PoolingStrategy,
    compute_tokenizer_fingerprint,
    compute_weight_fingerprint,
)
from rhscope.activations.extract import _pool, extract_activations  # noqa: F401 - _pool re-exported for test access

__all__ = [
    "ActivationCache",
    "PoolingStrategy",
    "compute_tokenizer_fingerprint",
    "compute_weight_fingerprint",
    "extract_activations",
]
