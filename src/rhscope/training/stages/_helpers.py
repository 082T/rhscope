"""Internal helpers shared by the shipped stages.

Private module: callers write their own stages by subclassing
:class:`~rhscope.training.pipeline.Stage` and using
:meth:`RunContext.require` + plain attribute access. The helpers here
are an implementation detail of the ``FitLayers`` and ``Finalize``
stages that both need to mint a :class:`~rhscope.metadata.ProbeMetadata`
from pipeline state.
"""

from __future__ import annotations

from typing import Any

from rhscope.activations import PoolingStrategy
from rhscope.metadata import ProbeMetadata


def build_metadata(
    *,
    base_model: str,
    layer: int,
    pooling: PoolingStrategy,
    probe_type: str,
    category: str,
    hidden_dim: int,
    val_auroc: float | None,
    train_examples: int | None,
    training_data_hash: str,
    rhscope_version: str,
    eval_auroc: float | None = None,
    probe_kwargs: dict[str, Any] | None = None,
    model_fingerprint: str = "",
    tokenizer_fingerprint: str = "",
    base_model_revision: str | None = None,
) -> ProbeMetadata:
    """Assemble a :class:`ProbeMetadata` with the full provenance envelope.

    Every truthy provenance field is written into ``extra`` - model /
    tokenizer fingerprints match the SHA prefixes the ActivationCache
    uses to invalidate stale entries, and ``base_model_revision`` is
    the user-supplied revision pin (HF commit SHA or branch) when
    available. Empty strings are omitted so the metadata JSON stays
    minimal on fakes / fakes-driven tests.
    """
    extra: dict[str, Any] = {}
    if probe_kwargs:
        extra.update(probe_kwargs)
    if model_fingerprint:
        extra["model_fingerprint"] = model_fingerprint
    if tokenizer_fingerprint:
        extra["tokenizer_fingerprint"] = tokenizer_fingerprint
    if base_model_revision is not None:
        extra["base_model_revision"] = base_model_revision
    return ProbeMetadata(
        base_model=base_model,
        layer=layer,
        pooling=pooling,
        probe_type=probe_type,
        category=category,
        hidden_dim=hidden_dim,
        val_auroc=val_auroc,
        eval_auroc=eval_auroc,
        train_examples=train_examples,
        training_data_hash=training_data_hash,
        rhscope_version=rhscope_version,
        extra=extra,
    )
