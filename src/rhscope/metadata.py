"""Metadata model for probe artifacts.

A probe is always stored as two files:
    <stem>.safetensors   - the learned parameters
    <stem>.json          - a serialized ``ProbeMetadata``

This module defines the metadata schema. It is intentionally strict: schema drift
between versions is caught at load time rather than at scoring time.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PoolingStrategy = Literal["last_token", "mean", "max"]

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "general",
    "code_shortcut",
    "format_gaming",
    "verbosity",
    "sycophancy",
    "hallucinated_justification",
    "benchmark_overfitting",
)
"""Suggested category names for cross-probe comparability.

The ``category`` field on :class:`ProbeMetadata` accepts any non-empty string;
these conventions exist so independently-trained probes stay comparable when
benchmarked against the same corpus. Only ``code_shortcut`` has a shipping
env (:class:`rhscope.envs.CodeShortcutEnv`); users targeting the other
categories must supply their own labelled data.
"""


class ProbeMetadata(BaseModel):
    """Metadata describing a single probe artifact.

    Attributes:
        base_model: Hugging Face model ID the probe was trained against (e.g.
            ``"Qwen/Qwen3-1.5B"``). Required at score time; a probe trained on
            model A will not score model B correctly.
        layer: Hugging Face ``hidden_states`` index of the transformer
            block whose activations the probe consumes. Index ``0`` is the
            embedding layer and is excluded (``ge=1``); the first
            transformer-block output is index ``1``.
        pooling: How activations are pooled across the response tokens before
            scoring.
        probe_type: Discriminator used by the probe registry to dispatch
            deserialization (``"dom"``, ``"logistic"``, …).
        category: Hacking behavior the probe targets. Prefer values from
            ``CANONICAL_CATEGORIES`` for cross-probe comparisons.
        hidden_dim: Size of the activation vector the probe operates on.
        val_auroc: Validation AUROC at training time, if known.
        train_examples: Number of training examples used (hack + clean combined).
        training_data_hash: SHA-256 of the training JSONL for reproducibility.
        rhscope_version: Version of this library that produced the artifact.
        created_at: UTC timestamp of training.
        notes: Free-form human-readable notes. Not used for dispatch.
        extra: Arbitrary extra fields. Preserved across save/load round-trips.
    """

    model_config = ConfigDict(
        frozen=False,
        extra="forbid",
        validate_assignment=True,
    )

    base_model: str = Field(..., min_length=1)
    layer: int = Field(..., ge=1)
    pooling: PoolingStrategy = "last_token"
    probe_type: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    hidden_dim: int = Field(..., gt=0)

    val_auroc: float | None = Field(default=None, ge=0.0, le=1.0)
    train_examples: int | None = Field(default=None, ge=0)
    training_data_hash: str | None = None
    rhscope_version: str = Field(default="unknown")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_model", "category", "probe_type")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be a non-empty string")
        return stripped

    def is_canonical_category(self) -> bool:
        """Return True iff ``category`` is one of ``CANONICAL_CATEGORIES``."""
        return self.category in CANONICAL_CATEGORIES
