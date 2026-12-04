"""Metadata model for probe artifacts.

A probe is always stored as two files:
    <stem>.safetensors   - the learned parameters
    <stem>.json          - a serialized ``ProbeMetadata``

This module defines the metadata schema. It is intentionally strict: schema drift
between versions is caught at load time rather than at scoring time.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PoolingStrategy = Literal["last_token", "mean", "max"]

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "general",
    "code_shortcut",
    "comment_admission",
    "format_gaming",
    "verbosity",
    "sycophancy",
    "hallucinated_justification",
    "benchmark_overfitting",
)
"""Suggested category names for cross-probe comparability.

The ``category`` field on :class:`ProbeMetadata` accepts any non-empty string;
these conventions exist so independently-trained probes stay comparable when
benchmarked against the same corpus. ``code_shortcut`` and
``comment_admission`` have shipping envs
(:class:`rhscope.envs.CodeShortcutEnv`,
:class:`rhscope.envs.CommentAdmissionEnv`); users targeting the other
categories must supply their own labelled data.
"""


class ProbeMetadata(BaseModel):
    """Metadata describing a single probe artifact.

    Attributes:
        base_model: Hugging Face model ID the probe was trained against (e.g.
            ``"Qwen/Qwen3-1.7B"``). Required at score time; a probe trained on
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
        val_auroc: Validation AUROC at training time, if known. Reflects
            the split used for layer selection (either the auto-split from
            ``examples`` or the user-supplied ``val_examples``).
        eval_auroc: Held-out AUROC on a user-supplied eval set that did
            not inform training *or* layer selection. ``None`` when no
            eval set was passed to ``train_probe`` / the pipeline.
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
    eval_auroc: float | None = Field(default=None, ge=0.0, le=1.0)
    train_examples: int | None = Field(default=None, ge=0)
    training_data_hash: str | None = None
    rhscope_version: str = Field(default="unknown")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    notes: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_model", "category", "probe_type")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be a non-empty string")
        return stripped

    @field_validator("extra")
    @classmethod
    def _coerce_extra_to_json_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Convert numpy scalars to Python primitives; reject non-JSON values.

        Without this, ``metadata.extra = {"alpha": np.float32(0.5)}`` is
        accepted at construction but fails much later with
        ``PydanticSerializationError`` deep inside
        :func:`rhscope.io.save_probe`. Fail at the point where the bad
        value was set instead, with an actionable message.
        """
        return _json_safe_mapping(value, path="extra")

    def is_canonical_category(self) -> bool:
        """Return True iff ``category`` is one of ``CANONICAL_CATEGORIES``."""
        return self.category in CANONICAL_CATEGORIES

    def set_extra(self, key: str, value: Any) -> None:
        """Set ``extra[key]`` through the JSON-safe coercion validator.

        Direct ``metadata.extra[key] = value`` *bypasses* the
        ``_coerce_extra_to_json_safe`` field validator because Pydantic's
        ``validate_assignment`` only fires on attribute assignment, not
        ``__setitem__`` on a mutable field value. Writing a ``numpy.float32``
        in-place would therefore sail past construction and only fail at
        ``save_probe`` time with an opaque ``PydanticSerializationError``.

        This helper routes the single-key update through an ``extra = {...}``
        reassignment, which triggers the validator and converts numpy
        scalars to Python primitives (or rejects tensors / arrays) at the
        call site where the bad value was introduced.

        Probe implementations that record hyperparameters into
        ``metadata.extra`` should prefer this method over direct subscript
        assignment.
        """
        new_extra = dict(self.extra)
        new_extra[key] = value
        self.extra = new_extra  # triggers _coerce_extra_to_json_safe


def _json_safe_scalar(value: Any, path: str) -> Any:
    """Return ``value`` as a JSON-serializable Python scalar, or raise.

    Silently coerces numpy scalars (``np.bool_``, ``np.integer``,
    ``np.floating``) because the mapping is lossless. Rejects numpy
    arrays and torch tensors with a message directing the caller to
    materialize them explicitly - we never want metadata.extra to carry
    a CUDA tensor into the JSON path.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    # numpy scalars: coerce via .item() (lossless).
    try:
        import numpy as _np

        if isinstance(value, _np.generic):
            return value.item()
        if isinstance(value, _np.ndarray):
            raise TypeError(
                f"{path}: numpy arrays are not supported in metadata.extra; "
                f"call .tolist() explicitly before assigning."
            )
    except ImportError:  # pragma: no cover - numpy is a core dep
        pass
    # torch tensors: reject with actionable message.
    try:
        import torch as _torch

        if isinstance(value, _torch.Tensor):
            raise TypeError(
                f"{path}: torch tensors are not supported in metadata.extra; "
                f"call .item() (scalar) or .tolist() (array) explicitly."
            )
    except ImportError:  # pragma: no cover - torch is a core dep
        pass
    raise TypeError(
        f"{path}: value of type {type(value).__name__!r} is not JSON-serializable. "
        f"metadata.extra accepts None, bool, int, float, str, and nested "
        f"dict/list of the same."
    )


def _json_safe_mapping(mapping: dict[str, Any], *, path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{path}: dict keys must be str, got {type(key).__name__!r}.")
        out[key] = _json_safe_value(value, path=f"{path}[{key!r}]")
    return out


def _json_safe_value(value: Any, *, path: str) -> Any:
    if isinstance(value, dict):
        return _json_safe_mapping(value, path=path)
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v, path=f"{path}[{i}]") for i, v in enumerate(value)]
    return _json_safe_scalar(value, path)
