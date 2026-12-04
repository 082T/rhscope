"""Tests for ``rhscope.metadata``."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from rhscope.metadata import CANONICAL_CATEGORIES, ProbeMetadata


class TestProbeMetadataConstruction:
    def test_minimal_valid(self, sample_metadata: ProbeMetadata) -> None:
        assert sample_metadata.base_model == "HuggingFaceTB/SmolLM-135M"
        assert sample_metadata.layer == 5
        assert sample_metadata.hidden_dim == 576
        assert sample_metadata.pooling == "last_token"

    def test_defaults_filled(self, metadata_factory) -> None:
        meta = metadata_factory()
        assert meta.val_auroc is None
        assert meta.eval_auroc is None
        assert meta.train_examples is None
        assert meta.training_data_hash is None
        assert meta.notes == ""
        assert meta.extra == {}
        assert isinstance(meta.created_at, datetime)
        assert meta.created_at.tzinfo is UTC

    def test_eval_auroc_roundtrips_via_json(self, metadata_factory) -> None:
        meta = metadata_factory(val_auroc=0.9, eval_auroc=0.82)
        payload = meta.model_dump_json()
        restored = ProbeMetadata.model_validate_json(payload)
        assert restored.val_auroc == 0.9
        assert restored.eval_auroc == 0.82

    def test_extra_preserved(self, metadata_factory) -> None:
        meta = metadata_factory(extra={"grad_steps": 123, "notes_v2": "hello"})
        assert meta.extra == {"grad_steps": 123, "notes_v2": "hello"}


class TestProbeMetadataValidation:
    def test_rejects_empty_base_model(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(base_model="")

    def test_rejects_whitespace_only_base_model(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(base_model="   ")

    def test_strips_base_model_whitespace(self, metadata_factory) -> None:
        meta = metadata_factory(base_model="  Qwen/Qwen3-1.7B  ")
        assert meta.base_model == "Qwen/Qwen3-1.7B"

    def test_rejects_negative_layer(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(layer=-1)

    def test_rejects_zero_hidden_dim(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(hidden_dim=0)

    def test_rejects_out_of_range_auroc(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(val_auroc=1.5)

    def test_rejects_out_of_range_eval_auroc(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(eval_auroc=1.2)

    def test_rejects_unknown_field(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(unknown_field="oops")

    def test_rejects_invalid_pooling(self, metadata_factory) -> None:
        with pytest.raises(ValidationError):
            metadata_factory(pooling="softmax")


class TestCanonicalCategory:
    def test_recognizes_canonical(self, metadata_factory) -> None:
        meta = metadata_factory(category="code_shortcut")
        assert meta.is_canonical_category() is True

    def test_rejects_non_canonical(self, metadata_factory) -> None:
        meta = metadata_factory(category="my_custom_category")
        assert meta.is_canonical_category() is False

    def test_all_canonical_accepted(self, metadata_factory) -> None:
        for category in CANONICAL_CATEGORIES:
            meta = metadata_factory(category=category)
            assert meta.is_canonical_category() is True


class TestProbeMetadataSerialization:
    def test_json_roundtrip_preserves_fields(self, sample_metadata: ProbeMetadata) -> None:
        payload = sample_metadata.model_dump_json()
        restored = ProbeMetadata.model_validate_json(payload)
        assert restored == sample_metadata

    def test_json_roundtrip_preserves_extra(self, metadata_factory) -> None:
        meta = metadata_factory(extra={"foo": [1, 2, 3], "bar": {"nested": True}})
        restored = ProbeMetadata.model_validate_json(meta.model_dump_json())
        assert restored.extra == meta.extra


class TestProbeMetadataExtraJsonSafety:
    """Regression: ``metadata.extra`` must fail fast on non-JSON values.

    Previously numpy scalars / tensors / arrays were accepted silently
    and then crashed with ``PydanticSerializationError`` at save time;
    the construction-time validator makes the failure point actionable.
    """

    def test_numpy_scalars_coerced_to_python_primitives(self, metadata_factory) -> None:
        import numpy as np

        meta = metadata_factory(
            extra={
                "alpha": np.float32(0.5),
                "count": np.int64(7),
                "flag": np.bool_(True),
            }
        )
        assert meta.extra["alpha"] == pytest.approx(0.5, abs=1e-6)
        assert isinstance(meta.extra["count"], int)
        assert isinstance(meta.extra["flag"], bool)
        assert isinstance(meta.model_dump_json(), str)

    def test_nested_numpy_scalars_coerced(self, metadata_factory) -> None:
        import numpy as np

        meta = metadata_factory(
            extra={"nested": {"inner": np.int64(3), "list": [np.float32(0.1), 0.2]}}
        )
        assert isinstance(meta.extra["nested"]["inner"], int)
        assert isinstance(meta.extra["nested"]["list"][0], float)
        assert isinstance(meta.model_dump_json(), str)

    def test_torch_tensor_rejected_at_construction(self, metadata_factory) -> None:
        import torch

        with pytest.raises((TypeError, ValueError), match="torch tensors"):
            metadata_factory(extra={"t": torch.tensor(1.0)})

    def test_numpy_array_rejected_at_construction(self, metadata_factory) -> None:
        import numpy as np

        with pytest.raises((TypeError, ValueError), match="numpy arrays"):
            metadata_factory(extra={"a": np.array([1.0, 2.0])})

    def test_set_extra_coerces_numpy_scalars(self, metadata_factory) -> None:
        """Regression: direct ``metadata.extra[k] = np.float32(...)``
        bypasses the field validator (Pydantic ``validate_assignment``
        fires on attribute assignment, not ``__setitem__``). The
        ``set_extra`` helper routes the mutation through an attribute
        reassignment so numpy scalars are coerced at the call site.
        """
        import numpy as np

        meta = metadata_factory()
        meta.set_extra("alpha", np.float32(0.5))
        assert isinstance(meta.extra["alpha"], float)
        assert meta.extra["alpha"] == pytest.approx(0.5, abs=1e-6)
        assert isinstance(meta.model_dump_json(), str)

    def test_set_extra_rejects_torch_tensor(self, metadata_factory) -> None:
        import torch

        meta = metadata_factory()
        with pytest.raises((TypeError, ValueError), match="torch tensors"):
            meta.set_extra("t", torch.tensor(1.0))
