"""Tests for the per-probe ``metadata.extra`` typed schemas.

These tests guard the schema side of the serialization contract. The
JSON shape is unchanged (:class:`ProbeMetadata.extra` is still a free
``dict[str, Any]`` on disk), but every probe's extras dict must pass
its registered sub-model's validation. This catches drift in two
directions:

- A probe writes a key the schema does not know about -> catch the
  typo / rename at test time instead of at load time, long after the
  bad probe has shipped.
- A saved probe is loaded with extras that violate the schema (wrong
  type, out-of-range value) -> ``probe.extras()`` raises
  ``ValidationError`` instead of silently returning a dict with garbage
  values that only surfaces during scoring.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from rhscope import DoMProbe, LogisticProbe, MLPProbe, OnlineProbe, ProbeMetadata
from rhscope.probes.extras import (
    DoMExtras,
    LogisticExtras,
    MLPExtras,
    OnlineExtras,
    registered_extras_types,
    validate_probe_extras,
)

# --- Direct schema validation --------------------------------------------


class TestValidateProbeExtras:
    def test_dom_defaults_validate(self) -> None:
        got = validate_probe_extras("dom", {"whiten": False})
        assert isinstance(got, DoMExtras)
        assert got.whiten is False
        assert got.zca_shrinkage is None

    def test_dom_whiten_with_diagnostics(self) -> None:
        got = validate_probe_extras(
            "dom", {"whiten": True, "zca_shrinkage": 0.42, "zca_cond": 12.5}
        )
        assert got.whiten is True
        assert got.zca_shrinkage == pytest.approx(0.42)
        assert got.zca_cond == pytest.approx(12.5)

    def test_logistic_defaults_and_overrides(self) -> None:
        got = validate_probe_extras("logistic", {"l2": 0.5, "max_iter": 500})
        assert isinstance(got, LogisticExtras)
        assert got.l2 == pytest.approx(0.5)
        assert got.max_iter == 500

    def test_mlp_defaults_and_overrides(self) -> None:
        got = validate_probe_extras("mlp", {"hidden_size": 128, "l2": 1e-3, "seed": 7})
        assert isinstance(got, MLPExtras)
        assert got.hidden_size == 128
        assert got.seed == 7

    def test_online_defaults(self) -> None:
        got = validate_probe_extras("online_dom", {})
        assert isinstance(got, OnlineExtras)

    def test_unknown_probe_type_falls_back_to_passthrough(self) -> None:
        """Regression: unregistered probe types used to raise ``KeyError``,
        which was asymmetric with the ``Probe`` auto-registry (a
        third-party ``Probe`` subclass registered itself but its
        ``.extras()`` would then crash). Now falls back to a permissive
        ``_PassthroughExtras`` view so ``.extras()`` works out of the
        box; third parties can call :func:`register_extras_schema` to
        swap in a typed schema.
        """
        from rhscope.probes.extras import _PassthroughExtras

        view = validate_probe_extras("made_up", {"foo": 1, "bar": "baz"})
        assert isinstance(view, _PassthroughExtras)
        # The passthrough preserves the raw dict content losslessly.
        assert dict(view) == {"foo": 1, "bar": "baz"}

    def test_register_extras_schema_enables_typed_access(self) -> None:
        """A third-party probe type can register its own schema; then
        ``validate_probe_extras`` dispatches to it instead of the
        passthrough fallback.
        """
        from pydantic import BaseModel, Field

        from rhscope.probes.extras import _REGISTRY, register_extras_schema

        class _SVMExtras(BaseModel):
            gamma: float = Field(..., gt=0)

        try:
            register_extras_schema("test_svm", _SVMExtras)
            view = validate_probe_extras("test_svm", {"gamma": 0.5})
            assert isinstance(view, _SVMExtras)
            assert view.gamma == pytest.approx(0.5)
        finally:
            _REGISTRY.pop("test_svm", None)

    def test_register_extras_schema_rejects_collision(self) -> None:
        from pydantic import BaseModel

        from rhscope.probes.extras import _REGISTRY, register_extras_schema

        class _ExtrasA(BaseModel):
            pass

        class _ExtrasB(BaseModel):
            pass

        try:
            register_extras_schema("test_collision", _ExtrasA)
            with pytest.raises(RuntimeError, match="already registered"):
                register_extras_schema("test_collision", _ExtrasB)
            # Re-registering the SAME class is a no-op (reload / re-import safe).
            register_extras_schema("test_collision", _ExtrasA)
        finally:
            _REGISTRY.pop("test_collision", None)

    def test_unknown_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            validate_probe_extras("dom", {"whiten": False, "foo": 1})

    def test_out_of_range_shrinkage_rejected(self) -> None:
        with pytest.raises(ValidationError):
            validate_probe_extras("dom", {"whiten": True, "zca_shrinkage": 1.5})

    def test_negative_l2_rejected(self) -> None:
        with pytest.raises(ValidationError):
            validate_probe_extras("logistic", {"l2": -0.1})

    def test_zero_max_iter_rejected(self) -> None:
        with pytest.raises(ValidationError):
            validate_probe_extras("logistic", {"max_iter": 0})

    def test_wrong_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            validate_probe_extras("mlp", {"hidden_size": "big"})

    def test_registered_types_covers_shipped_probes(self) -> None:
        # Every shipped probe type must have a registered extras schema.
        types = set(registered_extras_types())
        assert {"dom", "logistic", "mlp", "online_dom"}.issubset(types)


# --- Probe.extras() end-to-end -------------------------------------------


def _metadata(probe_type: str) -> ProbeMetadata:
    return ProbeMetadata(
        base_model="test/model",
        layer=3,
        pooling="last_token",
        probe_type=probe_type,
        category="general",
        hidden_dim=8,
    )


class TestProbeExtrasAccessor:
    def test_dom_probe_extras_roundtrip(self) -> None:
        probe = DoMProbe(metadata=_metadata("dom"), whiten=True)
        got = probe.extras()
        assert isinstance(got, DoMExtras)
        assert got.whiten is True

    def test_logistic_probe_extras_roundtrip(self) -> None:
        probe = LogisticProbe(metadata=_metadata("logistic"), l2=0.25, max_iter=50)
        got = probe.extras()
        assert isinstance(got, LogisticExtras)
        assert got.l2 == pytest.approx(0.25)
        assert got.max_iter == 50

    def test_mlp_probe_extras_roundtrip(self) -> None:
        probe = MLPProbe(metadata=_metadata("mlp"), hidden_size=32, l2=0.01, seed=11)
        got = probe.extras()
        assert isinstance(got, MLPExtras)
        assert got.hidden_size == 32
        assert got.seed == 11

    def test_online_probe_extras_roundtrip(self) -> None:
        probe = OnlineProbe.empty(base_model="test/model", hidden_dim=8)
        got = probe.extras()
        assert isinstance(got, OnlineExtras)

    def test_extras_reflects_post_fit_diagnostics(self) -> None:
        """Whitened DoM writes ``zca_shrinkage`` + ``zca_cond`` during ``fit``."""
        probe = DoMProbe(metadata=_metadata("dom"), whiten=True)
        hack = torch.randn(20, 8)
        clean = torch.randn(20, 8)
        probe.fit(hack, clean)
        got = probe.extras()
        assert got.whiten is True
        assert got.zca_shrinkage is not None
        assert got.zca_cond is not None

    def test_extras_rejects_polluted_metadata(self) -> None:
        """A rogue caller inserting an unknown key raises at ``extras()``."""
        probe = DoMProbe(metadata=_metadata("dom"))
        probe.metadata.extra["mystery_key"] = 42
        with pytest.raises(ValidationError):
            probe.extras()
