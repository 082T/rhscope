"""Typed schemas for per-probe hyperparameters stored under ``metadata.extra``.

:class:`~rhscope.metadata.ProbeMetadata` carries a free-form ``extra:
dict[str, Any]`` for probe-type-specific tunables that the base schema
cannot know about ahead of time (``whiten`` for DoM, ``l2`` /
``max_iter`` for logistic, ``hidden_size`` / ``seed`` for MLP, plus
post-fit diagnostics like ``zca_shrinkage``). That flexibility is
necessary - a new probe type can land without a core-schema migration -
but it means no validation, no deprecation story if a key is renamed,
and no single place to see the shape of what each probe writes.

This module ships one Pydantic model per probe type:

- :class:`DoMExtras` for :class:`~rhscope.probes.dom.DoMProbe`.
- :class:`LogisticExtras` for :class:`~rhscope.probes.logistic.LogisticProbe`.
- :class:`MLPExtras` for :class:`~rhscope.probes.mlp.MLPProbe`.
- :class:`OnlineExtras` for :class:`~rhscope.probes.online.OnlineProbe`
  (empty today; placeholder for future online-specific diagnostics).

:func:`validate_probe_extras` is the public entry point: it dispatches
on ``probe_type`` and returns the parsed sub-model, raising
:class:`pydantic.ValidationError` on schema drift. The on-disk JSON
shape is unchanged - the models are read-time typed views over the
existing ``extra`` dict. Users who want the typed accessor call
``probe.extras()`` (returns the matching sub-model); users who want the
raw dict keep using ``probe.metadata.extra`` as before.

Adding a new probe type:

    1. Subclass :class:`Probe` as usual, write to ``metadata.extra``
       with the keys the probe needs.
    2. Define ``<Name>Extras(BaseModel)`` in this module (or in the
       same module as the probe subclass) with the fields and
       validators.
    3. Register under ``_REGISTRY`` below so
       :func:`validate_probe_extras` can dispatch.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _BaseExtras(BaseModel):
    """Shared base: forbid unknown fields, assign-time validation.

    Subclasses add the probe-specific fields. ``extra="allow"`` is NOT
    used: the point of this schema is to catch typos and silent
    renames.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DoMExtras(_BaseExtras):
    """Schema for :class:`~rhscope.probes.dom.DoMProbe`'s ``metadata.extra``.

    Attributes:
        whiten: Whether the probe used ZCA-whitened difference-of-means.
        zca_shrinkage: Ledoit-Wolf shrinkage intensity alpha chosen by
            the fit. Only written when ``whiten=True``; ``None`` for the
            unwhitened variant.
        zca_cond: Condition number of the shrunken within-class
            covariance at fit time. Only written when ``whiten=True``.
        zca_eig_floor: Absolute eigenvalue floor applied during
            inverse-square-root of the covariance, computed relative to
            the covariance's largest eigenvalue so the clamp adapts to
            the activation scale. Only written when ``whiten=True``.
        online_snapshot: ``True`` iff this probe was produced by
            :meth:`~rhscope.probes.online.OnlineProbe.snapshot`. Provenance
            marker only; does not affect scoring.
    """

    whiten: bool = False
    zca_shrinkage: float | None = Field(default=None, ge=0.0, le=1.0)
    zca_cond: float | None = Field(default=None, ge=0.0)
    zca_eig_floor: float | None = Field(default=None, ge=0.0)
    online_snapshot: bool = False


class LogisticExtras(_BaseExtras):
    """Schema for :class:`~rhscope.probes.logistic.LogisticProbe`'s ``metadata.extra``.

    Attributes:
        l2: L2 penalty on the weight vector.
        max_iter: Solver iteration cap.
    """

    l2: float = Field(default=1.0, gt=0.0)
    max_iter: int = Field(default=200, gt=0)


class MLPExtras(_BaseExtras):
    """Schema for :class:`~rhscope.probes.mlp.MLPProbe`'s ``metadata.extra``.

    Attributes:
        hidden_size: Width of the hidden layer.
        l2: L2 penalty strength on weight matrices.
        seed: Torch RNG seed for the Xavier init + shuffle.
    """

    hidden_size: int = Field(default=64, gt=0)
    l2: float = Field(default=1e-3, ge=0.0)
    seed: int = 0


class OnlineExtras(_BaseExtras):
    """Schema for :class:`~rhscope.probes.online.OnlineProbe`'s ``metadata.extra``.

    Currently empty: the online probe tracks running means via internal
    state, not metadata. Reserved for future streaming diagnostics
    (e.g. observed counts, last-update step).
    """


class _PassthroughExtras(BaseModel):
    """Generic typed view over ``metadata.extra`` for unregistered probe types.

    Third-party probe subclasses inherit the ``Probe`` auto-registry
    automatically but do not inherit an extras schema. Rather than force
    them to touch core code to make ``.extras()`` work, this permissive
    view accepts any dict and exposes it as a Pydantic model instance -
    typed access is unavailable (no field names to autocomplete) but
    ``dict(view)`` round-trips the original ``extra`` losslessly.

    Third-party authors who want typed access can call
    :func:`register_extras_schema` to attach their own ``_BaseExtras``
    subclass; the registry is open after import.
    """

    model_config = ConfigDict(extra="allow", frozen=False)


_REGISTRY: dict[str, type[BaseModel]] = {
    "dom": DoMExtras,
    "logistic": LogisticExtras,
    "mlp": MLPExtras,
    "online_dom": OnlineExtras,
}


def register_extras_schema(probe_type: str, schema_cls: type[BaseModel]) -> None:
    """Register a Pydantic model as the extras schema for ``probe_type``.

    Pairs with :meth:`Probe.__init_subclass__` auto-registration so a
    third-party probe type ships with typed ``.extras()`` access::

        class SAEProbe(Probe):
            probe_type = "sae"
            ...

        class SAEExtras(_BaseExtras):
            dict_size: int = Field(..., gt=0)
            sparsity: float = Field(..., ge=0, le=1)

        register_extras_schema("sae", SAEExtras)

    If ``probe_type`` is already registered with a *different* class,
    raises ``RuntimeError`` - re-registration of the same class is a
    no-op (so re-import in tests / notebooks is safe).

    Args:
        probe_type: The registry discriminator string.
        schema_cls: A Pydantic ``BaseModel`` subclass. Typically a
            subclass of :class:`_BaseExtras` so unknown keys are
            rejected, but any ``BaseModel`` works.
    """
    existing = _REGISTRY.get(probe_type)
    if existing is not None and existing is not schema_cls:
        raise RuntimeError(
            f"Extras schema for probe_type={probe_type!r} already registered "
            f"as {existing.__name__}; cannot re-register with {schema_cls.__name__}."
        )
    _REGISTRY[probe_type] = schema_cls


def validate_probe_extras(probe_type: str, extras: dict[str, Any]) -> BaseModel:
    """Return the parsed typed sub-model for ``probe_type``'s ``metadata.extra``.

    Unregistered probe types fall back to :class:`_PassthroughExtras`, a
    permissive view that accepts any JSON-safe dict. This keeps the
    extras-schema registry symmetric with the probe registry: a
    third-party ``class MyProbe(Probe)`` just works through ``.extras()``
    without requiring a core-code change. For typed access with unknown-
    key rejection, call :func:`register_extras_schema`.

    Args:
        probe_type: Discriminator stored on :class:`ProbeMetadata`.
        extras: The raw ``metadata.extra`` dict as loaded from JSON.

    Returns:
        The parsed sub-model. Raises
        :class:`pydantic.ValidationError` if the dict does not match the
        schema (unknown keys, wrong types, out-of-range values) and a
        schema is registered; returns a permissive passthrough view
        otherwise.
    """
    schema_cls = _REGISTRY.get(probe_type, _PassthroughExtras)
    return schema_cls.model_validate(extras)


def registered_extras_types() -> list[str]:
    """Return the sorted list of probe types with a registered extras schema."""
    return sorted(_REGISTRY)
