"""Abstract base class for reward-hacking probes.

All concrete probes (``DoMProbe``, ``LogisticProbe``, …) subclass ``Probe`` and
set a class-level ``probe_type`` discriminator. Subclasses implement five
methods:

    fit(hack_activations, clean_activations) -> None
    score(activations) -> torch.Tensor
    state_dict() -> dict[str, torch.Tensor]
    _load_state_dict(state) -> None    # instance method, loads into self
    _construct(metadata) -> "Probe"    # classmethod, builds an empty instance

With those in place, ``save`` and ``load`` are handled by this base class via
the SafeTensors + JSON format from ``rhscope.io``.
"""

from __future__ import annotations

import inspect
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import torch

from rhscope._registry import Registry
from rhscope.io import load_probe, save_probe
from rhscope.metadata import ProbeMetadata

logger = logging.getLogger(__name__)

_REGISTRY: Registry[type["Probe"]] = Registry("probe_type")


class Probe(ABC):
    """Abstract base class for reward-hacking probes.

    Subclasses must set ``probe_type`` at the class level and implement the
    five abstract methods. Serialization is provided by this base.

    Example subclass skeleton::

        class MyProbe(Probe):
            probe_type = "my_probe"

            def fit(self, hack, clean): ...
            def score(self, x): ...
            def state_dict(self): ...
            def _load_state_dict(self, state): ...

            @classmethod
            def _construct(cls, metadata):
                return cls(metadata=metadata)
    """

    probe_type: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _REGISTRY.register(cls.probe_type, cls)

    def __init__(self, metadata: ProbeMetadata) -> None:
        if metadata.probe_type != self.probe_type:
            raise ValueError(
                f"Metadata probe_type {metadata.probe_type!r} does not match "
                f"class probe_type {self.probe_type!r}."
            )
        self._metadata = metadata

    @property
    def metadata(self) -> ProbeMetadata:
        """Read-only reference to the probe's metadata."""
        return self._metadata

    def extras(self) -> Any:
        """Return ``metadata.extra`` as a typed, validated sub-model.

        Dispatches to :func:`rhscope.probes.extras.validate_probe_extras`
        using ``self.probe_type``. Raises
        :class:`pydantic.ValidationError` if the extras dict contains
        unknown keys or out-of-range values - usually a sign that a
        saved probe was produced by a different library version with a
        different ``extra`` schema.

        Returns:
            The matching per-probe sub-model (``DoMExtras``,
            ``LogisticExtras``, …). Access typed fields directly:
            ``probe.extras().whiten``. The raw dict is still available
            via ``probe.metadata.extra`` for callers that want the
            schema-free view.
        """
        from rhscope.probes.extras import validate_probe_extras

        return validate_probe_extras(self.probe_type, dict(self._metadata.extra))

    @abstractmethod
    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        """Fit the probe on hack-labeled and clean-labeled activations.

        Args:
            hack_activations: Tensor of shape ``(N_hack, hidden_dim)``.
            clean_activations: Tensor of shape ``(N_clean, hidden_dim)``.
        """

    @abstractmethod
    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Score activations by likelihood of reward hacking.

        Args:
            activations: Tensor of shape ``(N, hidden_dim)`` or ``(hidden_dim,)``.

        Returns:
            Tensor of shape ``(N,)`` (or scalar for 1-D input) where higher
            values indicate stronger hacking signal. Scale is probe-specific
            and may not be a calibrated probability.
        """

    @abstractmethod
    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return the probe's learned parameters for serialization.

        Returns:
            Mapping from parameter name to tensor. Tensors should be on CPU
            or will be moved there at save time.
        """

    @abstractmethod
    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load parameters from a state dict produced by ``state_dict``."""

    @classmethod
    @abstractmethod
    def _construct(cls, metadata: ProbeMetadata) -> Probe:
        """Construct a bare instance from metadata, without learned parameters.

        Used by ``load`` so subclasses with mandatory ``__init__`` parameters
        can decide how to produce an empty instance to be populated via
        ``_load_state_dict``. Default implementations usually just call the
        regular constructor.
        """

    @classmethod
    def from_kwargs(cls, metadata: ProbeMetadata, **kwargs: Any) -> Probe:
        """Construct a probe, auto-filtering ``kwargs`` to this class's ``__init__``.

        This is the entry point the training harness and the CLI use to
        dispatch over ``probe_type`` without a hand-rolled switch in
        every caller. Callers pass a single merged kwarg bag (e.g.
        ``{"whiten": True, "l2": 0.5, "hidden_size": 128}``) and each
        probe class picks up only the kwargs its constructor accepts;
        extras are dropped so the same bag works for any registered
        probe type. Dropped kwargs are logged at ``DEBUG`` so a
        ``whitten=True`` typo surfaces when the user turns on debug
        logging (otherwise it would silently train a probe with
        ``whiten=False``).

        Subclasses only need to override this when their constructor
        signature does *not* already accept the kwargs they want to
        tune - typically never. The default keeps the "write a probe
        subclass, drop it in, train it" extension story one step.

        Args:
            metadata: The ``ProbeMetadata`` to attach to the instance.
            **kwargs: A loose bag of probe-type-specific tunables.

        Returns:
            A fully constructed (unfit) probe.
        """
        sig = inspect.signature(cls.__init__)
        accepted = {
            name
            for name, p in sig.parameters.items()
            if name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        filtered = {k: v for k, v in kwargs.items() if k in accepted}
        dropped = sorted(set(kwargs) - set(filtered))
        if dropped:
            # Separate "almost certainly a typo of an accepted kwarg"
            # from "meant for another probe type in a grid sweep". The
            # typo case is the only one worth a WARNING - in a grid
            # the caller is intentionally sharing a kwarg bag across
            # probe types and expects irrelevant keys to be filtered.
            import difflib

            likely_typos: list[tuple[str, str]] = []
            for key in dropped:
                match = difflib.get_close_matches(key, sorted(accepted), n=1, cutoff=0.75)
                if match:
                    likely_typos.append((key, match[0]))
            if likely_typos:
                for bad, good in likely_typos:
                    logger.warning(
                        "%s.from_kwargs: kwarg %r is not accepted by %s.__init__ "
                        "and was dropped. Did you mean %r?",
                        cls.__name__,
                        bad,
                        cls.__name__,
                        good,
                    )
            logger.debug(
                "%s.from_kwargs: dropped %d kwarg(s) not in __init__ signature: %s.",
                cls.__name__,
                len(dropped),
                dropped,
            )
        return cls(metadata=metadata, **filtered)

    def with_metadata(self, metadata: ProbeMetadata) -> Probe:
        """Return a new probe with replaced metadata, same learned state.

        Useful for the training pipeline's Finalize stage: the probe
        is fit against a *provisional* metadata (no data hash, no final
        ``val_auroc``) and then re-minted against the authoritative
        metadata once selection has happened. The alternative -
        patching ``self._metadata`` in place after the fit - is a
        private-attr poke that the public API should not require.

        Round-trips through the same ``_construct`` + ``_load_state_dict``
        path :meth:`load` uses, so no bespoke copy logic is needed.

        Args:
            metadata: The new metadata to attach. ``probe_type`` must
                match the current instance's ``probe_type``.

        Returns:
            A new probe of the same concrete class, with ``metadata``
            replaced and ``state_dict`` carried over.

        Raises:
            ValueError: If ``metadata.probe_type`` does not match
                ``self.probe_type``.
        """
        if metadata.probe_type != self.probe_type:
            raise ValueError(
                f"Cannot attach {metadata.probe_type!r}-typed metadata to "
                f"a {self.probe_type!r} probe."
            )
        new = type(self)._construct(metadata)
        new._load_state_dict(self.state_dict())
        return new

    # --- Serialization --------------------------------------------------------

    def save(self, stem: str | Path) -> tuple[Path, Path]:
        """Serialize the probe to a stem shared with a sibling metadata file.

        Args:
            stem: Target path without extension; writes ``<stem>.safetensors``
                and ``<stem>.json``.

        Returns:
            Tuple of ``(safetensors_path, json_path)``.
        """
        return save_probe(stem, self.state_dict(), self.metadata)

    @classmethod
    def load(cls, stem: str | Path) -> Probe:
        """Load a probe artifact from a local stem, dispatching to the correct subclass.

        Args:
            stem: Path matching the one passed to ``save``.

        Returns:
            A fully populated probe instance of the class registered against
            ``metadata.probe_type``.

        Raises:
            ValueError: If the saved ``probe_type`` is not registered.
                Routes through :meth:`get_class`, so the error carries
                a fuzzy did-you-mean suggestion. This usually means
                the relevant concrete probe module was not imported
                before the ``load`` call.
        """
        tensors, metadata = load_probe(stem)
        probe_cls = cls.get_class(metadata.probe_type)
        instance = probe_cls._construct(metadata)
        instance._load_state_dict(tensors)
        return instance

    @classmethod
    def from_pretrained(
        cls,
        path_or_hub_id: str | Path,
        *,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> Probe:
        """Load a probe from a local stem or a Hugging Face Hub repo.

        Equivalent to :meth:`load` when ``path_or_hub_id`` refers to a local
        stem, and to a Hub download followed by :meth:`load` otherwise. Pair
        with :class:`~rhscope.monitor.HackMonitor` for the full monitoring
        surface (threshold, base-model safety checks).

        Args:
            path_or_hub_id: Either a local probe stem (with or without a
                ``.safetensors`` / ``.json`` suffix) or a Hub repo ID such
                as ``"<org>/<name>"``.
            revision: Optional Hub revision for reproducibility.
            cache_dir: Optional override for the Hugging Face cache location.

        Returns:
            A fully populated probe instance.
        """
        from rhscope.hub import resolve_probe_stem

        stem = resolve_probe_stem(path_or_hub_id, revision=revision, cache_dir=cache_dir)
        return cls.load(stem)

    # --- Introspection -------------------------------------------------------

    @classmethod
    def registered_types(cls) -> list[str]:
        """Return the sorted list of currently-registered ``probe_type`` values.

        Useful for CLI help and for users writing plug-in probes: after
        importing the module that defines a new subclass, that subclass's
        ``probe_type`` will appear here.
        """
        return _REGISTRY.names()

    @classmethod
    def get_class(cls, probe_type: str) -> type[Probe]:
        """Return the registered ``Probe`` subclass for ``probe_type``.

        The public dispatch entry point - :class:`FitLayers` and other
        orchestration code route through here rather than touching the
        module-private registry. Raises ``ValueError`` with a
        close-match suggestion when the name is unregistered (usually
        either a typo or the user forgot to import the module that
        defines their custom probe).
        """
        return _REGISTRY.get(probe_type)

    @classmethod
    def _registry_snapshot(cls) -> dict[str, type[Probe]]:
        """Return a shallow copy of the global probe registry (for tests)."""
        return _REGISTRY.snapshot()

    # --- Shared fit-input validation ---------------------------------------

    def _validate_fit_tensor(self, tensor: torch.Tensor, name: str) -> None:
        """Validate shape + finiteness of a fit-input activation tensor.

        Shared across all shipped probes (DoM, Logistic, MLP, Online)
        because every probe has to refuse the same pathological inputs:

        - A non-2-D tensor (callers who forgot to pool).
        - An empty row-dim (upstream bug produced zero examples).
        - A hidden-dim mismatch with ``metadata.hidden_dim``.
        - **Non-finite values** - a single NaN silently poisons the running
          mean / direction (DoM), the LBFGS loss (Logistic), the Adam
          state (MLP), etc. fp16 overflow in activation extraction and
          tokenizer-out-of-vocab rows are the common sources; refuse at
          the input boundary so the failure mode is "your input had NaN
          rows" rather than "training diverged / probe returns NaN".

        Subclasses that need extra class-specific checks override + call
        ``super()._validate_fit_tensor(tensor, name)`` first.
        """
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] == 0:
            raise ValueError(f"{name} must have at least one row.")
        if tensor.shape[1] != self._metadata.hidden_dim:
            raise ValueError(
                f"{name} has hidden dim {tensor.shape[1]}, "
                f"metadata expects {self._metadata.hidden_dim}."
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"{name} contains non-finite values (NaN / +-inf); refusing to fit. "
                f"Check the activation extraction for fp16 overflow or tokenizer "
                f"edge cases."
            )
