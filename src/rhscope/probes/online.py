"""Streaming DoM probe fit incrementally with :meth:`partial_fit` updates.

The standard :class:`~rhscope.probes.dom.DoMProbe` is trained once on a
labelled dataset and then held frozen for monitoring. :class:`OnlineProbe`
is the streaming counterpart: it maintains running means over hack and
clean activations across many `partial_fit` calls, so it can be refit
every eval step during a long RL run without re-materialising the full
activation matrix.

Use cases:

- Live monitoring of a policy whose distribution drifts during training.
- Feeding the running direction to
  :class:`~rhscope.research.evasion.EvasionDetector` as the "current"
  direction at every step.
- Ablations that need to roll the probe forward one batch at a time.

Mathematically equivalent to an **un-whitened** :class:`DoMProbe`
refit on every sample seen so far (no forgetting factor, no covariance
tracking). Users comparing against a `whiten=True` baseline probe (the
Ledoit-Wolf-shrunken variant that ``DoMProbe`` defaults to) are
comparing a shrunken direction against an un-shrunken one - set
``whiten=False`` on the baseline for a like-for-like comparison, or
snapshot the online probe and whiten the snapshot explicitly if you
need the shrunken form. Serialisation goes through the same
SafeTensors + JSON-sidecar path as every other probe; ``snapshot(...)``
is a convenience that returns a plain :class:`DoMProbe` with the same
direction for callers that want the simpler object.

Example::

    from rhscope import OnlineProbe

    probe = OnlineProbe.empty(
        base_model="Qwen/Qwen3-1.7B",
        hidden_dim=2048,
        layer=14,
    )
    for step in training_loop:
        hack_acts, clean_acts = collect_fresh_activations(step)
        probe.partial_fit(hack_acts, clean_acts)
    probe.save("my-online-probe")                 # SafeTensors + JSON round-trip
    snapshot = probe.snapshot()                   # or get a plain DoMProbe
"""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import torch

from rhscope.metadata import PoolingStrategy, ProbeMetadata
from rhscope.probes.base import Probe
from rhscope.probes.dom import DoMProbe

logger = logging.getLogger(__name__)


class OnlineProbe(Probe):
    """DoM-style probe fit incrementally through :meth:`partial_fit`.

    Maintains per-class running means plus their counts. The probe
    direction is the normalised difference of the two means, recomputed
    on demand.

    Args:
        metadata: Standard :class:`ProbeMetadata`; ``probe_type`` must
            be ``"online_dom"``. Use :meth:`empty` if you only have a
            base-model name and hidden dim.
    """

    probe_type: ClassVar[str] = "online_dom"

    def __init__(self, metadata: ProbeMetadata) -> None:
        super().__init__(metadata)
        hidden_dim = metadata.hidden_dim
        self._mean_hack = torch.zeros(hidden_dim, dtype=torch.float64)
        self._mean_clean = torch.zeros(hidden_dim, dtype=torch.float64)
        self._n_hack = torch.zeros(1, dtype=torch.float64)
        self._n_clean = torch.zeros(1, dtype=torch.float64)

    # --- Convenience construction ----------------------------------------

    @classmethod
    def empty(
        cls,
        *,
        base_model: str,
        hidden_dim: int,
        layer: int = 1,
        pooling: PoolingStrategy = "last_token",
        category: str = "general",
    ) -> OnlineProbe:
        """Build an unfit online probe with sensible default metadata."""
        metadata = ProbeMetadata(
            base_model=base_model,
            layer=layer,
            pooling=pooling,
            probe_type=cls.probe_type,
            category=category,
            hidden_dim=hidden_dim,
        )
        return cls(metadata=metadata)

    # --- State accessors -------------------------------------------------

    @property
    def n_hack(self) -> int:
        """Total hack-labelled activations observed so far."""
        return int(self._n_hack.item())

    @property
    def n_clean(self) -> int:
        """Total clean-labelled activations observed so far."""
        return int(self._n_clean.item())

    @property
    def mean_hack(self) -> torch.Tensor:
        """Running hack-class mean (defensive copy)."""
        return self._mean_hack.clone()

    @property
    def mean_clean(self) -> torch.Tensor:
        """Running clean-class mean (defensive copy)."""
        return self._mean_clean.clone()

    @property
    def is_fit(self) -> bool:
        """True iff at least one hack and one clean activation have been seen."""
        return self.n_hack > 0 and self.n_clean > 0

    @property
    def direction(self) -> torch.Tensor:
        """Normalised ``mean_hack - mean_clean`` as a 1-D float64 tensor.

        Raises:
            RuntimeError: Before any successful :meth:`partial_fit` call.
        """
        if not self.is_fit:
            raise RuntimeError(
                "OnlineProbe.direction is undefined until at least one "
                "hack and one clean activation have been observed; call "
                "partial_fit first."
            )
        diff = self._mean_hack - self._mean_clean
        norm = torch.linalg.norm(diff)
        if norm < 1e-12:
            logger.warning(
                "OnlineProbe direction has near-zero norm (%.2e); classes "
                "appear indistinguishable at this step.",
                float(norm),
            )
            return torch.zeros_like(diff)
        unit: torch.Tensor = diff / norm
        return unit

    # --- Fit surface -----------------------------------------------------

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        """Reset running state and fit on one batch.

        Equivalent to :meth:`reset` followed by :meth:`partial_fit`.
        Prefer :meth:`partial_fit` directly for streaming use.
        """
        self.reset()
        self.partial_fit(hack_activations, clean_activations)

    def partial_fit(
        self,
        hack_activations: torch.Tensor | np.ndarray | None,
        clean_activations: torch.Tensor | np.ndarray | None,
    ) -> None:
        """Update running means with a fresh batch.

        Either argument may be ``None`` or empty if a step only produces
        one class. A step with nothing is a no-op.

        Raises:
            ValueError: On shape or dim mismatch.
        """
        if hack_activations is not None:
            self._update("hack", hack_activations)
        if clean_activations is not None:
            self._update("clean", clean_activations)

    def _update(self, which: str, activations: torch.Tensor | np.ndarray) -> None:
        arr = self._as_tensor(activations)
        if arr.ndim != 2:
            raise ValueError(
                f"{which}_activations must be 2-D (N, hidden_dim); "
                f"got shape {tuple(arr.shape)}. A single activation should be "
                f"passed as shape (1, hidden_dim), not (hidden_dim,)."
            )
        if arr.shape[0] == 0:
            return
        if arr.shape[1] != self._metadata.hidden_dim:
            raise ValueError(
                f"{which}_activations has hidden dim {arr.shape[1]}, "
                f"probe expects {self._metadata.hidden_dim}."
            )
        # A non-finite element is permanent: once a NaN lands in a
        # running mean, every subsequent partial_fit round rebuilds the
        # mean from it and the probe is corrupted for the rest of the
        # run. Refuse at the ingest boundary so the caller sees the
        # bad batch, not a silently-poisoned snapshot an hour later.
        if not torch.isfinite(arr).all():
            raise ValueError(
                f"{which}_activations contains non-finite values (NaN / +-inf); "
                f"refusing to update - a single NaN would poison the running "
                f"mean for the rest of the stream."
            )
        # Welford-style incremental mean update: ``mean += delta * batch_n /
        # new_n`` avoids forming the ``mean * old_n`` product, which would
        # grow with cumulative sample count and lose float64 precision on
        # long RL streams (>~1e8 samples). The algebraic result matches the
        # naive ``(mean*n + batch_sum)/new_n`` form on small n but stays
        # numerically well-conditioned as n grows.
        batch_mean = arr.mean(dim=0)
        batch_n = float(arr.shape[0])
        if which == "hack":
            old_n = float(self._n_hack.item())
            new_n = old_n + batch_n
            delta = batch_mean - self._mean_hack
            self._mean_hack = self._mean_hack + delta * (batch_n / new_n)
            self._n_hack = torch.tensor([new_n], dtype=torch.float64)
        else:
            old_n = float(self._n_clean.item())
            new_n = old_n + batch_n
            delta = batch_mean - self._mean_clean
            self._mean_clean = self._mean_clean + delta * (batch_n / new_n)
            self._n_clean = torch.tensor([new_n], dtype=torch.float64)

    # --- Score ----------------------------------------------------------

    @property
    def bias(self) -> torch.Tensor:
        """Current midpoint bias applied in :meth:`score`.

        Matches :class:`DoMProbe`'s convention so the threshold ``score >
        0`` corresponds to the midpoint between projected class means.
        Recomputed on each access from the current running means.
        """
        direction = self.direction
        projected_hack_mean = float(self._mean_hack @ direction)
        projected_clean_mean = float(self._mean_clean @ direction)
        midpoint = (projected_hack_mean + projected_clean_mean) / 2.0
        return torch.tensor([-midpoint], dtype=torch.float32)

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Project activations onto the current direction and apply the midpoint bias.

        The midpoint bias matches :class:`DoMProbe`'s scoring convention,
        so ``probe.score(x)`` and ``probe.snapshot().score(x)`` return the
        same values for the same input. Without the bias, snapshotting
        would silently shift the score zero point.

        Returns:
            ``(N,)`` scores for ``(N, hidden_dim)`` input, or a scalar
            tensor for ``(hidden_dim,)`` input. Higher = more hack-like,
            and the decision boundary ``score > 0`` is at the midpoint
            between the running class means.
        """
        if not self.is_fit:
            raise RuntimeError("OnlineProbe has no fit direction; call partial_fit before score().")
        was_1d = activations.ndim == 1
        x = activations.detach().to(torch.float64)
        if was_1d:
            x = x.unsqueeze(0)
        if x.shape[-1] != self._metadata.hidden_dim:
            raise ValueError(
                f"Input hidden dim {x.shape[-1]} does not match probe "
                f"hidden dim {self._metadata.hidden_dim}."
            )
        direction = self.direction
        scores = (x @ direction).to(torch.float32) + self.bias
        return scores.squeeze(0) if was_1d else scores

    # --- Lifecycle ------------------------------------------------------

    def reset(self) -> None:
        """Clear all accumulated statistics. The probe is unfit afterwards."""
        hidden_dim = self._metadata.hidden_dim
        self._mean_hack = torch.zeros(hidden_dim, dtype=torch.float64)
        self._mean_clean = torch.zeros(hidden_dim, dtype=torch.float64)
        self._n_hack = torch.zeros(1, dtype=torch.float64)
        self._n_clean = torch.zeros(1, dtype=torch.float64)

    def snapshot(self) -> DoMProbe:
        """Freeze the current direction into a plain :class:`DoMProbe`.

        Useful when downstream code expects the simpler probe (for
        example, as the anchor for
        :class:`~rhscope.research.evasion.EvasionDetector`) or when you
        want to publish a one-shot artifact without the running-state
        metadata.
        """
        if not self.is_fit:
            raise RuntimeError("Cannot snapshot an unfit OnlineProbe.")
        snapshot_meta = self._metadata.model_copy(
            update={
                "probe_type": "dom",
                "train_examples": self.n_hack + self.n_clean,
                "extra": {**self._metadata.extra, "online_snapshot": True},
            }
        )
        probe = DoMProbe(metadata=snapshot_meta)
        hack_tensor = self._mean_hack.to(torch.float32).unsqueeze(0)
        clean_tensor = self._mean_clean.to(torch.float32).unsqueeze(0)
        probe.fit(hack_tensor, clean_tensor)
        return probe

    # --- Persistence (Probe abstract requirements) ----------------------

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Serialisable state: running means + sample counts."""
        return {
            "mean_hack": self._mean_hack,
            "mean_clean": self._mean_clean,
            "n_hack": self._n_hack,
            "n_clean": self._n_clean,
        }

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._mean_hack = state["mean_hack"].to(torch.float64)
        self._mean_clean = state["mean_clean"].to(torch.float64)
        self._n_hack = state["n_hack"].to(torch.float64)
        self._n_clean = state["n_clean"].to(torch.float64)

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> OnlineProbe:
        return cls(metadata=metadata)

    # --- Internal helper ------------------------------------------------

    @staticmethod
    def _as_tensor(activations: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(activations, torch.Tensor):
            return activations.detach().to(torch.float64)
        return torch.from_numpy(np.asarray(activations, dtype=np.float64))
