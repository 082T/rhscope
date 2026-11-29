"""Difference-of-means (DoM) probe.

Given pooled activations labeled as hack vs clean, the DoM probe stores a
single direction::

    direction = (mean_hack - mean_clean) / ||mean_hack - mean_clean||

Score of a new activation ``x`` is the signed projection ``direction · x``.
Higher = more hack-like.

Optionally, the probe can store a *whitened* direction computed from the
pooled within-class covariance (ZCA-style). This often improves separability
when class covariances are similar but highly anisotropic.

References:
    Arxiv 2609.19101 - "Monitoring and Discovering Reward Hacking with
    Internal Representations". The core difference-of-means construction is
    from this paper.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from rhscope.metadata import ProbeMetadata
from rhscope.probes.base import Probe


class DoMProbe(Probe):
    """Difference-of-means probe over pooled activations.

    Attributes:
        probe_type: Discriminator used by the ``Probe`` registry.
        whiten: If True, compute the direction from whitened activations.
            This information is stored in metadata.extra so ``load`` can
            round-trip it faithfully.
    """

    probe_type: ClassVar[str] = "dom"

    def __init__(self, metadata: ProbeMetadata, *, whiten: bool = False) -> None:
        super().__init__(metadata)
        self._direction: torch.Tensor = torch.zeros(metadata.hidden_dim, dtype=torch.float32)
        self._bias: torch.Tensor = torch.zeros(1, dtype=torch.float32)
        self._whiten: bool = whiten
        self._metadata.extra.setdefault("whiten", whiten)

    @property
    def direction(self) -> torch.Tensor:
        """Unit-norm direction vector (hidden_dim,)."""
        return self._direction

    @property
    def whiten(self) -> bool:
        """``True`` iff the probe uses the ZCA-whitened direction variant."""
        return self._whiten

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        """Fit by taking the normalized difference of class means.

        Args:
            hack_activations: Shape ``(N_hack, hidden_dim)``.
            clean_activations: Shape ``(N_clean, hidden_dim)``.

        Raises:
            ValueError: If either tensor is empty, has the wrong rank, or has
                hidden dimension different from the probe's metadata.
        """
        self._validate_fit_input(hack_activations, "hack_activations")
        self._validate_fit_input(clean_activations, "clean_activations")

        hack = hack_activations.detach().to(torch.float32)
        clean = clean_activations.detach().to(torch.float32)

        mean_hack = hack.mean(dim=0)
        mean_clean = clean.mean(dim=0)

        if self._whiten:
            # Pooled within-class covariance
            centered_hack = hack - mean_hack
            centered_clean = clean - mean_clean
            n = hack.shape[0] + clean.shape[0] - 2
            if n < 1:
                n = 1
            cov = (centered_hack.T @ centered_hack + centered_clean.T @ centered_clean) / n
            cov = cov + 1e-4 * torch.eye(cov.shape[0], dtype=cov.dtype)
            # Symmetric eigendecomposition for ZCA whitening of the difference
            eigvals, eigvecs = torch.linalg.eigh(cov)
            inv_sqrt = eigvecs @ torch.diag(1.0 / torch.sqrt(eigvals.clamp(min=1e-8))) @ eigvecs.T
            direction = inv_sqrt @ (mean_hack - mean_clean)
        else:
            direction = mean_hack - mean_clean

        norm = torch.linalg.norm(direction)
        if norm < 1e-12:
            raise ValueError(
                "Class means are indistinguishable; cannot fit DoM probe. "
                "Check that your hack and clean examples differ."
            )
        self._direction = direction / norm

        # Bias such that the threshold ``score > 0`` corresponds to the midpoint
        # between projected class means.
        projected_hack_mean = float(mean_hack @ self._direction)
        projected_clean_mean = float(mean_clean @ self._direction)
        midpoint = (projected_hack_mean + projected_clean_mean) / 2.0
        self._bias = torch.tensor([-midpoint], dtype=torch.float32)

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Project activations onto the probe's direction.

        Args:
            activations: ``(N, hidden_dim)`` or ``(hidden_dim,)``.

        Returns:
            ``(N,)`` or scalar tensor. Higher = more hack-like.
        """
        was_1d = activations.ndim == 1
        x = activations.detach().to(torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        if x.shape[-1] != self._direction.shape[0]:
            raise ValueError(
                f"Input hidden dim {x.shape[-1]} does not match probe "
                f"hidden dim {self._direction.shape[0]}."
            )
        scores = x @ self._direction + self._bias
        return scores.squeeze(0) if was_1d else scores

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return the learned direction and bias tensors."""
        return {"direction": self._direction, "bias": self._bias}

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._direction = state["direction"].to(torch.float32)
        self._bias = state["bias"].to(torch.float32)
        self._whiten = bool(self._metadata.extra.get("whiten", False))

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> DoMProbe:
        whiten = bool(metadata.extra.get("whiten", False))
        return cls(metadata=metadata, whiten=whiten)

    # --- internal ---------------------------------------------------------

    def _validate_fit_input(self, tensor: torch.Tensor, name: str) -> None:
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] == 0:
            raise ValueError(f"{name} must have at least one row.")
        if tensor.shape[1] != self._metadata.hidden_dim:
            raise ValueError(
                f"{name} has hidden dim {tensor.shape[1]}, "
                f"metadata expects {self._metadata.hidden_dim}."
            )
