"""Difference-of-means (DoM) probe.

Given pooled activations labeled as hack vs clean, the DoM probe stores a
single direction::

    direction = (mean_hack - mean_clean) / ||mean_hack - mean_clean||

Score of a new activation ``x`` is the signed projection ``direction · x``.
Higher = more hack-like.

Optionally, the probe can store a *whitened* direction computed from the
pooled within-class covariance (ZCA-style). This often improves separability
when class covariances are similar but highly anisotropic. In the whitened
variant the covariance estimate is regularised by Ledoit-Wolf shrinkage
toward a scaled identity; the shrinkage intensity is chosen from the data
rather than fixed, so narrow-data / high-dim regimes degrade gracefully
instead of being dominated by a hand-picked ``1e-4 * I`` ridge. The chosen
shrinkage intensity and the final condition number are stored in
``metadata.extra`` for post-hoc diagnostics.

The difference-of-means construction is a standard activation-probing
technique and predates this library; see e.g. Marks & Tegmark,
"The Geometry of Truth" (arXiv:2310.06824) and the broader
representation-engineering literature for background. The Ledoit-Wolf
shrinkage estimator is the one from Ledoit & Wolf, "A well-conditioned
estimator for large-dimensional covariance matrices" (2004).
"""

from __future__ import annotations

import logging
from typing import ClassVar

import torch

from rhscope.metadata import ProbeMetadata
from rhscope.probes.base import Probe

logger = logging.getLogger(__name__)


def _ledoit_wolf_shrinkage(centered: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return ``(shrunk_cov, alpha)`` for Ledoit-Wolf shrinkage of pooled data.

    ``centered`` is the ``(N, d)`` matrix of samples already shifted to zero
    mean (per-class, not globally). Ledoit-Wolf shrinks the sample covariance
    ``S = X.T X / N`` toward the scaled identity ``mu * I`` where
    ``mu = tr(S) / d``, with an optimal shrinkage intensity ``alpha`` derived
    from the data:

        alpha = clamp(b_bar_sq / d_sq, 0, 1)
        d_sq  = || S - mu * I ||_F^2
        b_bar_sq = (1 / n^2) * (sum_t || x_t ||^4 - n * || S ||_F^2)

    The identity for ``sum_t || x_t x_t^T - S ||_F^2`` collapses to the
    cheap ``sum_t ||x_t||^4 - n ||S||_F^2`` via ``X.T X = n S``, so this
    implementation is ``O(N * d)`` rather than ``O(N * d^2)``. On
    high-``d`` narrow-``N`` regimes (the typical RL activation regime)
    this is the only thing that keeps the whitening numerically sane.

    Returns the shrunk covariance plus the scalar ``alpha`` (shrinkage
    intensity) for the caller to persist as a diagnostic.
    """
    n = int(centered.shape[0])
    d = int(centered.shape[1])
    if n < 2:
        # Degenerate: nothing to estimate. Fall back to a scaled identity
        # with unit variance so downstream ``eigh`` still runs.
        return torch.eye(d, dtype=centered.dtype, device=centered.device), 1.0
    # ``S`` uses the biased 1/n estimator to keep the LW algebra clean;
    # the pooled unbiased form (1/(n-2)) differs by a constant factor that
    # cancels in the direction normalisation downstream.
    s = centered.T @ centered / n
    mu = torch.trace(s) / d
    target = mu * torch.eye(d, dtype=s.dtype, device=s.device)
    d_sq = ((s - target) ** 2).sum()
    if float(d_sq) <= 0.0:
        return target, 1.0
    sample_norms_sq = (centered * centered).sum(dim=1)
    sum_norms_fourth = (sample_norms_sq**2).sum()
    b_bar_sq = (sum_norms_fourth - n * (s * s).sum()) / (n * n)
    b_sq = torch.clamp(b_bar_sq, max=d_sq)
    alpha = torch.clamp(b_sq / d_sq, min=0.0, max=1.0)
    shrunk = (1.0 - alpha) * s + alpha * target
    return shrunk, float(alpha.detach().cpu())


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
        # Unconditional assignment: the constructor kwarg is the source of
        # truth for this instance. Using ``setdefault`` would let a stale
        # pre-existing ``metadata.extra["whiten"]`` silently override the
        # kwarg on load+resave, producing a probe that fits one way and
        # saves a different flag.
        self._metadata.set_extra("whiten", whiten)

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
            # Pooled within-class covariance via Ledoit-Wolf shrinkage. The
            # LW intensity is derived from the data rather than fixed, so
            # the previous ``1e-4 * I`` hand-picked ridge no longer silently
            # dominates narrow-sample / high-dim regimes.
            #
            # Done in float64 end-to-end: the LW inner sums (``d_sq``,
            # ``sum_norms_fourth``) accumulate ``d * n`` quadratic
            # quantities, and float32 loses precision on ~4096-dim
            # activations before the eigval clamp fires. Direction is
            # downcast back to float32 at the end.
            centered_hack = (hack - mean_hack).to(torch.float64)
            centered_clean = (clean - mean_clean).to(torch.float64)
            pooled_centered = torch.cat([centered_hack, centered_clean], dim=0)
            cov, alpha = _ledoit_wolf_shrinkage(pooled_centered)
            # Symmetric eigendecomposition for ZCA whitening of the difference.
            # A small floor on eigvals avoids a divide-by-zero on exactly-rank-
            # deficient inputs; the LW shrinkage above should already make this
            # rare in practice.
            eigvals, eigvecs = torch.linalg.eigh(cov)
            # Scale-relative eigenvalue floor. An absolute floor (``1e-8``)
            # is no floor at all on activations with trace ~1e4 and
            # collapses most directions on activations with trace ~1e-4.
            # Clamp at ``eigvals.max() * 1e-6`` so the floor adapts to the
            # covariance's own scale; record the resolved floor alongside
            # ``zca_cond`` for reproducibility.
            eig_max = float(eigvals.max())
            eig_floor = max(eig_max * 1e-6, 1e-12)
            eig_clamped = eigvals.clamp(min=eig_floor)
            inv_sqrt = eigvecs @ torch.diag(1.0 / torch.sqrt(eig_clamped)) @ eigvecs.T
            mean_diff64 = (mean_hack - mean_clean).to(torch.float64)
            direction = (inv_sqrt @ mean_diff64).to(torch.float32)
            # Record diagnostics in metadata.extra. ``alpha`` near 1 means
            # the data were too narrow / too high-dim to estimate a reliable
            # covariance and the whitening collapsed to (near-)identity.
            # ``cond`` is the condition number of the shrunk covariance -
            # large values warn that the inverse-sqrt is numerically delicate.
            cond = float(eig_clamped.max() / eig_clamped.min())
            self._metadata.set_extra("zca_shrinkage", float(alpha))
            self._metadata.set_extra("zca_cond", cond)
            self._metadata.set_extra("zca_eig_floor", eig_floor)
            if alpha > 0.9:
                logger.warning(
                    "DoMProbe(whiten=True): Ledoit-Wolf shrinkage alpha=%.3f is "
                    "near 1 - sample covariance was poorly conditioned, so the "
                    "whitened direction is close to the un-whitened one. "
                    "Consider training on more examples (n=%d, hidden_dim=%d) "
                    "or setting whiten=False.",
                    alpha,
                    pooled_centered.shape[0],
                    pooled_centered.shape[1],
                )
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
        # A single non-finite element silently poisons the running mean /
        # direction (NaN * anything = NaN; inf propagates through LW
        # shrinkage into eigvecs). fp16 overflow at the probe layer and
        # tokenizer-out-of-vocab rows are the common sources; refuse
        # rather than publish a NaN probe that scores every example to
        # NaN downstream.
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"{name} contains non-finite values (NaN / +-inf); refusing "
                f"to fit. Check the activation extraction for fp16 overflow "
                f"or tokenizer edge cases."
            )
