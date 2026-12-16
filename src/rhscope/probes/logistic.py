"""L2-regularized logistic regression probe over pooled activations.

Trained with torch-native L-BFGS; converges quickly for the probe sizes we
care about (hidden dims up to ~8k, dataset sizes up to ~50k). The ``score``
method returns raw logits; apply ``metrics.sigmoid`` to get calibrated-ish
probabilities for ECE and Brier.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch.nn import functional as F  # noqa: N812

from rhscope.metadata import ProbeMetadata
from rhscope.probes.base import Probe


class LogisticProbe(Probe):
    """Binary logistic-regression probe with L2 regularization.

    Attributes:
        probe_type: Discriminator used by the ``Probe`` registry.
        l2: Strength of the L2 penalty on weights (not bias). Recorded in
            metadata.extra for round-trip.
    """

    probe_type: ClassVar[str] = "logistic"

    def __init__(
        self,
        metadata: ProbeMetadata,
        *,
        l2: float = 1.0,
        max_iter: int = 200,
    ) -> None:
        super().__init__(metadata)
        self._weights: torch.Tensor = torch.zeros(metadata.hidden_dim, dtype=torch.float32)
        self._bias: torch.Tensor = torch.zeros(1, dtype=torch.float32)
        self._l2 = float(l2)
        self._max_iter = int(max_iter)
        # Unconditional assignment so the constructor kwarg is the source
        # of truth. ``setdefault`` would let a stale pre-existing
        # ``metadata.extra["l2"]`` silently override the explicit kwarg on
        # a load+resave cycle - producing a probe that fit with one l2
        # but saved a different one.
        self._metadata.set_extra("l2", self._l2)
        self._metadata.set_extra("max_iter", self._max_iter)

    @property
    def weights(self) -> torch.Tensor:
        """Learned weight vector of shape ``(hidden_dim,)``."""
        return self._weights

    @property
    def bias(self) -> torch.Tensor:
        """Learned scalar bias stored as a 1-element tensor."""
        return self._bias

    @property
    def l2(self) -> float:
        """Active L2 penalty coefficient applied to ``weights`` during fit."""
        return self._l2

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        """Fit the logistic probe with L-BFGS.

        Args:
            hack_activations: Shape ``(N_hack, hidden_dim)``.
            clean_activations: Shape ``(N_clean, hidden_dim)``.

        Raises:
            ValueError: If inputs are empty, mis-shaped, or mis-dimensioned.
        """
        self._validate_fit_input(hack_activations, "hack_activations")
        self._validate_fit_input(clean_activations, "clean_activations")

        x = torch.cat(
            [
                hack_activations.detach().to(torch.float32),
                clean_activations.detach().to(torch.float32),
            ],
            dim=0,
        )
        y = torch.cat(
            [
                torch.ones(hack_activations.shape[0], dtype=torch.float32),
                torch.zeros(clean_activations.shape[0], dtype=torch.float32),
            ],
            dim=0,
        )

        w = torch.zeros(x.shape[1], dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        n = x.shape[0]
        l2 = self._l2

        optimizer = torch.optim.LBFGS(
            [w, b],
            lr=1.0,
            max_iter=self._max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            """L-BFGS closure: evaluate loss + gradient at the current parameters."""
            optimizer.zero_grad()
            logits = x @ w + b
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="mean")
            reg = (l2 / (2.0 * n)) * (w * w).sum()
            loss = bce + reg
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimizer.step(closure)  # type: ignore[no-untyped-call]

        # Post-fit NaN/inf guard. Input-level finiteness is already
        # enforced in ``_validate_fit_input``, but LBFGS can still diverge
        # into non-finite weights on pathological inputs (near-zero
        # l2, exact collinearity, extreme feature magnitudes). Returning
        # NaN weights silently poisons every downstream ``score`` call;
        # mirror ``MLPProbe``'s diverged-training policy and refuse.
        if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
            raise RuntimeError(
                "LogisticProbe.fit: LBFGS produced non-finite weights "
                "(NaN / +-inf). Try increasing ``l2``, standardizing the "
                "activation scale (e.g. insert ``WhitenActivations`` before "
                "``fit_layers``), or reducing ``max_iter``."
            )

        self._weights = w.detach().clone()
        self._bias = b.detach().clone()

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Return logits (not probabilities) for each activation.

        Args:
            activations: ``(N, hidden_dim)`` or ``(hidden_dim,)``.

        Returns:
            Logit tensor. Apply ``torch.sigmoid`` or ``metrics.sigmoid`` for
            probabilities.
        """
        was_1d = activations.ndim == 1
        x = activations.detach().to(torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        if x.shape[-1] != self._weights.shape[0]:
            raise ValueError(
                f"Input hidden dim {x.shape[-1]} does not match probe "
                f"hidden dim {self._weights.shape[0]}."
            )
        logits = x @ self._weights + self._bias
        return logits.squeeze(0) if was_1d else logits

    def probabilities(self, activations: torch.Tensor) -> torch.Tensor:
        """Sigmoid of ``score`` - convenience wrapper."""
        return torch.sigmoid(self.score(activations))

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return the learned weights and bias tensors."""
        return {"weights": self._weights, "bias": self._bias}

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._weights = state["weights"].to(torch.float32)
        self._bias = state["bias"].to(torch.float32)
        self._l2 = float(self._metadata.extra.get("l2", 1.0))
        self._max_iter = int(self._metadata.extra.get("max_iter", 200))

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> LogisticProbe:
        l2 = float(metadata.extra.get("l2", 1.0))
        # Previously ``_construct`` ignored ``max_iter`` in metadata.extra
        # and always used the constructor default (200). A probe fit with
        # ``max_iter=500`` then round-tripped as ``max_iter=200``, and a
        # subsequent load+resave silently rewrote the stored value.
        max_iter = int(metadata.extra.get("max_iter", 200))
        return cls(metadata=metadata, l2=l2, max_iter=max_iter)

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
        # A single non-finite element silently poisons the LBFGS fit
        # (NaN loss / inf gradient); the scipy wrapper would return a
        # NaN weight vector that scores every example to NaN
        # downstream. Refuse at the input boundary.
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values (NaN / +-inf); refusing to fit.")
