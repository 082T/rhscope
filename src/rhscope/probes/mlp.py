"""Shallow MLP probe for cases where the hacking concept is not linearly separable.

Linear probes (:class:`~rhscope.probes.dom.DoMProbe` and
:class:`~rhscope.probes.logistic.LogisticProbe`) are the right default
because they are cheap, easy to analyse, and work surprisingly well for
the kinds of concepts rhscope targets. But a small two-layer MLP is a
strictly stronger baseline worth having on hand - reviewers consistently
ask for it, and on some hacking patterns that depend on non-linear
feature combinations it outperforms the linear baselines by a meaningful
margin. When it does *not* beat the linear probe, that is itself a
useful observation.

The probe is a single hidden layer with ``tanh`` nonlinearity followed
by a linear head. Trained with Adam + early stopping on an internal
validation split carved from the ``fit`` input. Weight tensors are
persisted via :meth:`state_dict` and round-trip through the same
SafeTensors loader as the linear probes.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch.nn import functional as F  # noqa: N812

from rhscope.metadata import ProbeMetadata
from rhscope.probes.base import Probe


class MLPProbe(Probe):
    """Binary classifier with one hidden ``tanh`` layer.

    Attributes:
        probe_type: Discriminator used by the :class:`Probe` registry.
        hidden_size: Width of the hidden layer. Recorded in
            ``metadata.extra`` for round-trip.
        l2: L2 penalty applied to the weight matrices (not biases).
        lr: Adam learning rate.
        max_epochs: Hard cap on training epochs; early stopping usually
            stops sooner.
        patience: Epochs to wait for validation AUROC improvement before
            stopping.
    """

    probe_type: ClassVar[str] = "mlp"

    def __init__(
        self,
        metadata: ProbeMetadata,
        *,
        hidden_size: int | None = None,
        l2: float | None = None,
        lr: float = 1e-3,
        max_epochs: int = 200,
        patience: int = 15,
    ) -> None:
        super().__init__(metadata)
        # Prefer explicit kwargs; fall back to metadata.extra (for round-trip);
        # final fallback is the library default.
        resolved_hidden = (
            hidden_size if hidden_size is not None else int(metadata.extra.get("hidden_size", 64))
        )
        resolved_l2 = l2 if l2 is not None else float(metadata.extra.get("l2", 1e-3))
        self._hidden_size = int(resolved_hidden)
        self._l2 = float(resolved_l2)
        self._lr = float(lr)
        self._max_epochs = int(max_epochs)
        self._patience = int(patience)
        # Record the resolved values back onto metadata so save/load persists them.
        self._metadata.extra["hidden_size"] = self._hidden_size
        self._metadata.extra["l2"] = self._l2
        # Initialised at construction so state_dict is always serialisable.
        self._w1 = torch.zeros(metadata.hidden_dim, self._hidden_size, dtype=torch.float32)
        self._b1 = torch.zeros(self._hidden_size, dtype=torch.float32)
        self._w2 = torch.zeros(self._hidden_size, dtype=torch.float32)
        self._b2 = torch.zeros(1, dtype=torch.float32)

    @property
    def hidden_size(self) -> int:
        """Width of the hidden layer."""
        return self._hidden_size

    @property
    def l2(self) -> float:
        """L2 penalty strength."""
        return self._l2

    def fit(
        self,
        hack_activations: torch.Tensor,
        clean_activations: torch.Tensor,
    ) -> None:
        """Fit the MLP probe with Adam and internal early stopping.

        Args:
            hack_activations: ``(N_hack, hidden_dim)``.
            clean_activations: ``(N_clean, hidden_dim)``.

        Raises:
            ValueError: If inputs are empty or mis-shaped.
        """
        self._validate(hack_activations, "hack_activations")
        self._validate(clean_activations, "clean_activations")

        rng = torch.Generator().manual_seed(0)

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

        # Deterministic shuffle into a train/val split carved from the fit
        # data. An external caller does their own train/val/test split; this
        # internal one is purely for MLP early stopping.
        perm = torch.randperm(x.shape[0], generator=rng)
        x = x[perm]
        y = y[perm]
        n_val = max(4, x.shape[0] // 5)
        n_train = x.shape[0] - n_val
        if n_train <= 0:
            # Degenerate tiny input: skip early stopping, train on all of it.
            x_train, y_train, x_val, y_val = x, y, x, y
        else:
            x_train, y_train = x[:n_train], y[:n_train]
            x_val, y_val = x[n_train:], y[n_train:]

        # Fresh Xavier-style init for training; seeded for reproducibility.
        hidden = self._hidden_size
        in_dim = x.shape[1]
        w1 = torch.empty(in_dim, hidden)
        torch.nn.init.xavier_uniform_(w1, generator=rng)
        w1 = w1.requires_grad_(True)
        b1 = torch.zeros(hidden, requires_grad=True)
        w2 = torch.empty(hidden, 1)
        torch.nn.init.xavier_uniform_(w2, generator=rng)
        w2 = w2.squeeze(-1).requires_grad_(True)
        b2 = torch.zeros(1, requires_grad=True)

        optimizer = torch.optim.Adam([w1, b1, w2, b2], lr=self._lr)

        best_val_loss = float("inf")
        best_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        epochs_since_improve = 0

        for _epoch in range(self._max_epochs):
            optimizer.zero_grad()
            h = torch.tanh(x_train @ w1 + b1)
            logits = h @ w2 + b2
            bce = F.binary_cross_entropy_with_logits(logits, y_train)
            reg = self._l2 * ((w1 * w1).sum() + (w2 * w2).sum())
            loss = bce + reg
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()

            with torch.no_grad():
                hv = torch.tanh(x_val @ w1 + b1)
                val_logits = hv @ w2 + b2
                val_loss = F.binary_cross_entropy_with_logits(val_logits, y_val).item()
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_params = (
                    w1.detach().clone(),
                    b1.detach().clone(),
                    w2.detach().clone(),
                    b2.detach().clone(),
                )
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1
                if epochs_since_improve >= self._patience:
                    break

        if best_params is None:
            best_params = (
                w1.detach().clone(),
                b1.detach().clone(),
                w2.detach().clone(),
                b2.detach().clone(),
            )
        self._w1, self._b1, self._w2, self._b2 = best_params

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Return pre-sigmoid logits for each activation row.

        Args:
            activations: ``(N, hidden_dim)`` or ``(hidden_dim,)``.
        """
        was_1d = activations.ndim == 1
        x = activations.detach().to(torch.float32)
        if was_1d:
            x = x.unsqueeze(0)
        if x.shape[-1] != self._w1.shape[0]:
            raise ValueError(
                f"Input hidden dim {x.shape[-1]} does not match probe "
                f"hidden dim {self._w1.shape[0]}."
            )
        h = torch.tanh(x @ self._w1 + self._b1)
        logits = h @ self._w2 + self._b2
        return logits.squeeze(0) if was_1d else logits

    def probabilities(self, activations: torch.Tensor) -> torch.Tensor:
        """Sigmoid of :meth:`score`."""
        return torch.sigmoid(self.score(activations))

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return all four learned tensors keyed for SafeTensors persistence."""
        return {
            "w1": self._w1,
            "b1": self._b1,
            "w2": self._w2,
            "b2": self._b2,
        }

    def _load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._w1 = state["w1"].to(torch.float32)
        self._b1 = state["b1"].to(torch.float32)
        self._w2 = state["w2"].to(torch.float32)
        self._b2 = state["b2"].to(torch.float32)
        self._hidden_size = int(self._w1.shape[1])
        self._l2 = float(self._metadata.extra.get("l2", 1e-3))

    @classmethod
    def _construct(cls, metadata: ProbeMetadata) -> MLPProbe:
        hidden_size = int(metadata.extra.get("hidden_size", 64))
        l2 = float(metadata.extra.get("l2", 1e-3))
        return cls(metadata=metadata, hidden_size=hidden_size, l2=l2)

    # --- internal ------------------------------------------------------------

    def _validate(self, tensor: torch.Tensor, name: str) -> None:
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] == 0:
            raise ValueError(f"{name} must have at least one row.")
        if tensor.shape[1] != self._metadata.hidden_dim:
            raise ValueError(
                f"{name} has hidden dim {tensor.shape[1]}, "
                f"metadata expects {self._metadata.hidden_dim}."
            )
