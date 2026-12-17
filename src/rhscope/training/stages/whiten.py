"""``WhitenActivations``: optional per-feature standardization of activations.

Opt-in stage - NOT part of the default pipeline. Insert manually when the
probe family cares about per-dimension scale::

    from rhscope.training import ProbePipeline, WhitenActivations

    pipe = ProbePipeline.default().insert_after(
        "extract_acts",
        WhitenActivations(),
    )
"""

from __future__ import annotations

from typing import ClassVar

import torch

from rhscope.training.pipeline import RunContext, Stage


class WhitenActivations(Stage):
    """Per-feature standardization of pooled activations before probe fit.

    Fits per-layer mean + std on the training activations and applies
    the same affine transform to both train and val splits. Insert
    between ``extract_acts`` and ``fit_layers`` when the probe family
    cares about per-dimension scale (``LogisticProbe`` and
    ``MLPProbe`` do; ``DoMProbe`` is scale-invariant along its chosen
    direction).

    This is a lighter alternative to :class:`DoMProbe`'s
    ``whiten=True`` ZCA transform. The ZCA path is a within-class
    whitening fit *inside* the probe; this stage is a per-feature
    rescaling fit *outside* the probe, so it transfers across probe
    families.

    Args:
        eps: Floor on per-feature std to prevent divide-by-zero on
            dead features (features with constant value in train).
        fit_on: Which split provides the statistics. Only ``"train"``
            is supported - fitting on val would leak selection signal.

    Reads: ``train_acts``, ``val_acts``, ``candidate_layers``.
    Writes: ``train_acts``, ``val_acts`` (in-place replacement).

    Example::

        from rhscope.training import ProbePipeline, WhitenActivations

        pipe = ProbePipeline.default().insert_after(
            "extract_acts",
            WhitenActivations(),
        )
    """

    name: ClassVar[str] = "whiten_activations"

    def __init__(self, *, eps: float = 1e-6, fit_on: str = "train") -> None:
        if fit_on != "train":
            raise ValueError(
                f"WhitenActivations supports fit_on='train' only (got "
                f"{fit_on!r}); fitting whitening stats on val would leak "
                f"val information into the training distribution."
            )
        self._eps = float(eps)

    def run(self, ctx: RunContext) -> None:
        train_acts = ctx.require("train_acts")
        val_acts = ctx.require("val_acts")
        layers = ctx.require("candidate_layers")

        for layer in layers:
            train = train_acts[layer].to(torch.float32)
            val = val_acts[layer].to(torch.float32)
            mean = train.mean(dim=0)
            std = train.std(dim=0).clamp(min=self._eps)
            train_acts[layer] = (train - mean) / std
            val_acts[layer] = (val - mean) / std
