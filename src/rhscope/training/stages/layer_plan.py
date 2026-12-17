"""``LayerPlan`` stage: resolve candidate layers + pin the base-model name."""

from __future__ import annotations

from typing import ClassVar

from rhscope.training.layer_select import candidate_layers
from rhscope.training.pipeline import RunContext, Stage


class LayerPlan(Stage):
    """Resolve the candidate-layers list and pin the base-model string.

    Reads: ``cfg.layers``, ``cfg.base_model_name``, ``model.config``.
    Writes: ``candidate_layers``, ``base_model``.
    """

    name: ClassVar[str] = "layer_plan"

    def run(self, ctx: RunContext) -> None:
        num_hidden = int(ctx.model.config.num_hidden_layers)
        # Treat ``None`` the same as ``"auto"``: callers who leave the
        # layers field unset (passing ``None`` through an argparse /
        # config bridge) should land on the auto-selection path rather
        # than crashing with ``'NoneType' object is not iterable``.
        if ctx.cfg.layers is None or ctx.cfg.layers == "auto":
            resolved = candidate_layers(num_hidden)
        else:
            resolved = sorted(set(ctx.cfg.layers))
            for idx in resolved:
                if not 1 <= idx <= num_hidden:
                    raise ValueError(
                        f"Layer {idx} out of range for model with num_hidden_layers={num_hidden}."
                    )
        ctx.candidate_layers = resolved
        ctx.base_model = str(
            ctx.cfg.base_model_name or getattr(ctx.model.config, "name_or_path", "unknown")
        )
