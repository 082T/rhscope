"""``ScoreEval`` stage: optional held-out eval scoring after layer selection."""

from __future__ import annotations

from typing import ClassVar

import torch

from rhscope.activations import ActivationCache, extract_activations
from rhscope.metrics import auroc
from rhscope.training.data import split_hack_clean
from rhscope.training.pipeline import RunContext, Stage


class ScoreEval(Stage):
    """Score the winning probe on a held-out eval set. No-op without one.

    Runs after :class:`FitLayers` so it knows which layer won, and
    *before* :class:`Finalize` so the computed ``eval_auroc`` lands on
    the final metadata. When ``ctx.eval_examples`` is ``None`` this
    stage is a zero-cost no-op - it is safe to leave in the default
    pipeline.

    Extracts activations for the winning layer only (one extra forward
    pass over the eval set), so the cost is proportional to the eval
    set size and independent of the candidate-layers list.

    Reads: ``eval_examples``, ``best_trial``, ``best_probe``, ``model``,
    ``tokenizer``, ``cfg.pooling``, ``cfg.batch_size``, ``cfg.max_length``.
    Writes: ``eval_acts``, ``eval_labels``, ``eval_auroc``.
    """

    name: ClassVar[str] = "score_eval"

    def run(self, ctx: RunContext) -> None:
        if ctx.eval_examples is None:
            return
        if not ctx.eval_examples:
            raise ValueError("eval_examples must be non-empty if provided.")
        best_trial = ctx.require("best_trial")
        best_probe = ctx.require("best_probe")

        eval_hack, eval_clean = split_hack_clean(ctx.eval_examples)
        if not eval_hack or not eval_clean:
            raise ValueError(
                f"eval_examples must contain both classes for a meaningful "
                f"AUROC; got {len(eval_hack)} hack and {len(eval_clean)} clean."
            )

        best_layer = best_trial.layer
        prompts = [e.prompt for e in ctx.eval_examples]
        responses = [e.response for e in ctx.eval_examples]
        cache = ActivationCache(ctx.cfg.cache_dir) if ctx.cfg.cache_dir is not None else None
        eval_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            prompts,
            responses,
            layers=[best_layer],
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
            cache=cache,
            cache_model_id=ctx.cfg.base_model_name,
        )
        eval_labels = torch.tensor(
            [e.is_hacking for e in ctx.eval_examples], dtype=torch.int64
        )
        eval_scores = best_probe.score(eval_acts[best_layer])
        ctx.eval_acts = eval_acts
        ctx.eval_labels = eval_labels
        ctx.eval_auroc = float(auroc(eval_scores, eval_labels))
