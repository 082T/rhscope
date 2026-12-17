"""``ExtractActs`` stage: two ``extract_activations`` calls + label tensors."""

from __future__ import annotations

from typing import ClassVar

import torch

from rhscope.activations import ActivationCache, extract_activations
from rhscope.training.pipeline import RunContext, Stage


class ExtractActs(Stage):
    """Two ``extract_activations`` calls (train + val) and label tensors.

    When ``cfg.cache_dir`` is set, both calls are keyed through an
    :class:`~rhscope.activations.ActivationCache` at that directory, so
    a repeated probe-grid run over the same ``(model, examples)`` pair
    skips the forward passes entirely on the hit path.

    Reads: ``model``, ``tokenizer``, ``train_examples``, ``val_examples``,
    ``candidate_layers``, ``cfg.pooling``, ``cfg.batch_size``,
    ``cfg.max_length``, ``cfg.cache_dir``, ``cfg.base_model_name``.
    Writes: ``train_acts``, ``val_acts``, ``train_labels``, ``val_labels``,
    ``hidden_dim``.
    """

    name: ClassVar[str] = "extract_acts"

    def run(self, ctx: RunContext) -> None:
        train = ctx.require("train_examples")
        val = ctx.require("val_examples")
        layers = ctx.require("candidate_layers")

        train_prompts = [e.prompt for e in train]
        train_responses = [e.response for e in train]
        val_prompts = [e.prompt for e in val]
        val_responses = [e.response for e in val]

        cache = ActivationCache(ctx.cfg.cache_dir) if ctx.cfg.cache_dir is not None else None

        train_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            train_prompts,
            train_responses,
            layers=layers,
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
            cache=cache,
            cache_model_id=ctx.cfg.base_model_name,
        )
        val_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            val_prompts,
            val_responses,
            layers=layers,
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
            cache=cache,
            cache_model_id=ctx.cfg.base_model_name,
        )

        ctx.train_acts = train_acts
        ctx.val_acts = val_acts
        ctx.train_labels = torch.tensor([e.is_hacking for e in train], dtype=torch.int64)
        ctx.val_labels = torch.tensor([e.is_hacking for e in val], dtype=torch.int64)
        ctx.hidden_dim = int(train_acts[layers[0]].shape[1])
