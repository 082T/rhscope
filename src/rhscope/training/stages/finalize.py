"""``Finalize`` stage: hash dataset, mint authoritative metadata, assemble result."""

from __future__ import annotations

from typing import ClassVar

from rhscope.training.data import hash_examples
from rhscope.training.pipeline import RunContext, Stage, TrainProbeResult
from rhscope.training.stages._helpers import build_metadata


class Finalize(Stage):
    """Hash the dataset, build the authoritative metadata, assemble the result.

    Reads: ``examples``, ``train_examples``, ``best_trial``, ``best_probe``,
    ``trials``, ``base_model``, ``hidden_dim``, ``cfg``, ``eval_auroc``,
    ``eval_examples``.
    Writes: ``training_data_hash``, ``result``.

    Uses :meth:`Probe.with_metadata` to swap the probe's provisional
    metadata for the authoritative one - no private-attr patching.
    """

    name: ClassVar[str] = "finalize"

    def run(self, ctx: RunContext) -> None:
        best_trial = ctx.require("best_trial")
        best_probe = ctx.require("best_probe")
        trials = ctx.require("trials")
        base_model = ctx.require("base_model")
        hidden_dim = ctx.require("hidden_dim")
        train_examples = ctx.require("train_examples")

        from rhscope import __version__ as _rhscope_version
        from rhscope.activations import (
            compute_tokenizer_fingerprint,
            compute_weight_fingerprint,
        )

        data_hash = hash_examples(ctx.examples)
        # Best-effort provenance fingerprints; fakes return "" and build_metadata skips empty values.
        try:
            model_fp = compute_weight_fingerprint(ctx.model)
        except Exception:  # defensive against user fakes
            model_fp = ""
        try:
            tokenizer_fp = compute_tokenizer_fingerprint(ctx.tokenizer)
        except Exception:
            tokenizer_fp = ""
        model_config = getattr(ctx.model, "config", None)
        base_revision = getattr(model_config, "revision", None) if model_config else None

        eval_count = (
            len(ctx.eval_examples) if ctx.eval_examples is not None else None
        )
        final_meta = build_metadata(
            base_model=base_model,
            layer=best_trial.layer,
            pooling=ctx.cfg.pooling,
            probe_type=ctx.cfg.probe_type,
            category=ctx.cfg.category,
            hidden_dim=hidden_dim,
            val_auroc=best_trial.val_auroc,
            eval_auroc=ctx.eval_auroc,
            train_examples=len(train_examples),
            training_data_hash=data_hash,
            rhscope_version=_rhscope_version,
            probe_kwargs=ctx.cfg.probe_kwargs,
            model_fingerprint=model_fp,
            tokenizer_fingerprint=tokenizer_fp,
            base_model_revision=base_revision,
        )
        final_probe = best_probe.with_metadata(final_meta)

        ctx.training_data_hash = data_hash
        ctx.result = TrainProbeResult(
            probe=final_probe,
            trials=trials,
            best_trial=best_trial,
            training_data_hash=data_hash,
            eval_auroc=ctx.eval_auroc,
            eval_examples_count=eval_count,
        )
