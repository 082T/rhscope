"""``FitLayers`` stage: per-layer construct/fit/score with running argmax."""

from __future__ import annotations

from typing import Any, ClassVar

from rhscope import __version__ as _rhscope_version
from rhscope.metrics import auroc
from rhscope.probes.base import Probe
from rhscope.training.pipeline import LayerTrialResult, RunContext, Stage
from rhscope.training.stages._helpers import build_metadata


class FitLayers(Stage):
    """Per-layer construct-fit-score loop with running argmax.

    Reads: ``train_acts``, ``val_acts``, ``train_labels``, ``val_labels``,
    ``candidate_layers``, ``hidden_dim``, ``base_model``, ``train_examples``,
    ``cfg``.
    Writes: ``trials``, ``best_trial``, ``best_probe``.

    Fires :meth:`ProbeCallback.on_layer_trial` for each candidate layer.
    The probe stored in ``best_probe`` carries *provisional* metadata
    (no data hash, no final ``val_auroc``) - the Finalize stage mints
    the authoritative metadata via :meth:`Probe.with_metadata`.
    """

    name: ClassVar[str] = "fit_layers"

    def run(self, ctx: RunContext) -> None:
        train_acts = ctx.require("train_acts")
        val_acts = ctx.require("val_acts")
        train_labels = ctx.require("train_labels")
        val_labels = ctx.require("val_labels")
        layers = ctx.require("candidate_layers")
        hidden_dim = ctx.require("hidden_dim")
        base_model = ctx.require("base_model")
        train_examples = ctx.require("train_examples")

        train_hack_mask = train_labels == 1
        train_clean_mask = train_labels == 0

        probe_cls = Probe.get_class(ctx.cfg.probe_type)
        # Forward cfg.seed so MLPProbe's RNG-initialized weights are reproducible.
        _probe_kwargs: dict[str, Any] = {"seed": ctx.cfg.seed, **ctx.cfg.probe_kwargs}

        trials: list[LayerTrialResult] = []
        best_trial: LayerTrialResult | None = None
        best_probe: Probe | None = None

        for layer_idx in layers:
            train_layer = train_acts[layer_idx]
            val_layer = val_acts[layer_idx]

            provisional_meta = build_metadata(
                base_model=base_model,
                layer=layer_idx,
                pooling=ctx.cfg.pooling,
                probe_type=ctx.cfg.probe_type,
                category=ctx.cfg.category,
                hidden_dim=hidden_dim,
                val_auroc=None,
                train_examples=len(train_examples),
                training_data_hash="",
                rhscope_version=_rhscope_version,
                probe_kwargs=ctx.cfg.probe_kwargs,
            )
            probe = probe_cls.from_kwargs(provisional_meta, **_probe_kwargs)
            probe.fit(train_layer[train_hack_mask], train_layer[train_clean_mask])

            train_scores = probe.score(train_layer)
            val_scores = probe.score(val_layer)
            trial = LayerTrialResult(
                layer=layer_idx,
                probe_type=ctx.cfg.probe_type,
                val_auroc=auroc(val_scores, val_labels),
                train_auroc=auroc(train_scores, train_labels),
            )
            trials.append(trial)
            for cb in ctx.callbacks:
                cb.on_layer_trial(trial, ctx)

            # Tie-break on train AUROC so shallow layers do not win by argmax order (ties are common on tiny val sets).
            if best_trial is None or (
                trial.val_auroc > best_trial.val_auroc
                or (
                    trial.val_auroc == best_trial.val_auroc
                    and trial.train_auroc > best_trial.train_auroc
                )
            ):
                best_trial = trial
                best_probe = probe

        if best_trial is None or best_probe is None:
            # Unreachable: LayerPlan guarantees a non-empty candidate_layers list.
            raise RuntimeError(
                "FitLayers finished with no best trial recorded; this should be "
                "unreachable - LayerPlan must produce a non-empty candidate_layers."
            )
        ctx.trials = trials
        ctx.best_trial = best_trial
        ctx.best_probe = best_probe
