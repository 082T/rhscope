"""Probe training entry point.

:func:`train_probe` is the ergonomic one-call surface over
:class:`~rhscope.training.pipeline.ProbePipeline`'s default
five-stage pipeline. For custom stage composition
(whitening, feature selection, bandit layer picks) use the pipeline
directly::

    from rhscope.training import ProbePipeline, TrainProbeConfig

    pipeline = ProbePipeline.default().insert_after(
        "extract_acts", MyWhitener()
    )
    result = pipeline.run(model, tokenizer, examples, cfg=TrainProbeConfig(...))

The model and tokenizer are passed in already loaded so the caller
controls device placement and dtype. For a convenience loader keyed
off a model name, see :func:`load_model_for_probing`.
"""

from __future__ import annotations

from typing import Any, Literal

import torch

from rhscope.activations import PoolingStrategy
from rhscope.training.data import HackExample
from rhscope.training.pipeline import (
    LayerTrialResult,
    ProbePipeline,
    ProbeType,
    TrainProbeConfig,
    TrainProbeResult,
)

__all__ = [
    "LayerTrialResult",
    "ProbeType",
    "TrainProbeResult",
    "load_model_for_probing",
    "train_probe",
]


def train_probe(
    model: Any,
    tokenizer: Any,
    examples: list[HackExample] | None = None,
    *,
    train_examples: list[HackExample] | None = None,
    val_examples: list[HackExample] | None = None,
    eval_examples: list[HackExample] | None = None,
    probe_type: ProbeType = "dom",
    layers: list[int] | Literal["auto"] = "auto",
    pooling: PoolingStrategy = "last_token",
    category: str = "general",
    base_model_name: str | None = None,
    val_fraction: float = 0.2,
    batch_size: int = 8,
    max_length: int = 1024,
    seed: int = 0,
    probe_kwargs: dict[str, Any] | None = None,
    split_group_key: str | None = "prompt",
) -> TrainProbeResult:
    """Train a reward-hacking probe over labeled examples.

    Thin wrapper around :meth:`ProbePipeline.default().run
    <rhscope.training.pipeline.ProbePipeline.run>`. The pipeline runs
    six stages in order:

        1. ``split_data`` - stratified train/val split (auto-split
           path) or validation of a caller-supplied split (pre-split
           path).
        2. ``layer_plan`` - resolve ``layers="auto"`` to concrete indices.
        3. ``extract_acts`` - two forward passes over the candidate
           layers (train + val) and label tensors.
        4. ``fit_layers`` - construct + fit + score a probe per layer,
           running argmax selection by val AUROC.
        5. ``score_eval`` - score the winning probe on
           ``eval_examples`` (one extra forward pass over the eval set
           at the winning layer) and record ``eval_auroc`` on the
           metadata. No-op when ``eval_examples`` is ``None``.
        6. ``finalize`` - hash the dataset, build the authoritative
           metadata, re-attach it to the winning probe.

    Three input modes:

    - **Auto-split** (default, backwards-compatible): pass ``examples``
      only. Internally split at ``val_fraction`` with grouping by
      ``split_group_key``.
    - **Pre-split**: pass ``train_examples`` and ``val_examples``,
      omit ``examples``. The library uses them as-is;
      ``val_fraction`` and ``split_group_key`` are ignored.
    - **Held-out eval** (orthogonal): add ``eval_examples``. The
      winning probe is scored on it exactly once and the result is
      stored as ``probe.metadata.eval_auroc`` and
      ``TrainProbeResult.eval_auroc``. Eval examples influence neither
      training nor layer selection.

    The returned probe is fit on the train split only, so
    ``probe.metadata.val_auroc`` honestly describes the persisted
    weights. ``probe.metadata.eval_auroc`` (when present) is scored on
    data the probe has never touched.

    Args:
        model: A loaded Hugging Face causal LM.
        tokenizer: Matching tokenizer.
        examples: Labeled examples for the auto-split path. Must
            contain at least one of each class. Mutually exclusive with
            ``(train_examples, val_examples)``.
        train_examples: Caller-supplied training split (pre-split path).
            Must be passed together with ``val_examples``.
        val_examples: Caller-supplied layer-selection split (pre-split
            path). Must be passed together with ``train_examples``.
        eval_examples: Optional held-out eval set. The winning probe is
            scored on it after training; result lands on
            ``probe.metadata.eval_auroc``.
        probe_type: One of the registered probe types (``"dom"``,
            ``"logistic"``, ``"mlp"`` ship with the library).
        layers: Explicit list of layer indices, or ``"auto"`` to use
            :func:`~rhscope.training.layer_select.candidate_layers`.
        pooling: Pooling strategy over the sequence dimension.
        category: Category label stored in the probe's metadata
            (e.g. ``"code_shortcut"``, ``"general"``).
        base_model_name: Hugging Face model ID for metadata; defaults
            to ``model.config.name_or_path``.
        val_fraction: Fraction of examples held out for layer selection.
            Ignored on the pre-split path.
        batch_size: Batch size for activation extraction.
        max_length: Token truncation length.
        seed: RNG seed for the train/val split and reproducible probe
            construction.
        probe_kwargs: Per-probe-type keyword arguments
            (``{"l2": 0.5}`` for logistic, ``{"whiten": True}`` for
            DoM, ``{"hidden_size": 128}`` for MLP). Filtered against
            each probe's ``__init__`` signature, so the same dict can
            be reused across ``probe_type`` values.
        split_group_key: Passed to
            :func:`~rhscope.training.data.train_val_split`. Defaults to
            ``"prompt"`` so a prompt's responses cannot straddle the
            train/val boundary; set to ``None`` for the pre-0.1.4
            row-wise split. Ignored on the pre-split path.

    Returns:
        :class:`TrainProbeResult` with the fitted probe, every trial's
        AUROCs, the winning trial, and (when applicable) the held-out
        eval AUROC.

    Raises:
        ValueError: If inputs are invalid (empty, single-class,
            out-of-range layer, or input-mode violations such as
            passing both ``examples`` and ``train_examples``).
    """
    cfg = TrainProbeConfig(
        probe_type=probe_type,
        layers=layers,
        pooling=pooling,
        category=category,
        base_model_name=base_model_name,
        val_fraction=val_fraction,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        probe_kwargs=dict(probe_kwargs or {}),
        split_group_key=split_group_key,
    )
    return ProbePipeline.default().run(
        model,
        tokenizer,
        examples,
        train_examples=train_examples,
        val_examples=val_examples,
        eval_examples=eval_examples,
        cfg=cfg,
    )


def load_model_for_probing(
    model_name_or_path: str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Convenience loader used by the CLI and ``train_probe`` callers.

    Imports Transformers lazily so that it is only required when a
    model is actually being probed.

    Args:
        model_name_or_path: Hugging Face model ID or local path.
        device: Where to place the model (defaults to ``"cuda"`` if
            available, else CPU).
        dtype: Torch dtype for the model weights.
        trust_remote_code: Forwarded to
            ``AutoModelForCausalLM.from_pretrained``.

    Returns:
        A ``(model, tokenizer)`` pair.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target_device: torch.device
    if device is None:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        target_device = torch.device(device)
    else:
        target_device = device

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    model.to(target_device)  # type: ignore[arg-type]
    model.eval()  # type: ignore[no-untyped-call]
    return model, tokenizer
