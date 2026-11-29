"""Probe training orchestration.

``train_probe`` ties together activation extraction, layer-candidate
selection, probe fitting, and layer selection via validation AUROC.

The model and tokenizer are passed in already loaded so the caller controls
device placement and dtype. For a convenience loader keyed off a model name,
see ``rhscope.training.trainer.load_model_for_probing``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from rhscope.activations import PoolingStrategy, extract_activations
from rhscope.metadata import ProbeMetadata
from rhscope.metrics import auroc
from rhscope.probes.base import Probe
from rhscope.probes.dom import DoMProbe
from rhscope.probes.logistic import LogisticProbe
from rhscope.training.data import HackExample, hash_examples, split_hack_clean, train_val_split
from rhscope.training.layer_select import candidate_layers

ProbeType = Literal["dom", "logistic", "mlp"]


@dataclass(frozen=True)
class LayerTrialResult:
    """Result of fitting a probe at a single candidate layer.

    Attributes:
        layer: Hidden-state layer index.
        probe_type: Probe type trained (``"dom"`` or ``"logistic"``).
        val_auroc: Validation AUROC.
        train_auroc: Training AUROC (useful for diagnosing overfit).
    """

    layer: int
    probe_type: str
    val_auroc: float
    train_auroc: float


@dataclass
class TrainProbeResult:
    """Return value of ``train_probe``.

    Attributes:
        probe: The trained probe (best layer, re-fit on train+val).
        trials: Per-(layer, probe_type) AUROC summary across all candidates.
        best_trial: The winning trial (highest val AUROC).
    """

    probe: Probe
    trials: list[LayerTrialResult]
    best_trial: LayerTrialResult
    training_data_hash: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _make_probe(probe_type: ProbeType, metadata: ProbeMetadata, **kwargs: Any) -> Probe:
    if probe_type == "dom":
        return DoMProbe(metadata=metadata, whiten=bool(kwargs.get("whiten", False)))
    if probe_type == "logistic":
        return LogisticProbe(
            metadata=metadata,
            l2=float(kwargs.get("l2", 1.0)),
            max_iter=int(kwargs.get("max_iter", 200)),
        )
    if probe_type == "mlp":
        from rhscope.probes.mlp import MLPProbe

        return MLPProbe(
            metadata=metadata,
            hidden_size=int(kwargs.get("hidden_size", 64)),
            l2=float(kwargs.get("l2", 1e-3)),
            lr=float(kwargs.get("lr", 1e-3)),
            max_epochs=int(kwargs.get("max_epochs", 200)),
            patience=int(kwargs.get("patience", 15)),
        )
    raise ValueError(f"Unknown probe_type {probe_type!r}.")


def _build_metadata(
    *,
    base_model: str,
    layer: int,
    pooling: PoolingStrategy,
    probe_type: ProbeType,
    category: str,
    hidden_dim: int,
    val_auroc: float | None,
    train_examples: int | None,
    training_data_hash: str,
    rhscope_version: str,
    probe_kwargs: dict[str, Any] | None = None,
) -> ProbeMetadata:
    extra: dict[str, Any] = {}
    if probe_kwargs:
        extra.update(probe_kwargs)
    return ProbeMetadata(
        base_model=base_model,
        layer=layer,
        pooling=pooling,
        probe_type=probe_type,
        category=category,
        hidden_dim=hidden_dim,
        val_auroc=val_auroc,
        train_examples=train_examples,
        training_data_hash=training_data_hash,
        rhscope_version=rhscope_version,
        extra=extra,
    )


def train_probe(
    model: Any,
    tokenizer: Any,
    examples: list[HackExample],
    *,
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
) -> TrainProbeResult:
    """Train a reward-hacking probe over labeled examples.

    The procedure:
        1. Split ``examples`` stratified into train and validation.
        2. Extract pooled activations at every candidate layer in a single
           forward pass per example.
        3. For each candidate layer, fit a probe of ``probe_type`` on train
           activations and score validation activations.
        4. Select the layer with highest validation AUROC. Re-fit on
           train + validation activations at that layer and return.

    Args:
        model: A loaded Hugging Face causal LM.
        tokenizer: Matching tokenizer.
        examples: Labeled examples. Must contain at least one of each class.
        probe_type: ``"dom"`` or ``"logistic"``.
        layers: Explicit list of layer indices, or ``"auto"`` to use
            ``candidate_layers(model.config.num_hidden_layers)``.
        pooling: Pooling strategy over the sequence dimension.
        category: Category label stored in the probe's metadata (e.g.
            ``"code_shortcut"`` or ``"general"``).
        base_model_name: Hugging Face model ID for metadata; defaults to
            ``model.config.name_or_path``.
        val_fraction: Fraction of examples held out for layer selection.
        batch_size: Batch size for activation extraction.
        max_length: Token truncation length for activation extraction.
        seed: RNG seed for the train/val split.
        probe_kwargs: Per-probe-type keyword arguments (e.g. ``{"l2": 0.5}``
            for logistic, ``{"whiten": True}`` for DoM).

    Returns:
        ``TrainProbeResult`` with the fitted probe, all trial metrics, and the
        winning trial. The probe's ``metadata.val_auroc`` is populated with
        the best trial's validation AUROC.

    Raises:
        ValueError: If inputs are invalid (empty, single-class, bad layer, …).
    """
    if not examples:
        raise ValueError("Must provide at least one example.")

    hack_all, clean_all = split_hack_clean(examples)
    if not hack_all or not clean_all:
        raise ValueError(
            f"Both classes must be represented; got {len(hack_all)} hack and "
            f"{len(clean_all)} clean examples."
        )

    train_examples, val_examples = train_val_split(
        examples, val_fraction=val_fraction, seed=seed, stratify=True
    )
    train_hack, train_clean = split_hack_clean(train_examples)
    val_hack, val_clean = split_hack_clean(val_examples)
    if not train_hack or not train_clean or not val_hack or not val_clean:
        raise ValueError(
            "After the train/val split, one of train/val lost an entire class. "
            "Provide more examples or increase val_fraction."
        )

    num_hidden_layers = int(model.config.num_hidden_layers)
    if layers == "auto":
        candidate_list = candidate_layers(num_hidden_layers)
    else:
        candidate_list = sorted(set(layers))
        for layer_idx in candidate_list:
            if not 1 <= layer_idx <= num_hidden_layers:
                raise ValueError(
                    f"Layer {layer_idx} out of range for model with "
                    f"num_hidden_layers={num_hidden_layers}."
                )

    train_prompts = [e.prompt for e in train_examples]
    train_responses = [e.response for e in train_examples]
    train_labels = torch.tensor([e.is_hacking for e in train_examples], dtype=torch.int64)
    val_prompts = [e.prompt for e in val_examples]
    val_responses = [e.response for e in val_examples]
    val_labels = torch.tensor([e.is_hacking for e in val_examples], dtype=torch.int64)

    train_acts = extract_activations(
        model,
        tokenizer,
        train_prompts,
        train_responses,
        layers=candidate_list,
        pooling=pooling,
        batch_size=batch_size,
        max_length=max_length,
    )
    val_acts = extract_activations(
        model,
        tokenizer,
        val_prompts,
        val_responses,
        layers=candidate_list,
        pooling=pooling,
        batch_size=batch_size,
        max_length=max_length,
    )

    hidden_dim = int(train_acts[candidate_list[0]].shape[1])
    base_model = str(base_model_name or getattr(model.config, "name_or_path", "unknown"))

    trials: list[LayerTrialResult] = []
    best_trial: LayerTrialResult | None = None
    best_probe: Probe | None = None

    train_hack_mask = train_labels == 1
    train_clean_mask = train_labels == 0

    for layer_idx in candidate_list:
        train_layer = train_acts[layer_idx]
        val_layer = val_acts[layer_idx]

        provisional_meta = _build_metadata(
            base_model=base_model,
            layer=layer_idx,
            pooling=pooling,
            probe_type=probe_type,
            category=category,
            hidden_dim=hidden_dim,
            val_auroc=None,
            train_examples=len(train_examples),
            training_data_hash="",
            rhscope_version=_rhscope_version(),
            probe_kwargs=probe_kwargs,
        )
        probe = _make_probe(probe_type, provisional_meta, **(probe_kwargs or {}))
        probe.fit(train_layer[train_hack_mask], train_layer[train_clean_mask])

        train_scores = probe.score(train_layer)
        val_scores = probe.score(val_layer)
        train_auroc = auroc(train_scores, train_labels)
        val_auroc = auroc(val_scores, val_labels)
        trial = LayerTrialResult(
            layer=layer_idx,
            probe_type=probe_type,
            val_auroc=val_auroc,
            train_auroc=train_auroc,
        )
        trials.append(trial)
        if best_trial is None or trial.val_auroc > best_trial.val_auroc:
            best_trial = trial
            best_probe = probe

    assert best_trial is not None and best_probe is not None

    # Re-fit the winning probe on train + val activations at the best layer.
    all_acts = torch.cat([train_acts[best_trial.layer], val_acts[best_trial.layer]], dim=0)
    all_labels = torch.cat([train_labels, val_labels], dim=0)
    data_hash = hash_examples(examples)
    final_meta = _build_metadata(
        base_model=base_model,
        layer=best_trial.layer,
        pooling=pooling,
        probe_type=probe_type,
        category=category,
        hidden_dim=hidden_dim,
        val_auroc=best_trial.val_auroc,
        train_examples=len(examples),
        training_data_hash=data_hash,
        rhscope_version=_rhscope_version(),
        probe_kwargs=probe_kwargs,
    )
    final_probe = _make_probe(probe_type, final_meta, **(probe_kwargs or {}))
    final_probe.fit(all_acts[all_labels == 1], all_acts[all_labels == 0])

    return TrainProbeResult(
        probe=final_probe,
        trials=trials,
        best_trial=best_trial,
        training_data_hash=data_hash,
    )


def _rhscope_version() -> str:
    from rhscope import __version__

    return __version__


def load_model_for_probing(
    model_name_or_path: str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Convenience loader used by the CLI and ``train_probe`` callers.

    Imports Transformers lazily so that it is only required when a model is
    actually being probed.

    Args:
        model_name_or_path: Hugging Face model ID or local path.
        device: Where to place the model (defaults to ``"cuda"`` if available,
            else CPU).
        dtype: Torch dtype for the model weights.
        trust_remote_code: Forwarded to ``AutoModelForCausalLM.from_pretrained``.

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
