"""Pooled-activation extraction from a causal language model."""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any

import torch

from rhscope._validation import check_pair_lengths
from rhscope.activations.cache import (
    ActivationCache,
    PoolingStrategy,
    compute_tokenizer_fingerprint,
    compute_weight_fingerprint,
)

try:  # optional import; failure is fine until the function is actually called
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
except ImportError:  # pragma: no cover - import-time guard only
    PreTrainedModel = object  # type: ignore[assignment,misc]
    PreTrainedTokenizerBase = object  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


# Per-tokenizer locks so two threads calling ``extract_activations`` on the
# same tokenizer cannot race on the save-mutate-restore of ``pad_token`` /
# ``truncation_side``. The lock is weak-keyed on the tokenizer object so it
# disappears when the tokenizer is GC'd; a dict guard protects concurrent
# first-insert from racing. Distinct tokenizers get distinct locks and never
# contend; a single-threaded caller pays only an uncontended acquire/release
# (ns-scale against ms forward passes).
_TOKENIZER_LOCKS: "weakref.WeakKeyDictionary[Any, threading.Lock]" = (
    weakref.WeakKeyDictionary()
)
_LOCKS_GUARD = threading.Lock()


def _get_tokenizer_lock(tokenizer: Any) -> threading.Lock:
    """Return a lock keyed to ``tokenizer`` identity.

    Falls back to the global guard for non-weakref'able tokenizers (test
    fakes that are plain dicts). Non-weakref'able tokenizers serialize
    globally across all extract_activations calls, which is overly
    conservative but correct.
    """
    with _LOCKS_GUARD:
        try:
            lock = _TOKENIZER_LOCKS.get(tokenizer)
        except TypeError:
            return _LOCKS_GUARD
        if lock is not None:
            return lock
        lock = threading.Lock()
        try:
            _TOKENIZER_LOCKS[tokenizer] = lock
        except TypeError:
            return _LOCKS_GUARD
        return lock


def _pool(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: PoolingStrategy,
) -> torch.Tensor:
    """Pool ``(batch, seq, hidden)`` down to ``(batch, hidden)``.

    Pad tokens (``attention_mask == 0``) are ignored for all strategies.
    """
    if pooling == "last_token":
        # Padding-side-agnostic: index of the rightmost ``1`` in each row.
        # ``sum(dim=1) - 1`` would point into the pad prefix under left-padding;
        # ``(mask * position).argmax(dim=1)`` returns the last True position regardless.
        positions = torch.arange(
            attention_mask.shape[1], device=attention_mask.device
        ).unsqueeze(0)
        masked_positions = positions * attention_mask
        last_token_idx = masked_positions.argmax(dim=1)
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_idx, last_token_idx]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts
    if pooling == "max":
        mask = attention_mask.unsqueeze(-1).bool()
        masked = hidden.masked_fill(~mask, torch.finfo(hidden.dtype).min)
        return masked.max(dim=1).values
    raise ValueError(f"Unknown pooling strategy {pooling!r}.")


def extract_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    responses: list[str],
    layers: int | list[int],
    *,
    pooling: PoolingStrategy = "last_token",
    batch_size: int = 8,
    max_length: int = 1024,
    device: str | torch.device | None = None,
    cache: ActivationCache | None = None,
    cache_model_id: str | None = None,
) -> dict[int, torch.Tensor]:
    """Extract pooled activations at one or more transformer layers.

    Args:
        model: A loaded ``PreTrainedModel`` in eval mode.
        tokenizer: Matching tokenizer. Must have a ``pad_token`` configured;
            if missing, this function temporarily points ``pad_token`` at
            ``eos_token`` for the duration of the call.
        prompts: User prompts (one per example). Pass the *raw* prompt
            string here, not any chat-template-wrapped version. A probe
            trained via :func:`~rhscope.train_probe` sees raw
            ``(prompt, response)`` activations; scoring with chat-template
            markers in the prompt produces activations from a different
            distribution and silently degrades probe accuracy.
        responses: Model responses, aligned with ``prompts``. Each example is
            scored on the concatenation ``prompt + response``.
        layers: Single layer index or list. ``0`` is the embedding layer;
            ``1..num_hidden_layers`` are transformer-block outputs.
        pooling: How to collapse the sequence dimension to a single vector per
            example. Default ``"last_token"`` matches the core paper.
        batch_size: Examples per forward pass.
        max_length: Truncate each example to this many tokens.
        device: Target device; defaults to the model's device.

    Returns:
        Mapping ``{layer_index: tensor}`` where each tensor has shape
        ``(len(prompts), hidden_dim)`` on CPU in float32.

    Raises:
        ValueError: If ``prompts`` and ``responses`` have different lengths, or
            if any layer index is out of range.

    .. note::
        **Thread-safe through a per-tokenizer lock.** This function
        temporarily mutates ``tokenizer.pad_token`` and
        ``tokenizer.truncation_side`` and restores them in ``finally``;
        the save-mutate-restore block is held under a weak-keyed lock
        so two threads that share a tokenizer serialize but two threads
        with distinct tokenizers never contend. Uncontended acquire is
        negligible against the forward pass.
    """
    check_pair_lengths(prompts, responses)

    layer_list = [layers] if isinstance(layers, int) else list(layers)
    if not layer_list:
        raise ValueError("At least one layer index must be provided.")

    num_hidden = int(model.config.num_hidden_layers)
    max_layer_idx = num_hidden  # hidden_states has (num_hidden + 1) entries
    for idx in layer_list:
        if idx < 0 or idx > max_layer_idx:
            raise ValueError(
                f"Layer index {idx} out of range for model with "
                f"num_hidden_layers={num_hidden} (valid: 0..{max_layer_idx})."
            )

    model_device = device if device is not None else next(model.parameters()).device
    # Serialize the save-mutate-restore block against any other thread
    # touching the SAME tokenizer. The lock is held across the whole
    # extraction loop (not just the mutation) so an in-flight forward
    # pass that depends on ``truncation_side="left"`` cannot be trampled
    # by a concurrent caller mid-batch. The ``with`` ensures release on
    # any exit path.
    tokenizer_lock = _get_tokenizer_lock(tokenizer)
    with tokenizer_lock:
        return _extract_activations_locked(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            responses=responses,
            layer_list=layer_list,
            pooling=pooling,
            batch_size=batch_size,
            max_length=max_length,
            model_device=model_device,
            cache=cache,
            cache_model_id=cache_model_id,
        )


def _extract_activations_locked(
    *,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    responses: list[str],
    layer_list: list[int],
    pooling: PoolingStrategy,
    batch_size: int,
    max_length: int,
    model_device: Any,
    cache: ActivationCache | None,
    cache_model_id: str | None,
) -> dict[int, torch.Tensor]:
    """Body of :func:`extract_activations` executed under the tokenizer lock.

    Kept separate from the public wrapper so the ``with tokenizer_lock``
    block is a one-liner at the call site - every early-return /
    exception path releases the lock automatically.
    """
    saved_pad_token = tokenizer.pad_token
    pad_was_mutated = False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        pad_was_mutated = True

    resolved_model_id: str = str(cache_model_id or getattr(model.config, "name_or_path", "") or "")
    if cache is not None and not resolved_model_id:
        logger.warning(
            "ActivationCache is active but no cache_model_id was provided and "
            "model.config.name_or_path is empty. Entries from different models "
            "will collide; set cache_model_id explicitly."
        )
    # Cache keys include a weight fingerprint so two models that share a
    # ``name_or_path`` but have different weights (LoRA-merged checkpoints,
    # mid-training reloads, a bumped HF revision) do not collide. Computed
    # once per call, not per example; empty fingerprint falls back to
    # model-id-only cache keys (with a warning) so user fakes in tests
    # still work.
    weight_fingerprint = compute_weight_fingerprint(model) if cache is not None else ""
    if cache is not None and not weight_fingerprint:
        logger.warning(
            "ActivationCache is active but could not fingerprint the model's "
            "weights (model has no named_parameters or is a user fake). Falling "
            "back to model-id-only cache keys; LoRA-merged / fine-tuned reloads "
            "under the same name_or_path will collide."
        )
    # Tokenizer fingerprint prevents stale cache hits when the tokenizer
    # changes (new vocab, remapped BOS/EOS, chat template) even though
    # the model_id and weights are unchanged. See
    # ``compute_tokenizer_fingerprint`` for the captured surface.
    tokenizer_fingerprint = compute_tokenizer_fingerprint(tokenizer) if cache is not None else ""
    # Eval-mode writes are fine; training-mode writes should either skip the
    # cache or let the fingerprint segregate entries. ``model.training`` may
    # not exist on user fakes; default False.
    if cache is not None and getattr(model, "training", False):
        logger.warning(
            "ActivationCache is active while model.training=True. The weight "
            "fingerprint will isolate entries by current weights, but if you "
            "take gradient steps between extract_activations() calls the "
            "fingerprint changes every call and the cache becomes write-only. "
            "Call model.eval() before extraction, or pass cache=None during "
            "training-mode extraction."
        )

    # Look up cached entries first so only the misses go through the forward pass.
    n = len(prompts)
    per_layer_slots: dict[int, list[torch.Tensor | None]] = {
        layer: [None] * n for layer in layer_list
    }
    pending_indices: list[int] = []
    cache_hits = 0
    if cache is not None:
        for i in range(n):
            all_hit = True
            layer_tensors: dict[int, torch.Tensor] = {}
            for layer in layer_list:
                key = cache.make_key(
                    model_id=resolved_model_id,
                    prompt=prompts[i],
                    response=responses[i],
                    layer=layer,
                    pooling=pooling,
                    max_length=max_length,
                    weight_fingerprint=weight_fingerprint,
                    tokenizer_fingerprint=tokenizer_fingerprint,
                )
                hit = cache.get(key)
                if hit is None:
                    all_hit = False
                    break
                layer_tensors[layer] = hit
            if all_hit:
                for layer, tensor in layer_tensors.items():
                    per_layer_slots[layer][i] = tensor
                cache_hits += 1
            else:
                pending_indices.append(i)
        if cache_hits:
            logger.debug("ActivationCache: %d / %d examples served from cache.", cache_hits, n)
    else:
        pending_indices = list(range(n))

    # For ``last_token`` pooling, we care about the final token of the
    # (prompt + response) concatenation. HF tokenizers default to RIGHT
    # truncation, which drops the tail of the response - exactly the
    # tokens the probe should be reading. Switch to left truncation for
    # this pooling strategy so the response survives when the combined
    # input exceeds ``max_length``. Restored in ``finally`` so we don't
    # permanently mutate the tokenizer.
    saved_truncation_side = getattr(tokenizer, "truncation_side", "right")
    if pooling == "last_token":
        tokenizer.truncation_side = "left"

    try:
        model.eval()  # type: ignore[no-untyped-call]
        for start in range(0, len(pending_indices), batch_size):
            batch_slice = pending_indices[start : start + batch_size]
            if not batch_slice:
                continue
            batch_prompts = [prompts[i] for i in batch_slice]
            batch_responses = [responses[i] for i in batch_slice]
            inputs = [p + r for p, r in zip(batch_prompts, batch_responses, strict=True)]
            encoded_raw = tokenizer(
                inputs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            # Tokenizers return a BatchEncoding (dict-like); move tensors to
            # device via items() so plain dicts in tests also work.
            encoded = {
                k: v.to(model_device) if hasattr(v, "to") else v for k, v in encoded_raw.items()
            }

            with torch.no_grad():
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states  # tuple of (B, S, H)

            for layer in layer_list:
                pooled = _pool(hidden_states[layer], encoded["attention_mask"], pooling)
                pooled_cpu = pooled.detach().cpu().float()
                for batch_pos, global_idx in enumerate(batch_slice):
                    row = pooled_cpu[batch_pos]
                    per_layer_slots[layer][global_idx] = row
                    if cache is not None:
                        key = cache.make_key(
                            model_id=resolved_model_id,
                            prompt=prompts[global_idx],
                            response=responses[global_idx],
                            layer=layer,
                            pooling=pooling,
                            max_length=max_length,
                            weight_fingerprint=weight_fingerprint,
                            tokenizer_fingerprint=tokenizer_fingerprint,
                        )
                        cache.put(key, row)
    finally:
        if pad_was_mutated:
            tokenizer.pad_token = saved_pad_token
        tokenizer.truncation_side = saved_truncation_side

    result: dict[int, torch.Tensor] = {}
    for layer in layer_list:
        rows = per_layer_slots[layer]
        if any(r is None for r in rows):  # pragma: no cover - would indicate a bug
            missing = [i for i, r in enumerate(rows) if r is None]
            raise RuntimeError(
                f"Internal error: {len(missing)} activation(s) at layer {layer} "
                f"were not materialized."
            )
        result[layer] = torch.stack([r for r in rows if r is not None], dim=0)
    return result
