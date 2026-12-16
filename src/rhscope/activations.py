"""Activation extraction from causal language models.

The primary entry point is ``extract_activations``: given a Hugging Face causal
LM and a list of ``(prompt, response)`` pairs, it returns the pooled
activations at one or more transformer layers.

Layer indexing follows Hugging Face convention: ``hidden_states[k]`` where
``k = 0`` is the token embeddings and ``k = 1..num_hidden_layers`` are the
outputs of each transformer block. Probing at ``k = 0`` is rarely useful; the
``candidate_layers`` helper in ``rhscope.training.layer_select`` excludes it.

Caching
-------
``extract_activations`` accepts an optional ``cache`` argument. When provided,
activations are keyed on a SHA-256 of ``(model_id, example_text, layer,
pooling, max_length)`` and reused across calls. This is the single biggest
speedup for a probe-grid run where the same model and examples are shared
across many categories.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load_file as _load_safetensors
from safetensors.torch import save_file as _save_safetensors

from rhscope._validation import check_pair_lengths

try:  # optional import; failure is fine until the function is actually called
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
except ImportError:  # pragma: no cover - import-time guard only
    PreTrainedModel = object  # type: ignore[assignment,misc]
    PreTrainedTokenizerBase = object  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

PoolingStrategy = Literal["last_token", "mean", "max"]


class ActivationCache:
    """Content-addressed disk cache for pooled activations.

    Keys are SHA-256 hashes of ``(model_id, example_text, layer, pooling,
    max_length)``. Tensors are stored as individual SafeTensors files; a
    hit is a single mmap read. Misses fall through to the extractor and
    populate the cache.

    The cache is safe to share across processes on the same filesystem -
    SafeTensors writes are atomic (temp file + rename).

    Example::

        cache = ActivationCache("~/.cache/rhscope/activations")
        acts = extract_activations(model, tokenizer, prompts, responses,
                                   layers=[5, 10], cache=cache)
    """

    _TENSOR_KEY = "activation"

    def __init__(self, directory: str | Path) -> None:
        self._root = Path(directory).expanduser()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def directory(self) -> Path:
        """Root directory where per-example tensor files live."""
        return self._root

    @staticmethod
    def make_key(
        *,
        model_id: str,
        prompt: str,
        response: str,
        layer: int,
        pooling: PoolingStrategy,
        max_length: int,
        weight_fingerprint: str = "",
        tokenizer_fingerprint: str = "",
    ) -> str:
        """Return the SHA-256 hex digest keying one cached activation.

        ``weight_fingerprint`` is a short string that changes with the
        model's weights (not just its ``name_or_path``). When the caller
        goes through :func:`extract_activations` it is populated
        automatically via :func:`compute_weight_fingerprint`; callers
        building keys by hand can pass ``""`` to opt out (not
        recommended - LoRA-merged / fine-tuned reloads
        under the same ``name_or_path`` will collide and serve stale
        activations).

        ``tokenizer_fingerprint`` is a short string that changes with the
        tokenizer's vocabulary, special tokens, or chat template. The
        tokenizer determines the actual token ids the model sees, so a
        tokenizer upgrade (different vocab, new chat template, remapped
        BOS/EOS) produces different activations for the *same* raw text.
        Without this field in the cache key, upgrading only the
        tokenizer silently serves stale activations. Populated by
        :func:`extract_activations` via
        :func:`compute_tokenizer_fingerprint`; callers building keys by
        hand can pass ``""`` to preserve the pre-fix behaviour.
        """
        payload = json.dumps(
            {
                "model_id": model_id,
                "prompt": prompt,
                "response": response,
                "layer": int(layer),
                "pooling": str(pooling),
                "max_length": int(max_length),
                "weight_fingerprint": str(weight_fingerprint),
                "tokenizer_fingerprint": str(tokenizer_fingerprint),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        # Shard by first two chars so a single directory doesn't accumulate
        # millions of files on very large runs.
        return self._root / key[:2] / f"{key}.safetensors"

    def get(self, key: str) -> torch.Tensor | None:
        """Return the cached activation for ``key``, or ``None`` on miss."""
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return _load_safetensors(str(path))[self._TENSOR_KEY]
        except Exception as e:  # pragma: no cover - corrupt cache entry
            import contextlib

            logger.warning("Dropping corrupt cache entry %s: %s", path, e)
            with contextlib.suppress(OSError):
                path.unlink()
            return None

    def put(self, key: str, tensor: torch.Tensor) -> None:
        """Store ``tensor`` under ``key``. Overwrites existing entries atomically."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        _save_safetensors({self._TENSOR_KEY: tensor.detach().cpu().contiguous()}, str(tmp))
        tmp.replace(path)

    def clear(self) -> None:
        """Delete all cache entries. Keeps the root directory itself."""
        for child in self._root.iterdir():
            if child.is_dir():
                for grandchild in child.iterdir():
                    grandchild.unlink(missing_ok=True)
                child.rmdir()
            else:
                child.unlink(missing_ok=True)


def compute_tokenizer_fingerprint(tokenizer: PreTrainedTokenizerBase) -> str:
    """Return a short fingerprint of ``tokenizer``'s surface identity.

    Captures the tokenizer attributes that determine the token ids the
    model sees: vocab size, special-token ids, and chat template.
    A tokenizer upgrade (new vocab, remapped BOS/EOS, new chat template)
    changes this fingerprint and invalidates cached activations keyed
    on the previous one.

    Not cryptographic; collisions are possible for two tokenizers that
    happen to agree on all tracked fields. The intent is to catch
    accidental staleness, not adversarial inputs.

    Returns ``""`` if the tokenizer exposes no useful attributes (test
    fakes / mocks), which reverts cache keying to the pre-fix behaviour.
    """
    if tokenizer is None:
        return ""
    h = hashlib.sha256()
    pieces = (
        type(tokenizer).__name__,
        str(getattr(tokenizer, "vocab_size", "")),
        str(getattr(tokenizer, "bos_token_id", "")),
        str(getattr(tokenizer, "eos_token_id", "")),
        str(getattr(tokenizer, "pad_token_id", "")),
        str(getattr(tokenizer, "unk_token_id", "")),
        str(getattr(tokenizer, "model_max_length", "")),
        str(getattr(tokenizer, "chat_template", "") or ""),
        # ``padding_side`` and ``truncation_side`` determine which end of
        # over-long / under-long inputs the model sees. Without these in
        # the fingerprint, swapping ``truncation_side`` from "right" to
        # "left" (natural for chat-first models where the prompt tail
        # matters more than the preamble) silently serves back cached
        # activations computed from a differently-sliced input.
        str(getattr(tokenizer, "padding_side", "")),
        str(getattr(tokenizer, "truncation_side", "")),
    )
    if not any(pieces[1:]):
        # None of the salient attributes are populated - likely a fake
        # tokenizer in a test. Fall back to empty fingerprint rather
        # than hashing an all-empty tuple.
        return ""
    for p in pieces:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")  # field separator
    return h.hexdigest()[:16]


def compute_weight_fingerprint(model: PreTrainedModel) -> str:
    """Return a short fingerprint of ``model``'s weights.

    Used by :class:`ActivationCache` to prevent stale-entry collisions
    when two models share a ``name_or_path`` but have different weights
    (LoRA-merged checkpoints, mid-training reloads, different HF
    revisions). The fingerprint is deterministic given the weights but
    *not* cryptographic - a motivated adversary could craft a collision;
    we're defending against accidental ones.

    Strategy: hash per-parameter ``(name, shape, float32-sum)`` tuples
    from the model's named parameters. Summation is cheap, deterministic
    once dtype is normalised, and sensitive to any nonzero weight update.
    Returned as a 16-char hex prefix to keep cache keys human-scan-able.

    Failure mode: if the model has no ``named_parameters`` (a fake/mock
    or a frozen state_dict wrapper), the function returns ``""`` and
    :func:`extract_activations` logs a warning. ``""`` is a valid
    fingerprint - it falls back to model-id-only cache keys.
    """
    if not hasattr(model, "named_parameters"):
        return ""
    h = hashlib.sha256()
    try:
        params = list(model.named_parameters())
    except Exception:  # pragma: no cover - defensive against user fakes
        return ""
    if not params:
        return ""
    for name, param in params:
        # ``float()`` on a scalar torch tensor is deterministic; we
        # accept the float32 round-trip because any real weight change
        # exceeds float32 precision.
        tensor = param.detach()
        try:
            total = float(tensor.to(torch.float32).sum().item())
        except Exception:  # pragma: no cover - defensive
            continue
        h.update(name.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(f"{total:.6e}".encode("ascii"))
    return h.hexdigest()[:16]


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
        # ``sum(dim=1) - 1`` only works for right-padding; chat-first
        # tokenizers (Qwen2.5-Coder-Instruct, Llama-Instruct, Mistral-
        # Instruct) default to ``padding_side="left"``, where that formula
        # points into the pad prefix and silently pools a pad activation.
        # ``(mask * position).argmax(dim=1)`` returns the last True position
        # regardless of pad side.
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

    .. warning::
        **Not thread-safe when a tokenizer is shared across callers.**
        This function temporarily mutates ``tokenizer.pad_token`` and
        ``tokenizer.truncation_side`` and restores them in ``finally``.
        Two threads extracting activations with the same tokenizer have
        a torn save/restore race: one thread's save observes the other's
        mid-call mutation as the "original" state, and the restore writes
        the wrong value back. Call this function from one thread per
        tokenizer, or clone the tokenizer before sharing across workers.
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
        # Restore both tokenizer attributes we mutated, even on exception,
        # so callers get the exact tokenizer state they passed in.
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
