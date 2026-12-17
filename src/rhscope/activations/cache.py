"""Content-addressed activation cache + model / tokenizer fingerprints.

The cache keys activations on ``(model_id, example_text, layer, pooling,
max_length, weight_fingerprint, tokenizer_fingerprint)``. The two
fingerprints prevent stale hits when a model or tokenizer is upgraded
under the same ``name_or_path`` - see each helper's docstring for the
exact surface that invalidates a cached entry.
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
