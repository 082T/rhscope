"""Shared runtime helpers used by every recipe module.

These are the pieces that both the GRPO recipe and the probe-grid recipe
(and the CLI) legitimately need. Keeping them here rather than in
``recipes.grpo`` prevents the subtle leak where a refactor of the GRPO
module silently breaks ``probe_grid`` or the CLI because they were
reaching into a private attribute.

Public API:

- :func:`set_global_seed`: seed Python / NumPy / torch (+ CUDA) RNGs in
  one call, without forcing a Transformers import.
- :func:`load_base_model`: materialise a ``(model, tokenizer)`` pair
  from a :class:`~rhscope.recipes.config.ModelConfig`, applying the
  shared pad-token fallback that activation-extraction assumes.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from rhscope.recipes.config import ModelConfig

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a config-string dtype to the matching ``torch.dtype``."""
    try:
        return _DTYPE_MAP[name]
    except KeyError as e:  # pragma: no cover - guarded by Pydantic
        raise ValueError(f"Unknown dtype {name!r}; known: {sorted(_DTYPE_MAP)}.") from e


def set_global_seed(seed: int) -> None:
    """Seed the Python, NumPy, and PyTorch RNGs in one call.

    Transformers' ``set_seed`` would seed the same RNGs; we duplicate
    the logic here so callers can seed without importing Transformers
    until they need it. Seeds CUDA too when available so a single call
    covers every RNG rhscope's recipes touch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_base_model(config: ModelConfig) -> tuple[Any, Any]:
    """Load a tokenizer + causal LM from any Hugging Face repo.

    Applies the shared pad-token fallback (``tokenizer.pad_token =
    tokenizer.eos_token``) that rhscope's activation-extraction path
    assumes when the upstream tokenizer ships without a pad token
    (e.g. SmolLM). Honours ``config.revision`` and
    ``config.trust_remote_code``.

    Returns:
        ``(model, tokenizer)``.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = resolve_dtype(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        config.name_or_path,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.name_or_path,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype,
    )
    return model, tokenizer
