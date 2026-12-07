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

    When ``config.load_in_4bit`` or ``config.load_in_8bit`` is set, the
    model is loaded quantized via ``bitsandbytes``. ``config.dtype``
    becomes the *compute* dtype in that case. 4-bit uses NF4 with
    double quantization (QLoRA defaults); 8-bit uses the standard
    LLM.int8() recipe. Quantization is CUDA-only.

    Returns:
        ``(model, tokenizer)``.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = resolve_dtype(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        config.name_or_path,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config: Any = None
    if config.load_in_4bit or config.load_in_8bit:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "load_in_4bit / load_in_8bit require a CUDA GPU; "
                "bitsandbytes has no CPU-only path."
            )
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as e:
            raise RuntimeError(
                "load_in_4bit / load_in_8bit require ``bitsandbytes`` and a "
                "recent ``transformers``. Install with: "
                "pip install 'bitsandbytes>=0.43'"
            ) from e
        if config.load_in_4bit:
            # NF4 + double quantization + bf16/fp16 compute: the QLoRA
            # paper's default. Matches what Kaggle T4/P100 users want for
            # 7B-scale fine-tuning on the 14.6 GB budget.
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs: dict[str, Any] = {
        "revision": config.revision,
        "trust_remote_code": config.trust_remote_code,
    }
    if quantization_config is not None:
        # bitsandbytes places weights via device_map; a later .to() call
        # would error ("Cannot move a quantized model to another device").
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = "auto"
    else:
        # torch_dtype only applies when NOT quantized; bitsandbytes
        # controls the compute dtype via bnb_4bit_compute_dtype above.
        model_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(config.name_or_path, **model_kwargs)
    if quantization_config is None:
        # Full-precision models default to CPU under from_pretrained with
        # no device_map. Move to GPU explicitly - any caller doing real
        # work with this model needs it on CUDA, and silent CPU fallback
        # produced 100x-too-slow training in the evasion-demo pipeline
        # before this fix (33 min for 10 SFT steps on a 3B base). Match
        # load_model_for_probing's "cuda if available, else cpu" default.
        import torch

        if torch.cuda.is_available():
            model = model.to("cuda")
    return model, tokenizer
