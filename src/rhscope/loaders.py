"""Helpers that materialize a Hugging Face causal LM + tokenizer for scoring.

Used by probe training, probe eval, env-eval, the leaderboard, and the
monitor. Lives at the package root (rather than inside ``training/``)
because it's used by every subsystem that touches a base model, not just
training - putting it under ``training`` left the only non-training
caller (bench, monitor, env-eval) reaching into
``training.trainer.load_model_for_probing`` for an unrelated utility.

The original name is re-exported from
:mod:`rhscope.training.trainer` for back-compat with older notebooks and
callers that imported from the training module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    # Published as a public type alias so callers can write
    # ``model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase`` on
    # their own code and get proper IDE completion without taking a
    # hard transformers runtime dep where unneeded.
    ModelTokenizer = tuple[PreTrainedModel, PreTrainedTokenizerBase]
else:
    ModelTokenizer = tuple


def load_model_for_probing(
    model_name_or_path: str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    trust_remote_code: bool = False,
) -> ModelTokenizer:
    """Convenience loader used across the library wherever a base model
    + tokenizer pair is needed for scoring.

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
        A ``(model, tokenizer)`` pair. The model is placed on
        ``device`` and switched to ``eval()`` mode; the tokenizer's
        ``pad_token`` is backfilled from ``eos_token`` when missing
        (the fallback activation-extraction assumes).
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
