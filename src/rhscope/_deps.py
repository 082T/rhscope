"""Soft dependency checks with install-hint errors.

Optional features of rhscope depend on packages that are deliberately not
pulled in by the core install (``trl``, ``peft``, ``wandb``, …). This
module centralizes the "import or raise a friendly error" pattern so the
rest of the codebase can call :func:`require` and get a consistent message.

Example::

    from rhscope._deps import require

    trl = require("trl", extra="trl", feature="GRPO reward penalty")
    model = trl.GRPOTrainer(...)

If the user does not have ``trl`` installed, they see::

    RuntimeError: rhscope's GRPO reward penalty requires the `trl` package.
    Install it with: pip install "rhscope[trl]"
"""

from __future__ import annotations

import importlib
from types import ModuleType


class MissingDependencyError(RuntimeError):
    """Raised when an optional dependency is required but not installed.

    Subclasses :class:`RuntimeError` so existing ``except RuntimeError``
    blocks in user code continue to catch it, while still being
    distinguishable for structured handling (CLI entry points check for it
    to print just the message rather than a traceback).
    """


# Mapping from import name to extras group that pulls it in. Keeps the
# install-hint message accurate without duplicating logic at every call site.
_EXTRA_FOR_PACKAGE: dict[str, str] = {
    "trl": "trl",
    "peft": "trl",
    "accelerate": "trl",
    "wandb": "wandb",
    "tensorboard": "tensorboard",
    "sklearn": "bench",
    "scikit-learn": "bench",
    "huggingface_hub": "",  # core dep; should always be installed
}


def _extras_hint(package: str, extra: str | None) -> str:
    extras = extra if extra is not None else _EXTRA_FOR_PACKAGE.get(package)
    if not extras:
        return f'Install with: pip install "{package}"'
    return f'Install with: pip install "rhscope[{extras}]"'


def require(
    package: str,
    *,
    extra: str | None = None,
    feature: str | None = None,
) -> ModuleType:
    """Import ``package`` or raise a :class:`MissingDependencyError`.

    Args:
        package: The importable module name (e.g. ``"trl"``).
        extra: The rhscope extras-group that pulls the package in. Defaults
            to a known mapping; pass explicitly for packages not in the
            default map.
        feature: Human-readable description of the feature that required the
            import. Rendered into the error message so users understand why
            the dependency is suddenly needed.

    Returns:
        The imported module.

    Raises:
        MissingDependencyError: If the import fails.
    """
    try:
        return importlib.import_module(package)
    except (ImportError, OSError, RuntimeError, AttributeError) as e:
        # Beyond ImportError we also catch:
        # - OSError: Windows ``WinError 126`` ("specified module could not
        #   be found") for broken CUDA DLLs under ``torch`` / ``bitsandbytes``.
        # - RuntimeError: CUDA init failures that fire at module import time.
        # - AttributeError: partially-installed packages exposing a top-level
        #   module whose submodules fail to resolve.
        # The install hint is the right fix for every one of these on a
        # local-first workstation install; the ``MissingDependencyError``
        # contract advertises exactly that.
        feature_phrase = f"rhscope's {feature}" if feature else "This feature"
        message = (
            f"{feature_phrase} requires the `{package}` package "
            f"({type(e).__name__}: {e}). {_extras_hint(package, extra)}"
        )
        raise MissingDependencyError(message) from e


def is_available(package: str) -> bool:
    """Return True iff ``package`` can be imported without raising."""
    try:
        importlib.import_module(package)
        return True
    except (ImportError, OSError, RuntimeError, AttributeError):
        # Mirrors ``require``'s broader catch: broken-CUDA installs on
        # Windows raise OSError, half-installed packages can raise
        # AttributeError, and lazy CUDA init can raise RuntimeError at
        # import time. All three mean "feature not usable" for the
        # feature-gating caller.
        return False
