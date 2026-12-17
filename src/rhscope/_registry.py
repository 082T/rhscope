"""Generic name-keyed registry used by the three auto-registering ABCs.

:class:`~rhscope.probes.base.Probe`, :class:`~rhscope.envs.base.BaseEnv`,
and the per-probe extras schema in :mod:`rhscope.probes.extras` each
need the same lookup surface: register a class under a string key,
look it up with a fuzzy ``did you mean`` hint on miss, and list
registered keys for CLI help. Rather than re-implement the
~20-line block three times, they share this helper.

The registry is not thread-safe at the ``register`` boundary - the
intent is one registration per class-creation, which happens on
import. Lookups (``get`` / ``names``) are read-only on a dict and
fine under CPython's GIL; free-threaded Python would need an
explicit lock on ``register``.
"""

from __future__ import annotations

import difflib
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Name-keyed registry with fuzzy ``did you mean`` lookup.

    Attributes:
        label: Short human-readable name for the registered concept
            (``"probe_type"``, ``"env name"``, ``"extras schema"``).
            Used only for error-message phrasing.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._items: dict[str, T] = {}

    @property
    def label(self) -> str:
        """Human-readable kind of thing this registry holds."""
        return self._label

    def register(self, key: str, item: T) -> None:
        """Register ``item`` under ``key``.

        Empty keys are ignored (keeps intermediate ABCs that have not yet
        set a discriminator out of the registry). Re-registering the same
        item under the same key is a no-op, so import-cycle re-entries do
        not raise. Re-registering a *different* item under an existing
        key raises ``RuntimeError``.
        """
        if not key:
            return
        existing = self._items.get(key)
        if existing is not None and existing is not item:
            existing_name = getattr(existing, "__name__", repr(existing))
            item_name = getattr(item, "__name__", repr(item))
            raise RuntimeError(
                f"{self._label} {key!r} already registered by {existing_name}; "
                f"cannot re-register with {item_name}."
            )
        self._items[key] = item

    def get(self, key: str) -> T:
        """Return the item registered under ``key``.

        On miss, raises ``ValueError`` with a case-insensitive
        :func:`difflib.get_close_matches` suggestion so typos
        (``'DoM'`` -> ``'dom'``, ``'mpl'`` -> ``'mlp'``) produce a
        pointer to the intended key.
        """
        item = self._items.get(key)
        if item is not None:
            return item
        known = sorted(self._items)
        # Match case-insensitively so ``'DoM'`` -> ``'dom'`` is a hit;
        # ``get_close_matches`` is case-sensitive, so lower both sides
        # for the fuzzy step and map the hit back to the original key
        # spelling.
        lower_map = {k.lower(): k for k in known}
        lower_hit = difflib.get_close_matches(
            key.lower(), list(lower_map), n=1, cutoff=0.6
        )
        hint = f" Did you mean {lower_map[lower_hit[0]]!r}?" if lower_hit else ""
        raise ValueError(
            f"Unknown {self._label} {key!r}. Known: {known!r}.{hint}"
        )

    def names(self) -> list[str]:
        """Return the sorted list of currently-registered keys."""
        return sorted(self._items)

    def snapshot(self) -> dict[str, T]:
        """Return a shallow copy of the registry (useful for tests)."""
        return dict(self._items)
