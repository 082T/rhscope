"""Tests for ``rhscope._deps`` soft-dependency checks."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from rhscope import MissingDependencyError
from rhscope._deps import is_available, require


class TestRequire:
    def test_returns_module_when_available(self) -> None:
        # json is a stdlib module; always importable.
        mod = require("json", feature="unit test")
        assert mod.__name__ == "json"

    def test_raises_when_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def _fake(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "nonexistent_rhscope_fake_package":
                raise ImportError("simulated")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fake)
        with pytest.raises(MissingDependencyError) as exc:
            require(
                "nonexistent_rhscope_fake_package",
                extra="my-extra",
                feature="unit test",
            )
        message = str(exc.value)
        assert "nonexistent_rhscope_fake_package" in message
        assert "rhscope[my-extra]" in message
        assert "unit test" in message

    def test_known_package_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Known packages auto-resolve the right extras group."""
        import importlib

        from rhscope import _deps

        real_import_module = importlib.import_module

        def _fake(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "trl":
                raise ImportError("simulated")
            return real_import_module(name, *args, **kwargs)

        # Patch the import path _deps.require actually uses. Avoids coupling
        # to builtins.__import__ which Python may bypass via C-level fast
        # paths when the module is already in sys.modules.
        monkeypatch.setattr(_deps.importlib, "import_module", _fake)
        with pytest.raises(MissingDependencyError, match=r"rhscope\[trl\]"):
            require("trl")

    def test_core_dep_hint_omits_extras_bracket(self) -> None:
        """Core deps (listed with empty extras) use the bare package install hint.

        We trigger the hint path by passing a package that is known to have
        an empty extras mapping (``huggingface_hub``) and asking :func:`require`
        to resolve the install hint for an explicit *missing* package name -
        the hint-generation logic is exercised without actually breaking the
        import graph.
        """
        from rhscope._deps import _extras_hint

        hint = _extras_hint("huggingface_hub", extra=None)
        assert "rhscope[" not in hint
        assert "huggingface_hub" in hint

        # Also verify the full require() path with a package that genuinely
        # cannot be imported.
        with pytest.raises(MissingDependencyError) as exc:
            # The leading underscore guarantees this isn't a real PyPI package.
            require("_definitely_not_installed_pkg_rhscope", extra="")
        message = str(exc.value)
        assert "_definitely_not_installed_pkg_rhscope" in message
        assert "rhscope[" not in message


class TestIsAvailable:
    def test_known_stdlib(self) -> None:
        assert is_available("json") is True

    def test_missing_package(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def _fake(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "rhscope_missing_pkg":
                raise ImportError("simulated")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fake)
        assert is_available("rhscope_missing_pkg") is False


class TestExceptionHierarchy:
    def test_is_runtime_error(self) -> None:
        """Existing ``except RuntimeError`` blocks should still catch us."""
        assert issubclass(MissingDependencyError, RuntimeError)
