"""Single source of truth for the package version.

``pyproject.toml`` declares ``dynamic = ["version"]`` and hatchling reads
``__version__`` from this module at build time. The top-level
:mod:`rhscope` package re-exports this attribute so ``rhscope.__version__``
always matches whatever is on PyPI.

Bump this string on release; the release workflow verifies the tag,
this file, and the published package metadata all agree.
"""

__version__ = "0.1.4.dev0"
