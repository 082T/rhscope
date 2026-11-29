"""Sphinx configuration for the rhscope documentation site."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable for autodoc without requiring an editable install.
_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

from rhscope import __version__

# -- Project ----------------------------------------------------------------
project = "rhscope"
author = "rhscope contributors"
copyright = "2026, rhscope contributors"
version = release = __version__

# -- Extensions -------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

# -- HTML output ------------------------------------------------------------
html_theme = "furo"
html_title = f"rhscope {version}"
html_static_path: list[str] = []
templates_path = ["_templates"]
html_theme_options = {
    "sidebar_hide_name": False,
    "source_repository": "https://github.com/__OWNER__/rhscope",
    "source_branch": "main",
    "source_directory": "docs/",
}

# -- Autodoc / autosummary --------------------------------------------------
autosummary_generate = True
autoclass_content = "both"             # class docstring + __init__ docstring
autodoc_member_order = "bysource"
autodoc_typehints = "description"      # inline type hints into parameter descriptions
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "inherited-members": False,
}

# -- Napoleon (Google-style docstrings) -------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_use_rtype = False
napoleon_use_param = True
# Render ``Attributes:`` sections as ``:ivar:`` field lists inline rather
# than separate ``.. attribute::`` directives. Prevents duplicate-object
# warnings for dataclass fields that autodoc also detects natively.
napoleon_use_ivar = True

# -- MyST -------------------------------------------------------------------
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "attrs_inline",
    "attrs_block",
    "linkify",
]
myst_heading_anchors = 3

# -- Intersphinx ------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "transformers": ("https://huggingface.co/docs/transformers/main/en/", None),
}

# Suppress warnings about unresolved cross-references in optional-dep stubs.
nitpicky = False
