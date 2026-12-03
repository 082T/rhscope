"""Shared validators used across detectors, probes, activations, and integrations.

These helpers deduplicate the handful of lightweight preconditions we
check at every library boundary. Pulling them here keeps the error
messages uniform so callers who grep for one string hit all the sites.
"""

from __future__ import annotations

from collections.abc import Sized


def check_pair_lengths(prompts: Sized, responses: Sized) -> None:
    """Raise ``ValueError`` if ``prompts`` and ``responses`` differ in length.

    The error message is intentionally uniform across the codebase so a
    grep on ``"prompts and responses must have the same length"`` hits
    every site that performs this check.

    Args:
        prompts: Any sized iterable; typically a list of strings.
        responses: Any sized iterable paired with ``prompts``.
    """
    if len(prompts) != len(responses):
        raise ValueError(
            f"prompts and responses must have the same length; got "
            f"{len(prompts)} and {len(responses)}."
        )
