"""Low-level I/O for probe artifacts.

A probe artifact is two sibling files:

    foo.safetensors   - tensor weights (SafeTensors format)
    foo.json          - ``ProbeMetadata`` serialized as JSON

Users should normally call ``Probe.save`` / ``Probe.load`` from
``rhscope.probes.base`` instead of these helpers directly. The separation lets
us round-trip raw tensor dicts in tests and makes the on-disk format trivially
inspectable (SafeTensors is well-supported; JSON is plain text).
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
from pathlib import Path

import torch
from safetensors.torch import load_file as _load_safetensors
from safetensors.torch import save_file as _save_safetensors

from rhscope.metadata import ProbeMetadata

logger = logging.getLogger(__name__)


def _paths(stem: str | Path) -> tuple[Path, Path]:
    """Return ``(safetensors_path, json_path)`` for a given stem.

    Accepts a bare stem, a ``.safetensors`` path, or a ``.json`` path; in all
    three cases the two sibling paths are returned. A stem with an unrecognised
    suffix (e.g. ``probe.v2``) has that suffix silently replaced by
    ``.safetensors`` / ``.json`` - a warning is logged so a user who typed
    ``save_probe("probe.v2")`` can see where the ``.v2`` went.
    """
    stem_path = Path(stem)
    if stem_path.suffix in (".safetensors", ".json"):
        stem_path = stem_path.with_suffix("")
    elif stem_path.suffix:
        logger.warning(
            "io._paths: dropping unrecognised suffix %r from probe stem %r; "
            "writing to %r + %r. Pass a stem without an extension, or use "
            "``.safetensors`` / ``.json`` explicitly.",
            stem_path.suffix,
            str(stem_path),
            str(stem_path.with_suffix("").with_suffix(".safetensors")),
            str(stem_path.with_suffix("").with_suffix(".json")),
        )
        stem_path = stem_path.with_suffix("")
    return stem_path.with_suffix(".safetensors"), stem_path.with_suffix(".json")


def _tmp_sibling(target: Path) -> Path:
    """Return a unique sibling tmp path next to ``target`` for atomic writes."""
    return target.with_name(f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def save_probe(
    stem: str | Path,
    tensors: dict[str, torch.Tensor],
    metadata: ProbeMetadata,
) -> tuple[Path, Path]:
    """Save a probe's tensors and metadata to disk atomically-per-file.

    Both files are written to unique sibling tempfiles first, then
    ``os.replace``'d into their final paths. A crash or concurrent writer
    cannot leave a reader observing a half-written ``.safetensors`` or
    ``.json``; readers always see the previous committed pair until both
    replaces have landed. Weights are published before metadata so that
    ``load_probe`` is never fooled by new metadata pointing at stale
    weights.

    Note: this is per-file atomic, not cross-file atomic. A crash between
    the two ``os.replace`` calls can leave new weights + old metadata (or
    new weights with no metadata on first save). Readers detect the
    missing-metadata case via ``FileNotFoundError``; stale metadata is
    expected to be rare in practice and is bounded by the gap between the
    two renames.

    Args:
        stem: Target path without extension (or ending in ``.safetensors``);
            two files are written sharing this stem.
        tensors: Dict of named tensors comprising the probe's state. Must be
            non-empty; all tensors are moved to CPU and converted to contiguous
            memory before writing.
        metadata: Validated ``ProbeMetadata`` instance to serialize alongside.

    Returns:
        A ``(safetensors_path, json_path)`` tuple of the files written.

    Raises:
        ValueError: If ``tensors`` is empty.
    """
    if not tensors:
        raise ValueError("Refusing to save a probe with an empty tensor dict.")

    safetensors_path, json_path = _paths(stem)
    safetensors_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_tensors = {name: t.detach().cpu().contiguous() for name, t in tensors.items()}

    tmp_safetensors = _tmp_sibling(safetensors_path)
    tmp_json = _tmp_sibling(json_path)
    try:
        _save_safetensors(cpu_tensors, str(tmp_safetensors))
        tmp_json.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        # Both tmp files exist and are fully written. Publish weights first
        # so a reader that races the metadata rename sees "no metadata"
        # (clean FileNotFoundError) rather than "new metadata, old weights".
        os.replace(tmp_safetensors, safetensors_path)
        os.replace(tmp_json, json_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp_safetensors.unlink()
        with contextlib.suppress(FileNotFoundError):
            tmp_json.unlink()
        raise

    return safetensors_path, json_path


def load_probe(stem: str | Path) -> tuple[dict[str, torch.Tensor], ProbeMetadata]:
    """Load a probe's tensors and metadata from disk.

    Args:
        stem: Path matching the one passed to ``save_probe``; accepts a bare
            stem, a ``.safetensors`` path, or a ``.json`` path.

    Returns:
        A ``(tensors, metadata)`` tuple.

    Raises:
        FileNotFoundError: If either sibling file is missing.
    """
    stem_path = Path(stem)
    if stem_path.suffix in (".safetensors", ".json"):
        stem_path = stem_path.with_suffix("")
    safetensors_path, json_path = _paths(stem_path)

    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Probe tensors file not found: {safetensors_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Probe metadata file not found: {json_path}")

    tensors = _load_safetensors(str(safetensors_path))
    metadata = ProbeMetadata.model_validate_json(json_path.read_text(encoding="utf-8"))

    return tensors, metadata
