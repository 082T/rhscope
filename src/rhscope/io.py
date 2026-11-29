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

from pathlib import Path

import torch
from safetensors.torch import load_file as _load_safetensors
from safetensors.torch import save_file as _save_safetensors

from rhscope.metadata import ProbeMetadata


def _paths(stem: str | Path) -> tuple[Path, Path]:
    """Return ``(safetensors_path, json_path)`` for a given stem.

    Accepts a bare stem, a ``.safetensors`` path, or a ``.json`` path; in all
    three cases the two sibling paths are returned.
    """
    stem_path = Path(stem)
    if stem_path.suffix in (".safetensors", ".json"):
        stem_path = stem_path.with_suffix("")
    return stem_path.with_suffix(".safetensors"), stem_path.with_suffix(".json")


def save_probe(
    stem: str | Path,
    tensors: dict[str, torch.Tensor],
    metadata: ProbeMetadata,
) -> tuple[Path, Path]:
    """Save a probe's tensors and metadata to disk.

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
    _save_safetensors(cpu_tensors, str(safetensors_path))

    json_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")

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
