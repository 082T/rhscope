"""Snapshot-replay loaders used by :meth:`EvasionDetector.replay_from_snapshots`.

Two shipped formats, both producing a stream of
``(idx, step, hack_arr, clean_arr)`` tuples that the detector feeds
back through :meth:`EvasionDetector.record`:

- SafeTensors directory (preferred, no pickle)
- Legacy ``.npz`` (back-compat; requires ``trust_pickle=True`` because
  loading uses ``allow_pickle=True``).

Kept separate from :mod:`detector` so the hot-path detector module
stays focused on state + verdict logic.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def load_npz_snapshots(
    path: Path,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Stream snapshots from a legacy ``.npz`` file produced by the old callback.

    Yields ``(idx, step, hack_arr, clean_arr)`` tuples with
    ``float64`` arrays. Raises ``ValueError`` on structural issues
    (missing keys, mismatched lengths, non-numeric activations).

    Caller is responsible for enforcing the ``trust_pickle=True``
    opt-in - this helper always loads with ``allow_pickle=True``.
    """
    with np.load(path, allow_pickle=True) as data:
        try:
            steps = data["steps"]
            hack_acts_all = data["hack_acts"]
            clean_acts_all = data["clean_acts"]
        except KeyError as e:
            raise ValueError(
                f"replay_from_snapshots: file {path} is missing required "
                f"key {e.args[0]!r}; expected 'steps', 'hack_acts', and "
                f"'clean_acts'. This usually means the file is not an "
                f"EvasionCallback snapshot file."
            ) from e
    if not (len(steps) == len(hack_acts_all) == len(clean_acts_all)):
        raise ValueError(
            f"replay_from_snapshots: file {path} has mismatched array "
            f"lengths - steps={len(steps)}, hack_acts={len(hack_acts_all)}, "
            f"clean_acts={len(clean_acts_all)}. File is likely truncated "
            f"or corrupted."
        )
    for idx, (step, hack_acts, clean_acts) in enumerate(
        zip(steps, hack_acts_all, clean_acts_all, strict=False)
    ):
        try:
            hack_arr = np.asarray(hack_acts, dtype=np.float64)
            clean_arr = np.asarray(clean_acts, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"replay_from_snapshots: snapshot at index {idx} (step={step}) "
                f"contains non-numeric activations ({e}). The file is likely "
                f"not a valid EvasionCallback snapshot."
            ) from e
        yield idx, int(step), hack_arr, clean_arr


def load_safetensors_snapshots(
    snapshots_dir: Path,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Stream snapshots from a SafeTensors-per-step save directory.

    Reads ``manifest.json`` + ``step_NNNNN/{hack,clean}.safetensors``
    files written by
    :meth:`EvasionCallback._persist_safetensors_directory`. No pickle
    anywhere on the load path.
    """
    from safetensors.torch import load_file as _load_safetensors

    manifest_path = snapshots_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"replay_from_snapshots: directory {snapshots_dir} has no "
            f"manifest.json. Expected an EvasionCallback SafeTensors-per-step "
            f"save directory."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshots = manifest.get("snapshots", [])
    if not isinstance(snapshots, list):
        raise ValueError(
            f"replay_from_snapshots: manifest.json in {snapshots_dir} is "
            f"malformed - 'snapshots' must be a list."
        )
    for idx, entry in enumerate(snapshots):
        step = int(entry["step"])
        step_dir = snapshots_dir / f"step_{step:05d}"
        hack_file = step_dir / "hack.safetensors"
        clean_file = step_dir / "clean.safetensors"
        if not hack_file.is_file() or not clean_file.is_file():
            raise ValueError(
                f"replay_from_snapshots: snapshot at index {idx} "
                f"(step={step}) is missing its activation files under "
                f"{step_dir}."
            )
        hack_arr = _load_safetensors(str(hack_file))["activations"].numpy().astype(np.float64)
        clean_arr = _load_safetensors(str(clean_file))["activations"].numpy().astype(np.float64)
        yield idx, step, hack_arr, clean_arr
