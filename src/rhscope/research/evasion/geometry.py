"""Geometry primitives shared across the evasion module.

Kept separate from :mod:`detector` so the standalone subspace-angle
helper can be imported without pulling in the full detector + torch
hot path.
"""

from __future__ import annotations

import numpy as np
import torch

# ``subspace_angle`` folds its sign and returns values in ``[0, pi/2]``
# (max 90 deg), so an ``angle_threshold_deg`` suggestion above 90 can
# never be crossed by any real drift report. The calibrator in
# :mod:`rhscope.research.evasion.thresholds` clamps to this ceiling.
ANGLE_CEILING_DEG = 90.0


def _as_float64_ndarray(x: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert a torch tensor or numpy array to a float64 ndarray.

    Tensors are detached and moved to CPU before conversion. Numpy arrays
    are passed through :func:`numpy.asarray` to normalise scalar shapes
    and non-contiguous memory layouts.
    """
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return arr.astype(np.float64, copy=False)


def subspace_angle(a: torch.Tensor | np.ndarray, b: torch.Tensor | np.ndarray) -> float:
    """Return the angle in radians between two 1-D direction vectors.

    Both vectors are normalized before the inner product is taken; sign
    is folded (``pi - theta`` collapses to ``theta``) because the probe's
    sign is arbitrary - only the subspace matters, not the orientation
    along it.

    Args:
        a: First direction.
        b: Second direction.

    Returns:
        Angle in ``[0, pi/2]`` radians. ``0`` means parallel (same
        subspace); ``pi/2`` means orthogonal (completely rotated).

    Raises:
        ValueError: On shape mismatch or on either input being the zero vector.
    """
    a_flat = _as_float64_ndarray(a).reshape(-1)
    b_flat = _as_float64_ndarray(b).reshape(-1)
    if a_flat.shape != b_flat.shape:
        raise ValueError(f"shape mismatch: {a_flat.shape} vs {b_flat.shape}.")
    a_norm = np.linalg.norm(a_flat)
    b_norm = np.linalg.norm(b_flat)
    if a_norm == 0.0 or b_norm == 0.0:
        raise ValueError("both vectors must be non-zero to compute a subspace angle.")
    cos = float(np.dot(a_flat, b_flat) / (a_norm * b_norm))
    cos = max(-1.0, min(1.0, cos))
    theta = float(np.arccos(abs(cos)))  # fold sign: probes do not care about direction
    return theta
