"""Feature extraction for turning‑point detection.

Given a sliding window of recent poses (4×4 matrices) we compute simple
geometric descriptors that can be fed to a heuristic scorer.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple


def extract_translations(poses: List[np.ndarray]) -> np.ndarray:
    """Return an ``N×3`` array of translation vectors extracted from poses.
    ``poses`` is a list of 4×4 world←camera matrices.
    """
    trans = np.array([p[:3, 3] for p in poses])  # shape (N, 3)
    return trans


def compute_angular_velocities(poses: List[np.ndarray]) -> np.ndarray:
    """Estimate angular velocity magnitude between successive poses.

    Returns an ``(N-1,)`` array where each entry is the angle (in radians)
    between the optical axes of two consecutive poses.
    """
    if len(poses) < 2:
        return np.array([])
    axes = np.array([p[:3, 2] for p in poses])  # camera's forward Z axis in world
    # Normalize each axis
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    # Compute dot product between successive axes
    dot = np.einsum('ij,ij->i', axes[:-1], axes[1:])
    dot = np.clip(dot, -1.0, 1.0)
    angles = np.arccos(dot)  # radians
    return angles


def compute_forward_progress(translations: np.ndarray) -> np.ndarray:
    """Compute incremental forward distance (along the camera Z axis).
    ``translations`` is an ``N×3`` array from ``extract_translations``.
    Returns ``(N-1,)`` distances.
    """
    diffs = np.diff(translations, axis=0)
    # Project onto the previous frame's forward axis (approximate with Z unit)
    # Assuming camera looks roughly along +Z in world after our mock pose.
    forward = np.array([0, 0, 1], dtype=np.float64)
    distances = diffs @ forward
    return distances
