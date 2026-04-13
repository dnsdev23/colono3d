"""Export utilities for ColRecon.

This module provides simple functions to write point‑cloud data and other
pipeline outputs to disk. The implementations are deliberately lightweight –
they use only the standard library and NumPy – so they work in the minimal
environment used for the mock pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable
import numpy as np


def write_ply(points: np.ndarray, filename: Path) -> None:
    """Write an ``Nx3`` array of points to an ASCII PLY file.

    Parameters
    ----------
    points:
        NumPy array of shape ``(N, 3)`` containing XYZ coordinates.
    filename:
        Destination file path. Parent directories are created automatically.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in points:
            f.write(f"{x} {y} {z}\n")


def write_turning_csv(records: Iterable[tuple[int, float, str]], filename: Path) -> None:
    """Write turning‑score records to a CSV file.

    Each record is a tuple ``(frame_idx, score, label)``.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8", newline="") as f:
        f.write("frame_idx,score,label\n")
        for frame_idx, score, label in records:
            f.write(f"{frame_idx},{score:.6f},{label}\n")
