"""Simple visualization utilities for ColRecon evaluation.

These functions generate basic plots using matplotlib. They are optional
dependencies – the core library works without matplotlib. If matplotlib is not
installed, the functions raise an informative ImportError.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np


def _ensure_matplotlib():
    try:
        import matplotlib.pyplot as plt  # noqa: F401
    except Exception as e:
        raise ImportError(
            "matplotlib is required for visualization functions. "
            "Install it with 'pip install matplotlib'"
        ) from e
    return __import__("matplotlib.pyplot")


def plot_reconstruction_quality(scores: Sequence[float], output_path: Path) -> None:
    """Plot a time‑series of turning scores.
    
    Parameters
    ----------
    scores: Sequence[float]
        List of turning scores (0‑1).
    output_path: Path
        Where to save the PNG image.
    """
    plt = _ensure_matplotlib()
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(scores, marker="o", linestyle="-", color="#2c3e50")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Turning Score")
    ax.set_title("Turning Score Over Time")
    ax.grid(True, alpha=0.3)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_turning_events(events: Sequence[Tuple[int, float, str]], output_path: Path) -> None:
    """Scatter plot of turning events with labels.
    
    Parameters
    ----------
    events: Sequence[Tuple[int, float, str]]
        List of (frame_idx, score, label).
    output_path: Path
        Destination PNG file.
    """
    plt = _ensure_matplotlib()
    frame_idxs = np.array([e[0] for e in events])
    scores = np.array([e[1] for e in events])
    labels = [e[2] for e in events]

    fig, ax = plt.subplots(figsize=(8, 4))
    # Use different colors for each label
    unique_labels = sorted(set(labels))
    colors = plt.cm.tab10.colors
    label_to_color = {lbl: colors[i % len(colors)] for i, lbl in enumerate(unique_labels)}
    for lbl in unique_labels:
        mask = np.array(labels) == lbl
        ax.scatter(frame_idxs[mask], scores[mask], label=lbl,
                   color=label_to_color[lbl], s=30, alpha=0.7)
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Score")
    ax.set_title("Turning Event Scores")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
