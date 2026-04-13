"""Utility helpers for depth estimation.

The project ships with a very lightweight *mock* depth estimator (see
``colrecon.depth.base``).  That estimator is sufficient for the UI prototype
and for early development of the pipeline.  When a real monocular depth
model becomes available the user can replace ``get_default_estimator`` with a
factory that loads the desired model – the rest of the code base only depends
on the abstract :class:`DepthEstimator` interface.
"""

from __future__ import annotations

from typing import Optional

# The abstract base class lives in ``colrecon.depth.base``
from colrecon.depth.base import MockDepthEstimator, DepthEstimator

__all__ = ["get_default_estimator"]


def get_default_estimator() -> DepthEstimator:
    """Return a ready‑to‑use depth estimator.

    At the moment this simply returns an instance of :class:`MockDepthEstimator`
    which generates a depth map based on image brightness.  The function is a
    convenient indirection point so that later we can replace the mock with a
    real learned model (MiDaS, DPT, etc.) without touching the UI or pipeline
    code.
    """
    # The mock estimator uses a default scale of 0.001 m per intensity units.
    # These hyper‑parameters are deliberately small; they produce a shallow
    # point‑cloud that is still visible in the VTK viewer.
    return MockDepthEstimator(scale=0.001, noise_level=0.02)