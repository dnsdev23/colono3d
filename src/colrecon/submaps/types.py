"""Data structures for sub‑map handling.

A *sub‑map* represents a short, stable segment of the colon where tracking is
confident.  When tracking is lost or a certain number of consecutive frames are
rejected, we close the current sub‑map and start a new one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class SubmapConfig:
    submap_id: int
    start_frame: int
    end_frame: int = -1  # will be filled when sub‑map is closed
    num_frames: int = 0
    num_accepted: int = 0
    points: List[Tuple[float, float, float]] = field(default_factory=list)
    status: str = "active"  # "active", "completed", "failed"

    def add_point(self, pt: Tuple[float, float, float]):
        self.points.append(pt)
        self.num_frames += 1

    def accept_point(self, pt: Tuple[float, float, float]):
        self.points.append(pt)
        self.num_frames += 1
        self.num_accepted += 1

    def close(self, last_frame: int, status: str = "completed"):
        self.end_frame = last_frame
        self.status = status

    def to_dict(self):
        return {
            "submap_id": self.submap_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "num_frames": self.num_frames,
            "num_accepted": self.num_accepted,
            "status": self.status,
            "points": self.points,
        }
