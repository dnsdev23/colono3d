"""Mock tracking backend.

The mock backend mimics a SLAM/visual‑odometry system without any heavy
dependencies.  It simply accumulates a forward translation along the camera's
optical axis and provides a confidence that starts high and degrades after a
configurable number of frames.  When confidence falls below a threshold the
backend reports ``tracking_ok == False`` – the pipeline can then start a new
sub‑map.
"""

from __future__ import annotations

import numpy as np

from .base import TrackerBackend


class MockTrackerBackend(TrackerBackend):
    """Very small imitation of a SLAM backend.

    * **pose** – a 4×4 homogeneous matrix that starts as identity and moves
      forward ``step`` metres per processed frame.
    * **confidence** – starts at ``1.0`` and is multiplied by ``decay`` each
      frame.  When it drops below ``min_confidence`` the tracker reports lost.
    """

    def __init__(self, step: float = 0.005, decay: float = 0.995, min_confidence: float = 0.6):
        self.step = step
        self.decay = decay
        self.min_confidence = min_confidence
        self.pose = np.eye(4, dtype=np.float32)
        self.confidence = 1.0
        self.tracking_ok = True
        self.frame_counter = 0

    # -----------------------------------------------------------------
    # TrackerBackend API
    # -----------------------------------------------------------------
    def initialize(self, cfg=None) -> None:
        """Reset to initial state (useful between video runs)."""
        self.pose = np.eye(4, dtype=np.float32)
        self.confidence = 1.0
        self.tracking_ok = True
        self.frame_counter = 0

    def process_frame(self, image: np.ndarray, frame_id: int) -> tuple[np.ndarray, float]:
        """Advance the pose and confidence.

        Parameters
        ----------
        image: np.ndarray
            RGB frame – unused in the mock implementation.
        frame_id: int
            Index of the current frame (ignored, but kept for API compatibility).
        """
        # Simulate forward motion along the Z axis (camera looks towards -Z in
        # typical OpenCV coordinates, but we keep a simple forward translation).
        translation = np.array([0.0, 0.0, self.step], dtype=np.float32)
        self.pose[:3, 3] += translation

        # Decay confidence over time.
        self.confidence *= self.decay
        if self.confidence < self.min_confidence:
            self.tracking_ok = False
        else:
            self.tracking_ok = True

        self.frame_counter += 1
        return self.pose.copy(), float(self.confidence)

    def get_last_pose(self) -> np.ndarray:
        return self.pose.copy()

    def is_tracking_ok(self) -> bool:
        return bool(self.tracking_ok)

    def reset(self) -> None:
        """Force a reset (e.g., when a tracking loss is detected)."""
        self.initialize()
