"""Abstract tracking backend interface.

The real system will eventually plug in OneSLAM (or any other visual‑odometry
library).  For now we provide a *mock* implementation that simply moves the
camera forward and supplies a confidence score.  This keeps the rest of the
pipeline functional without requiring heavy external dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Dict, Any


class TrackerBackend(ABC):
    """Common interface for pose‑tracking back‑ends.

    Implementations must provide a way to initialise, process a frame and
    retrieve the latest pose as a 4×4 homogeneous transformation matrix.
    """

    @abstractmethod
    def initialize(self, cfg: Dict[str, Any] | None = None) -> None:
        """Prepare the tracker (load models, allocate buffers, etc.)."""
        pass

    @abstractmethod
    def process_frame(self, image: np.ndarray, frame_id: int) -> Tuple[np.ndarray, float]:
        """Process a single RGB frame.

        Returns
        -------
        pose : np.ndarray
            4×4 transformation matrix (world ← camera).
        confidence : float
            A value in ``[0, 1]`` indicating how reliable the pose is.
        """
        pass

    @abstractmethod
    def get_last_pose(self) -> np.ndarray:
        """Return the most recent pose estimate (4×4 matrix)."""
        pass

    @abstractmethod
    def is_tracking_ok(self) -> bool:
        """Return ``True`` if the tracker believes it is currently tracking."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state (e.g., when tracking is lost)."""
        pass
