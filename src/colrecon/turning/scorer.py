"""Heuristic turning‑point scorer.

The scorer consumes a sliding window of recent poses and quality‑gate
information, then produces a scalar score (0‑1) and an optional label:
``none``, ``approaching`` or ``turning``.

The implementation is intentionally simple – it combines three cues:

* **curvature** – large angular changes between consecutive poses imply a turn;
* **angular velocity** – rapid changes indicate an abrupt turn;
* **forward progress** – slowdown of forward motion is typical when the endoscope
  is negotiating a bend.

Weights and thresholds are configurable via the ``CaseConfig`` fields.
"""

from __future__ import annotations

import numpy as np

from .features import extract_translations, compute_angular_velocities, compute_forward_progress


class TurningScorer:
    """Compute a turning score from a pose history.

    Parameters
    ----------
    window_size : int
        Number of recent poses to consider.
    angle_thresh : float
        Threshold (radians) for angular velocity to start raising the score.
    progress_thresh : float
        Minimum forward progress (metres) – below this the score is increased.
    weight_angle : float
    weight_progress : float
    weight_curvature : float
    """

    def __init__(self, *, window_size: int = 30, angle_thresh: float = 0.5, progress_thresh: float = 0.02,
                 weight_angle: float = 0.5, weight_progress: float = 0.3, weight_curvature: float = 0.2):
        self.window_size = window_size
        self.angle_thresh = angle_thresh
        self.progress_thresh = progress_thresh
        self.weight_angle = weight_angle
        self.weight_progress = weight_progress
        self.weight_curvature = weight_curvature
        self.poses = []  # list of 4×4 matrices
        self.accepted_flags = []  # whether each pose belonged to an accepted frame
        self.frame_idxs = []  # corresponding frame indices

    # -----------------------------------------------------------------
    def add_pose(self, pose: np.ndarray, accepted: bool) -> None:
        """Append a new pose to the history.
        ``pose`` must be a 4×4 numpy array.
        """
        self.poses.append(pose.copy())
        self.accepted_flags.append(bool(accepted))
        # Trim to the configured window size
        if len(self.poses) > self.window_size:
            self.poses.pop(0)
            self.accepted_flags.pop(0)

    # -----------------------------------------------------------------
    def compute(self) -> tuple[float, str]:
        """Return ``(score, label)`` for the current window.

        * ``score`` – float in ``[0, 1]`` where higher values indicate a higher
          likelihood that a turning event is occurring.
        * ``label`` – one of ``"none"``, ``"approaching"`` or ``"turning"``.
        """
        if len(self.poses) < 2:
            return 0.0, "none"

        # Use only accepted frames for the main cues, but keep the full history
        # for continuity.
        accepted_poses = [p for p, a in zip(self.poses, self.accepted_flags) if a]
        if len(accepted_poses) < 2:
            # Not enough good frames – we stay in "none".
            return 0.0, "none"

        # --- curvature (angular velocity) -------------------------------------------------
        ang_vel = compute_angular_velocities(accepted_poses)  # (N-1,)
        max_ang = np.max(ang_vel) if ang_vel.size > 0 else 0.0
        angle_score = min(1.0, max_ang / self.angle_thresh)

        # --- forward progress ------------------------------------------------------------
        translations = extract_translations(accepted_poses)
        forward_dist = compute_forward_progress(translations)  # (N-1,)
        # Use the *minimum* forward step as a measure of slowdown.
        min_forward = np.min(forward_dist) if forward_dist.size > 0 else 0.0
        progress_score = 1.0 - min(1.0, min_forward / self.progress_thresh)

        # --- curvature (geometric) ------------------------------------------------------
        # Simple curvature: distance between first and last translation divided by
        # arc length (sum of segment lengths).  Values close to 1 indicate a straight
        # line; lower values imply curvature.
        if translations.shape[0] >= 2:
            chord = np.linalg.norm(translations[-1] - translations[0])
            arc = np.sum(np.linalg.norm(np.diff(translations, axis=0), axis=1))
            curvature = 1.0 - (chord / arc) if arc > 0 else 0.0
        else:
            curvature = 0.0
        curvature_score = curvature  # already in [0, 1]

        # Combine weighted scores
        combined = (self.weight_angle * angle_score +
                    self.weight_progress * progress_score +
                    self.weight_curvature * curvature_score)
        combined = max(0.0, min(1.0, combined))

        # Derive a discrete label
        if combined < 0.3:
            label = "none"
        elif combined < 0.7:
            label = "approaching"
        else:
            label = "turning"

        return combined, label

    def get_history(self) -> list[tuple[int, float, str]]:
        """Return the history of turning scores and labels.
        
        Returns a list of tuples (frame_idx, score, label) for each frame
        processed. Frame indices are inferred from the order of addition.
        """
        history = []
        for i, (pose, accepted) in enumerate(zip(self.poses, self.accepted_flags)):
            if accepted:
                score, label = self.compute()
                # Use the frame index (i) as a proxy - in real usage this should
                # be replaced with actual frame indices from the video
                history.append((i, score, label))
        return history
