"""Tests for the turning scorer heuristic."""

import numpy as np

from colrecon.turning.scorer import TurningScorer

def _make_pose(z_translation: float, angle_rad: float = 0.0) -> np.ndarray:
    """Create a simple pose with a forward translation and optional yaw rotation.
    Rotation around the Y‑axis (up) is applied for simplicity.
    """
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    # Rotation matrix around Y
    R = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ])
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R
    pose[:3, 3] = np.array([0, 0, z_translation], dtype=np.float32)
    return pose

def test_turning_scorer_detects_rotation():
    scorer = TurningScorer(window_size=5, angle_thresh=0.3, progress_thresh=0.01)
    # Add a sequence of poses with increasing yaw, simulating a turn.
    for i in range(5):
        angle = i * 0.2  # radians
        pose = _make_pose(z_translation=0.5, angle_rad=angle)
        scorer.add_pose(pose, accepted=True)
    score, label = scorer.compute()
    # With rotation the angular velocity should exceed the threshold, yielding a non‑zero score.
    assert score > 0.0
    assert label in {"approaching", "turning"}

def test_turning_scorer_no_rotation_low_score():
    scorer = TurningScorer(window_size=5, angle_thresh=0.3, progress_thresh=0.01)
    # Straight forward poses (no rotation)
    for _ in range(5):
        pose = _make_pose(z_translation=0.5, angle_rad=0.0)
        scorer.add_pose(pose, accepted=True)
    score, label = scorer.compute()
    # No rotation => score should be near zero and label "none"
    assert score < 0.1
    assert label == "none"
