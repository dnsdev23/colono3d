"""Pipeline orchestrator for a single colonoscopy reconstruction case.

The orchestrator follows the high‑level steps outlined in the TODO list:

1. Load configuration (already handled by the CLI).
2. Open the video and iterate over frames according to stride/max‑frames.
3. For each frame:
   * Apply the quality gate.
   * Estimate depth.
   * Estimate pose via the mock tracker.
   * Back‑project depth to 3‑D points and transform into world coordinates.
   * Update the sub‑map manager and turning scorer.
4. After processing, summarise results into a :class:`ProcessingResult`.

All heavy external dependencies (deep‑learning models, SLAM) are intentionally
omitted – the mock components provide deterministic behaviour suitable for a
prototype.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List

from colrecon.utils.depth import get_default_estimator
from colrecon.tracking.mock_backend import MockTrackerBackend
from colrecon.quality.gate import QualityGate
from colrecon.submaps.manager import SubmapManager
from colrecon.turning.scorer import TurningScorer
from colrecon.types.records import ProcessingResult
from colrecon.types.models import CaseConfig


@dataclass
class ProcessingResult:
    total_frames: int
    accepted_frames: int
    tracking_uptime_ratio: float
    num_submaps: int
    total_points: int
    average_turning_score: float
    final_turning_label: str


def _backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert a depth map to 3‑D points in camera coordinates.

    This mirrors the helper used in the UI prototype.
    """
    h, w = depth.shape
    i, j = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    z = depth.ravel()
    x = (j.ravel() - K[0, 2]) * z / K[0, 0]
    y = (i.ravel() - K[1, 2]) * z / K[1, 1]
    pts = np.vstack((x, y, z)).T
    return pts


def process_case(cfg) -> ProcessingResult:
    """Run the full reconstruction pipeline for a single case.

    This function now also writes the final point cloud (PLY), submap point
    clouds, and turning‑score CSV into ``cfg.output_dir``.
    """
    """Run the full reconstruction pipeline for a single case.

    Parameters
    ----------
    cfg : colrecon.types.models.CaseConfig
        Configuration loaded by ``colrecon.utils.config.load_config``.
    """
    # ------------------------------------------------------------------
    # Initialise components
    from colrecon.recon.export import write_ply, write_turning_csv
    import os
    from pathlib import Path
    import numpy as np
    # ------------------------------------------------------------------
    depth_estimator = get_default_estimator()
    tracker = MockTrackerBackend()
    quality_gate = QualityGate(
        max_blur_score=cfg.max_blur_score,
        max_specular_ratio=cfg.max_specular_ratio,
        max_contact_ratio=cfg.max_contact_ratio,
    )
    submap_manager = SubmapManager(
        min_submap_frames=cfg.min_submap_frames,
        max_consecutive_rejected=cfg.max_consecutive_rejected,
    )
    turning_scorer = TurningScorer(
        window_size=cfg.turning_window_size,
        angle_thresh=cfg.angular_velocity_threshold,
        progress_thresh=cfg.linear_velocity_threshold,
    )

    # Camera intrinsics – derived from config (fallback to defaults)
    fx = getattr(cfg, "camera_fx", 525.0)
    fy = getattr(cfg, "camera_fy", 525.0)
    cx = getattr(cfg, "camera_cx", 319.5)
    cy = getattr(cfg, "camera_cy", 239.5)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    # ------------------------------------------------------------------
    # Open video
    # Prepare containers for final outputs
    all_points: list[np.ndarray] = []
    turning_records: list[tuple[int, float, str]] = []
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(str(cfg.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {cfg.video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = cfg.frame_stride if cfg.frame_stride and cfg.frame_stride > 0 else 1
    max_frames = cfg.max_frames

    frame_indices = list(range(0, total_frames, stride))
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    # ------------------------------------------------------------------
    # Run processing loop
    # ------------------------------------------------------------------
    tracker.initialize()
    submap_manager.start_new(frame_id=0)

    accepted_cnt = 0
    total_pts = 0

    for idx, frame_idx in enumerate(frame_indices):
        # Seek and read frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Quality gate
        decision = quality_gate.evaluate(rgb)

        # Depth estimation (always executed – cheap mock)
        depth, _ = depth_estimator.predict(rgb)

        # Pose estimation
        pose, conf = tracker.process_frame(rgb, frame_idx)

        # Back‑project and transform to world coordinates
        pts_cam = _backproject(depth, K)
        num = pts_cam.shape[0]
        hom = np.hstack((pts_cam, np.ones((num, 1), dtype=np.float32)))
        pts_world = (pose @ hom.T).T[:, :3]

        # Accumulate points for final cloud export
        all_points.append(pts_world)

        # Sub‑map manager – store points regardless of acceptance, but mark status
        for p in pts_world:
            submap_manager.add_point(p.tolist(), decision.accepted, frame_idx)

        # Turning scorer – always updated for continuity
        turning_scorer.add_pose(pose, decision.accepted)

        if decision.accepted:
            accepted_cnt += 1
            total_pts += pts_world.shape[0]

    # ------------------------------------------------------------------
    # Finalise and summarise
    # Consolidate all points into a single array for export
    if all_points:
        cloud = np.vstack(all_points)
    else:
        cloud = np.empty((0, 3), dtype=np.float32)

    # Export overall point cloud
    output_dir = Path(cfg.output_dir)
    write_ply(cloud, output_dir / "cloud.ply")

    # Export submaps (each submap already holds its points)
    submap_manager.save(output_dir / "submaps")

    # Export turning scores CSV – collect from the scorer
    # The TurningScorer keeps an internal history of (frame, score, label)
    turning_records = turning_scorer.get_history()  # returns list of tuples
    write_turning_csv(turning_records, output_dir / "turning.csv")

    cap.release()
    submap_manager.finalize(frame_idx)
    final_score, final_label = turning_scorer.compute()
    submaps = submap_manager.get_submaps()
    total_processed = len(frame_indices)
    tracking_uptime = accepted_cnt / total_processed if total_processed else 0.0

    result = ProcessingResult(
        total_frames=total_processed,
        accepted_frames=accepted_cnt,
        tracking_uptime_ratio=tracking_uptime,
        num_submaps=len(submaps),
        total_points=total_pts,
        average_turning_score=final_score,
        final_turning_label=final_label,
    )
    return result
