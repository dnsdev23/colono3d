"""Simple sub‑map manager.

The manager tracks the current active sub‑map, closes it when tracking fails
or when a configurable number of consecutive rejected frames is reached, and
creates a new sub‑map.  It stores points (as 3‑D tuples) for each sub‑map and can
export them as PLY files using VTK (export functionality is optional for the
prototype).
"""

from __future__ import annotations

from typing import List, Tuple
from pathlib import Path

from .types import SubmapConfig


class SubmapManager:
    """Manage a series of sub‑maps during a reconstruction run.

    Parameters
    ----------
    min_submap_frames : int
        Minimum number of frames before a sub‑map can be closed.
    max_consecutive_rejected : int
        After this many rejected frames in a row the current sub‑map is closed
        and a new one starts.
    """

    def __init__(self, min_submap_frames: int = 10, max_consecutive_rejected: int = 10):
        self.min_submap_frames = min_submap_frames
        self.max_consecutive_rejected = max_consecutive_rejected
        self.submaps: List[SubmapConfig] = []
        self.current: SubmapConfig | None = None
        self.consecutive_rejected = 0

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------
    def start_new(self, frame_id: int) -> None:
        """Create a fresh sub‑map beginning at *frame_id*.
        The previous sub‑map (if any) is closed automatically.
        """
        if self.current is not None:
            # Close previous sub‑map (if it meets the min‑frame requirement)
            if self.current.num_frames >= self.min_submap_frames:
                self.current.close(self.current.end_frame, status="completed")
            else:
                self.current.close(self.current.end_frame, status="failed")
            self.submaps.append(self.current)
        submap_id = len(self.submaps)
        self.current = SubmapConfig(submap_id=submap_id, start_frame=frame_id)
        self.consecutive_rejected = 0

    def add_point(self, pt: Tuple[float, float, float], accepted: bool, frame_id: int) -> None:
        """Add a point to the active sub‑map.
        *pt* is the 3‑D point in world coordinates.
        *accepted* indicates whether the frame passed the quality gate.
        """
        if self.current is None:
            self.start_new(frame_id)
        if accepted:
            self.current.accept_point(pt)
            self.consecutive_rejected = 0
        else:
            self.current.add_point(pt)  # keep point for completeness
            self.consecutive_rejected += 1
            # If we have too many rejected frames, start a new sub‑map.
            if self.consecutive_rejected >= self.max_consecutive_rejected:
                self.start_new(frame_id)

    def finalize(self, last_frame: int) -> None:
        """Close the active sub‑map (if any) at the end of processing."""
        if self.current is not None:
            # close with appropriate status based on frame count
            status = "completed" if self.current.num_frames >= self.min_submap_frames else "failed"
            self.current.close(last_frame, status=status)
            self.submaps.append(self.current)
            self.current = None

    def get_submaps(self) -> List[SubmapConfig]:
        return self.submaps

    def save(self, out_dir: Path) -> None:
        """Export each sub‑map as a PLY file and a JSON metadata file.

        The function creates ``out_dir`` if it does not exist and writes:
        * ``submap_<id>.ply`` – point cloud for that sub‑map
        * ``submaps.json`` – list of sub‑map metadata dictionaries
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        import json
        from .types import SubmapConfig
        from colrecon.recon.export import write_ply
        meta = []
        for sm in self.submaps:
            pts = np.asarray(sm.points, dtype=np.float32)
            write_ply(pts, out_dir / f"submap_{sm.submap_id}.ply")
            meta.append(sm.to_dict())
        if self.current is not None:
            sm = self.current
            pts = np.asarray(sm.points, dtype=np.float32)
            write_ply(pts, out_dir / f"submap_{sm.submap_id}.ply")
            meta.append(sm.to_dict())
        with open(out_dir / "submaps.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
