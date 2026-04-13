"""Data records for ColRecon system."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np
from datetime import datetime


@dataclass
class FrameRecord:
    """Record for a single video frame."""
    
    frame_id: int
    timestamp_sec: float
    image_path: str
    accepted: bool = False
    blur_score: float = 0.0
    specular_ratio: float = 0.0
    contact_ratio: float = 0.0
    tracking_state: str = "pending"
    submap_id: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_id": self.frame_id,
            "timestamp_sec": self.timestamp_sec,
            "image_path": self.image_path,
            "accepted": self.accepted,
            "blur_score": self.blur_score,
            "specular_ratio": self.specular_ratio,
            "contact_ratio": self.contact_ratio,
            "tracking_state": self.tracking_state,
            "submap_id": self.submap_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameRecord":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class PoseRecord:
    """Record for camera pose estimation."""
    
    frame_id: int
    submap_id: int
    T_wc: np.ndarray  # 4x4 transformation matrix [world <- camera]
    pose_confidence: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_id": self.frame_id,
            "submap_id": self.submap_id,
            "T_wc": self.T_wc.tolist(),
            "pose_confidence": self.pose_confidence,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PoseRecord":
        """Create from dictionary."""
        T_wc = np.array(data["T_wc"])
        return cls(
            frame_id=data["frame_id"],
            submap_id=data["submap_id"],
            T_wc=T_wc,
            pose_confidence=data["pose_confidence"],
        )


@dataclass
class DepthRecord:
    """Record for depth estimation."""
    
    frame_id: int
    depth_path: str
    depth_scale_status: str = "unknown"
    depth_valid_ratio: float = 0.0
    depth_stats: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_id": self.frame_id,
            "depth_path": self.depth_path,
            "depth_scale_status": self.depth_scale_status,
            "depth_valid_ratio": self.depth_valid_ratio,
            "depth_stats": self.depth_stats,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DepthRecord":
        """Create from dictionary."""
        return cls(
            frame_id=data["frame_id"],
            depth_path=data["depth_path"],
            depth_scale_status=data.get("depth_scale_status", "unknown"),
            depth_valid_ratio=data.get("depth_valid_ratio", 0.0),
            depth_stats=data.get("depth_stats", {}),
        )


@dataclass
class TurningRecord:
    """Record for turning point detection."""
    
    frame_id: int
    turning_score: float = 0.0
    lumen_shift_score: float = 0.0
    rotation_score: float = 0.0
    low_progress_score: float = 0.0
    event_label: str = "none"  # "none", "approaching", "turning"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_id": self.frame_id,
            "turning_score": self.turning_score,
            "lumen_shift_score": self.lumen_shift_score,
            "rotation_score": self.rotation_score,
            "low_progress_score": self.low_progress_score,
            "event_label": self.event_label,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TurningRecord":
        """Create from dictionary."""
        return cls(
            frame_id=data["frame_id"],
            turning_score=data.get("turning_score", 0.0),
            lumen_shift_score=data.get("lumen_shift_score", 0.0),
            rotation_score=data.get("rotation_score", 0.0),
            low_progress_score=data.get("low_progress_score", 0.0),
            event_label=data.get("event_label", "none"),
        )


@dataclass
class ProcessingResult:
    """Container for processing results."""
    
    frame_records: List[FrameRecord]
    pose_records: List[PoseRecord]
    depth_records: List[DepthRecord]
    turning_records: List[TurningRecord]
    submap_configs: List[Dict[str, Any]]
    
    # Summary statistics
    total_frames: int = 0
    accepted_frames: int = 0
    tracking_uptime_ratio: float = 0.0
    num_submaps: int = 0
    total_points: int = 0
    average_turning_score: float = 0.0
    processing_time_sec: float = 0.0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_records": [r.to_dict() for r in self.frame_records],
            "pose_records": [r.to_dict() for r in self.pose_records],
            "depth_records": [r.to_dict() for r in self.depth_records],
            "turning_records": [r.to_dict() for r in self.turning_records],
            "submap_configs": self.submap_configs,
            "summary": {
                "total_frames": self.total_frames,
                "accepted_frames": self.accepted_frames,
                "tracking_uptime_ratio": self.tracking_uptime_ratio,
                "num_submaps": self.num_submaps,
                "total_points": self.total_points,
                "average_turning_score": self.average_turning_score,
                "processing_time_sec": self.processing_time_sec,
                "start_time": self.start_time.isoformat() if self.start_time else None,
                "end_time": self.end_time.isoformat() if self.end_time else None,
            }
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProcessingResult":
        """Create from dictionary."""
        return cls(
            frame_records=[FrameRecord.from_dict(r) for r in data["frame_records"]],
            pose_records=[PoseRecord.from_dict(r) for r in data["pose_records"]],
            depth_records=[DepthRecord.from_dict(r) for r in data["depth_records"]],
            turning_records=[TurningRecord.from_dict(r) for r in data["turning_records"]],
            submap_configs=data["submap_configs"],
            **data["summary"]
        )