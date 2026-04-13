"""Configuration and model classes for ColRecon system."""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from pathlib import Path


@dataclass
class CaseConfig:
    """Configuration for a single colonoscopy case."""
    
    # Case identification
    case_id: str = "default_case"
    
    # Video input
    video_path: str = "data/raw/colonoscopy.mp4"
    output_dir: str = "data/output/default_case"
    frame_stride: int = 1
    max_frames: Optional[int] = None
    
    # Preprocessing parameters
    brightness_target: float = 0.5
    clahe_clip_limit: float = 2.0
    
    # Quality gate thresholds
    max_blur_score: float = 100.0
    max_specular_ratio: float = 0.1
    max_contact_ratio: float = 0.8
    
    # Tracking parameters
    min_pose_confidence: float = 0.7
    max_consecutive_rejected: int = 10
    
    # Submap parameters
    min_submap_frames: int = 10
    submap_confidence_threshold: float = 0.5
    
    # Turning detection parameters
    turning_window_size: int = 30
    turning_score_threshold: float = 0.7
    angular_velocity_threshold: float = 0.5
    linear_velocity_threshold: float = 0.1
    
    # Camera intrinsics (default values, should be calibrated)
    camera_fx: float = 525.0
    camera_fy: float = 525.0
    camera_cx: float = 319.5
    camera_cy: float = 239.5
    camera_width: int = 640
    camera_height: int = 480
    
    # Depth estimation parameters
    depth_model_path: Optional[str] = None
    depth_model_type: str = "existing"
    depth_batch_size: int = 1
    depth_save_preview: bool = True
    
    # Logging parameters
    log_level: str = "INFO"
    log_to_file: bool = True
    log_file_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "case_id": self.case_id,
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "frame_stride": self.frame_stride,
            "max_frames": self.max_frames,
            "brightness_target": self.brightness_target,
            "clahe_clip_limit": self.clahe_clip_limit,
            "max_blur_score": self.max_blur_score,
            "max_specular_ratio": self.max_specular_ratio,
            "max_contact_ratio": self.max_contact_ratio,
            "min_pose_confidence": self.min_pose_confidence,
            "max_consecutive_rejected": self.max_consecutive_rejected,
            "min_submap_frames": self.min_submap_frames,
            "submap_confidence_threshold": self.submap_confidence_threshold,
            "turning_window_size": self.turning_window_size,
            "turning_score_threshold": self.turning_score_threshold,
            "angular_velocity_threshold": self.angular_velocity_threshold,
            "linear_velocity_threshold": self.linear_velocity_threshold,
            "camera_fx": self.camera_fx,
            "camera_fy": self.camera_fy,
            "camera_cx": self.camera_cx,
            "camera_cy": self.camera_cy,
            "camera_width": self.camera_width,
            "camera_height": self.camera_height,
            "depth_model_path": self.depth_model_path,
            "depth_model_type": self.depth_model_type,
            "depth_batch_size": self.depth_batch_size,
            "depth_save_preview": self.depth_save_preview,
            "log_level": self.log_level,
            "log_to_file": self.log_to_file,
            "log_file_path": self.log_file_path,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaseConfig":
        """Create from dictionary."""
        return cls(**data)
    
    def get_camera_matrix(self) -> np.ndarray:
        """Get camera intrinsics matrix."""
        return np.array([
            [self.camera_fx, 0, self.camera_cx],
            [0, self.camera_fy, self.camera_cy],
            [0, 0, 1]
        ])
    
    def get_camera_distortion(self) -> np.ndarray:
        """Get camera distortion coefficients (assuming zero for now)."""
        return np.zeros(5)  # [k1, k2, p1, p2, k3]


@dataclass
class SubmapConfig:
    """Configuration for a single submap."""
    
    submap_id: int
    start_frame: int
    end_frame: int
    num_frames: int
    num_accepted_frames: int
    status: str = "active"  # "active", "completed", "failed"
    
    # Performance metrics
    average_confidence: float = 0.0
    total_distance: float = 0.0
    total_rotation: float = 0.0
    
    # Point cloud info
    point_cloud_path: Optional[str] = None
    num_points: int = 0
    avg_point_density: float = 0.0
    
    # Metadata
    creation_time: Optional[str] = None
    completion_time: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "submap_id": self.submap_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "num_frames": self.num_frames,
            "num_accepted_frames": self.num_accepted_frames,
            "status": self.status,
            "average_confidence": self.average_confidence,
            "total_distance": self.total_distance,
            "total_rotation": self.total_rotation,
            "point_cloud_path": self.point_cloud_path,
            "num_points": self.num_points,
            "avg_point_density": self.avg_point_density,
            "creation_time": self.creation_time,
            "completion_time": self.completion_time,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubmapConfig":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class ProcessingStats:
    """Statistics for processing a case."""
    
    total_frames: int = 0
    accepted_frames: int = 0
    rejected_frames: int = 0
    tracking_uptime_ratio: float = 0.0
    num_submaps: int = 0
    total_points: int = 0
    average_turning_score: float = 0.0
    
    # Time statistics
    processing_time_sec: float = 0.0
    video_duration_sec: float = 0.0
    frames_per_second: float = 0.0
    
    # Quality statistics
    average_blur_score: float = 0.0
    average_specular_ratio: float = 0.0
    average_contact_ratio: float = 0.0
    
    # Failure statistics
    blur_rejections: int = 0
    specular_rejections: int = 0
    contact_rejections: int = 0
    tracking_failures: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_frames": self.total_frames,
            "accepted_frames": self.accepted_frames,
            "rejected_frames": self.rejected_frames,
            "tracking_uptime_ratio": self.tracking_uptime_ratio,
            "num_submaps": self.num_submaps,
            "total_points": self.total_points,
            "average_turning_score": self.average_turning_score,
            "processing_time_sec": self.processing_time_sec,
            "video_duration_sec": self.video_duration_sec,
            "frames_per_second": self.frames_per_second,
            "average_blur_score": self.average_blur_score,
            "average_specular_ratio": self.average_specular_ratio,
            "average_contact_ratio": self.average_contact_ratio,
            "blur_rejections": self.blur_rejections,
            "specular_rejections": self.specular_rejections,
            "contact_rejections": self.contact_rejections,
            "tracking_failures": self.tracking_failures,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProcessingStats":
        """Create from dictionary."""
        return cls(**data)