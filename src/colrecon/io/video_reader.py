"""Video reading and frame extraction utilities."""

import cv2
import os
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import json
import pandas as pd
from datetime import datetime
import logging

from colrecon.types.records import FrameRecord


logger = logging.getLogger(__name__)


class VideoReader:
    """Video reader for colonoscopy reconstruction."""
    
    def __init__(self, video_path: str):
        """Initialize video reader.
        
        Args:
            video_path: Path to video file (mp4, avi, etc.)
        """
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Open video file
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
        
        logger.info(f"Loaded video: {video_path}")
        logger.info(f"  Resolution: {self.width}x{self.height}")
        logger.info(f"  FPS: {self.fps}")
        logger.info(f"  Frame count: {self.frame_count}")
        logger.info(f"  Duration: {self.duration:.2f} seconds")
    
    def extract_frames(
        self,
        output_dir: str,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ) -> List[FrameRecord]:
        """Extract frames from video and save to disk.
        
        Args:
            output_dir: Directory to save extracted frames
            frame_stride: Extract every N-th frame
            max_frames: Maximum number of frames to extract
            start_frame: Starting frame index
            end_frame: Ending frame index (exclusive)
            
        Returns:
            List of FrameRecord objects
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate frame range
        if end_frame is None:
            end_frame = self.frame_count
        end_frame = min(end_frame, self.frame_count)
        
        if start_frame >= end_frame:
            raise ValueError("start_frame must be less than end_frame")
        
        # Adjust for frame stride
        frame_indices = range(start_frame, end_frame, frame_stride)
        
        if max_frames is not None:
            frame_indices = list(frame_indices)[:max_frames]
        
        logger.info(f"Extracting {len(frame_indices)} frames from {start_frame} to {end_frame-1}")
        
        frame_records = []
        
        # Set starting time
        start_time = datetime.now()
        
        for i, frame_idx in enumerate(frame_indices):
            # Extract frame
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            
            if not ret:
                logger.warning(f"Could not read frame {frame_idx}")
                continue
            
            # Generate frame filename
            frame_filename = f"frame_{frame_idx:06d}.jpg"
            frame_path = output_dir / frame_filename
            
            # Save frame
            cv2.imwrite(str(frame_path), frame)
            
            # Calculate timestamp
            timestamp_sec = frame_idx / self.fps
            
            # Create frame record
            frame_record = FrameRecord(
                frame_id=frame_idx,
                timestamp_sec=timestamp_sec,
                image_path=str(frame_path),
                accepted=False,  # Will be set during quality gating
                blur_score=0.0,
                specular_ratio=0.0,
                contact_ratio=0.0,
                tracking_state="pending",
                submap_id=0
            )
            
            frame_records.append(frame_record)
            
            # Progress logging
            if (i + 1) % 100 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                logger.info(f"  Extracted {i+1}/{len(frame_indices)} frames in {elapsed:.2f}s")
        
        # Clean up
        self.cap.release()
        
        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f"Frame extraction completed in {elapsed:.2f}s")
        
        return frame_records
    
    def get_video_info(self) -> Dict[str, Any]:
        """Get video information.
        
        Returns:
            Dictionary with video properties
        """
        return {
            'path': str(self.video_path),
            'fps': self.fps,
            'frame_count': self.frame_count,
            'width': self.width,
            'height': self.height,
            'duration': self.duration,
            'file_size_mb': self.video_path.stat().st_size / (1024 * 1024),
        }
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()


def extract_video_frames(
    video_path: str,
    output_dir: str,
    frame_stride: int = 1,
    max_frames: Optional[int] = None,
    **kwargs
) -> List[FrameRecord]:
    """Convenience function to extract video frames.
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save frames
        frame_stride: Extract every N-th frame
        max_frames: Maximum frames to extract
        **kwargs: Additional arguments for VideoReader
        
    Returns:
        List of FrameRecord objects
    """
    with VideoReader(video_path) as reader:
        return reader.extract_frames(
            output_dir=output_dir,
            frame_stride=frame_stride,
            max_frames=max_frames,
            **kwargs
        )