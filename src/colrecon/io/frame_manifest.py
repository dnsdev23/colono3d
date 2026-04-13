"""Frame manifest utilities for colonoscopy reconstruction."""

import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
from dataclasses import asdict

from colrecon.types.records import FrameRecord


def save_manifest(
    frame_records: List[FrameRecord],
    output_dir: str,
    format: str = 'json'
) -> None:
    """Save frame records to manifest file.
    
    Args:
        frame_records: List of FrameRecord objects
        output_dir: Directory to save manifest files
        format: File format ('json' or 'csv')
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if format == 'json':
        manifest_path = output_dir / 'frame_manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump([asdict(r) for r in frame_records], f, indent=2)
    
    elif format == 'csv':
        manifest_path = output_dir / 'frame_manifest.csv'
        with open(manifest_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=asdict(frame_records[0]).keys())
            writer.writeheader()
            writer.writerows([asdict(r) for r in frame_records])
    
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_manifest(manifest_path: str) -> List[FrameRecord]:
    """Load frame records from manifest file.
    
    Args:
        manifest_path: Path to manifest file
        
    Returns:
        List of FrameRecord objects
    """
    manifest_path = Path(manifest_path)
    
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    
    if manifest_path.suffix.lower() == '.json':
        with open(manifest_path, 'r') as f:
            data = json.load(f)
        return [FrameRecord.from_dict(item) for item in data]
    
    elif manifest_path.suffix.lower() == '.csv':
        df = pd.read_csv(manifest_path)
        return [FrameRecord(**row.to_dict()) for _, row in df.iterrows()]
    
    else:
        raise ValueError(f"Unsupported file format: {manifest_path.suffix}")


def create_frame_manifest(
    video_path: str,
    output_dir: str,
    frame_stride: int = 1,
    max_frames: Optional[int] = None
) -> List[FrameRecord]:
    """Create frame manifest from video file.
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save frames and manifest
        frame_stride: Extract every N-th frame
        max_frames: Maximum number of frames to extract
        
    Returns:
        List of FrameRecord objects
    """
    from .video_reader import extract_video_frames
    
    return extract_video_frames(
        video_path=video_path,
        output_dir=output_dir,
        frame_stride=frame_stride,
        max_frames=max_frames
    )


def get_frame_stats(frame_records: List[FrameRecord]) -> Dict[str, Any]:
    """Compute statistics for frame records.
    
    Args:
        frame_records: List of FrameRecord objects
        
    Returns:
        Dictionary with frame statistics
    """
    if not frame_records:
        return {
            'total_frames': 0,
            'accepted_frames': 0,
            'accepted_ratio': 0.0,
            'total_duration': 0.0,
            'fps': 0.0,
        }
    
    total_frames = len(frame_records)
    accepted_frames = sum(1 for r in frame_records if r.accepted)
    accepted_ratio = accepted_frames / total_frames if total_frames > 0 else 0.0
    
    # Calculate duration
    first_timestamp = min(r.timestamp_sec for r in frame_records)
    last_timestamp = max(r.timestamp_sec for r in frame_records)
    total_duration = last_timestamp - first_timestamp
    
    # Calculate average FPS
    if total_duration > 0 and len(frame_records) > 1:
        fps = (len(frame_records) - 1) / total_duration
    else:
        fps = 0.0
    
    return {
        'total_frames': total_frames,
        'accepted_frames': accepted_frames,
        'accepted_ratio': accepted_ratio,
        'total_duration': total_duration,
        'fps': fps,
        'first_timestamp': first_timestamp,
        'last_timestamp': last_timestamp,
    }