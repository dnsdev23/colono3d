"""Point cloud data structures and utilities."""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from .backprojection import CameraIntrinsics, estimate_point_cloud_density, backproject_depth_to_world


@dataclass
class PointCloud:
    """Represents a 3D point cloud with optional colors and metadata."""
    
    points: np.ndarray  # N x 3 array of 3D coordinates
    colors: Optional[np.ndarray] = None  # N x 3 array of RGB colors (0-255)
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Validate point cloud data."""
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(f"Points must be N x 3 array, got {self.points.shape}")
        
        if self.colors is not None:
            if self.colors.shape[0] != self.points.shape[0]:
                raise ValueError(f"Colors must have same number of points as points array")
            if self.colors.ndim != 2 or self.colors.shape[1] != 3:
                raise ValueError(f"Colors must be N x 3 array, got {self.colors.shape}")
    
    @property
    def num_points(self) -> int:
        """Get number of points in the cloud."""
        return len(self.points)
    
    @property
    def has_colors(self) -> bool:
        """Check if point cloud has color information."""
        return self.colors is not None
    
    @property
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get bounding box as (min_coords, max_coords)."""
        if self.num_points == 0:
            return np.zeros(3), np.zeros(3)
        return np.min(self.points, axis=0), np.max(self.points, axis=0)
    
    def get_density_stats(self, voxel_size: float = 0.001) -> Dict[str, float]:
        """Get point cloud density statistics."""
        return estimate_point_cloud_density(self.points, voxel_size)
    
    def save_ply(self, filepath: str) -> None:
        """Save point cloud as PLY file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if self.num_points == 0:
            raise ValueError("Cannot save empty point cloud")
        
        with open(filepath, 'w') as f:
            # PLY header
            f.write("ply\\n")
            f.write("format ascii 1.0\\n")
            f.write(f"element vertex {self.num_points}\\n")
            f.write("property float x\\n")
            f.write("property float y\\n")
            f.write("property float z\\n")
            
            if self.has_colors:
                f.write("property uchar red\\n")
                f.write("property uchar green\\n")
                f.write("property uchar blue\\n")
            
            f.write("end_header\\n")
            
            # Write points
            for i, point in enumerate(self.points):
                line = f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}"
                
                if self.has_colors:
                    color = self.colors[i]
                    line += f" {int(color[0])} {int(color[1])} {int(color[2])}"
                
                f.write(line + "\\n")
    
    def save_json(self, filepath: str) -> None:
        """Save point cloud metadata as JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'num_points': self.num_points,
            'has_colors': self.has_colors,
            'bounds': {
                'min': self.bounds[0].tolist(),
                'max': self.bounds[1].tolist()
            },
            'density_stats': self.get_density_stats(),
        }
        
        if self.metadata:
            data['metadata'] = self.metadata
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load_ply(cls, filepath: str) -> 'PointCloud':
        """Load point cloud from PLY file."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"PLY file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Parse header
        vertex_start = None
        has_colors = False
        
        for i, line in enumerate(lines):
            if line.strip() == "end_header":
                vertex_start = i + 1
                break
            
            if "property uchar red" in line:
                has_colors = True
        
        if vertex_start is None:
            raise ValueError("Invalid PLY file: end_header not found")
        
        # Parse vertices
        points = []
        colors = []
        
        for line in lines[vertex_start:]:
            if line.strip() == "":
                continue
            
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            point = [float(parts[0]), float(parts[1]), float(parts[2])]
            points.append(point)
            
            if has_colors and len(parts) >= 6:
                color = [int(parts[3]), int(parts[4]), int(parts[5])]
                colors.append(color)
        
        points = np.array(points)
        colors = np.array(colors) if colors else None
        
        return cls(points=points, colors=colors)


class PointCloudBuilder:
    """Builder class for accumulating point clouds from multiple frames."""
    
    def __init__(self, intrinsics: CameraIntrinsics, voxel_size: float = 0.001):
        self.intrinsics = intrinsics
        self.voxel_size = voxel_size
        self.points = []
        self.colors = []
        self.metadata = []
        
    def add_frame(self, depth: np.ndarray, pose: np.ndarray, 
                  frame_id: int, confidence: float, **frame_metadata) -> None:
        """Add depth frame with pose to point cloud.
        
        Args:
            depth: Depth map (H, W) in meters
            pose: 4x4 transformation matrix (world <- camera)
            frame_id: Frame identifier
            confidence: Tracking confidence (0-1)
            frame_metadata: Additional metadata for this frame
        """
        # Get point cloud from this frame
        frame_points, frame_colors = create_point_cloud_from_depth(
            depth, self.intrinsics.K, pose
        )
        
        # Add metadata
        frame_metadata.update({
            'frame_id': frame_id,
            'confidence': confidence,
            'num_points': len(frame_points),
        })
        
        # Store for accumulation
        self.points.append(frame_points)
        self.colors.append(frame_colors)
        self.metadata.append(frame_metadata)
    
    def get_cumulative_cloud(self) -> PointCloud:
        """Get accumulated point cloud from all frames."""
        if not self.points:
            return PointCloud(points=np.empty((0, 3)))
        
        # Concatenate all points and colors
        all_points = np.vstack(self.points)
        all_colors = np.vstack(self.colors) if self.colors[0] is not None else None
        
        # Combine metadata
        combined_metadata = {
            'num_frames': len(self.points),
            'total_points': len(all_points),
            'voxel_size': self.voxel_size,
            'frames': self.metadata,
        }
        
        return PointCloud(points=all_points, colors=all_colors, metadata=combined_metadata)
    
    def get_submap_clouds(self) -> List[PointCloud]:
        """Get point clouds grouped by submaps (if tracking loss occurred)."""
        # This is a placeholder - in a real implementation, you'd group by
        # tracking loss events or confidence thresholds
        submaps = []
        
        if not self.points:
            return submaps
        
        # Simple submap splitting based on confidence
        current_submap_points = []
        current_submap_colors = []
        current_submap_metadata = []
        
        for i, (points, colors, meta) in enumerate(zip(self.points, self.colors, self.metadata)):
            # Start new submap if confidence is too low
            if meta['confidence'] < 0.6 and current_submap_points:
                # Finish current submap
                submap = PointCloud(
                    points=np.vstack(current_submap_points),
                    colors=np.vstack(current_submap_colors) if current_submap_colors[0] is not None else None,
                    metadata={'frames': current_submap_metadata}
                )
                submaps.append(submap)
                
                # Start new submap
                current_submap_points = [points]
                current_submap_colors = [colors]
                current_submap_metadata = [meta]
            else:
                current_submap_points.append(points)
                current_submap_colors.append(colors)
                current_submap_metadata.append(meta)
        
        # Add final submap
        if current_submap_points:
            submap = PointCloud(
                points=np.vstack(current_submap_points),
                colors=np.vstack(current_submap_colors) if current_submap_colors[0] is not None else None,
                metadata={'frames': current_submap_metadata}
            )
            submaps.append(submap)
        
        return submaps
    
    def clear(self) -> None:
        """Clear accumulated point clouds."""
        self.points = []
        self.colors = []
        self.metadata = []


def create_point_cloud_from_depth(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Create point cloud from depth map with camera pose.
    
    Args:
        depth: Depth map as numpy array (H, W) in meters
        K: 3x3 camera intrinsic matrix
        T_wc: 4x4 transformation matrix (world <- camera)
        
    Returns:
        Tuple of (points, colors) where:
        - points: N x 3 array of 3D points in world coordinates
        - colors: N x 3 array of RGB colors (0-255)
    """
    # Get world coordinates
    world_points = backproject_depth_to_world(depth, K, T_wc)
    
    # Get corresponding pixel coordinates for color extraction
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
    
    # Flatten all arrays
    points_flat = world_points.reshape(-1, 3)
    colors_flat = np.stack([u.flatten(), v.flatten(), np.ones_like(u.flatten())], axis=1).astype(np.uint8)
    
    # Remove invalid points (zero depth)
    valid_mask = depth.flatten() > 0
    valid_points = points_flat[valid_mask]
    valid_colors = colors_flat[valid_mask]
    
    return valid_points, valid_colors