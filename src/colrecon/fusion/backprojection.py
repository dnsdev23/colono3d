"""Depth map back-projection utilities."""

import numpy as np
from typing import Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    width: int  # Image width
    height: int  # Image height
    
    @property
    def K(self) -> np.ndarray:
        """Get 3x3 camera intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    @property
    def K_inv(self) -> np.ndarray:
        """Get inverse of camera intrinsic matrix."""
        return np.linalg.inv(self.K)


def backproject_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Back-project depth map to 3D points in camera coordinates.
    
    Args:
        depth: Depth map as numpy array (H, W) in meters
        K: 3x3 camera intrinsic matrix
        
    Returns:
        N x 3 array of 3D points in camera coordinates
    """
    if depth.ndim != 2:
        raise ValueError(f"Depth map must be 2D, got {depth.ndim}D")
    if K.shape != (3, 3):
        raise ValueError(f"Camera matrix must be 3x3, got {K.shape}")
    
    height, width = depth.shape
    
    # Create pixel coordinate grids
    u, v = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
    
    # Convert to homogeneous coordinates
    pixels = np.stack([u.flatten(), v.flatten(), np.ones_like(u.flatten())], axis=0)
    
    # Back-project through camera intrinsics
    K_inv = np.linalg.inv(K)
    camera_coords = K_inv @ pixels
    
    # Scale by depth and add z=1 for valid pixels
    valid_depth = depth.flatten()
    valid_mask = valid_depth > 0
    
    # Only process valid depth pixels
    points_3d = np.zeros((3, len(valid_depth)))
    points_3d[:, valid_mask] = camera_coords[:, valid_mask] * valid_depth[valid_mask]
    
    return points_3d.T  # Return as N x 3


def backproject_depth_to_world(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
    """Back-project depth map to 3D points in world coordinates.
    
    Args:
        depth: Depth map as numpy array (H, W) in meters
        K: 3x3 camera intrinsic matrix
        T_wc: 4x4 transformation matrix (world <- camera)
        
    Returns:
        N x 3 array of 3D points in world coordinates
    """
    # Get camera coordinates first
    camera_points = backproject_depth(depth, K)
    
    # Convert to homogeneous coordinates
    camera_points_homo = np.hstack([camera_points, np.ones((camera_points.shape[0], 1))])
    
    # Transform to world coordinates
    world_points_homo = T_wc @ camera_points_homo.T
    
    return world_points_homo.T[:, :3]  # Return as N x 3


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


def estimate_point_cloud_density(points: np.ndarray, voxel_size: float = 0.001) -> Dict[str, float]:
    """Estimate point cloud density statistics.
    
    Args:
        points: N x 3 array of 3D points
        voxel_size: Size of voxels for density calculation (meters)
        
    Returns:
        Dictionary with density statistics
    """
    if len(points) == 0:
        return {
            'num_points': 0,
            'density': 0.0,
            'avg_spacing': 0.0,
            'bbox_volume': 0.0,
        }
    
    # Calculate bounding box
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)
    bbox_volume = np.prod(max_coords - min_coords)
    
    # Estimate density using voxel counting
    if bbox_volume > 0:
        estimated_voxels = bbox_volume / (voxel_size ** 3)
        density = len(points) / estimated_voxels
    else:
        density = 0.0
    
    # Estimate average spacing
    if len(points) > 1:
        # Use k-nearest neighbors approximation for simplicity
        from scipy.spatial.distance import cdist
        distances = cdist(points[::max(1, len(points)//1000)], points[::max(1, len(points)//1000)])  # Sample for performance
        np.fill_diagonal(distances, np.inf)
        avg_spacing = np.mean(np.min(distances, axis=1))
    else:
        avg_spacing = 0.0
    
    return {
        'num_points': len(points),
        'density': density,
        'avg_spacing': avg_spacing,
        'bbox_volume': bbox_volume,
        'min_coords': min_coords.tolist(),
        'max_coords': max_coords.tolist(),
    }