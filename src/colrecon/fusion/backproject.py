"""Depth to 3D point cloud back-projection."""

import numpy as np
from typing import Tuple, Optional, Dict, Any
import cv2


def backproject_depth_to_points(
    depth_map: np.ndarray,
    pose_matrix: np.ndarray,
    camera_intrinsics: np.ndarray,
    mask: Optional[np.ndarray] = None,
    subsample_factor: int = 1
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Back-project depth map to 3D points using camera pose and intrinsics.
    
    Args:
        depth_map: Depth map as numpy array (H, W), dtype float32
        pose_matrix: 4x4 transformation matrix [world <- camera]
        camera_intrinsics: 3x3 camera matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        mask: Optional binary mask (H, W) to filter points
        subsample_factor: Factor to subsample points (1 = no subsampling)
        
    Returns:
        Tuple of (points, stats) where points is (N, 3) array and stats is dict
    """
    # Validate inputs
    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2:
        raise ValueError("Depth map must be 2D numpy array (H, W)")
    
    if pose_matrix.shape != (4, 4):
        raise ValueError("Pose matrix must be 4x4 transformation matrix")
    
    if camera_intrinsics.shape != (3, 3):
        raise ValueError("Camera intrinsics must be 3x3 matrix")
    
    # Create pixel grid
    height, width = depth_map.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    
    # Convert to homogeneous coordinates
    pixels = np.stack([u.flatten(), v.flatten(), np.ones_like(u.flatten())], axis=0)
    
    # Back-project to camera coordinates using depth
    if depth_map.dtype != np.float32:
        depth_map = depth_map.astype(np.float32)
    
    # Avoid division by zero
    valid_depth = depth_map.flatten() > 0
    depth_values = depth_map.flatten()
    
    # Compute camera coordinates (z = depth, x = u * z / fx, y = v * z / fy)
    fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]
    
    x_cam = (pixels[0] - cx) * depth_values / fx
    y_cam = (pixels[1] - cy) * depth_values / fy
    z_cam = depth_values
    
    # Combine to camera coordinate points
    camera_points = np.stack([x_cam, y_cam, z_cam], axis=1)
    
    # Apply mask if provided
    if mask is not None:
        if mask.shape != (height, width):
            raise ValueError("Mask must have same shape as depth map")
        valid_pixels = mask.flatten() > 0
        valid_depth = np.logical_and(valid_depth, valid_pixels)
    
    # Filter out invalid points
    valid_points = camera_points[valid_depth]
    
    # Transform to world coordinates using pose
    if valid_points.shape[0] > 0:
        # Add homogeneous coordinate
        valid_points_homo = np.hstack([valid_points, np.ones((valid_points.shape[0], 1))])
        
        # Apply transformation
        world_points_homo = pose_matrix @ valid_points_homo.T
        
        # Convert back to 3D
        world_points = world_points_homo[:3, :].T
    else:
        world_points = np.empty((0, 3))
    
    # Subsample if requested
    if subsample_factor > 1 and world_points.shape[0] > 0:
        # Random subsampling
        indices = np.random.choice(
            world_points.shape[0], 
            size=world_points.shape[0] // subsample_factor, 
            replace=False
        )
        world_points = world_points[indices]
    
    # Compute statistics
    stats = {
        'original_pixels': width * height,
        'valid_pixels': np.sum(valid_depth),
        'valid_ratio': np.sum(valid_depth) / (width * height),
        'final_points': world_points.shape[0],
        'subsample_factor': subsample_factor,
        'depth_min': np.min(depth_values[valid_depth]) if np.any(valid_depth) else 0,
        'depth_max': np.max(depth_values[valid_depth]) if np.any(valid_depth) else 0,
        'depth_mean': np.mean(depth_values[valid_depth]) if np.any(valid_depth) else 0,
        'pose_matrix': pose_matrix.tolist(),
    }
    
    return world_points, stats


def create_camera_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Create 3x3 camera intrinsics matrix.
    
    Args:
        fx: Focal length in x
        fy: Focal length in y  
        cx: Principal point x
        cy: Principal point y
        
    Returns:
        3x3 camera matrix
    """
    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)


def create_identity_pose() -> np.ndarray:
    """Create 4x4 identity transformation matrix.
    
    Returns:
        4x4 identity matrix
    """
    return np.eye(4, dtype=np.float32)


def create_pose_matrix(
    translation: np.ndarray,
    rotation: np.ndarray
) -> np.ndarray:
    """Create 4x4 transformation matrix from translation and rotation.
    
    Args:
        translation: 3D translation vector [tx, ty, tz]
        rotation: 3x3 rotation matrix
        
    Returns:
        4x4 transformation matrix
    """
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def create_inverse_pose(pose_matrix: np.ndarray) -> np.ndarray:
    """Create inverse of 4x4 transformation matrix.
    
    Args:
        pose_matrix: 4x4 transformation matrix
        
    Returns:
        4x4 inverse transformation matrix
    """
    # Extract rotation and translation
    rotation = pose_matrix[:3, :3]
    translation = pose_matrix[:3, 3]
    
    # Inverse: R^T * (-R^T * t)
    inv_rotation = rotation.T
    inv_translation = -inv_rotation @ translation
    
    # Create inverse pose
    inv_pose = np.eye(4, dtype=np.float32)
    inv_pose[:3, :3] = inv_rotation
    inv_pose[:3, 3] = inv_translation
    
    return inv_pose