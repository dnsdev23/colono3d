"""Geometry utilities for ColRecon system."""

import numpy as np
from typing import List, Tuple, Optional


def create_transformation_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Create 4x4 transformation matrix from rotation and translation.
    
    Args:
        rotation: 3x3 rotation matrix
        translation: 3x1 translation vector
        
    Returns:
        4x4 transformation matrix [world <- camera]
    """
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation.flatten()
    return T


def decompose_transformation_matrix(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose 4x4 transformation matrix into rotation and translation.
    
    Args:
        T: 4x4 transformation matrix
        
    Returns:
        Tuple of (rotation, translation)
    """
    rotation = T[:3, :3]
    translation = T[:3, 3]
    return rotation, translation


def rotation_matrix_to_euler_angles(R: np.ndarray, order: str = 'xyz') -> np.ndarray:
    """Convert rotation matrix to Euler angles.
    
    Args:
        R: 3x3 rotation matrix
        order: Euler angle order (e.g., 'xyz', 'zyx')
        
    Returns:
        Euler angles in radians
    """
    # Implementation based on common Euler angle conversion
    # This is a simplified version - may need adjustment for specific use case
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    
    singular = sy < 1e-6
    
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0
    
    if order.lower() == 'xyz':
        return np.array([x, y, z])
    elif order.lower() == 'zyx':
        return np.array([z, y, x])
    else:
        raise ValueError(f"Unsupported Euler angle order: {order}")


def euler_angles_to_rotation_matrix(euler: np.ndarray, order: str = 'xyz') -> np.ndarray:
    """Convert Euler angles to rotation matrix.
    
    Args:
        euler: Euler angles in radians
        order: Euler angle order
        
    Returns:
        3x3 rotation matrix
    """
    if order.lower() == 'xyz':
        rx, ry, rz = euler
    elif order.lower() == 'zyx':
        rz, ry, rx = euler
    else:
        raise ValueError(f"Unsupported Euler angle order: {order}")
    
    # Create individual rotation matrices
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    
    # Combine rotations
    if order.lower() == 'xyz':
        return Rz @ Ry @ Rx
    elif order.lower() == 'zyx':
        return Rx @ Ry @ Rz


def compute_trajectory_metrics(poses: List[np.ndarray]) -> dict:
    """Compute trajectory metrics from a list of poses.
    
    Args:
        poses: List of 4x4 transformation matrices
        
    Returns:
        Dictionary with trajectory metrics
    """
    if len(poses) < 2:
        return {
            'total_distance': 0.0,
            'total_rotation': 0.0,
            'average_linear_velocity': 0.0,
            'average_angular_velocity': 0.0,
        }
    
    # Extract positions
    positions = np.array([pose[:3, 3] for pose in poses])
    
    # Compute distances between consecutive frames
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    total_distance = np.sum(distances)
    
    # Compute rotations
    rotations = [pose[:3, :3] for pose in poses]
    angular_distances = []
    for i in range(len(rotations) - 1):
        R_diff = rotations[i+1].T @ rotations[i]
        # Compute rotation angle from trace
        trace = np.trace(R_diff)
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        angular_distances.append(angle)
    
    total_rotation = np.sum(angular_distances) if angular_distances else 0.0
    
    # Compute velocities (assuming 1 time unit between frames)
    average_linear_velocity = np.mean(distances) if distances else 0.0
    average_angular_velocity = np.mean(angular_distances) if angular_distances else 0.0
    
    return {
        'total_distance': float(total_distance),
        'total_rotation': float(total_rotation),
        'average_linear_velocity': float(average_linear_velocity),
        'average_angular_velocity': float(average_angular_velocity),
        'num_poses': len(poses),
    }


def pose_distance(T1: np.ndarray, T2: np.ndarray) -> Tuple[float, float]:
    """Compute distance between two poses.
    
    Args:
        T1, T2: 4x4 transformation matrices
        
    Returns:
        Tuple of (position_distance, rotation_distance)
    """
    # Position distance
    pos_dist = np.linalg.norm(T1[:3, 3] - T2[:3, 3])
    
    # Rotation distance
    R_diff = T1[:3, :3].T @ T2[:3, :3]
    trace = np.trace(R_diff)
    rot_dist = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    
    return pos_dist, rot_dist