"""Input/output utilities for depth maps."""

import numpy as np
import os
from pathlib import Path
from typing import Optional, Dict, Any
import json
from PIL import Image

import cv2


def save_depth_map(
    depth_map: np.ndarray,
    path: str,
    save_preview: bool = True,
    preview_size: tuple = (512, 512),
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Save depth map to file.
    
    Args:
        depth_map: Depth map as numpy array (H, W)
        path: Path to save the depth map (.npy or .png)
        save_preview: Whether to save a preview image
        preview_size: Size of the preview image (width, height)
        metadata: Optional metadata to save alongside the depth map
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save depth map
    if path.suffix.lower() == '.npy':
        np.save(path, depth_map)
    elif path.suffix.lower() == '.png':
        # Convert depth to 16-bit PNG for better precision
        # Normalize to 16-bit range
        depth_normalized = np.nan_to_num(depth_map, nan=0.0)
        if depth_normalized.max() > 0:
            depth_normalized = (depth_normalized / depth_normalized.max() * 65535).astype(np.uint16)
        else:
            depth_normalized = np.zeros_like(depth_map, dtype=np.uint16)
        
        cv2.imwrite(str(path), depth_normalized)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    
    # Save preview image
    if save_preview:
        preview_path = path.with_suffix('.png')
        
        # Normalize depth for visualization
        depth_normalized = np.nan_to_num(depth_map, nan=0.0)
        if depth_normalized.max() > 0:
            depth_normalized = (depth_normalized - depth_normalized.min()) / (depth_normalized.max() - depth_normalized.min())
        else:
            depth_normalized = np.zeros_like(depth_map)
        
        # Convert to 8-bit and save as RGB
        depth_8bit = (depth_normalized * 255).astype(np.uint8)
        depth_rgb = cv2.cvtColor(depth_8bit, cv2.COLOR_GRAY2RGB)
        
        # Resize if needed
        if preview_size:
            depth_rgb = cv2.resize(depth_rgb, preview_size, interpolation=cv2.INTER_AREA)
        
        cv2.imwrite(str(preview_path), depth_rgb)
    
    # Save metadata
    if metadata:
        metadata_path = path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)


def load_depth_map(path: str) -> tuple:
    """Load depth map from file.
    
    Args:
        path: Path to the depth map file (.npy, .png, or .tiff)
        
    Returns:
        Tuple of (depth_map, metadata)
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Depth map file not found: {path}")
    
    # Load depth map
    if path.suffix.lower() == '.npy':
        depth_map = np.load(path)
    elif path.suffix.lower() == '.png':
        # Load as 16-bit and convert back to float
        depth_uint16 = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth_uint16.dtype == np.uint16:
            depth_map = depth_uint16.astype(np.float32) / 65535.0
        else:
            depth_map = depth_uint16.astype(np.float32) / 255.0
    elif path.suffix.lower() == '.tiff':
        depth_map = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    
    # Load metadata
    metadata = {}
    metadata_path = path.with_suffix('.json')
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    return depth_map, metadata


def save_depth_sequence(
    depth_maps: list,
    base_path: str,
    format: str = 'npy',
    save_previews: bool = True,
    metadata_list: Optional[list] = None
) -> list:
    """Save a sequence of depth maps.
    
    Args:
        depth_maps: List of depth maps
        base_path: Base path for saving (will append frame number)
        format: File format ('npy' or 'png')
        save_previews: Whether to save preview images
        metadata_list: Optional list of metadata for each depth map
        
    Returns:
        List of file paths where depth maps were saved
    """
    base_path = Path(base_path)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    for i, depth_map in enumerate(depth_maps):
        # Create file path
        frame_path = base_path.with_name(f"{base_path.stem}_{i:06d}.{format}")
        
        # Get metadata for this frame
        metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else None
        
        # Save depth map
        save_depth_map(depth_map, str(frame_path), save_previews, metadata=metadata)
        saved_paths.append(frame_path)
    
    return saved_paths


def load_depth_sequence(base_path: str, num_frames: Optional[int] = None) -> tuple:
    """Load a sequence of depth maps.
    
    Args:
        base_path: Base path for loading (will append frame number)
        num_frames: Number of frames to load (optional)
        
    Returns:
        Tuple of (depth_maps, metadata_list)
    """
    base_path = Path(base_path)
    
    if not base_path.exists():
        raise FileNotFoundError(f"Base path not found: {base_path}")
    
    depth_maps = []
    metadata_list = []
    frame_index = 0
    
    while True:
        if num_frames is not None and frame_index >= num_frames:
            break
        
        # Try different file extensions
        for ext in ['.npy', '.png', '.tiff']:
            frame_path = base_path.with_name(f"{base_path.stem}_{frame_index:06d}{ext}")
            
            if frame_path.exists():
                depth_map, metadata = load_depth_map(str(frame_path))
                depth_maps.append(depth_map)
                metadata_list.append(metadata)
                break
        
        # If no file found, stop
        else:
            break
        
        frame_index += 1
    
    return depth_maps, metadata_list


def create_depth_colormap(
    depth_map: np.ndarray,
    colormap: str = 'viridis',
    clip_percentiles: tuple = (1, 99)
) -> np.ndarray:
    """Apply colormap to depth map for visualization.
    
    Args:
        depth_map: Depth map as numpy array
        colormap: Colormap name ('viridis', 'plasma', 'magma', 'inferno', 'jet', etc.)
        clip_percentiles: Percentiles to clip for better visualization
        
    Returns:
        Colored depth map as numpy array (H, W, 3)
    """
    # Remove invalid values
    depth_valid = np.nan_to_num(depth_map, nan=0.0)
    
    # Clip percentiles for better visualization
    if clip_percentiles[0] > 0 or clip_percentiles[1] < 100:
        vmin = np.percentile(depth_valid, clip_percentiles[0])
        vmax = np.percentile(depth_valid, clip_percentiles[1])
        depth_valid = np.clip(depth_valid, vmin, vmax)
    
    # Normalize to 0-1
    if depth_valid.max() > depth_valid.min():
        depth_normalized = (depth_valid - depth_valid.min()) / (depth_valid.max() - depth_valid.min())
    else:
        depth_normalized = np.zeros_like(depth_valid)
    
    # Apply colormap
    try:
        colormap_func = getattr(cv2, f'COLORMAP_{colormap.upper()}')
        colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), colormap_func)
    except (AttributeError, ValueError):
        # Fall back to viridis if colormap not found
        colormap_func = cv2.COLORMAP_VIRIDIS
        colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), colormap_func)
    
    return colored


def save_depth_visualization(
    depth_map: np.ndarray,
    path: str,
    colormap: str = 'viridis',
    clip_percentiles: tuple = (1, 99),
    resize: Optional[tuple] = None
) -> None:
    """Save depth map as colored visualization.
    
    Args:
        depth_map: Depth map as numpy array
        path: Output path for the visualization
        colormap: Colormap name
        clip_percentiles: Percentiles to clip
        resize: Optional resize dimensions (width, height)
    """
    colored = create_depth_colormap(depth_map, colormap, clip_percentiles)
    
    if resize:
        colored = cv2.resize(colored, resize, interpolation=cv2.INTER_AREA)
    
    cv2.imwrite(path, colored)