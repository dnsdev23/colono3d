"""Image normalization utilities for colonoscopy preprocessing."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any
from .types import PreprocessResult


def normalize_brightness(
    image: np.ndarray,
    target_mean: float = 0.5,
    clip_percentiles: Tuple[float, float] = (1, 99)
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Normalize image brightness.
    
    Args:
        image: Input image as numpy array (H, W, 3) or (H, W)
        target_mean: Target mean brightness (0-1)
        clip_percentiles: Percentiles to clip for robust normalization
        
    Returns:
        Tuple of (normalized_image, stats)
    """
    # Convert to grayscale for brightness analysis
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Compute current brightness statistics
    current_mean = np.mean(gray.astype(np.float32) / 255.0)
    current_std = np.std(gray.astype(np.float32) / 255.0)
    
    # Clip percentiles for robust normalization
    vmin = np.percentile(gray, clip_percentiles[0])
    vmax = np.percentile(gray, clip_percentiles[1])
    
    # Normalize brightness
    normalized = np.clip(gray.astype(np.float32), vmin, vmax)
    normalized = (normalized - vmin) / (vmax - vmin)
    
    # Scale to target mean
    current_mean_norm = np.mean(normalized)
    if current_mean_norm > 0:
        scale_factor = target_mean / current_mean_norm
        normalized = normalized * scale_factor
    
    # Convert back to 8-bit
    normalized_8bit = (normalized * 255).astype(np.uint8)
    
    # Convert back to 3-channel if needed
    if len(image.shape) == 3:
        normalized_color = cv2.cvtColor(normalized_8bit, cv2.COLOR_GRAY2BGR)
    else:
        normalized_color = normalized_8bit
    
    stats = {
        'original_mean': current_mean,
        'original_std': current_std,
        'normalized_mean': np.mean(normalized),
        'normalized_std': np.std(normalized),
        'clip_min': vmin,
        'clip_max': vmax,
        'scale_factor': scale_factor if 'scale_factor' in locals() else 1.0,
        'target_mean': target_mean,
    }
    
    return normalized_color, stats


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    
    Args:
        image: Input image as numpy array
        clip_limit: Contrast limit for CLAHE
        grid_size: Size of the grid for histogram equalization
        
    Returns:
        CLAHE-enhanced image
    """
    # Create CLAHE object
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    
    # Convert to LAB color space for better results
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel only
        l_clahe = clahe.apply(l)
        
        # Merge channels back
        lab_clahe = cv2.merge([l_clahe, a, b])
        
        # Convert back to BGR
        result = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    else:
        # Apply CLAHE directly to grayscale image
        result = clahe.apply(image)
    
    return result


def preprocess_frame(
    image: np.ndarray,
    target_brightness: float = 0.5,
    clahe_clip_limit: float = 2.0
) -> PreprocessResult:
    """Apply full preprocessing pipeline to a frame.
    
    Args:
        image: Input RGB image as numpy array
        target_brightness: Target mean brightness (0-1)
        clahe_clip_limit: CLAHE contrast limit
        
    Returns:
        PreprocessResult object
    """
    # Step 1: Normalize brightness
    normalized_image, brightness_stats = normalize_brightness(
        image, target_brightness
    )
    
    # Step 2: Apply CLAHE
    clahe_image = apply_clahe(normalized_image, clahe_clip_limit)
    
    # Step 3: Detect specular highlights (will be implemented in specularity.py)
    specular_mask = None
    specular_stats = {}
    
    result = PreprocessResult(
        processed_image=clahe_image,
        specular_mask=specular_mask,
        brightness_stats=brightness_stats,
        specular_stats=specular_stats
    )
    
    return result