"""Abstract base class for depth estimation."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from PIL import Image


class DepthEstimator(ABC):
    """Abstract interface for depth estimation models."""
    
    @abstractmethod
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Predict depth map from RGB image.
        
        Args:
            image: RGB image as numpy array (H, W, 3) or (H, W)
            
        Returns:
            Tuple of (depth_map, metadata)
            - depth_map: Depth map as numpy array (H, W) in meters
            - metadata: Dictionary with prediction metadata
        """
        pass
    
    @abstractmethod
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Predict depth maps for a batch of images.
        
        Args:
            images: List of RGB images as numpy arrays
            
        Returns:
            List of (depth_map, metadata) tuples
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the depth model.
        
        Returns:
            Dictionary with model information (name, input size, etc.)
        """
        pass
    
    def compute_depth_stats(self, depth_map: np.ndarray) -> Dict[str, float]:
        """Compute basic statistics for a depth map.
        
        Args:
            depth_map: Depth map as numpy array
            
        Returns:
            Dictionary with depth statistics
        """
        # Remove invalid pixels (typically zeros or NaN)
        valid_depth = depth_map[np.isfinite(depth_map) & (depth_map > 0)]
        
        if len(valid_depth) == 0:
            return {
                'min': 0.0,
                'max': 0.0,
                'mean': 0.0,
                'median': 0.0,
                'std': 0.0,
                'valid_ratio': 0.0,
                'min_valid': 0.0,
                'max_valid': 0.0,
            }
        
        return {
            'min': float(np.min(valid_depth)),
            'max': float(np.max(valid_depth)),
            'mean': float(np.mean(valid_depth)),
            'median': float(np.median(valid_depth)),
            'std': float(np.std(valid_depth)),
            'valid_ratio': float(len(valid_depth) / depth_map.size),
            'min_valid': float(np.min(valid_depth)),
            'max_valid': float(np.max(valid_depth)),
        }


class MockDepthEstimator(DepthEstimator):
    """Mock depth estimator for testing purposes."""
    
    def __init__(self, scale: float = 0.001, noise_level: float = 0.1):
        self.scale = scale
        self.noise_level = noise_level
        self.model_info = {
            'name': 'MockDepthEstimator',
            'description': 'Mock depth estimator for testing',
            'version': '1.0.0',
            'input_size': None,
        }
    
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Generate mock depth map based on image brightness."""
        # Convert to grayscale if RGB
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # Create depth map based on brightness (brighter = closer)
        normalized = gray / 255.0
        depth_map = normalized * self.scale
        
        # Add some noise
        noise = np.random.normal(0, self.noise_level * self.scale, depth_map.shape)
        depth_map = np.maximum(depth_map + noise, 0)
        
        metadata = {
            'model_name': self.model_info['name'],
            'prediction_time': 0.1,  # Mock prediction time
            'input_size': gray.shape,
            'processing_method': 'mock',
        }
        
        return depth_map, metadata
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Predict depth maps for a batch of images."""
        return [self.predict(img) for img in images]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return self.model_info.copy()