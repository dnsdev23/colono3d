"""Data types for preprocessing module."""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


@dataclass
class PreprocessResult:
    """Result of frame preprocessing."""
    
    processed_image: np.ndarray
    specular_mask: Optional[np.ndarray] = None
    brightness_stats: dict = None
    specular_stats: dict = None
    
    def __post_init__(self):
        if self.brightness_stats is None:
            self.brightness_stats = {}
        if self.specular_stats is None:
            self.specular_stats = {}
    
    @property
    def has_specular_mask(self) -> bool:
        """Check if specular mask is available."""
        return self.specular_mask is not None and self.specular_mask is not None
    
    def get_specular_ratio(self) -> float:
        """Get ratio of specular pixels."""
        if not self.has_specular_mask:
            return 0.0
        
        total_pixels = self.specular_mask.size
        specular_pixels = np.sum(self.specular_mask > 0)
        return specular_pixels / total_pixels if total_pixels > 0 else 0.0