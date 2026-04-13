"""Preprocessing module for colonoscopy reconstruction."""

from .normalize import normalize_brightness, apply_clahe
from .specularity import detect_specular_highlights
from .types import PreprocessResult

__all__ = [
    "normalize_brightness",
    "apply_clahe", 
    "detect_specular_highlights",
    "PreprocessResult",
]