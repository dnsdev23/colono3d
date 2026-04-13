"""Configuration handling utilities."""

import yaml
from pathlib import Path
from typing import Dict, Any, Union

from colrecon.types.models import CaseConfig


def load_config(config_path: Union[str, Path]) -> CaseConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        CaseConfig object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Convert to CaseConfig object
    return CaseConfig(**config_dict)


def save_config(config: CaseConfig, config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: CaseConfig object to save
        config_path: Path to save configuration
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to dictionary for YAML serialization
    config_dict = {
        "case_id": config.case_id,
        "video_path": config.video_path,
        "output_dir": config.output_dir,
        "frame_stride": config.frame_stride,
        "max_frames": config.max_frames,
        "brightness_target": config.brightness_target,
        "clahe_clip_limit": config.clahe_clip_limit,
        "max_blur_score": config.max_blur_score,
        "max_specular_ratio": config.max_specular_ratio,
        "max_contact_ratio": config.max_contact_ratio,
        "min_pose_confidence": config.min_pose_confidence,
        "max_consecutive_rejected": config.max_consecutive_rejected,
        "min_submap_frames": config.min_submap_frames,
        "submap_confidence_threshold": config.submap_confidence_threshold,
        "turning_window_size": config.turning_window_size,
        "turning_score_threshold": config.turning_score_threshold,
        "angular_velocity_threshold": config.angular_velocity_threshold,
        "linear_velocity_threshold": config.linear_velocity_threshold,
    }
    
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)


def create_default_config() -> Dict[str, Any]:
    """Create default configuration dictionary.
    
    Returns:
        Default configuration as dictionary
    """
    return {
        "case_id": "default_case",
        "video_path": "data/raw/colonoscopy.mp4",
        "output_dir": "data/output/default_case",
        "frame_stride": 1,
        "max_frames": None,
        "brightness_target": 0.5,
        "clahe_clip_limit": 2.0,
        "max_blur_score": 100.0,
        "max_specular_ratio": 0.1,
        "max_contact_ratio": 0.8,
        "min_pose_confidence": 0.7,
        "max_consecutive_rejected": 10,
        "min_submap_frames": 10,
        "submap_confidence_threshold": 0.5,
        "turning_window_size": 30,
        "turning_score_threshold": 0.7,
        "angular_velocity_threshold": 0.5,
        "linear_velocity_threshold": 0.1,
    }