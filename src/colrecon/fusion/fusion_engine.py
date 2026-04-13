"""Main fusion engine that coordinates depth-pose fusion."""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import time
from pathlib import Path
import logging
import json

from .backprojection import CameraIntrinsics, create_point_cloud_from_depth
from .point_cloud import PointCloud, PointCloudBuilder
from ..depth.base import DepthEstimator
from ..tracking.base import TrackerBackend
from ..quality.gate import QualityGate


class FusionEngine:
    """Main engine for fusing depth and pose data into 3D reconstructions."""
    
    def __init__(self, 
                 intrinsics: CameraIntrinsics,
                 depth_estimator: DepthEstimator,
                 tracker: TrackerBackend,
                 quality_gate: QualityGate,
                 voxel_size: float = 0.001,
                 max_points_per_cloud: int = 1000000):
        """Initialize fusion engine.
        
        Args:
            intrinsics: Camera intrinsic parameters
            depth_estimator: Depth estimation model
            tracker: Camera pose tracker
            quality_gate: Frame quality assessment
            voxel_size: Voxel size for density calculations (meters)
            max_points_per_cloud: Maximum points before submap creation
        """
        self.intrinsics = intrinsics
        self.depth_estimator = depth_estimator
        self.tracker = tracker
        self.quality_gate = quality_gate
        self.voxel_size = voxel_size
        self.max_points_per_cloud = max_points_per_cloud
        
        # Processing state
        self.current_frame_id = 0
        self.processed_frames = 0
        self.accepted_frames = 0
        self.rejected_frames = 0
        
        # Point cloud building
        self.cloud_builder = PointCloudBuilder(intrinsics, voxel_size)
        self.current_submaps = []
        
        # Performance tracking
        self.processing_times = {
            'depth_estimation': [],
            'tracking': [],
            'quality_check': [],
            'fusion': [],
        }
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def initialize(self) -> None:
        """Initialize the fusion engine."""
        self.logger.info("Initializing fusion engine...")
        
        # Reset trackers
        self.tracker.initialize()
        self.depth_estimator = self.depth_estimator  # Already initialized
        self.quality_gate = self.quality_gate  # Already initialized
        
        # Reset state
        self.current_frame_id = 0
        self.processed_frames = 0
        self.accepted_frames = 0
        self.rejected_frames = 0
        self.cloud_builder.clear()
        self.current_submaps = []
        self.processing_times = {key: [] for key in self.processing_times.keys()}
        
        self.logger.info("Fusion engine initialized successfully")
    
    def process_frame(self, image: np.ndarray, frame_id: Optional[int] = None) -> Dict[str, Any]:
        """Process a single frame through the fusion pipeline.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            frame_id: Optional frame ID (auto-incremented if None)
            
        Returns:
            Dictionary with processing results
        """
        start_time = time.time()
        
        if frame_id is None:
            frame_id = self.current_frame_id
            self.current_frame_id += 1
        
        results = {
            'frame_id': frame_id,
            'success': False,
            'point_cloud': None,
            'submap_created': False,
            'processing_time': 0.0,
            'stage_times': {},
        }
        
        # Stage 1: Depth Estimation
        depth_start = time.time()
        try:
            depth_map, depth_metadata = self.depth_estimator.predict(image)
            results['depth_stats'] = self.depth_estimator.compute_depth_stats(depth_map)
            depth_time = time.time() - depth_start
            self.processing_times['depth_estimation'].append(depth_time)
            results['stage_times']['depth_estimation'] = depth_time
        except Exception as e:
            self.logger.error(f"Depth estimation failed for frame {frame_id}: {e}")
            return results
        
        # Stage 2: Quality Assessment
        quality_start = time.time()
        try:
            quality_result = self.quality_gate.evaluate(image)
            quality_time = time.time() - quality_start
            self.processing_times['quality_check'].append(quality_time)
            results['stage_times']['quality_check'] = quality_time
            results['quality_metrics'] = {
                'accepted': quality_result.accepted,
                'reason': quality_result.reason,
                'blur': quality_result.blur,
                'specular': quality_result.specular,
                'contact': quality_result.contact
            }
            
            # Skip frame if quality is too poor
            if not quality_result.accepted:
                self.rejected_frames += 1
                self.logger.info(f"Frame {frame_id} rejected due to poor quality: {quality_result.reason}")
                return results
                
        except Exception as e:
            self.logger.error(f"Quality assessment failed for frame {frame_id}: {e}")
            return results
        
        # Stage 3: Pose Tracking
        tracking_start = time.time()
        try:
            pose, confidence = self.tracker.process_frame(image, frame_id)
            tracking_time = time.time() - tracking_start
            self.processing_times['tracking'].append(tracking_time)
            results['stage_times']['tracking'] = tracking_time
            results['pose'] = pose
            results['confidence'] = confidence
            
            # Check if tracking is lost
            if not self.tracker.is_tracking_ok():
                self.logger.warning(f"Tracking lost at frame {frame_id}, confidence: {confidence}")
                
        except Exception as e:
            self.logger.error(f"Tracking failed for frame {frame_id}: {e}")
            return results
        
        # Stage 4: Fusion
        fusion_start = time.time()
        try:
            # Add frame to point cloud builder
            self.cloud_builder.add_frame(
                depth_map, pose, frame_id, confidence,
                quality_metrics=quality_result,
                depth_metadata=depth_metadata
            )
            
            fusion_time = time.time() - fusion_start
            self.processing_times['fusion'].append(fusion_time)
            results['stage_times']['fusion'] = fusion_time
            
            # Check if we need to create a submap
            cumulative_cloud = self.cloud_builder.get_cumulative_cloud()
            if cumulative_cloud.num_points >= self.max_points_per_cloud:
                self._create_submap()
                results['submap_created'] = True
            
            # Mark as successful
            results['success'] = True
            results['point_cloud'] = cumulative_cloud
            self.accepted_frames += 1
            
        except Exception as e:
            self.logger.error(f"Fusion failed for frame {frame_id}: {e}")
            return results
        
        # Update statistics
        self.processed_frames += 1
        processing_time = time.time() - start_time
        results['processing_time'] = processing_time
        
        return results
    
    def _create_submap(self) -> None:
        """Create a submap from accumulated point cloud and reset builder."""
        self.logger.info("Creating submap from accumulated point cloud")
        
        # Get current submaps
        submaps = self.cloud_builder.get_submap_clouds()
        
        # Add to current submaps list
        self.current_submaps.extend(submaps)
        
        # Reset builder
        self.cloud_builder.clear()
        
        self.logger.info(f"Created {len(submaps)} submap(s)")
    
    def get_current_reconstruction(self) -> PointCloud:
        """Get the current accumulated point cloud."""
        return self.cloud_builder.get_cumulative_cloud()
    
    def get_all_submaps(self) -> List[PointCloud]:
        """Get all created submaps."""
        return self.current_submaps.copy()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return {
            'processed_frames': self.processed_frames,
            'accepted_frames': self.accepted_frames,
            'rejected_frames': self.rejected_frames,
            'current_submaps': len(self.current_submaps),
            'total_points': sum(submap.num_points for submap in self.current_submaps),
            'processing_times': {
                stage: {
                    'total': sum(times),
                    'mean': np.mean(times) if times else 0.0,
                    'std': np.std(times) if times else 0.0,
                    'count': len(times)
                }
                for stage, times in self.processing_times.items()
            },
            'acceptance_rate': (self.accepted_frames / max(1, self.processed_frames))
        }
    
    def save_reconstruction(self, output_dir: str) -> Dict[str, str]:
        """Save current reconstruction and submaps to disk.
        
        Args:
            output_dir: Directory to save reconstruction files
            
        Returns:
            Dictionary with file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        # Save current reconstruction
        current_cloud = self.get_current_reconstruction()
        if current_cloud.num_points > 0:
            current_ply = output_path / "current_reconstruction.ply"
            current_json = output_path / "current_reconstruction.json"
            
            current_cloud.save_ply(str(current_ply))
            current_cloud.save_json(str(current_json))
            
            saved_files['current_ply'] = str(current_ply)
            saved_files['current_json'] = str(current_json)
        
        # Save submaps
        for i, submap in enumerate(self.current_submaps):
            if submap.num_points > 0:
                submap_ply = output_path / f"submap_{i:03d}.ply"
                submap_json = output_path / f"submap_{i:03d}.json"
                
                submap.save_ply(str(submap_ply))
                submap.save_json(str(submap_json))
                
                saved_files[f'submap_{i}_ply'] = str(submap_ply)
                saved_files[f'submap_{i}_json'] = str(submap_json)
        
        # Save statistics
        stats_json = output_path / "processing_statistics.json"
        with open(stats_json, 'w') as f:
            json.dump(self.get_statistics(), f, indent=2)
        saved_files['statistics'] = str(stats_json)
        
        self.logger.info(f"Saved reconstruction to {output_dir}")
        return saved_files
    
    def reset(self) -> None:
        """Reset the fusion engine state."""
        self.logger.info("Resetting fusion engine")
        self.initialize()
    
    def estimate_memory_usage(self) -> Dict[str, int]:
        """Estimate current memory usage in bytes."""
        current_cloud = self.get_current_reconstruction()
        
        memory_usage = {
            'current_cloud_points': current_cloud.num_points * 3 * 4,  # float32, 3 coordinates
            'current_cloud_colors': current_cloud.num_points * 3 * 1 if current_cloud.has_colors else 0,  # uint8, 3 channels
            'submaps_total_points': sum(submap.num_points for submap in self.current_submaps) * 3 * 4,
        }
        
        # Add metadata overhead (rough estimate)
        memory_usage['metadata_overhead'] = len(self.current_submaps) * 1000  # ~1KB per submap
        
        return memory_usage