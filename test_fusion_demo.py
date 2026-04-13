#!/usr/bin/env python3
"""Demo script for depth-pose fusion functionality."""

import numpy as np
import cv2
import sys
import os
from pathlib import Path

# Add src to path so we can import colrecon modules
sys.path.insert(0, str(Path(__file__).parent / "src"))

from colrecon.fusion import FusionEngine, CameraIntrinsics
from colrecon.depth.base import MockDepthEstimator
from colrecon.tracking.mock_backend import MockTrackerBackend
from colrecon.quality.gate import QualityGate


def create_demo_video_frames(num_frames: int = 100, width: int = 640, height: int = 480) -> List[np.ndarray]:
    """Create synthetic video frames for testing."""
    frames = []
    
    for i in range(num_frames):
        # Create a simple synthetic frame with some patterns
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add some color gradients
        frame[:, :, 0] = (i * 2) % 256  # Blue channel
        frame[:, :, 1] = ((i * 3) + 100) % 256  # Green channel
        frame[:, :, 2] = ((i * 4) + 200) % 256  # Red channel
        
        # Add some synthetic features
        cv2.circle(frame, (width//2 + i*2, height//2), 20, (255, 255, 255), -1)
        
        # Add some noise
        noise = np.random.normal(0, 10, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        frames.append(frame)
    
    return frames


def demo_depth_pose_fusion():
    """Demonstrate depth-pose fusion functionality."""
    print("🚀 ColRecon Depth-Pose Fusion Demo")
    print("=" * 50)
    
    # Setup camera intrinsics (typical for endoscopy)
    intrinsics = CameraIntrinsics(
        fx=500.0,  # Focal length x
        fy=500.0,  # Focal length y  
        cx=320.0,  # Principal point x
        cy=240.0,  # Principal point y
        width=640,  # Image width
        height=480   # Image height
    )
    
    # Initialize components
    depth_estimator = MockDepthEstimator(scale=0.01, noise_level=0.05)
    tracker = MockTrackerBackend(step=0.01, decay=0.995, min_confidence=0.6)
    quality_gate = QualityGate()
    
    # Create fusion engine
    fusion_engine = FusionEngine(
        intrinsics=intrinsics,
        depth_estimator=depth_estimator,
        tracker=tracker,
        quality_gate=quality_gate,
        voxel_size=0.001,
        max_points_per_cloud=50000  # Create submaps at 50k points
    )
    
    # Initialize the engine
    fusion_engine.initialize()
    
    # Create synthetic video frames
    print(f"📹 Creating 50 synthetic video frames...")
    frames = create_demo_video_frames(50, 640, 480)
    
    # Process frames
    print("🔄 Processing frames through fusion pipeline...")
    results = []
    
    for i, frame in enumerate(frames):
        result = fusion_engine.process_frame(frame, i)
        results.append(result)
        
        if (i + 1) % 10 == 0:
            print(f"   Processed {i + 1}/{len(frames)} frames...")
            
        # If submap was created, print info
        if result.get('submap_created'):
            print(f"🗂️  Submap created after frame {i + 1}")
    
    # Get results
    current_cloud = fusion_engine.get_current_reconstruction()
    submaps = fusion_engine.get_all_submaps()
    stats = fusion_engine.get_statistics()
    
    # Print summary
    print("\n📊 Processing Summary")
    print("-" * 30)
    print(f"Total frames processed: {stats['processed_frames']}")
    print(f"Frames accepted: {stats['accepted_frames']}")
    print(f"Frames rejected: {stats['rejected_frames']}")
    print(f"Acceptance rate: {stats['acceptance_rate']:.2%}")
    print(f"Current reconstruction points: {current_cloud.num_points:,}")
    print(f"Submaps created: {stats['current_submaps']}")
    print(f"Total points in submaps: {stats['total_points']:,}")
    
    # Print processing performance
    print("\n⚡ Performance Metrics")
    print("-" * 30)
    for stage, timing in stats['processing_times'].items():
        print(f"{stage}: {timing['mean']:.3f}s ± {timing['std']:.3f}s ({timing['count']} frames)")
    
    # Save results
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n💾 Saving results to {output_dir}/...")
    saved_files = fusion_engine.save_reconstruction(str(output_dir))
    
    # List saved files
    print("📁 Saved files:")
    for name, filepath in saved_files.items():
        print(f"   {name}: {Path(filepath).name}")
    
    # Analyze point cloud density
    if current_cloud.num_points > 0:
        density_stats = current_cloud.get_density_stats()
        print(f"\n📈 Point Cloud Analysis")
        print("-" * 30)
        print(f"Points: {density_stats['num_points']:,}")
        print(f"BBox volume: {density_stats['bbox_volume']:.6f} m³")
        print(f"Estimated density: {density_stats['density']:.2f} points/voxel")
        print(f"Average spacing: {density_stats['avg_spacing']:.6f} m")
    
    print("\n✅ Demo completed successfully!")
    return fusion_engine, results


if __name__ == "__main__":
    try:
        fusion_engine, results = demo_depth_pose_fusion()
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)