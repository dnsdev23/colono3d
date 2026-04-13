#!/usr/bin/env python3
"""
Integration test for ColRecon depth-pose fusion system.
Tests the complete pipeline with multiple frames.
"""

import sys
import numpy as np
from pathlib import Path
import time
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from colrecon.fusion.fusion_engine import FusionEngine
from colrecon.fusion.backprojection import CameraIntrinsics
from colrecon.depth.base import MockDepthEstimator
from colrecon.tracking.mock_backend import MockTrackerBackend
from colrecon.quality.gate import QualityGate


def create_realistic_frames(num_frames: int = 20):
    """Create more realistic synthetic frames for testing."""
    frames = []
    
    for i in range(num_frames):
        # Create a more realistic endoscopy-like frame
        height, width = 480, 640
        
        # Background with some texture
        frame = np.random.randint(20, 60, (height, width, 3), dtype=np.uint8)
        
        # Add some circular structures (like colon folds)
        center_y = height // 2 + int(50 * np.sin(i * 0.3))
        center_x = width // 2 + int(30 * np.cos(i * 0.2))
        
        # Draw circular structure
        cv2.circle(frame, (center_x, center_y), 40, (80, 80, 80), 2)
        cv2.circle(frame, (center_x, center_y), 20, (100, 100, 100), -1)
        
        # Add some bright spots (specular highlights)
        for _ in range(3):
            spot_x = np.random.randint(width)
            spot_y = np.random.randint(height)
            cv2.circle(frame, (spot_x, spot_y), 3, (200, 200, 200), -1)
        
        # Add some motion blur effect
        if i > 0:
            prev_frame = frames[-1]
            alpha = 0.3
            frame = cv2.addWeighted(frame, 1-alpha, prev_frame, alpha, 0)
        
        frames.append(frame)
    
    return frames


def test_complete_fusion_pipeline():
    """Test the complete fusion pipeline with realistic data."""
    print("🧪 ColRecon Complete Pipeline Integration Test")
    print("=" * 60)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Setup camera intrinsics
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480
    )
    
    # Initialize all components
    print("🔧 Initializing components...")
    
    depth_estimator = MockDepthEstimator(scale=0.005, noise_level=0.02)
    tracker = MockTrackerBackend(step=0.008, decay=0.992, min_confidence=0.65)
    quality_gate = QualityGate()
    
    fusion_engine = FusionEngine(
        intrinsics=intrinsics,
        depth_estimator=depth_estimator,
        tracker=tracker,
        quality_gate=quality_gate,
        voxel_size=0.001,
        max_points_per_cloud=25000  # Create submaps at 25k points for testing
    )
    
    fusion_engine.initialize()
    print("✅ All components initialized")
    
    # Create test frames
    print("📹 Creating realistic test frames...")
    frames = create_realistic_frames(20)
    print(f"✅ Created {len(frames)} test frames")
    
    # Process frames through the pipeline
    print("🔄 Processing frames through fusion pipeline...")
    results = []
    processing_times = []
    
    for i, frame in enumerate(frames):
        start_time = time.time()
        
        result = fusion_engine.process_frame(frame, i)
        results.append(result)
        
        processing_time = time.time() - start_time
        processing_times.append(processing_time)
        
        # Print progress
        if (i + 1) % 5 == 0:
            status = "✅" if result['success'] else "❌"
            submap_status = " 🗂️" if result.get('submap_created') else ""
            print(f"   {status} Frame {i+1:2d}/{len(frames)} - {processing_time:.3f}s{submap_status}")
    
    # Analyze results
    print("\n📊 Results Analysis")
    print("-" * 30)
    
    successful_frames = sum(1 for r in results if r['success'])
    acceptance_rate = successful_frames / len(results)
    
    print(f"Total frames: {len(results)}")
    print(f"Successful frames: {successful_frames}")
    print(f"Acceptance rate: {acceptance_rate:.1%}")
    
    if processing_times:
        avg_time = np.mean(processing_times)
        std_time = np.std(processing_times)
        print(f"Avg processing time: {avg_time:.3f}s ± {std_time:.3f}s")
    
    # Check point clouds
    current_cloud = fusion_engine.get_current_reconstruction()
    submaps = fusion_engine.get_all_submaps()
    
    print(f"\n📈 3D Reconstruction Results")
    print("-" * 30)
    print(f"Current reconstruction: {current_cloud.num_points:,} points")
    print(f"Submaps created: {len(submaps)}")
    
    total_submap_points = sum(s.num_points for s in submaps)
    print(f"Total submap points: {total_submap_points:,}")
    
    # Analyze current cloud
    if current_cloud.num_points > 0:
        density_stats = current_cloud.get_density_stats()
        print(f"\nDensity analysis:")
        print(f"  Points: {density_stats['num_points']:,}")
        print(f"  BBox volume: {density_stats['bbox_volume']:.6f} m³")
        print(f"  Density: {density_stats['density']:.2f} pts/voxel")
        print(f"  Avg spacing: {density_stats['avg_spacing']:.6f} m")
    
    # Get detailed statistics
    stats = fusion_engine.get_statistics()
    
    print(f"\n📊 Detailed Statistics")
    print("-" * 30)
    print(f"Processed frames: {stats['processed_frames']}")
    print(f"Accepted frames: {stats['accepted_frames']}")
    print(f"Rejected frames: {stats['rejected_frames']}")
    
    # Performance breakdown
    print(f"\n⚡ Performance Breakdown")
    print("-" * 30)
    for stage, timing in stats['processing_times'].items():
        if timing['count'] > 0:
            print(f"{stage}: {timing['mean']:.3f}s ± {timing['std']:.3f}s")
    
    # Save results
    print(f"\n💾 Saving results...")
    output_dir = Path("integration_test_output")
    output_dir.mkdir(exist_ok=True)
    
    saved_files = fusion_engine.save_reconstruction(str(output_dir))
    
    print(f"Saved files:")
    for name, filepath in saved_files.items():
        print(f"  {name}: {Path(filepath).name}")
    
    # Memory usage
    memory_usage = fusion_engine.estimate_memory_usage()
    print(f"\n💾 Memory Usage")
    print("-" * 30)
    for name, bytes_used in memory_usage.items():
        mb = bytes_used / (1024 * 1024)
        print(f"{name}: {mb:.1f} MB")
    
    print("\n🎉 Integration test completed successfully!")
    return fusion_engine, results


if __name__ == "__main__":
    try:
        fusion_engine, results = test_complete_fusion_pipeline()
        print("\n✅ All systems functional!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)