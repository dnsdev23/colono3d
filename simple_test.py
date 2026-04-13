#!/usr/bin/env python3
"""Simple test for the fusion components."""

import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from colrecon.fusion.backprojection import backproject_depth, CameraIntrinsics


def test_basic_backprojection():
    """Test basic depth backprojection functionality."""
    print("Testing depth backprojection...")
    
    # Create test camera intrinsics
    intrinsics = CameraIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480
    )
    
    # Create a simple test depth map
    depth_map = np.full((480, 640), 1.0, dtype=np.float32)  # 1 meter depth everywhere
    
    # Add some depth variation
    depth_map[200:280, 300:380] = 2.0  # Closer region
    
    try:
        # Test backprojection
        points = backproject_depth(depth_map, intrinsics.K)
        
        print(f"✅ Backprojection successful!")
        print(f"   Input depth shape: {depth_map.shape}")
        print(f"   Output points shape: {points.shape}")
        print(f"   Valid points: {np.sum(points[:, 2] > 0)}")
        
        # Check that we have some 3D points
        if len(points) > 0:
            print(f"   Point range: [{np.min(points, axis=0)}, {np.max(points, axis=0)}]")
        
        return True
        
    except Exception as e:
        print(f"❌ Backprojection failed: {e}")
        return False


def test_depth_pose_fusion():
    """Test depth-pose fusion with mock data."""
    print("\nTesting depth-pose fusion...")
    
    try:
        from colrecon.fusion.fusion_engine import FusionEngine
        from colrecon.depth.base import MockDepthEstimator
        from colrecon.tracking.mock_backend import MockTrackerBackend
        from colrecon.quality.gate import QualityGate
        from colrecon.fusion.backprojection import CameraIntrinsics
        
        # Setup components
        intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480
        )
        
        depth_estimator = MockDepthEstimator(scale=0.01, noise_level=0.05)
        tracker = MockTrackerBackend(step=0.01, decay=0.995, min_confidence=0.6)
        quality_gate = QualityGate()
        
        # Create fusion engine
        fusion_engine = FusionEngine(
            intrinsics=intrinsics,
            depth_estimator=depth_estimator,
            tracker=tracker,
            quality_gate=quality_gate,
            voxel_size=0.001
        )
        
        # Initialize
        fusion_engine.initialize()
        print("✅ Fusion engine initialized successfully!")
        
        # Test with a simple frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        result = fusion_engine.process_frame(frame, 0)
        
        if result['success']:
            print("✅ Frame processing successful!")
            print(f"   Point cloud points: {result['point_cloud'].num_points}")
            print(f"   Processing time: {result['processing_time']:.3f}s")
            return True
        else:
            print("❌ Frame processing failed")
            return False
            
    except Exception as e:
        print(f"❌ Depth-pose fusion test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🧪 ColRecon Fusion Component Tests")
    print("=" * 40)
    
    success1 = test_basic_backprojection()
    success2 = test_depth_pose_fusion()
    
    print("\n" + "=" * 40)
    if success1 and success2:
        print("🎉 All tests passed!")
    else:
        print("❌ Some tests failed")
        sys.exit(1)