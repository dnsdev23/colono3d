# ColRecon - Colonoscopy Reconstruction System

A minimal viable colonoscopy reconstruction system that can track camera motion, reconstruct local dense patches, survive tracking loss with submaps, and flag turning/difficult regions.

## Project Goal

Build the smallest useful colonoscopy reconstruction system that can:

- Track camera motion across usable video segments
- Reconstruct local dense patches
- Survive tracking loss with submaps
- Flag turning / difficult regions
- Avoid pretending it can build a perfect full-colon mesh from monocular video alone

## Architecture

### MVP Modules

1. **Video Input**
   - MP4/AVI video reading with OpenCV
   - Frame extraction with timestamps
   - Optional frame stride and max frames

2. **Preprocessing / Masking**
   - Brightness normalization
   - CLAHE on luminance channel
   - Specular highlight mask
   - Morphological cleanup

3. **Frame Quality Gate**
   - Blur detection using variance of Laplacian
   - Specular rejection
   - Contact/wall detection
   - Frame acceptance policy

4. **Pose Tracker**
   - OneSLAM as baseline (monocular endoscopy SLAM)
   - Frame-to-frame pose tracking
   - Keyframe selection
   - Relocalization hooks

5. **Depth Inference**
   - Monocular depth estimation adapter
   - Per-frame depth map inference
   - Local point cloud generation

6. **Depth-Pose Fusion**
   - Back-projection of depth maps
   - Point cloud accumulation
   - Submap-local reconstruction

7. **Submap Manager**
   - Short stable segments
   - One submap per stable segment
   - Submap confidence scoring
   - Tracking loss handling

8. **Turning-Point Scorer**
   - Short-term path curvature
   - Angular velocity
   - Forward progress slowdown
   - Tracking instability

9. **Visualization / Export**
   - PLY point cloud export
   - JSON/CSV metrics
   - Summary reports

## Development Plan

### Stage 1 - Repository Setup
- Create monorepo structure
- Define common config schema
- Create CLI for offline video processing

### Stage 2 - Video Ingestion
- Implement video reading
- Frame extraction with timestamps
- Manifest generation

### Stage 3 - Preprocessing & Quality Gate
- Brightness normalization
- Specular highlight detection
- Blur detection
- Frame acceptance policy

### Stage 4 - Depth Estimation
- Create depth adapter interface
- Integrate existing depth model
- Depth map saving and loading

### Stage 5 - Tracking Backend
- Integrate OneSLAM as baseline
- Implement tracking wrapper
- Mock backend for testing

### Stage 6 - Depth-Pose Fusion
- Back-projection math
- Point cloud accumulation
- Submap-local reconstruction

### Stage 7 - Submap Management
- Submap creation on tracking loss
- Metadata management
- Export functionality

### Stage 8 - Turning Detection
- Heuristic turning point detection
- Score computation
- Timeline generation

### Stage 9 - End-to-End Pipeline
- Assembly of all components
- Error handling
- Output generation

### Stage 10 - Evaluation Tools
- Metrics computation
- Visualization
- Batch processing

## Folder Structure

```
colrecon/
├── apps/
│   ├── offline_reconstruct.py    # Main reconstruction CLI
│   ├── batch_eval.py            # Batch evaluation
│   └── visualize_case.py        # Offline viewer
├── configs/
│   ├── default.yaml             # Default configuration
│   └── eval.yaml                # Evaluation configuration
├── data/
│   ├── raw/                     # Original videos
│   ├── processed/               # Extracted frames
│   └── outputs/                 # Reconstruction results
├── src/
│   ├── io/                      # Input/output utilities
│   ├── preprocess/              # Frame preprocessing
│   ├── quality/                 # Quality assessment
│   ├── tracking/                # Camera tracking
│   ├── depth/                   # Depth estimation
│   ├── fusion/                  # Depth-pose fusion
│   ├── submaps/                 # Submap management
│   ├── turning/                 # Turning detection
│   ├── recon/                   # Reconstruction export
│   ├── viz/                     # Visualization
│   └── utils/                   # Utilities
├── tests/                       # Unit tests
└── third_party/                 # Third-party code
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd colrecon

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Basic Usage

```bash
# Process a colonoscopy video
python apps/offline_reconstruct.py \
    --config configs/default.yaml \
    --video data/raw/colonoscopy.mp4 \
    --output data/output/my_case

# Visualize results
python apps/visualize_case.py \
    --data data/output/my_case
```

## Configuration

The system uses YAML configuration files. See `configs/default.yaml` for available options.

## Data Types

### FrameRecord
```python
{
    "frame_id": int,
    "timestamp_sec": float,
    "image_path": str,
    "accepted": bool,
    "blur_score": float,
    "specular_ratio": float,
    "contact_ratio": float,
    "tracking_state": str,
    "submap_id": int
}
```

### PoseRecord
```python
{
    "frame_id": int,
    "submap_id": int,
    "T_wc": [[...],[...],[...],[...]],  # 4x4 transformation matrix
    "pose_confidence": float
}
```

### DepthRecord
```python
{
    "frame_id": int,
    "depth_path": str,
    "depth_scale_status": str,
    "depth_valid_ratio": float
}
```

### TurningRecord
```python
{
    "frame_id": int,
    "turning_score": float,
    "lumen_shift_score": float,
    "rotation_score": float,
    "low_progress_score": float,
    "event_label": "none|approaching|turning"
}
```

## Development Status

- [x] Repository structure
- [x] Video ingestion
- [x] Preprocessing framework
- [x] Quality gate design
- [x] Depth estimation adapter
- [ ] Tracking backend (OneSLAM integration)
- [ ] Depth-pose fusion
- [ ] Submap management
- [ ] Turning detection
- [ ] End-to-end pipeline
- [ ] Evaluation tools
- [ ] Visualization

## License

[License information to be added]