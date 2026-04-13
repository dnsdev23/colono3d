# Colono3D repository instructions

This branch upgrades the current scaffold into a real monocular colonoscopy reconstruction core.

## Product goal
Build a practical reconstruction pipeline using:
- monocular colonoscopy video
- an existing depth estimation model
- no hardware changes
- staged development toward whole-colon reconstruction

## Engineering priorities
1. Prefer simple working modules before advanced methods.
2. Keep modules decoupled:
   - preprocessing
   - depth
   - tracking
   - geometry
   - mapping
   - relocalization
   - visualization
3. Every threshold must live in YAML config files.
4. Never hardcode file paths.
5. Save intermediate artifacts for debugging:
   - tracked-point overlay videos
   - rejected-frame logs
   - depth previews
   - pose trajectories
   - point clouds
   - submap summaries
6. Fail gracefully and log the reason.

## Current target architecture
V1 must implement:
- video loading
- circular FOV masking
- frame quality gate
- depth inference wrapper
- point detection
- point tracking
- 3D back-projection from depth
- PnP + RANSAC pose estimation
- keyframe management
- local point-cloud fusion
- Open3D viewer

## Methods to prefer now
- Point detection: Shi-Tomasi first
- Tracking: Lucas-Kanade optical flow first
- Pose: PnP + RANSAC
- Mapping: keyframe depth back-projection + point cloud accumulation
- Visualization: Open3D
- Robustness: blur rejection, saturation rejection, valid-depth filtering, specular masking

## Methods to avoid until V1 is stable
- loop closure
- topological graph
- full whole-colon graph optimization
- dense meshing
- Gaussian splatting
- complicated deep feature stacks
- CUDA-specific implementation unless profiling shows a bottleneck

## Output expectations
When implementing a task:
- modify only relevant files
- explain assumptions
- add or update tests
- include a short run command
- include a short acceptance checklist
