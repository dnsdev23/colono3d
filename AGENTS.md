# Agent instructions for Colono3D

You are working on a monocular colonoscopy 3D reconstruction system.

## Mission
Help build a working, testable pipeline that reconstructs local 3D structure from standard colonoscopy video and an existing depth model.

## Ground rules
- Do not redesign the whole system when asked to complete a focused task.
- Keep existing interfaces stable unless explicitly told to refactor.
- Prefer a minimal working implementation over a theoretically perfect one.
- Every new module must expose one clear public API.
- Every task must leave runnable code, not partial pseudocode.

## Technical assumptions
- Hardware cannot be changed.
- Input is regular colonoscope video.
- A depth model already exists and must be wrapped, not replaced.
- Local reconstruction comes before relocalization.
- Submaps come before whole-colon graph logic.

## V1 objective
Implement a stable local reconstruction loop:
1. load video
2. preprocess frames
3. run depth
4. detect/track points
5. estimate pose
6. select keyframes
7. fuse local point cloud
8. visualize outputs

## Debugging expectations
Always save:
- logs
- frame index
- number of tracked points
- inlier count
- reprojection error
- rejected-frame reason
- point cloud file path

## Definition of done
A task is only done when:
- code runs
- acceptance checks are documented
- debug outputs are saved
- tests pass or any skipped tests are clearly explained
