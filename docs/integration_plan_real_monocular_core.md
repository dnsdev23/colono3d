# Integration plan: real monocular core

## Objective
Turn the current ColRecon scaffold into a real monocular reconstruction program that works with:
- standard colonoscopy video
- the user's existing depth model
- no hardware changes

## Keep from current repo
- repo structure
- CLI and config pattern
- preprocessing layout
- quality gate concept
- submap concept
- export concept

## Replace first
- mock tracking backend
- default estimator-only runtime path
- any synthetic pose generation in the runtime loop

## V1 target
A working local reconstruction loop:
1. read video
2. preprocess frame
3. reject bad frames
4. run depth model
5. detect points
6. track points
7. back-project 3D using depth
8. estimate pose with PnP + RANSAC
9. select keyframes
10. fuse point cloud
11. export trajectory and PLY

## Files to focus on first
- apps/offline_reconstruct.py
- src/colrecon/tracking/
- src/colrecon/depth/
- src/colrecon/fusion/
- src/colrecon/quality/
- src/colrecon/viz/

## First implementation priorities
1. wrap existing depth model as primary runtime path
2. implement real tracking backend with Shi-Tomasi + LK + PnP
3. connect keyframe logic to point-cloud fusion
4. save overlay video, trajectory JSON, rejected-frame CSV, point-cloud PLY

## Do not add yet
- loop closure
- global topological graph
- whole-colon graph optimization
- dense meshing
- CUDA-specific path

## Success criteria for this branch
- runs on one real colonoscopy video
- produces a nontrivial trajectory
- exports a local point cloud
- logs failure reasons on bad frames
- supports restart into submaps when tracking fails
