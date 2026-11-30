# Architecture and roadmap

## Executable baseline
Synthetic observations -> oracle static/dynamic split -> rigid ICP against first scan -> voxel map -> time-indexed actor centroid -> metrics and artifacts.

## Proposed production architecture (not implemented)
1. Versioned sensor ingestion (ROS 2/MCAP), calibration, clock offsets and SE(3) frame conventions.
2. Offline ego-motion: IMU preintegration, GNSS, visual and LiDAR constraints, robust factor graph, loop closure, observability checks.
3. LiDAR deskewing, GICP, dynamic masks and tracks; sparse and dense map fusion with TSDF or surfels.
4. Optional neural scene representation (3D Gaussian Splatting) conditioned on metric geometry and actor trajectories. Evaluate geometric error independently of image quality.
5. Quality gates: independent reference poses, relative SE(3) error, geometric accuracy/completeness, dynamic ghosting, uncertainty coverage, per-scene failure flags.
6. Dataset export with source licenses, calibration hashes, model versions, coordinate frames, time stamps and provenance. Partition by drive/geography to avoid leakage.
7. Scale with drive-level shards, idempotent jobs, artifact manifests, retry policies, resource telemetry and regression suites.

## Milestones
- M1: synthetic geometry baseline (included).
- M2: partial-overlap observations, occlusions, outliers, motion distortion, robust registration and independent pose priors.
- M3: authorized real dataset adapter, sensor calibration and factor graph.
- M4: dynamic object tracks and dense geometry, uncertainty and quality gating.
- M5: distributed benchmark and neural rendering comparison.

No production accuracy or throughput claims until measured on representative independent data.
