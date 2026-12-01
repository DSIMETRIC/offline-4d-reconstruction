# Offline 4D Scene Reconstruction & Ground Truth Pipeline

**DSIMETRIC | Geometry, Motion, and Uncertainty for Autonomous Driving**

A research framework for offline reconstruction of dynamic road scenes from heterogeneous sensor observations. The project targets metric 3D geometry, accurate ego trajectories, time-dependent actor representations and quality-assessed ground truth for training, simulation and validation.

> Status: research prototype. This README describes the target architecture. Production-scale processing, real-sensor validation and neural reconstruction are roadmap items, not demonstrated capabilities.

## Introduction

Autonomous driving systems need reliable geometric supervision beyond individual sensor frames. Offline processing can exploit past and future observations, jointly refine sensor poses, separate moving objects from static structures and quantify reconstruction quality without the latency constraints of onboard inference.

We treat reconstruction as an inverse problem: estimate the latent scene, sensor trajectory and dynamic object states from noisy, incomplete and asynchronous measurements.

## Objectives

- Recover metrically consistent ego-motion and static scene geometry.
- Reconstruct dynamic actors in space and time.
- Combine camera, LiDAR, IMU and GNSS observations through calibrated sensor models.
- Generate versioned depth, occupancy, trajectories and semantic geometry.
- Report uncertainty, coverage, provenance and failure conditions.
- Support reproducible offline evaluation and scalable processing.

## Quick start — executable synthetic baseline

```bash
git clone https://github.com/DSIMETRIC/offline-4d-reconstruction.git
cd offline-4d-reconstruction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reconstruct.py --out outputs
python -m pytest -q
```

The baseline generates noisy synthetic point observations, estimates rigid poses by point-to-point ICP against the first scan, fuses static observations by voxel averaging, and estimates a moving actor's time-indexed centroid. Outputs are `static.ply`, `scene.npz` and `metrics.json`.

| Metric | Example, seed 7 / 12 frames |
|---|---:|
| Translation ATE RMSE | 0.41 mm |
| World-frame translation increment RMSE | 0.51 mm |
| Symmetric mean nearest-neighbor distance | 9.32 mm |
| Completeness at 0.1 m | 100% |
| Actor centroid RMSE | 2.12 mm |

See [example metrics](examples/metrics.json), [architecture](docs/architecture.md) and [tests](tests/test_reconstruct.py).

**Limitations:** full scene visibility, oracle static/dynamic labels and truth-perturbed translation priors. The first frame anchors the world frame. Translation increment error is not full SE(3) RPE; the Chamfer metric uses unsquared distances. These numbers characterize a controlled synthetic fixture only, not real-world reconstruction accuracy. This legacy baseline is retained for comparison. The extended synthetic pipeline below adds a small batch pose graph. Real sensor validation, neural rendering and calibrated uncertainty remain pending.

## Phases 2–4 — extended research prototype

```bash
python run_offline.py --out outputs/phases234
python -m pytest -q
```

The extended pipeline uses matched-target extrinsic calibration, validated NPZ ingestion, trimmed incremental ICP, geometric loop candidates, robust SciPy batch pose-graph optimization and background-residual clustering with gated Hungarian association. It exports refined poses, static observations, time-indexed object-local point samples and diagnostics.

```mermaid
flowchart TD
    A[Synthetic scans and calibration target] --> B[Calibrated body-frame observations]
    B --> C[Incremental trimmed ICP]
    C --> D[Geometrically checked loop candidates]
    D --> E[Robust batch pose graph]
    E --> F[Aligned observations]
    F --> G[Static reference residuals]
    G --> H[Euclidean clustering]
    H --> I[Gated temporal association]
    I --> J[Tracks and centered point samples]
    E --> K[Pose and registration diagnostics]
```

Limitations: the fixture supplies static-only scans for odometry and a separately generated background map. Motion proposals detect geometric novelty, not motion itself. Object samples are centroid-centered, not full rigid object pose or dense 4D shape estimates. The graph uses translation and SO(3) residuals with assumed noise and local approximate covariance, not calibrated uncertainty. An optional GTSAM backend and a KITTI file adapter are now available (see below). IMU preintegration, real-data validation and production-scale validation remain pending.

## GTSAM, KITTI and dense reconstruction

The next experimental layer adds an optional GTSAM Pose3 backend, a local KITTI odometry adapter, bounded CPU projective TSDF fusion and a CUDA gsplat training baseline.

```mermaid
flowchart TD
    A[Authorized KITTI scans] --> B[ICP and loop candidates]
    B --> C[GTSAM Pose3 graph]
    C --> D[Refined LiDAR map and trajectory]
    E[Calibrated depth and RGB views] --> F[Projective TSDF]
    F --> G[Surface samples]
    G --> H[Optional gsplat optimization]
    E --> H
    H --> I[Static Gaussian parameters]
    D --> J[Independent geometric evaluation]
    G --> J
    I --> K[Future held-out rendering evaluation]
```

### Local KITTI odometry

Obtain the dataset from the [official KITTI odometry site](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) and verify that your intended use complies with its terms. No dataset files are bundled or automatically downloaded.

```bash
pip install -r requirements-gtsam.txt
python run_kitti.py --root /path/to/dataset --sequence 00 --limit 30 --backend gtsam
```

Expected layout: `sequences/00/velodyne/*.bin`, `sequences/00/times.txt`, `sequences/00/calib.txt`, and optionally `poses/00.txt`. Reference poses are converted from camera to LiDAR coordinates and used only for evaluation. This is a local experiment, not the official KITTI benchmark. Dynamic returns, lack of deskewing, and ICP convergence remain limitations.

### Dense reconstruction

```bash
python run_dense.py --input views.npz --origin -2 -2 0 --shape 80 80 80 --voxel 0.05
```

The NPZ contract contains metric optical-axis `depth` (N,H,W), `intrinsics` (N,3,3), and `world_camera` (N,4,4). The optional `rgb` array (N,H,W,3) contains normalized colors. Unknown TSDF cells have zero weight; the exported points are near-zero voxel samples, not a meshed surface. KITTI LiDAR scans do not automatically supply this RGB-D contract.

For experimental static Gaussian training, install a compatible CUDA PyTorch build and `requirements-neural.txt`, then append `--neural --steps 100`. The current fixed-count Gaussian model optimizes RGB L1 on training views; no densification, dynamic Gaussians, held-out view metrics or geometric equivalence to TSDF are claimed.

The new modules and tests have been committed; actual KITTI, GTSAM and GPU execution results must be recorded before claiming validated performance.

## Phase 6 — Semantic ground truth, uncertainty and quality gates

```bash
python run_semantic.py --synthetic --out outputs/semantic
python -m pytest -q
```

```mermaid
flowchart TD
    A[Calibrated depth and semantic masks] --> B[Metric backprojection]
    P[Pose and measurement covariance] --> B
    B --> C[Per-view voxel evidence]
    C --> D[Semantic agreement and positional uncertainty proxy]
    D --> E[Per-voxel acceptance]
    E --> F[Independent reference metrics]
    F --> G{Dataset quality gates}
    G -->|Pass| H[Accepted research dataset]
    G -->|Fail or missing evidence| I[Quarantine]
    H --> J[Hashed provenance manifest]
    I --> J
```

The generic input contract extends the calibrated RGB-D NPZ format with integer `labels` of shape (N,H,W), optional `pose_cov` of shape (N,6,6), and independent `reference_points` and `reference_labels`. Use -1 for unknown labels. Pose covariance uses a left world-frame perturbation ordered translation then rotation; GTSAM local rotation-first marginal covariance must be transformed before use. The module does not automatically consume a GTSAM covariance diagonal.

Run external data with `python run_semantic.py --input views.npz --rights "your authorized usage basis" --out outputs/semantic`. Outputs are semantic_map.npz (including per-voxel acceptance mask), quality.json and manifest.json. The CLI exits with code 2 on quarantine; artifacts remain available for diagnosis.

Multi-view voting limits each frame to one total vote per voxel. Agreement and entropy are evidence statistics, not calibrated class probabilities. Positional uncertainty is a first-order propagation under assumed independent pixel/depth noise and supplied pose covariance; the maximum per-observation standard deviation is retained as a proxy, not a fused-map posterior. The independent reference evaluation reports distance-based precision/completeness, symmetric mean nearest-neighbor distance and reference-sample semantic IoU. Missing reference or missing pose uncertainty fails closed. Empirical chi-square coverage is available for independent matched residuals but is not yet a mandatory dataset gate.

The initial analytic plane fixture is synthetic. The semantic masks and covariance are supplied, not inferred. No private SemanticMap AI code, learned segmentation models, CVAT integration, dynamic semantic reconstruction or real-world calibration is included.

## Phase 7 — Batch execution and artifact dashboard

Independent synthetic sequence shards can be scheduled in local CPU processes or through an optional Ray backend. Each shard is keyed by seed and revision, publishes its artifacts atomically, records SHA-256 checksums, and reuses a completed result only after verifying the files. Retries cover ordinary Python exceptions; cluster/node failure recovery and concurrent coordinators are not supported. Use one coordinator per output root and a shared filesystem for Ray workers.

```mermaid
flowchart TD
    A[Seed and revision manifest] --> B[Local process pool or Ray]
    B --> C[Independent sequence shards]
    C --> D[Reconstruction and diagnostics]
    D --> E[Checksummed atomic artifact publication]
    E --> F[Batch throughput report]
    E --> G[Local Streamlit dashboard]
    E --> H[Verified completed-shard reuse]
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_batch.py --seeds 8 9 --workers 2
pip install -r requirements-dashboard.txt
streamlit run dashboard.py --server.address 127.0.0.1
```

Optional Ray: install requirements-ray.txt and append --backend ray. A remote cluster requires the same code, dependencies and shared output filesystem on each worker. Docker: build the supplied Dockerfile and mount /outputs; override the revision with an immutable build identifier for cache isolation. Dashboard is for trusted local artifacts only.

The synthetic batch benchmark reports wall time and freshly processed frames per second, not fleet-scale throughput. Ray cluster execution, GPU scheduling, object storage, production observability and fault tolerance remain future work.

### CI audit

Run 46474027163 confirmed the GTSAM test job, CPU tests and integrated geometric pipeline. The semantic CLI correctly quarantined its noisy fixture: accepted fraction 0.329 was below the 0.50 gate. A deterministic positive fixture and separate noisy fixture option were added without lowering acceptance thresholds; the revised CI checks both paths. No real-data or GPU validation is implied.

## Phase 8 — Multi-sensor fusion reference

```bash
pip install -r requirements-gtsam.txt
python run_fusion.py --out outputs/fusion
```

```mermaid
flowchart TD
    A[Matched 3D radar and LiDAR targets] --> B[Extrinsic calibration and rank check]
    C[Shared motion signals] --> D[Clock offset estimation]
    E[LiDAR relative poses] --> G[Joint GTSAM pose and velocity graph]
    F[IMU nominal preintegrated deltas] --> G
    H[Static radar Doppler and lever arm] --> G
    I[GNSS positions] --> G
    J[Known visual landmarks] --> G
    G --> K[Refined poses and velocities]
    G --> L[Local pose covariance]
```

Implemented sensor models: radar line-of-sight velocity with rotational lever arm, robust radar velocity fit, matched 3D target extrinsics, scalar motion clock offset, LiDAR deskew with interpolated poses, pinhole projection and nominal fixed-bias IMU integration. The joint graph combines relative LiDAR pose constraints, nominal IMU residuals, static radar Doppler, GNSS position priors and known-landmark visual reprojection. GTSAM custom factors use numerical Jacobians.

The fixture uses exact synthetic constraints and known associations. Calibration and deskew are separately tested utilities, not automatically estimated inside the joint graph. No raw radar ingestion, moving-return classification, unknown-landmark bundle adjustment, IMU bias estimation or preintegration covariance propagation is included. Two-dimensional radar requires a separate target measurement model; the matched-target calibration assumes 3D radar coordinates. Covariance is local, rotation-first GTSAM tangent covariance under assumed noise, not calibrated ground truth. Real data and full end-to-end sensor synchronization remain unvalidated.

## Phase 9 — Metric Gaussian Splatting without COLMAP

```mermaid
flowchart TD
    A[Optimized body poses from fusion.npz] --> C[Compose calibrated camera poses]
    B[Camera extrinsics and synchronized indices] --> C
    D[Training-only static LiDAR map] --> E[Voxel initialization and visibility-aware color]
    C --> E
    F[Training RGB views] --> E
    D --> G[Projected metric depth with z-buffer]
    E --> H[Differentiable Gaussian rendering]
    C --> H
    G --> I[RGB, depth, opacity and anchor losses]
    H --> I
    I --> H
    H --> J[Held-out RGB and depth evaluation]
    K[Independent evaluation LiDAR] --> J
```

```bash
python run_colmap_free.py --input views.npz --fusion outputs/fusion/fusion.npz --out outputs/colmap_free
# Optional GPU training after installing compatible CUDA PyTorch and requirements-neural.txt:
python run_colmap_free.py --input views.npz --fusion outputs/fusion/fusion.npz --out outputs/colmap_free --steps 300
```

The views NPZ contract contains normalized RGB (N,H,W,3), intrinsics (N,3,3), body_camera (C,4,4; camera-to-body), integer body_indices and camera_indices (N,), train_lidar_world and evaluation_lidar_world (M,3 each, in the same metric world frame as fusion poses), and disjoint train_indices and test_indices. Inputs must be synchronized, calibrated and static-filtered by the caller. Camera poses are composed directly from the fusion output; COLMAP is not used. Preparation runs on CPU and exports initial_gaussians.npz and report.json. GPU training optionally exports gaussians.npz and held-out PSNR, RGB MAE, depth MAE and opacity coverage. Training images alone initialize colors; evaluation LiDAR is not used for optimization. Caller must ensure independent source scans and avoid leakage through upstream mapping or pose estimation.

The experimental optimizer has fixed Gaussian count, RGB appearance and fixed camera poses. It uses expected rendered depth, sparse LiDAR supervision, opacity coverage and position regularization. No densification/pruning, spherical harmonics, joint pose refinement or dynamic Gaussian model is implemented. No real-data or CUDA benchmark has been performed. CPU preparation tests cover pose composition, z-buffer and training-only initialization.

## Phase 10 — Object-centric dynamic 4D Gaussian Splatting

```mermaid
flowchart TD
    A[Static LiDAR geometry] --> B[Static world-frame Gaussians]
    C[Dynamic tracks and local points] --> D[Actor-local Gaussians]
    C --> E[Time-indexed actor transforms]
    E --> F[Translation interpolation and rotation SLERP]
    D --> G[Transform means and orientations]
    F --> G
    B --> H[Compose scene at timestamp]
    G --> H
    H --> I[Joint differentiable RGB and depth rasterization]
    I --> J[Optional local Gaussian optimization]
    H --> K[Per-frame NPZ snapshots and actor IDs]
```

```bash
python run_offline.py --out outputs/phases234
python run_dynamic_gaussians.py --reconstruction outputs/phases234/reconstruction.npz --tracks outputs/phases234/tracks.json --out outputs/dynamic_gaussians
```

The CPU path uses the existing tracker output. Actor-local geometry is voxel-sampled from centroid-relative points; the legacy tracker does not estimate orientation, so its rotations are identity. The Trajectory class separately accepts supplied full SE(3) poses, interpolates translation and rotation with SLERP, and suppresses extrapolation and gaps beyond a configured threshold. Gaussian orientations use wxyz order. All actors and the static background share one rasterization call, allowing depth-aware occlusion compositing.

Optional CUDA training: append --views dynamic_views.npz --steps 300 after installing compatible CUDA PyTorch and requirements-neural.txt. The views contract is normalized rgb (N,H,W,3), intrinsics (N,3,3), world_camera (N,4,4), depth (N,H,W) with zero unknown, integer frame_indices, train_indices and test_indices. Splits must be disjoint by time frame. Actor geometry is initialized only from training frames; supplied trajectories at evaluation times are conditioning information, not predicted motion. The static map from the legacy pipeline can include held-out observations; supply a training-only static map for independent novel-view evaluation. Fixed-count, fixed-trajectory optimization uses RGB, sparse metric depth, opacity coverage and local position regularization. No motion prediction, learned deformation, actor pose refinement, densification, or real-data validation is claimed. GPU path is experimental and not exercised by CPU CI.

Exports: static.npz, actor_ID.npz (local model and trajectory), frame_NNNN.npz (world Gaussians with actor IDs), report.json. Use a fresh output directory per experiment. CPU tests cover pose/orientation transformation, interpolation gaps, train-only actor geometry and snapshot generation.

## Phase 11 — Reproducible benchmark protocol

```bash
python run_benchmark.py --synthetic --out outputs/benchmark
python run_benchmark.py --input evaluation.npz --dataset "authorized local sequence" --rights "your usage basis" --out outputs/real_benchmark
```

The evaluator accepts independent metric groups in a pickle-free NPZ: trajectory (poses, reference_poses, timestamps), geometry (points, reference_points), semantics (labels, reference_labels, classes), depth (depth, reference_depth). Each group must be complete. Trajectory evaluation assumes a common metric coordinate frame and matched times; no scale fitting or implicit alignment. Geometry reports symmetric mean nearest-neighbor distance, precision, completeness and F-score at 0.1 m. Semantic IoU requires corresponding samples and already remapped classes, ignoring reference label -1. Depth uses all valid reference pixels, including missing predictions as zero, and reports coverage separately.

Local adapters parse TUM pose files (xyzw), associate timestamps, and decode SemanticKITTI packed semantic and instance IDs. The KITTI odometry runner remains available. These are format adapters, not full dataset-specific perception pipelines. nuScenes, Oxford Radar RobotCar and Waymo adapters, official leaderboard metrics, tracking metrics and GPU profiling remain future work.

Reports include input SHA-256, dataset name, user-declared rights, environment and evaluation-only wall time. The caller must establish independent references and valid frame conventions. The synthetic fixture tests the evaluator, not reconstruction accuracy on real data. No datasets are downloaded or redistributed.

## System architecture

```mermaid
flowchart TD
    C[Multi-camera images] --> I[Ingestion and time alignment]
    L[LiDAR scans] --> I
    N[IMU and GNSS] --> I
    I --> K[Calibration and coordinate frames]
    K --> V[Visual and LiDAR odometry]
    K --> P[IMU preintegration and GNSS priors]
    V --> F[Offline factor graph optimization]
    P --> F
    F --> D[Static and dynamic decomposition]
    K --> D
    D --> S[Static geometry fusion]
    D --> T[Dynamic actor tracking]
    S --> R[Optional neural scene representation]
    T --> R
    S --> Q[Quality and uncertainty assessment]
    T --> Q
    R --> Q
    Q --> G[Versioned ground truth artifacts]
    G --> M[Training and validation]
    G --> X[Simulation and visualization]
```

## Reconstruction layers

| Layer | Responsibility | Candidate technologies |
|---|---|---|
| Ingestion | Decode, timestamp, validate and normalize observations | ROS 2, MCAP, dataset adapters |
| Calibration | Intrinsics, extrinsics, time offsets and frame conventions | OpenCV, Ceres |
| State estimation | Offline ego-pose refinement and loop closure | GTSAM, SE(3), robust factor graphs |
| Registration | Scan deskewing, correspondence and alignment | ICP, GICP, Open3D |
| Static geometry | Point clouds, surfaces, occupancy and visibility | Voxel fusion, TSDF |
| Dynamic geometry | Association, object poses, trajectories and time-varying shape | Segmentation, tracking, object-centric reconstruction |
| Neural rendering | Appearance modeling and novel-view synthesis | 3D Gaussian Splatting, radiance fields |
| Quality | Geometric residuals, confidence and failure detection | Reference metrics, covariance, coverage |
| Export | Versioned datasets and provenance | PLY, NPZ, JSON; future dataset schemas |

## Offline optimization

A batch estimator jointly optimizes trajectory states and available calibration or map variables using robust residuals. Factors may include visual reprojection, relative LiDAR pose, IMU preintegration, GNSS and loop closure.

```mermaid
flowchart LR
    X0((Pose 0)) --- I01[IMU factor] --- X1((Pose 1))
    X1 --- I12[IMU factor] --- X2((Pose 2))
    X0 --- L01[LiDAR factor] --- X1
    X1 --- L12[LiDAR factor] --- X2
    X0 --- G0[GNSS prior]
    X2 --- G2[GNSS prior]
    X0 --- V[Visual landmark] --- X2
    X0 --- LC[Loop closure if observed] --- X2
```

The graph is illustrative. Gauge freedom, observability, robust losses and sensor covariance must be addressed before interpreting estimated uncertainty.

## Dynamic scene representation

```mermaid
flowchart TD
    O[Aligned observations] --> A[Motion and semantic association]
    A --> B[Static background]
    A --> C[Dynamic instances]
    B --> D[World-frame geometry]
    C --> E[Object-frame geometry]
    C --> F[Time-indexed object poses]
    E --> H[Dynamic scene at time t]
    F --> H
    D --> J[4D scene representation]
    H --> J
    J --> K[Depth, occupancy, tracks and rendering]
```

Static geometry is represented in a stable world frame. Dynamic objects require persistent identities, object-local geometry and trajectories. Occluded and unobserved regions must remain distinguishable from measured free space. Neural rendering is complementary to metric geometry, not a substitute for geometric validation.

## Ground truth and quality gates

| Metric | Purpose |
|---|---|
| ATE / RPE | Absolute and relative trajectory error against independent reference |
| Rotation error | Orientation accuracy |
| Point-to-plane RMSE | Registration consistency |
| Chamfer distance | Bidirectional geometric discrepancy |
| Accuracy / completeness | Surface precision and coverage at declared thresholds |
| Dynamic trajectory error | Actor position and motion accuracy |
| Temporal consistency | Ghosting, identity switches and geometry stability |
| Uncertainty calibration | Agreement between confidence and observed errors |
| Throughput / peak memory | Offline scalability and resource consumption |

Ground truth is a quality-assessed estimate, not an assertion of perfect truth. Each exported artifact should carry source identifiers, timestamps, coordinate frames, calibration and algorithm versions, quality flags and evaluation metadata. Reference data must be independent of estimation wherever possible.

## Reproducible evaluation strategy

```mermaid
flowchart LR
    A[Authorized dataset] --> B[Immutable input manifest]
    B --> C[Versioned reconstruction job]
    C --> D[Artifacts and diagnostics]
    D --> E[Independent reference evaluation]
    E --> F{Quality gates}
    F -->|Pass| G[Approved dataset version]
    F -->|Fail| H[Quarantine and investigate]
```

Use synthetic fixtures for deterministic unit and regression testing, then evaluate on independently referenced real sequences with occlusions, partial overlap, calibration drift, moving objects and degraded sensors. Separate training and evaluation sequences geographically and temporally where applicable.

## Development roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Architecture, contracts and synthetic baseline | Implemented synthetic baseline |
| 1 | Reproducible ICP, voxel fusion and trajectory metrics | Implemented |
| 2 | Dataset ingestion, calibration and realistic LiDAR odometry | KITTI adapter implemented; real evaluation pending |
| 3 | Batch factor graph, loop closure and uncertainty | SciPy and GTSAM reference; real uncertainty calibration pending |
| 4 | Dynamic instance association and object-centric geometry | Reference clustering and tracking implemented; full geometry pending |
| 5 | TSDF and optional Gaussian Splatting | Experimental reference code; validation pending |
| 6 | Semantic enrichment, quality gates and dataset export | Synthetic reference implementation; real validation pending |
| 7 | Distributed jobs, profiling and real-world benchmarks | Local/Ray batch reference and dashboard; local CI passed; cluster validation pending |
| 8 | Radar, LiDAR, IMU, camera and GNSS fusion | Synthetic joint graph and calibration utilities; CI passed (46491055880) |
| 9 | Metric Gaussian Splatting without COLMAP | CPU preparation CI passed (46493739248); GPU validation pending |
| 10 | Object-centric dynamic Gaussian reconstruction | CPU CI passed (46638391432); GPU validation pending |
| 11 | Reproducible benchmark protocol | Local metrics and format adapters; real data execution pending |

## Engineering principles

- Metric correctness before photorealism.
- Explicit coordinate frames, timestamps and units.
- Modular sensor and reconstruction interfaces.
- Deterministic fixtures, regression tests and measurable acceptance criteria.
- No silent acceptance of invalid or poorly observed geometry.
- Dataset licensing, privacy and provenance by design.

## Scope and limitations

The project is an independent research effort. It is not a safety-certified system, an onboard driving stack, or a claim of affiliation with any autonomous driving company. Only authorized datasets and independently shareable code should be included. No third-party customer source code, sensor logs or proprietary model weights are required by the architecture.

## License

Public visibility does not itself grant an open-source license. See the repository license file if one is added.

**DSIMETRIC — Research and Engineering**
