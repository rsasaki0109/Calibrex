# Results overview

What has been audited, what each sensor pair is backed by, and the measured results behind it.

## Pre-registered SOTA audits

Calibrex may call a method state of the art only for a claim that a frozen
audit marks `supported`. The claim, scoring, held-out data, and thresholds are
committed **before** the held-out data is scored, each piece of evidence is a
digest-pinned artifact, and refuted audits stay on the
[SOTA leaderboard](sota_leaderboard.md). The counts
are the leaderboard's:

| Pair | Standing | Scope of the audited claim | Details |
|---|:---:|---|---|
| `imu-lidar` | supported 2, refuted 1 | Livox MID360 against LI-Init (GPL, run in a container): rotation and clock offset (4/4 gates), and the full extrinsic in a second round (4/4). The first full-extrinsic round was refuted (0/8) and stays listed. | [MID360 IMU-LiDAR](mid360_imu_lidar.md) |
| `lidar-vehicle` | supported 1 | Motion-only LiDAR-to-vehicle rotation against KITTI's `calib_imu_to_velo` on eight unseen drives (3/3 gates). Pitch and yaw only; roll stays unobservable. | [KITTI LiDAR-vehicle](kitti_lidar_vehicle.md#pre-registered-audit-supported) |
| `lidar-lidar` | refuted 3 | NTU VIRAL (two Ouster OS1-16): refuted 2/4. Accuracy gates pass, but the method does not beat scan-to-scan and cross-recording consistency fails (1.143, bound 1.0). GrandTour (Hesai XT-32 → MID360 on ANYmal): refuted 2/6. Same-time scans align within 35 mm on every mission, but cross-mission consistency fails (1.52) and an L1-like sparse target is inconclusive on 2 of 4 missions. GrandTour v2 refuted, 4/5 gates. | [NTU VIRAL LiDAR-LiDAR](ntu_viral_lidar_lidar.md#pre-registered-audit-refuted), [GrandTour LiDAR-LiDAR](grand_tour_lidar_lidar.md#result-refuted-2-of-6-gates), [GrandTour v2](grand_tour_lidar_lidar_v2.md) |
| `camera-imu` | supported 2, refuted 3 | Hilti 2022 forward cameras (cam0, cam1) against Kalibr, third round (7/7 gates): on five unseen recordings every axis the method judged was within 0.53 deg and every clock offset within 0.47 ms. The first two rounds (6/7, 5/7) required every axis constrained and stay listed. `calibrex check` on TUM-VI: the first audit was refuted (4/5), the second, with `--fail-on partial`, supported (5/5). | [Hilti camera-IMU](hilti_camera_imu.md#pre-registered-audit-v3-supported-7-of-7-gates) |
| `camera-camera` | refuted 1 | Hilti 2022 against Kalibr: refuted 4/6. Every scored pair was within 0.33 deg, but a 1 deg turn of a camera was flagged in only 70 percent of the trials. | [Hilti camera SOTA audits](hilti_camera_sota.md#camera-camera-refuted-4-of-6-gates) |
| `camera-lidar` | refuted 6 | Five audits of `calibrex check`'s per-axis verdicts and one with a checkerboard ([0/5 gates](board_camera_lidar.md#result-both-claims-refuted-no-estimate-on-any-day)). v6 (Argoverse 2, the second-LiDAR rule now also requiring the sizes to agree): refuted 7/9 on 120 unseen train logs. It flagged the published calibration on 2 of 111, judged every baseline axis within 1.05 deg and flagged 83 % of 3 deg turns, but one turned run flagged roll with a reading 4.15 deg from the truth (gate 2.5), and one 3 deg yaw turn was judged right. v5 (Argoverse 2, `--camera-lidar-lidar-agreement-deg 0.5`, confirming flags with the second LiDAR): refuted 7/9 on 120 unseen logs. It flagged the published calibration on 3 of 104, judged no 3 deg turn right and flagged 82 % of them, but one log judged roll 1.5 deg off with both LiDARs agreeing (gate 0.75), and one turned run judged yaw 3.85 deg off (gate 2). v4 (Argoverse 2, `--camera-lidar-edge-agreement-deg 0.5`): refuted 7/9 on 150 unseen logs. It flagged the published calibration on 8 of 136 and flagged 85 % of 3 deg turns, but one log judged roll 2.0 deg off (gate 1.25) and one 3 deg turn was judged right. KITTI v2: refuted 8/9 on 18 unseen drives of four other days. It never flagged a day's calibration, every judged axis was within 0.45 deg, and all 72 turns about judged axes were flagged; one turned run judged an axis 1.503 deg off (gate 1.5). v1: refuted 5/9 on 23 drives of 2011_09_26, where it flagged KITTI's calibration on three. | [v6](camera_lidar_v6_candidates.md#result-refuted-7-of-9-gates), [v5](camera_lidar_v5_candidates.md#result-refuted-7-of-9-gates), [v4](camera_lidar_v4_candidates.md#result-refuted-7-of-9-gates), [v2](kitti_camera_lidar_v2_check.md#results-refuted-8-of-9-gates), [v1](kitti_camera_lidar_check.md#results-refuted-5-of-9-gates) |
| `ins-lidar` | refuted 2 | KITTI + Boreas, 6/8 gates: eight estimated rotation axes within 0.286 deg and all eight 1 deg controls detected, but one KITTI recording has no observable rotation axis. A second audit gated per judged axis is refuted 7/8: all 17 estimated axes within 0.373 deg, but only 9 of 21 KITTI axes estimated. | [v1](ins_lidar_rotation_v1.md), [v2](ins_lidar_rotation_v2.md) |
| `camera` | supported 1 | Focal lengths on TUM-VI fisheye cameras against Kalibr, five unseen sequences: check never failed Kalibr's values and passed none of 20 cases with them 3 % off. No accuracy is claimed. | [Camera focal lengths](hilti_camera_imu.md#result-camera-focal-check-honesty-and-detection-supported) |
| `lidar-wheel_odometry` | refuted 1 | NCLT, five unseen sessions: no rotation was within 0.5 deg of NCLT's calibration (0.74–2.79 deg). `check` never failed the calibration. | [LiDAR-wheel odometry](lidar_wheel_odometry.md#result-accuracy-refuted-05-sessions-check-honesty-supported) |
| `gnss-imu` | no_claim | Native method, no audited claim yet. | [RTK-SLAM GNSS-IMU](rtk_slam_gnss_imu.md) |
| `imu-vehicle` | no_claim | Native method, no audited claim yet. | [Leaderboard](sota_leaderboard.md) |

A `supported` standing is scoped to its declared data, reference and quantities; it
is not a general accuracy claim. Held-out data is reserved per pair, and a
spent split cannot be reused for a second claim. The machine-readable
standings are in
[`sota_leaderboard.json`](../assets/sota_leaderboard.json).

```bash
calibrex sota audit protocol.yaml --output audit.yaml   # exit 0 only for supported
```

## Calibration coverage

All eleven target sensor pairs have a native method. "Audit standing" is the
standing on the [leaderboard](sota_leaderboard.md).

| Pair | Native command | Public data used | Audit standing |
|---|---|---|:---:|
| camera (focal lengths) | `calibrex check` (`camera-focal`), `calibrex camera-imu focal` | Hilti 2022; TUM-VI (dev room1; audit on room2–room6) | **supported** (1) |
| camera ↔ IMU | `calibrex camera-imu rotation` | Hilti 2022 (dev exp21, exp07; audits on exp01-exp04, exp15-exp23 and exp05-exp18), TUM-VI (two `check` audits) | **supported** (2) / refuted (3) |
| camera ↔ camera (stereo) | `calibrex check --pairs camera-camera` (rectified row offsets, rotation only; [tutorial](../tutorials/calibrex_check.md#camera-camera-a-stereo-pairs-rotation)) | Hilti 2022 (dev exp01, exp21; audit on twelve recordings) | refuted |
| camera ↔ LiDAR | `calibrex check` / `estimate` / `drift` (targetless edge alignment, rotation only; [results](camera_lidar_check.md)), `calibrex camera-lidar ...`, `calibrex demo kitti-lidar-camera-evidence` | KITTI raw (37 dev drives; audits on 23 and 18 drives) and Hilti 2022 (check), KITTI-shaped fixture, A2D2, ACFR | refuted |
| GNSS ↔ IMU | `calibrex gnss-imu compose` (from `calibrex gnss-lidar rtk-slam` and IMU-LiDAR) | RTK-SLAM | no_claim |
| IMU ↔ LiDAR | `calibrex imu-lidar livox`, `livox-translation`, `trajectory` | RTK-SLAM, Zenodo MID360 driving | **supported** (2) / refuted (1) |
| IMU ↔ vehicle | `calibrex imu-vehicle kitti` | KITTI raw | no_claim |
| INS ↔ LiDAR | `calibrex ins-lidar kitti` | KITTI raw + Boreas audit | refuted |
| LiDAR ↔ LiDAR | `calibrex lidar-lidar ros2` | NTU VIRAL, GrandTour | refuted |
| LiDAR ↔ vehicle | `calibrex lidar-vehicle kitti` | KITTI raw | **supported** (1) |
| LiDAR ↔ wheel odometry | `calibrex check` / `estimate` (`lidar-wheel_odometry`), `calibrex lidar-wheel trajectory`, `kitti` | KITTI raw (OXTS stands in for wheels); NCLT (dev 2012-01-08; audit on five sessions) | refuted |

Also native or adapter-backed: hand-eye `AX=XB` and robot-world `AX=YB`
(13 native methods, benchmarked below against OpenCV), radar extrinsics,
RGB-D joint SLAC, and solid-state LiDAR clock-offset profiling, mostly through
`calibrex calibrate <config>`. Open3D, Kalibr, Koide, ROS, and Autoware stay
behind adapters. See [calibration methods](../concepts/calibration_methods.md)
for solver-level detail, and the per-pair pages:
[IMU-LiDAR](mid360_imu_lidar.md),
[LiDAR-vehicle](kitti_lidar_vehicle.md),
[LiDAR-lidar](ntu_viral_lidar_lidar.md),
[camera-IMU](hilti_camera_imu.md),
[INS-LiDAR](kitti_ins_lidar.md),
[LiDAR-wheel](lidar_wheel_odometry.md),
[GNSS-LiDAR](rtk_slam_gnss_lidar.md),
[GNSS-IMU](rtk_slam_gnss_imu.md).

<p align="center">
  <img src="../../assets/lidar-calibration-coverage.svg" alt="Calibrex LiDAR calibration coverage map" width="100%">
</p>

## Real data, honest verdicts

Calibrex does not turn every run green. Weak excitation, failed controls, and
refuted audits are reported as evidence, not hidden as demo noise. A sample of
current results from the benchmark pages:

| Pair / data | Result | Verdict |
|---|---|:---:|
| `lidar-lidar`, NTU VIRAL held-out audit | Accuracy gates pass (0.489 deg, 0.077 m to design), but no gain over scan-to-scan (paired CI low −0.0048) and cross-recording consistency 1.143 vs bound 1.0; 2/4 gates | ❌ Refuted |
| `imu-lidar`, first full-extrinsic audit vs LI-Init | Lever-arm x unobservable on both recordings, so the claim was contradicted; kept on the leaderboard beside the later supported round | ❌ Refuted |
| `camera-imu`, Hilti 2022 dev (exp21, exp07), 10 camera runs | 5 pass, 1 warn, 4 inconclusive; side and down cameras on exp07 still do not constrain rotation (jackknife 0.35-0.7 deg) | ⚠️ Inconclusive |
| `ins-lidar`, KITTI drives 0005 + 0009 | Roll, pitch, and clock offset estimated; yaw and translations unobservable | ⚠️ Inconclusive |
| `lidar-wheel`, KITTI (OXTS stand-in) | Rotation matches lidar-vehicle within 0.004 deg; a 1 % speed-scale control is not detected | ⚠️ Warn |
| `imu-lidar`, MID360 driving | Roll estimated; yaw unobservable because a vehicle rotates almost only about the vertical axis | ⚠️ Inconclusive |
| `imu-lidar`, MID360 hand-held (RTK-SLAM seq2) | Every rotation axis estimated; held-out windows detect every known-bad shift | ✅ Pass |

The failure is part of the product: gates refuse to certify what the available
data cannot falsify.

## Public real-data benchmarks

Calibrex evaluates all 13 native hand-eye methods and seven OpenCV 4 variants
on the [ETHZ ASL real robot-arm dataset](https://projects.asl.ethz.ch/datasets/hand-eye-calibration-2017/).
Every method sees the same five digest-locked absolute-pose splits. `AX=XB` and
`AX=YB` are separate equation families and are never ranked together.

### Hand-eye `AX=XB`

<!-- calibrex-benchmark:ethz-real-hand-eye-ax-xb-multiseed-2026-07-28:start -->
| Method | Holdout rotation RMSE deg ↓ | Holdout translation RMSE mm ↓ | Failure rate | Runtime s |
|---|---:|---:|---:|---:|
| Calibrex Park-Martin | 0.867227 [0.759962, 0.958155] | 13.8759 [11.7678, 15.8266] | 0.0% | 0.153451 |
| Calibrex Tsai-Lenz | 0.875291 [0.77004, 0.967317] | 13.8652 [11.7326, 15.8293] | 0.0% | 0.126921 |
| Calibrex Daniilidis | 0.868969 [0.761845, 0.960775] | **13.8212 [11.9121, 15.6887]** | 0.0% | 0.322403 |
| Calibrex Andreff | **0.867199 [0.759958, 0.958223]** | 13.879 [11.7674, 15.8309] | 0.0% | 0.334728 |
| Calibrex Shiu-Ahmad | 1.6191 [0.787831, 3.10277] | 31.9219 [12.7334, 52.761] | 0.0% | 14.1537 |
| Calibrex Chou-Kamel | 0.867205 [0.759953, 0.958241] | 13.8795 [11.7684, 15.8315] | 0.0% | 0.129661 |
| Calibrex Horaud-Dornaika | 0.890804 [0.782116, 0.996268] | 14.1434 [11.8641, 16.1088] | 0.0% | 0.139859 |
| Calibrex H-D nonlinear | 0.885789 [0.777979, 0.991045] | 14.0634 [11.8408, 16.0027] | 0.0% | 19.4512 |
| OpenCV Tsai | 0.871872 [0.769051, 0.961725] | 13.8681 [11.8255, 15.6992] | 0.0% | 0.0368567 |
| OpenCV Park | 0.867225 [0.759969, 0.958144] | 13.8754 [11.7667, 15.8261] | 0.0% | 0.0280751 |
| OpenCV Horaud | 0.867203 [0.759961, 0.958229] | 13.879 [11.7674, 15.831] | 0.0% | 0.0248639 |
| OpenCV Andreff | 0.868623 [0.763653, 0.959819] | 15.4855 [13.6068, 17.338] | 0.0% | 0.0327896 |
| OpenCV Daniilidis | 0.871005 [0.764385, 0.963618] | 13.9265 [11.9635, 15.6961] | 0.0% | 0.0284915 |
<!-- calibrex-benchmark:ethz-real-hand-eye-ax-xb-multiseed-2026-07-28:end -->

### Robot-world hand-eye `AX=YB`

<!-- calibrex-benchmark:ethz-real-robot-world-hand-eye-ax-yb-multiseed-2026-07-28:start -->
| Method | Holdout rotation RMSE deg ↓ | Holdout translation RMSE mm ↓ | Failure rate | Runtime s |
|---|---:|---:|---:|---:|
| Calibrex Shah | 0.624739 [0.559308, 0.688861] | 10.7793 [9.53397, 11.9952] | 0.0% | 0.0206115 |
| Calibrex Li-Wang-Wu | 0.627131 [0.561467, 0.692796] | 19.651 [15.2668, 23.3423] | 0.0% | 0.0321106 |
| Calibrex Dornaika-Horaud | 0.624742 [0.559311, 0.688865] | 10.7793 [9.53399, 11.9952] | 0.0% | 0.0286939 |
| Calibrex Zhuang-Roth-Sudhakar | 0.651861 [0.569557, 0.733996] | 10.961 [9.65144, 12.1956] | 0.0% | 0.0213057 |
| Calibrex D-H nonlinear | 0.6265 [0.560987, 0.692012] | **10.7752 [9.52577, 12.0161]** | 0.0% | 0.217955 |
| OpenCV Shah | **0.624739 [0.559308, 0.688861]** | 10.7793 [9.53397, 11.9952] | 0.0% | 0.00343018 |
| OpenCV Li | 0.627131 [0.561467, 0.692796] | 19.651 [15.2668, 23.3423] | 0.0% | 0.00570322 |
<!-- calibrex-benchmark:ethz-real-robot-world-hand-eye-ax-yb-multiseed-2026-07-28:end -->

These are scoped consistency results, not blanket accuracy claims: the archive
does not provide an accepted ground-truth extrinsic. The tables report closure
RMSE on untouched holdout poses, retain failures in the denominator, and show
95% bootstrap intervals across splits. See the [full protocol, citations,
limitations, and reproducible provenance](ethz_hand_eye_opencv.md).

## Solid-state LiDAR

Start with the small Livox sample for a fast, no-ROS check. It writes a
calibrated `result.yaml`, `report.html`, evidence sidecars, and a verified
provenance bundle:

```bash
python -m pip install .
calibrex demo livox-evidence \
  --output-dir outputs/solid-state-livox-demo \
  --json
calibrex validate outputs/solid-state-livox-demo/result.yaml
calibrex verify outputs/solid-state-livox-demo/bundle.json
```

- **Real timing and clock offset.** The public TIERS VLP-16 ↔ Livox Horizon
  bag (about 7.18 GB, never downloaded automatically) is profiled with
  `calibrex continuous-time-lidar-pair`; see the
  [public-dataset tutorial](../tutorials/public_datasets.md#tiers-lidarscali-ros-1-bag-livox-horizon--avia).
  On the checked run the selected offset was **+40 ms** and train RMSE changed
  from **0.0957 m to 0.0240 m**, with **0.0242 m** holdout RMSE. This is an
  algorithmic estimate under the declared holdout: the public sequence has no
  independent clock ground truth.
- **Synthetic truth gate.** A deterministic benchmark recovers a known
  extrinsic and **+30 ms** clock offset and rejects a fixed-clock known-bad
  control (`tools/run_solid_state_synthetic_benchmark.py`). It verifies solver
  mechanics, not real-sensor accuracy. See the
  [YAML artifact](../assets/solid-state-synthetic-benchmark-v01.yaml) and
  [report](../assets/solid-state-synthetic-benchmark-v01.md).
- **Public cross-dataset benchmark.** Paired solver variants are compared on
  the same capture windows, temporal holdouts, and sampling seeds. In the v0.3
  matrix, adaptive wins 23/27 replicates with mean improvement 47.70%
  (bootstrap 95% CI [34.43, 59.99]%); AgRob Modular-e stays a visible
  counterexample (5/9, mean −1.34%). The public-only v0.4 candidate scores
  **27/27** replicates: adaptive wins **25/27**, mean improvement **57.20%**
  (95% CI **[45.69, 67.43]%**), and 9 of 54 variant artifacts hit the declared
  `max_iterations` category. See the
  [v0.3 report](../assets/solid-state-cross-dataset-benchmark-v03.md),
  [v0.4 report](../assets/solid-state-cross-dataset-benchmark-v04.md), and
  [train-only selection note](../assets/solid-state-cross-dataset-benchmark-v04-train-selection.md).
  These are ground-truth-free temporal-holdout results, not an absolute
  accuracy or SOTA claim.

Full commands for every step are in the
[solid-state public benchmark runbook](../tutorials/solid_state_public_benchmark.md).
The independent physical-metrology packet remains an optional future path and
is checked in as a planned template, not a result:
[YAML](../assets/solid-state-metrology-evaluation-v01.yaml) and
[report](../assets/solid-state-metrology-evaluation-v01.md).

## What is implemented in the current alpha

- typed config, result, comparison, protocol, policy, and evidence schemas
- native solvers for camera-IMU, IMU-LiDAR, GNSS-LiDAR/IMU, LiDAR-LiDAR,
  LiDAR/IMU-vehicle, LiDAR-wheel odometry, and INS-LiDAR, each with held-out
  windows, a block jackknife, and known-bad controls
- pair-agnostic pre-registered SOTA audits and per-pair standings (`calibrex sota`)
- offline and online/streaming LiDAR calibration for rosbag1, rosbag2, and MCAP
- motion compensation, per-point deskew, and trajectory evidence
- targetless camera-LiDAR mutual information and online monitoring
- native point-to-point, point-to-plane, hand-eye, and robot-world baselines
- backend-neutral joint SLAC with typed Schur pose elimination
- radar velocity, LiDAR-IMU rotation, and temporal-offset evidence
- typed external-run artifacts, Kalibr camchain and sensor_calib_tas importers, and Koide/Open3D,
  ROS, and Autoware adapter boundaries
- a frozen, SHA-bound full-scale KITTI reference-vs-known-bad falsification runner

See the [calibration methods](../concepts/calibration_methods.md) and
[changelog](https://github.com/rsasaki0109/Calibrex/blob/main/CHANGELOG.md) for solver-level detail and limitations.

## Performance work

- [Batched trajectory evaluation: measured CPU API ratios and complete evidence](screw_batched_evaluation.md)
- [Exact gyro clock derivatives and retained convergence limits](screw_gyro_clock.md)
- [LiDAR-IMU shared-rotation performance](lidar_imu_shared_rotations.md)
- [CUDA odometry in joint LiDAR-IMU calibration](cuda_joint_lidar_imu.md)
- [CUDA spatial pruning and bulk tree capture](cuda_spatial_pruning.md)
- [Fused CUDA normal preparation](cuda_normal_preparation.md)
- [Asynchronous CUDA normal preparation](cuda_normal_overlap.md)
- [Rejected CUDA spatial interval experiment](cuda_interval_pruning.md)
- [Batched probabilistic Camera–LiDAR refinement](probabilistic_pose_batching.md)
- [Selective runtime loading: 2.58x complete refinement CLI, 3.83x validation](lazy_runtime_loading.md)
- [Optional compiled PNG decoding for camera–LiDAR calibration](png_luminance_decoding.md)
- [Parallel empirical Camera–LiDAR uncertainty refits](empirical_refit_workers.md)
- [Compiled safe YAML loading for calibration artifacts](compiled_yaml_loading.md)
