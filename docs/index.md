---
title: Calibrex
description: Check whether the sensor calibration on your robot is still right, with one command and honest per-axis verdicts.
hide:
  - navigation
  - toc
---

<div class="cx-hero" markdown="1">

<p class="cx-eyebrow">Calibration evidence framework for robotics</p>

# Estimate it, check it, watch it drift.

<p class="cx-sub">Three commands for the sensor calibration of a robot, on ROS 2 and ROS 1 bags, with honest per-axis verdicts for LiDAR, IMU, camera, GNSS, and vehicle. Calibrex says plainly which axes it measured, which it could not judge, and what to record to fix that.</p>

<div class="cx-buttons" markdown="1">

[Get started](getting_started.md){ .md-button .md-button--primary }
[Try the simulator](app/simulate.html){ .md-button }
[日本語](getting_started_ja.md){ .md-button }
[GitHub :fontawesome-brands-github:](https://github.com/rsasaki0109/Calibrex){ .md-button }

</div>

<p class="cx-caption" lang="ja" markdown="1">日本語: [はじめに](getting_started_ja.md) ·
[シミュレーター](app/simulate.html?lang=ja) ·
使い方 ([check](tutorials/calibrex_check_ja.md), [estimate](tutorials/estimate_ja.md), [drift](tutorials/calibrex_drift_ja.md)) ·
[ブラウザで bag をチェック](app/check.html?lang=ja)</p>

<div class="cx-visual"><img src="assets/calibrex-montage.webp" width="960" height="540" alt="Montage: with the camera's calibration turned 3 degrees the LiDAR points miss a cyclist and a van on KITTI and calibrex check fails; with KITTI's own calibration they land on them and it passes. A second LiDAR snaps onto the first one's map, a MID-360 sweep bent by rotation is straightened by the gyro, camera and gyro turn rates lock together. In simulation, a radar's velocity arrows leave its path at 10 degrees off and two LiDARs' walls double at 4, each failing and then passing once corrected, and 25 of 25 checks are right"></div>

<p class="cx-caption">Real recordings: KITTI, NTU VIRAL and Hilti 2022 start from an error put in on purpose, and the
RTK-SLAM sweep is bent by the sensor's own motion. The radar, the two LiDARs seen from above and the
25-cell sweep are simulated.
(<a href="assets/calibrex-montage.json">Provenance</a>)</p>

</div>

<div class="cx-section" markdown="1">

## Where to start

<div class="grid cards" markdown>

-   :material-eye-outline: **Just looking**

    ---

    Break a calibration in the [browser simulator](app/simulate.html) and watch the check catch it,
    or run `calibrex demo check` after installing. No data needed.

-   :material-clipboard-check-outline: **I have a bag and a calibration**

    ---

    `calibrex check my_bag/ --plan` says in seconds what can be checked.
    [Check your own bag](getting_started.md#check-a-recording).

-   :material-ruler: **I have a bag, no calibration**

    ---

    `calibrex estimate my_bag/ --output est/` measures one from the recording.
    [Estimate one](getting_started.md#no-calibration-yet).

-   :material-web: **I cannot install anything**

    ---

    Drop a rosbag2 on the [bag check page](app/check.html). It runs in your browser and
    nothing is uploaded.

</div>

</div>

<div class="cx-section" markdown="1">

## Calibrex in a minute

<div class="cx-visual"><video controls muted playsinline preload="none" poster="assets/calibrex-simulation-poster.jpg" aria-label="Calibrex in a minute, in 3D: a camera and a LiDAR cross a hall, a 4 degree calibration error slides the LiDAR's points off the outlines in the camera picture, calibrex check fails it and passes the corrected one; with two LiDARs a 4 degree error doubles the walls; with a radar and an IMU a 10 degree error turns the measured velocity off the path; in an empty corridor the axis along it is left not judged; and a 100 ms clock offset is reported instead of a pass"><source src="assets/calibrex-simulation.mp4" type="video/mp4"></video></div>

<p class="cx-caption">Drawn from the browser simulator's own rigs and scans: every verdict is a real <code>calibrex check</code>
run on the recording shown (simulated data, not accuracy evidence). Rebuilt with <code>tools/sim_video.py</code>.
Japanese captions: <a href="assets/calibrex-simulation-ja.mp4">日本語字幕版</a>.
Try it yourself in the <a href="app/simulate.html">simulator</a>; its <b>Night view</b>, <b>Auto camera</b> and full screen look like the video.<br>
The simulator page in use, with a sweep of 25 checks: <a href="assets/calibrex-promo.mp4">56-second screen recording</a>
(<a href="assets/calibrex-promo-ja.mp4">日本語版</a>).<br>
On real recordings, in 30 seconds: <a href="tutorials/calibrex_check/#clock-offsets-beyond-the-search">sensors whose clocks are 0.8 s apart</a>
(<a href="assets/clock_offset_video/calibrex-0.7.4-ja.mp4">日本語版</a>).</p>

</div>

<div class="cx-section" markdown="1">

## The workflow

<div class="cx-visual"><img src="assets/calibrex-workflow.gif" alt="Terminal recording: calibrex estimate on a bag with no calibration (rotation observed, lever arm marked NOT MEASURED), calibrex check of the exported frames.yaml on another recording (pass on the three judged axes), and calibrex drift over three recordings flagging the one whose IMU was remounted"></div>

<p class="cx-caption">Real runs on the Koide hard-localization recordings (abridged output): estimate a calibration
from one bag, check it on another, then ask whether it changed across recordings. The
third recording is a copy with its IMU rotated 2° about z.</p>

| | Command | Question | Result |
|---|---|---|---|
| 1 | `calibrex estimate <bag>` | The bag has **no calibration yet**: what do the data say? | `frames.yaml`, static transforms, URDF joints, a Kalibr camchain; per-axis std; axes the data did not observe are marked **NOT MEASURED**; `--html` report |
| 2 | `calibrex check <bag2> --tf frames.yaml` | Is the deployed calibration still right on **another recording**? | `pass` / `warn` / `fail` / `inconclusive` per axis, what could not be judged, next steps, progress; `--html` report |
| 3 | `calibrex drift <bag1> <bag2> ...` | Did the calibration **change over time**, and in which bag? | `stable` / `drift` / `inconclusive` per axis, the deviating bag and the size of the change |

When a lever-arm axis is not observable, `estimate` and `check` say why (which rotation the
recording lacks) and how much motion or duration would fix it
([translation observability](concepts/translation_observability.md)). The same `check` and
`estimate` run in the [browser page](app/check.html) on your own bag, with no install and no upload.
Details and real outputs: [the workflow page](tutorials/workflow.md).

</div>

<div class="cx-section" markdown="1">

## What it does

<div class="grid cards" markdown>

-   :material-console-line: **One command, thirteen sensor pairs**

    ---

    `calibrex check` reads `/tf_static` (or the `frames.yaml` that `calibrex estimate` wrote) and
    checks every sensor pair it finds, from LiDAR-vehicle to camera-IMU. camera-LiDAR is judged
    on rotation only; translation is never judged.

-   :material-file-multiple-outline: **Reads your bag as it is**

    ---

    rosbag2 (`.db3`), ROS 2 MCAP (zstd/lz4) and ROS 1 `.bag` (bz2/lz4) are detected from the file:
    no conversion, no ROS install. Autoware's raw Velodyne packets are decoded too
    ([Autoware note](tutorials/calibrex_check.md#autoware-all-sensors-bag1)).

-   :material-ruler-square: **Honest per-axis verdicts**

    ---

    Partial coverage is named, not hidden: a `pass` covers only the judged axes, and
    detection power tells you whether the data could have caught a wrong calibration.

-   :material-web: **Check or estimate in your browser**

    ---

    Drop a ROS 2 bag on the [bag check page](app/check.html) to plan, run `calibrex check`
    or run `calibrex estimate` under Pyodide, with progress and downloads. Files are read
    in place and never uploaded. Compared with the command line on real bags of every pair:
    same verdicts (camera pairs agree within one to two sigma). No bag yet? The
    [simulator](app/simulate.html) turns or shifts a simulated rig's calibration (IMU + radar,
    two LiDARs, or a camera and a LiDAR) by an amount you choose and runs the same check on it.

-   :material-flag-checkered: **Pre-registered SOTA claims**

    ---

    Thresholds are frozen before held-out data is scored, and claims that fail stay on the
    [leaderboard](benchmarks/sota_leaderboard.md).

-   :material-shield-check-outline: **Evidence and provenance**

    ---

    Configs and results are schema-validated, every report records its inputs, and the
    README GIFs are digest-bound to their sources.

</div>

</div>

<div class="cx-section" markdown="1">

## Catching a bad calibration

<div class="cx-visual"><img src="assets/calibrex-check-story.gif" alt="calibrex check catches a bad calibration and confirms the good one on KITTI: with a 3 degree yaw error the LiDAR points miss the bollards and lidar-vehicle fails; restoring the vendor calibration file puts them back on the bollards and the re-check passes" loading="lazy"></div>

<p class="cx-caption">Real <code>calibrex check</code> runs on KITTI development drives: a deployed LiDAR transform
with a 3° yaw error <b>fails</b>; restoring the calibration file and re-checking
<b>passes</b> (pitch and yaw judged; roll is not observable from driving).</p>

</div>

<div class="cx-section" markdown="1">

## Camera ↔ LiDAR, rotation only

<div class="cx-visual"><img src="assets/calibrex-check-camera-lidar.gif" alt="calibrex check --pairs camera-lidar on KITTI drive 0005: LiDAR points projected through the vendor calibration land on the cyclist and bollards and the pair passes; turned 3 degrees about the camera y axis they miss and the pair fails on pitch" loading="lazy"></div>

<p class="cx-caption" markdown="1">Two real <code>calibrex check --pairs camera-lidar</code> runs on KITTI development drive 0005:
the vendor calibration <b>passes</b> (roll and pitch judged); the same calibration turned +3° about the
camera y axis <b>fails</b> (pitch 3.00° against 0.50°). The frames in between only slide the overlay.
Translation is not judged; [results and limits](benchmarks/camera_lidar_check.md).</p>

</div>

<div class="cx-section" markdown="1">

## Real data, rendered by the code

Every frame comes from a real recording, rendered by Calibrex's own code.

<div class="cx-showcase">
  <figure>
    <img src="assets/lidar-lidar-snap.gif" alt="Two Ouster LiDARs on NTU VIRAL: the second LiDAR scans snap onto the first LiDAR map" loading="lazy">
    <figcaption><b>LiDAR ↔ LiDAR snaps into focus</b> (NTU VIRAL tnp_01). From a labelled perturbed start to the <code>calibrex lidar-lidar</code> estimate; median point-to-plane residual 19.1 → 4.4 cm (the design value gives 4.6 cm).</figcaption>
  </figure>
  <figure>
    <img src="assets/mid360-deskew.gif" alt="A hand-held Livox MID360 sweep before and after gyro deskewing" loading="lazy">
    <figcaption><b>Gyro deskew</b> (RTK-SLAM, hand-held MID360. The fastest sweep of the run, 180 deg/s: raw vs deskewed with Calibrex's own IMU-LiDAR estimate; local surface thickness 3.42 → 2.19 cm.)</figcaption>
  </figure>
  <figure>
    <img src="assets/camera-imu-lock.gif" alt="Gyro and camera rate curves lock together as the calibration converges" loading="lazy">
    <figcaption><b>Camera ↔ IMU curves lock together</b> (Hilti 2022 exp21, development data. Rate RMSE 15.8 → 6.2 deg/s (the floor is camera-rate noise); the estimate is 0.45° and −0.21 ms from Kalibr's target-based calibration.)</figcaption>
  </figure>
  <figure>
    <img src="assets/calibrex-check-rig.gif" alt="The KITTI rig frame tree turning red as calibrex check fails lidar-vehicle" loading="lazy">
    <figcaption><b>The rig under a yaw error</b> (KITTI <code>/tf_static</code>. Rotation drawn ×8 for visibility; colours follow the real <code>calibrex check</code> verdict at each step.)</figcaption>
  </figure>
</div>

</div>

<div class="cx-section" markdown="1">

## SOTA standings

Calibrex calls a method state of the art only for a claim that a frozen,
pre-registered audit marks `supported`. Refuted audits are listed too.

| Pair | Standing | Notes |
|---|---|---|
| `imu-lidar` | <span class="cx-pill supported">supported</span> | Livox MID360 against LI-Init: rotation and clock offset, and the full extrinsic in a second round (the first round was refuted) |
| `lidar-vehicle` | <span class="cx-pill supported">supported</span> | KITTI motion-only rotation against calib_imu_to_velo, eight unseen drives |
| `camera-imu` | <span class="cx-pill supported">supported</span> | Hilti 2022 forward cameras against Kalibr: every judged axis within 1 deg, five unseen recordings (third round; the first two were refuted) |
| `lidar-lidar` | <span class="cx-pill refuted">refuted</span> | NTU VIRAL, 2/4 gates; GrandTour, 2/6 gates; [GrandTour v2, refuted, 4/5 gates](benchmarks/grand_tour_lidar_lidar_v2.md) |
| `camera-camera` | <span class="cx-pill refuted">refuted</span> | Hilti 2022 against Kalibr, 4/6 gates |
| `camera-lidar` | <span class="cx-pill refuted">refuted</span> | Argoverse 2 check v6 7/9 on 120 unseen train logs (size-agreeing second LiDAR: 2 of 111 calibrations flagged, every judged axis within 1.05 deg; one turned-run reading 4.15 deg off, one 3 deg turn judged right); v5 7/9 on 120 unseen logs (second-LiDAR confirmation: 3 of 104 calibrations flagged, no 3 deg turn judged right; one judged axis 1.5 deg off, one turned-run axis 3.85 deg off); v4 7/9 on 150 unseen logs (8 of 136 calibrations flagged; one judged axis 2.0 deg off, one 3 deg turn judged right); KITTI check verdicts: v2 8/9 gates on 18 unseen drives of four days (no calibration flagged; one turned-run axis 1.503 deg off, gate 1.5), v1 5/9 |
| `ins-lidar` | <span class="cx-pill refuted">refuted</span> | [KITTI + Boreas, 6/8 gates](benchmarks/ins_lidar_rotation_v1.md): estimated axes agree, but one recording has no observable rotation; [v2, 7/8 gates](benchmarks/ins_lidar_rotation_v2.md): all 17 estimated axes agree, but under half of KITTI's axes are estimated |
| `lidar-wheel_odometry` | <span class="cx-pill refuted">refuted</span> | [NCLT, five unseen sessions](benchmarks/lidar_wheel_odometry.md#result-accuracy-refuted-05-sessions-check-honesty-supported): yaw within 0.43 deg, roll and pitch up to 2.4 deg off (gate 0.5); check never failed the calibration |
| `camera` | <span class="cx-pill supported">supported</span> | [TUM-VI focal lengths, five unseen sequences](benchmarks/hilti_camera_imu.md#result-camera-focal-check-honesty-and-detection-supported): check never failed Kalibr's values and passed none of the 3 %-wrong ones (half inconclusive; no accuracy claim) |
| `gnss-imu`, `imu-vehicle` | <span class="cx-pill no_claim">no_claim</span> | Native method, no audited claim yet |

[Full leaderboard and protocols :material-arrow-right:](benchmarks/sota_leaderboard.md){ .md-button }

</div>

<div class="cx-section" markdown="1">

## Quickstart

```bash
python -m pip install calibrex
calibrex estimate my_bag/ --output est/ --html est.html     # no calibration yet
calibrex check other_bag/ --tf est/frames.yaml --html check.html
calibrex drift day1/ day2/ day3/ --output drift/
```

See [the workflow](tutorials/workflow.md), [Install and first check](getting_started.md), or the
[check tutorial](tutorials/calibrex_check.md) for the KITTI yaw-injection demo.

## Hand-eye benchmark

Five `AX=YB` methods were recomputed on the
[ETHZ ASL real robot-arm dataset](https://projects.asl.ethz.ch/datasets/hand-eye-calibration-2017/)
with one shared 80/20 split.

<!-- calibrex-benchmark:ethz-real-robot-world-hand-eye-2026-07-28:start -->
| Method | Rotation holdout RMSE deg ↓ | Translation holdout RMSE mm ↓ | Known-bad detection fraction ↑ | Failure rate | Runtime s |
|---|---:|---:|---:|---:|---:|
| Shah | **0.585795** | 10.0628 | **1** | 0.0% | — |
| Li-Wang-Wu | 0.58728 | 17.458 | **1** | 0.0% | — |
| Dornaika-Horaud | 0.585795 | 10.0628 | **1** | 0.0% | — |
| Zhuang-Roth-Sudhakar | 0.590747 | 10.132 | **1** | 0.0% | — |
| Calibrex nonlinear refinement | 0.58721 | **10.0394** | **1** | 0.0% | — |
<!-- calibrex-benchmark:ethz-real-robot-world-hand-eye-2026-07-28:end -->

Calibrex's nonlinear refinement is best on translation in this benchmark;
Shah is marginally best on rotation. These are held-out closure errors, not
ground-truth extrinsic errors. Read the [benchmark protocol and
provenance](benchmarks/ethz_robot_world_hand_eye.md).

## Integration paths

- [Open3D SLAC adapter](tutorials/open3d_slac.md)
- [Targetless LiDAR-camera adapter](tutorials/lidar_camera_adapter.md)
- [Solid-state LiDAR calibration](concepts/solid_state_lidar.md)
- [Problem builder](concepts/problem_builder.md)
- [Schema reference](reference/schemas.md)
- [License boundaries](concepts/license_boundaries.md)

## Current status

Calibrex is alpha research software. Failed controls are reported rather than
hidden; see the [changelog](changelog.md) and
[development roadmap](development_roadmap.md) for current limitations. Read the
[frame conventions](concepts/frame_conventions.md) before integrating transforms.

</div>
