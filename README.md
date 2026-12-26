<h1 align="center">Calibrex</h1>

<p align="center">
  <strong>Estimate it, check it, watch it drift.</strong><br>
  The sensor calibration of your robot, from ROS 2 and ROS 1 bags, with honest per-axis verdicts for
  LiDAR, IMU, camera, GNSS, and vehicle.
</p>

<p align="center">
  <img alt="Montage: with the camera's calibration turned 3 degrees the LiDAR points miss a cyclist and a van on KITTI and calibrex check fails; with KITTI's own calibration they land on them and it passes. A second LiDAR snaps onto the first one's map, a MID-360 sweep bent by rotation is straightened by the gyro, camera and gyro turn rates lock together, and 25 of 25 simulated checks are right" src="docs/assets/calibrex-montage.webp" width="100%">
</p>

<p align="center">
  <sub>Real recordings: KITTI, NTU VIRAL and Hilti 2022 start from an error put in on purpose, and the
  RTK-SLAM sweep is bent by the sensor's own motion. The 25-cell sweep is simulated.
  (<a href="docs/assets/calibrex-montage.json">Provenance</a>)</sub>
</p>

<p align="center">
  <a href="https://github.com/rsasaki0109/Calibrex/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rsasaki0109/Calibrex/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/rsasaki0109/Calibrex/releases/latest"><img alt="GitHub Release" src="https://img.shields.io/github/v/release/rsasaki0109/Calibrex"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-2f855a">
  <img alt="Status" src="https://img.shields.io/badge/status-alpha-f59e0b">
</p>

<p align="center">
  <code>pip install calibrex</code>, then <code>calibrex demo check</code> shows a pass and a
  fail in seconds with no dataset: <a href="#try-it-in-one-minute"><b>try it in one minute</b></a>.<br>
  No install at all: <a href="https://rsasaki0109.github.io/Calibrex/sim/"><b>break a calibration in the browser simulator</b></a>
  and watch <code>calibrex check</code> catch it
  (<a href="https://rsasaki0109.github.io/Calibrex/#calibrex-in-a-minute">one-minute video</a>).
</p>

## Where to start

| You have | Start with |
|---|---|
| Nothing yet, just looking | [`calibrex demo check`](#try-it-in-one-minute), or the [browser simulator](https://rsasaki0109.github.io/Calibrex/sim/) with no install |
| A bag and a calibration | [`calibrex check my_bag/ --plan`](#your-own-bag-in-three-commands) |
| A bag but no calibration | [`calibrex estimate my_bag/ --output est/`](#estimate-a-calibration-when-there-is-none) |
| Several bags of one rig | [`calibrex drift day1/ day2/ --output drift/`](#did-the-rig-change-between-recordings-calibrex-drift) |
| A rosbag2, but you cannot install anything | the [bag check page](https://rsasaki0109.github.io/Calibrex/app/check.html), in your browser; nothing is uploaded |

New here? [Get started](docs/getting_started.md) walks through the first check, how to read a
verdict, and what to do when you are stuck. 日本語: [はじめに](docs/getting_started_ja.md).

## Try it in one minute

No dataset and no ROS installation are needed:

```bash
python -m pip install calibrex
calibrex demo check
```

The demo writes a small **simulated** IMU + 4D radar bag and runs `calibrex check` on it
twice, in a few seconds:

- with the true mounting as the deployed calibration, the check **passes**;
- with the same mounting turned 4° in pitch, it **fails**, and names the axis
  (`pitch 4.31/0.5 deg [fail]`).

It shows what the command prints and how to read it. It is simulated data, not evidence
of accuracy; the real-data results are [below](#real-data-honest-verdicts).

### Then a real recording, in about two minutes

```bash
calibrex demo kitti-check
```

It downloads one 15 s KITTI drive from KITTI's server (about 650 MB, pinned by SHA-256),
converts it to a ROS 2 bag and checks the camera-LiDAR pair. With KITTI's calibration it
**passes**; with the camera turned 3° in pitch it **fails** (`pitch 3.05/0.5 deg [fail]`).
Each step prints the command it runs, so the same commands work on your bag. KITTI is
CC BY-NC-SA 3.0.

<p align="center">
  <img alt="calibrex check catches a bad calibration and confirms the good one on KITTI: with a 3 degree yaw error in the deployed LiDAR transform the LiDAR points miss the bollards and lidar-vehicle fails; restoring the vendor calibration file puts them back on the bollards and the re-check passes" src="docs/assets/calibrex-check-story.gif" width="100%">
</p>

<p align="center">
  <sub>Real <code>calibrex check</code> runs on KITTI development drives: a deployed
  LiDAR transform with a 3° yaw error <b>fails</b>; restoring the calibration file and
  re-checking <b>passes</b> (pitch and yaw judged; roll is not observable from driving).</sub>
</p>

For a larger simulated recording with a known truth (two spinning LiDARs, an IMU and a
camera, written as a ROS 2 MCAP bag by the
[Robot Native Engine](https://github.com/rsasaki0109/RobotNativeEngine) simulator), see
[Check a simulated rig](docs/tutorials/simulated_rig_rne.md).

### Your own bag in three commands

```bash
calibrex check my_bag/ --plan                                   # seconds: which sensor pairs can be checked, and why not the others
calibrex check my_bag/ --max-duration-s 120 --html check.html   # the first 120 s
calibrex check my_bag/ --max-duration-s 120 --tf fixed.urdf     # re-check another calibration: seconds, from the cache
```

- **The calibration** is read from the bag's `/tf_static`. Many bags have none, and then
  `check` needs `--tf` with the calibration you already use: the robot's URDF, a Kalibr
  `camchain-imucam.yaml`, or the FAST-LIO / FAST-LIVO config (`--tf` can be repeated).
  With none of those, `calibrex check my_bag/ --write-frames-template frames.yaml` writes
  a file naming the bag's sensor frames for you to fill in.
- **The first run is slow** for LiDAR and camera pairs: the estimators register every scan
  or track every frame. Measured on a shared CPU: 8.5 min for 40 s of Hesai LiDAR + IMU,
  28 min for 180 s of Livox MID360 with the lever arm, on one core. `check` now uses every
  CPU for its nearest-neighbour queries, about 20 % faster on four cores with identical
  estimates. Start with `--max-duration-s 120` and `--pairs`. The estimates are cached, so
  a re-check of the same recording takes seconds, `camera-lidar` included.
- **With an AI coding agent** (Claude Code), the repository's
  [`calibrex-check` skill](.claude/skills/calibrex-check/SKILL.md) walks it through these
  steps on your bag, and forbids it from tuning thresholds or calibrations until a check
  passes.
- **`inconclusive` is not a pass.** It means the recording could not judge that pair; the
  `next steps` block at the end of the output says what to try.
- **`pass (partial: roll, pitch only)`** vouches for the named axes only.
- **Camera pairs** need OpenCV: `pip install 'calibrex[opencv]'`.

<table>
  <tr>
    <td width="50%"><img alt="Two Ouster LiDARs on NTU VIRAL: the second LiDAR's scans move from a perturbed extrinsic to the calibrex estimate and snap onto the first LiDAR's map; the median point-to-plane residual drops from 19.1 cm to 4.4 cm" src="docs/assets/lidar-lidar-snap.gif" width="100%"></td>
    <td width="50%"><img alt="A hand-held Livox MID360 sweep at 180 deg/s: the raw 0.1 s sweep is bent by the rotation, and gyro deskewing with the calibrex IMU-LiDAR estimate straightens the ground and the poles" src="docs/assets/mid360-deskew.gif" width="100%"></td>
  </tr>
  <tr>
    <td><sub><b>LiDAR ↔ LiDAR snaps into focus</b> (NTU VIRAL tnp_01). From a
    labelled perturbed start to the <code>calibrex lidar-lidar</code> estimate;
    median point-to-plane residual 19.1 → 4.4 cm (the design value gives 4.6 cm).</sub></td>
    <td><sub><b>Gyro deskew</b> (RTK-SLAM, hand-held MID360). The fastest sweep of
    the run, 180 deg/s: raw vs deskewed with Calibrex's own IMU-LiDAR estimate;
    local surface thickness 3.42 → 2.19 cm.</sub></td>
  </tr>
  <tr>
    <td><img alt="Hilti 2022 exp21: gyro rates rotated into the camera frame and camera rates from tracked features start misaligned and lock together as rotation, time offset and gyro bias move to the calibrex estimate; the final frame compares with Kalibr" src="docs/assets/camera-imu-lock.gif" width="100%"></td>
    <td><img alt="The KITTI rig frame tree from /tf_static: the velo_link axes rotate with the injected yaw (drawn eight times larger) and turn red as calibrex check fails lidar-vehicle" src="docs/assets/calibrex-check-rig.gif" width="100%"></td>
  </tr>
  <tr>
    <td><sub><b>Camera ↔ IMU curves lock together</b> (Hilti 2022 exp21, development
    data). Rate RMSE 15.8 → 6.2 deg/s (the floor is camera-rate noise); the
    estimate is 0.45° and −0.21 ms from Kalibr's target-based calibration.</sub></td>
    <td><sub><b>The rig under an injected yaw error</b> (KITTI <code>/tf_static</code>).
    Rotation drawn ×8 for visibility; colours follow the real
    <code>calibrex check</code> verdict at each step.</sub></td>
  </tr>
</table>

<p align="center">
  <img alt="calibrex check --pairs camera-lidar on KITTI drive 0005: the LiDAR points projected through the vendor camera-LiDAR calibration land on the cyclist and the bollards and the pair passes; turning the camera tf 3 degrees about its y axis shifts them off the objects and the pair fails on pitch (3.00 degrees against a 0.50 degree tolerance); x y z are never judged" src="docs/assets/calibrex-check-camera-lidar.gif" width="100%">
</p>

<p align="center">
  <sub><b>Camera ↔ LiDAR, rotation only</b> (KITTI development drive 0005). Two real
  <code>calibrex check --pairs camera-lidar</code> runs: the vendor calibration <b>passes</b>
  (roll and pitch judged), the same calibration turned +3° about the camera y axis <b>fails</b>
  (pitch 3.00° against 0.50°). The frames in between only slide the overlay; they are not check
  results.</sub>
</p>

<p align="center"><sub>Every frame is rendered from a real recording by Calibrex's own code; generators, input digests and licenses are in <a href="docs/assets/readme-data-gifs.json"><code>readme-data-gifs.json</code></a>.</sub></p>

## The workflow

<p align="center">
  <img alt="Terminal recording: calibrex estimate on a bag with no calibration (roll, pitch and yaw observed, the lever arm marked NOT MEASURED), calibrex check of the exported frames.yaml on another recording (pass on the three judged axes, x y z unchecked), and calibrex drift over three recordings flagging the one whose IMU was remounted" src="docs/assets/calibrex-workflow.gif" width="100%">
</p>

<p align="center">
  <sub>Real runs on the Koide hard-localization recordings (abridged output): estimate a calibration
  from one bag, check it on another recording, then ask whether it changed across recordings. The
  third recording is a copy with its IMU rotated 2° about z.
  <a href="docs/tutorials/workflow.md">The full walkthrough</a>.</sub>
</p>

```bash
python -m pip install calibrex

calibrex estimate my_bag/ --output est/ --html est.html    # 1. no calibration yet: measure it, export frames.yaml / static transforms / URDF
calibrex check other_bag/ --tf est/frames.yaml --html check.html   # 2. is the deployed calibration still right on another recording?
calibrex drift day1/ day2/ day3/ --output drift/ --html drift.html # 3. did it change over time, and in which bag?
```

| Step | Command | You get |
|---|---|---|
| 1 | `calibrex estimate <bag>` | per pair each axis with its std and whether the data **observed** it; `frames.yaml` (loads with `--tf`), `static_transform_publisher` commands, URDF joints (and a Kalibr camchain); axes the data did not observe are marked **NOT MEASURED**, never written as measured; `--html` report |
| 2 | `calibrex check <bag2> --tf frames.yaml` | `pass` / `warn` / `fail` / `inconclusive` per axis, the axes it could not judge, the error the data could have detected, next steps, progress while it runs; `--html` report. Without `--tf` it reads the bag's `/tf_static` |
| 3 | `calibrex drift <bag1> <bag2> ...` | per axis `stable` / `drift` / `inconclusive` across recordings of one rig; the deviating bag and the size of the change |

### What it covers

| Pair | `check` judges | `estimate` / `drift` |
|---|---|---|
| IMU ↔ LiDAR | rotation, clock offset, lever arm when observed | yes |
| camera ↔ IMU | rotation, clock offset (needs intrinsics) | yes |
| **camera ↔ LiDAR** | **rotation only**, targetless edge alignment; translation is never judged | needs a rough `--tf` prior; rotation only |
| LiDAR ↔ LiDAR | rotation and translation | needs a rough `--tf` prior |
| GNSS ↔ LiDAR, GNSS ↔ IMU | antenna lever arm | yes |
| LiDAR / IMU / INS / wheels ↔ vehicle | the rotation axes the motion excites (roll is unobservable on planar driving); opt-in with `--vehicle-frame` | yes |
| camera focal length | deployed focal lengths | `check` only |

Every row reports per axis whether the data could judge it. camera-LiDAR is development evidence,
not a claim: on KITTI and Hilti recordings the unmodified reference never warned or failed and 23 of
27 perturbed candidates were flagged ([results](docs/benchmarks/camera_lidar_check.md)).

### Your bag format

`check`, `estimate` and `drift` read the bag as it is, with no conversion and no ROS installation;
the format is detected from the file:

| Your bag | Notes |
|---|---|
| rosbag2 directory or `.db3` (sqlite3) | per-message `zstd` / `lz4` needs `calibrex[rosbag2-compression]` |
| ROS 2 MCAP (`.mcap`) | chunks `none`, `zstd` or `lz4` |
| ROS 1 `.bag` | chunks `none`, `bz2` or `lz4` (`calibrex[rosbag1-lz4]` for `lz4`) |

Zstandard and LZ4 message and chunk readers consume and validate every frame, including
concatenated and skippable frames, even when the uncompressed size is unspecified.
They reject trailing garbage instead of ignoring it after the first frame.
ROS 1 bz2 chunks likewise require complete streams and reject trailing garbage;
concatenated streams and properly compressed empty data remain supported.
Truncated frames and codec-reported corruption
in Zstandard, LZ4 or ROS 1 bz2 chunks produce dataset read errors.
MCAP chunk sizes and declared ROS 1 chunk sizes are checked against the actual
expanded data, including explicit zero sizes, before their records are parsed.
Nonzero MCAP chunk CRCs are verified against the expanded records; zero retains
the format's checksum-omitted behavior.
MCAP field lengths are also checked against the enclosing record, so short
headers and payloads fail with a dataset read error.
Parsed MCAP string fields require valid UTF-8; malformed names are rejected
instead of silently replacing their bytes. Message payloads remain binary.
MCAP connections retain their declared message encoding. Typed sensor readers
and inspection require CDR for decoded sensor messages; raw iteration preserves
payload bytes for other encodings.
Outer MCAP payload reads use bounded blocks, including for `.mcap.zstd` streams,
so declared lengths do not directly determine individual read allocations.
ROS 1 inner record lengths are checked against the expanded chunk as well.

The sensor messages it reads:

| Sensor | Messages | Notes |
|---|---|---|
| camera | `sensor_msgs/Image`, or `CompressedImage` (JPEG / PNG) | compressed images need `calibrex[images]`; `<topic>/compressed` finds the `CameraInfo` and Kalibr camchain entry of its raw topic; any frame rate from 4 Hz, tracked about 10 Hz for `camera-imu` |
| LiDAR | `sensor_msgs/PointCloud2`, or Livox `CustomMsg` (`livox_ros_driver`, `livox_ros_driver2`) | per-point time from a time field or Livox `offset_time`; raw Velodyne packets via the converter below |
| IMU, GNSS, odometry | `Imu`, `NavSatFix`, `Odometry`, `TwistStamped`, Autoware `VelocityReport` | |

Public bags checked end to end with these paths:
- the FAST-LIVO handheld rig (Livox Avia `CustomMsg`, 10 Hz JPEG camera, ROS 2 MCAP);
- Newer College 2021 (Ouster OS0-128, four 30 Hz JPEG cameras, ROS 1 lz4).

Their results, including what each pair could not judge, are
[recorded in the tutorial](docs/tutorials/calibrex_check.md#fast-livo-hku1-and-hku2-jpeg-camera-and-livox-custommsg).

`calibrex check my_bag/ --plan` prints which sensor pairs the bag can be checked for, and why the
others are skipped, without running an estimator. Vehicle pairs are opt-in with
`--vehicle-frame base_link`. Details: [supported input formats](docs/tutorials/calibrex_check.md#supported-input-formats).

**Autoware bags.** Autoware's all-sensors sample records raw `velodyne_msgs/VelodyneScan` packets
and, as a point cloud, only one concatenated cloud in `base_link`. Calibrex decodes the packets
(VLP-16 and VLP-32C, single return) with `tools/velodyne_scan_to_pointcloud2.py` (in the repository), which writes a
derived bag with one `PointCloud2` per sensor, and reads `autoware_auto_vehicle_msgs/VelocityReport`
as wheel speed. On that bag (36.5 s, a straight drive) `lidar-lidar` gives a real `pass` for the
deployed `/tf_static` and `fail` for +1 / +3 deg and +5 cm perturbations; the IMU and GNSS pairs
stay `inconclusive` because a straight drive excites no rotation, and the output says how much
recording and turning would. See [the Autoware section](docs/tutorials/calibrex_check.md#autoware-all-sensors-bag1).

**In your browser, no install:** the
[bag check page](https://rsasaki0109.github.io/Calibrex/app/check.html) runs `calibrex check` and
`calibrex estimate` on your own rosbag2 (plan which pairs can be checked, then run them, with
progress, verdicts and `frames.yaml` downloads). Multi-GB bags are read lazily; it runs locally under
Pyodide, so no data is uploaded. It was compared with the command line on real bags (KITTI, Koide,
NTU VIRAL, RTK-SLAM, Hilti; 30-70 s slices, bags up to 22 GB): same verdicts, numbers equal to 1e-6
or better, except the camera pairs, whose estimates differ within one to two sigma because Pyodide
ships an older OpenCV. The page also takes `--topic-kind` and `--camera`. The
[browser calibration page](https://rsasaki0109.github.io/Calibrex/app/) calibrates an IMU against a
sensor trajectory (TUM): rotation, clock offset, gyro bias, and lever arm, with held-out evidence.
The [calibration simulator](https://rsasaki0109.github.io/Calibrex/app/simulate.html) runs
`calibrex check` on a simulated rig with the settings you choose: `calibrex demo check`'s IMU +
4D radar (a roll, pitch or yaw error), two spinning LiDARs in a furnished room (a rotation and
a translation error), or a camera and a LiDAR in a hall (a rotation error, judged by edge
alignment), with the recording length, motion and noise. It shows each axis's verdict next to
the injected truth, and a 3D view of the rig and its sensors: for the LiDARs, the doubled walls a
wrong extrinsic makes; for the camera, the LiDAR's depth edges projected into its image, sliding
off the outlines when the extrinsic is wrong. A sweep runs one axis from zero to a limit and
plots where the check starts to warn, fail or stop judging. A few seconds per run; simulated
data, not accuracy evidence.

<p align="center">
  <a href="https://rsasaki0109.github.io/Calibrex/sim/"><img alt="The browser calibration simulator: a camera and LiDAR rig with a 4 degree pitch error in the deployed extrinsic walks a hall; the LiDAR's depth edges projected with the deployed extrinsic (red) slide off the image's outlines while the true extrinsic's (teal) sit on them, and calibrex check fails pitch, measuring 4.00 degrees; the rig orbits at real size with the camera's true and deployed views; a sweep of the pitch error from 0 to 10 degrees passes at 0, fails from 1.67 degrees and is not judged at 10 degrees" src="docs/assets/calibrex-simulator.gif" width="100%"></a>
</p>

<p align="center">
  <sub>Real <code>calibrex check</code> runs in the
  <a href="https://rsasaki0109.github.io/Calibrex/app/simulate.html">simulator page</a> on
  simulated data (<code>tools/simulator_gif.py</code>; provenance in
  <code>docs/assets/calibrex-simulator.json</code>).</sub>
</p>

**When an axis is not observable, it says why and what would fix it.** For a lever-arm (translation)
axis `calibrex check` and `calibrex estimate` name the rotation the recording lacks, or how much more
of the same motion would reach the bound; see
[what makes a lever arm observable](docs/concepts/translation_observability.md). `calibrex --help`
groups the commands: **Start here** (`demo`, `check`, `estimate`, `drift`, `doctor`), per-pair
calibration, evidence and CI, and the rest.

<table>
  <tr>
    <td width="33%" valign="top">
      <strong>🔍 Three commands</strong><br>
      <code>estimate</code>, <code>check</code>, <code>drift</code>: reads the bag, finds the sensors, and covers up to ten pairs (GNSS, IMU, LiDAR, camera, vehicle).
    </td>
    <td width="33%" valign="top">
      <strong>⚖️ Honest verdicts</strong><br>
      Per-axis <code>pass</code> / <code>warn</code> / <code>fail</code> / <code>inconclusive</code>, with partial coverage and detection power reported.
    </td>
    <td width="33%" valign="top">
      <strong>🧪 Pre-registered SOTA</strong><br>
      Thresholds are frozen before held-out data is scored; refuted audits stay on the leaderboard.
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://rsasaki0109.github.io/Calibrex/"><strong>Docs</strong></a>
  ·
  <a href="#the-workflow"><strong>Workflow</strong></a>
  ·
  <a href="#estimate-a-calibration-when-there-is-none"><strong>Estimate</strong></a>
  ·
  <a href="#check-a-deployed-calibration"><strong>Check</strong></a>
  ·
  <a href="#did-the-rig-change-between-recordings-calibrex-drift"><strong>Drift</strong></a>
  ·
  <a href="#pre-registered-sota-audits"><strong>SOTA audits</strong></a>
  ·
  <a href="#calibration-coverage"><strong>Coverage</strong></a>
  ·
  <a href="#public-data-gallery"><strong>Gallery</strong></a>
  ·
  <a href="#try-it-in-one-minute"><strong>Quickstart</strong></a>
  ·
  <a href="docs/concepts/calibration_methods.md"><strong>Methods</strong></a>
</p>

## Estimate a calibration when there is none

`calibrex check` judges a candidate calibration. With a bag but none, every pair is
`skipped (no_candidate_calibration)`; `calibrex estimate` is the one-command path to one, and
`check` then verifies it on a different recording:

```bash
calibrex estimate my_bag/ --output est/                     # add --tf rough.yaml for a prior
calibrex check other_bag/ --tf est/frames.yaml              # verify on a different recording
calibrex estimate my_bag/ --output est/ --html est.html     # also a self-contained HTML report
```

`--html` (or `calibrex render est/bag_estimate.json --format html` later) writes a single
offline page: per pair each axis as value, 1 sigma and observability (axes the data did not
observe are greyed and marked "NOT MEASURED"), the exported and omitted frames, the exported
files with their digests, and copy buttons for the `calibrex check --tf` and
`static_transform_publisher` commands.

<p align="center">
  <img alt="The calibrex estimate HTML report for Koide indoor_easy_01: imu-lidar partial, roll pitch and yaw observed with standard deviation bars, x y z greyed as unobservable and from prior, NOT MEASURED, and the exported frame tree" src="docs/assets/calibrex-estimate-report.png" width="640">
</p>

It runs the same native estimators and keeps the estimates (`est/bag_estimate.json`,
`slac.bag_estimate/v0.1`): per pair the transform, each axis with its standard deviation,
and whether the data **observed** it (`observed`, `unobservable`, `control_not_detected`,
`not_estimated`), with the bag digest and settings as provenance. From the observed
frames it writes `frames.yaml` (loads directly with `--tf`), ROS 2
`static_transform_publisher` commands and a launch file, and URDF joints (plus a Kalibr
`camchain-imucam.yaml` when `--tf` gave a camchain, and `fast_lio_extrinsics.yaml` with
FAST-LIO's `extrinsic_R`/`extrinsic_T` and FAST-LIVO's `Rcl`/`Pcl` when an IMU-LiDAR edge was
exported). A frame with an axis the data did not
observe is **never** written as if measured: it is written only when a rough `--tf` prior
supplies that axis (the YAML marks it `NOT MEASURED`), otherwise it is omitted and listed
under `next steps`. Rotation-only estimators (camera-IMU, the vehicle pairs) therefore need a
rough lever arm from `--tf`; lidar-lidar registration and camera-lidar edge alignment (rotation only) also start from a `--tf` prior, and
camera-IMU and camera-LiDAR need the camera intrinsics (a `CameraInfo` topic or a Kalibr camchain;
`calibrex intrinsics guide --board 9x6x0.025` calibrates them live from a webcam or video and says
how to move the board next: [Camera intrinsics with live guidance](docs/tutorials/intrinsics_guide.md);
`calibrex intrinsics rotate` estimates them without a target, from the camera turned in place:
[Camera intrinsics without a target](docs/tutorials/intrinsics_rotate.md); pass the result with
`--intrinsics`: [From intrinsics to extrinsics](docs/tutorials/intrinsics_to_extrinsics.md)).
For the camera-LiDAR translation, record a checkerboard held still at a dozen poses and run
`calibrex estimate BAG --board 7x5x0.08` (inner corners and square size; `calibrex check
--board` judges a deployed one): all six axes, each with its std and whether the poses observed it
([camera-LiDAR from a checkerboard](docs/benchmarks/board_camera_lidar.md), development).

Real-data results, with the splits, exact commands and the failures (Hilti camera-IMU, Koide
imu-lidar, KITTI vehicle pairs, RTK-SLAM GNSS pairs):
[`calibrex estimate` on real data](docs/benchmarks/estimate_real_data.md).

## Check a deployed calibration

```bash
calibrex check my_bag/ --output check.json --html check.html     # reads /tf_static; add --tf rig.urdf to override
```

`calibrex check` asks whether the extrinsics deployed on a robot agree with what
a recording says (step 2 of [the workflow](#the-workflow); no calibration yet? [estimate one first](#estimate-a-calibration-when-there-is-none)). It reads the candidate transforms from the bag's `/tf_static`
(or `--tf`: the `frames.yaml` of `calibrex estimate`, URDF, Kalibr, RTK-SLAM or Hilti calibration files), detects the
sensor topics, works out which of its thirteen sensor pairs the bag can check, runs
the native estimator of each, and judges the deployed transform per axis against
the estimate and its uncertainty: `pass`, `warn`, `fail` or `inconclusive`. It
also checks the estimates against each other (rig closure) and reports which
axes it could not judge. Vehicle pairs (LiDAR, IMU or wheel odometry against the
vehicle frame) are opt-in with `--vehicle-frame base_link`.

With `--html`, every camera-LiDAR pair also draws a LiDAR scan on its camera image, coloured by
depth. It draws one image under the deployed calibration and one under the estimate. Neighbouring
scans are registered onto the drawn one, so a Livox rosette fills in. Look at both before trusting
a camera-LiDAR `warn` or `fail`. The edge alignment can prefer a wrong rotation, and the picture
shows which calibration puts the points on their objects
([how to read it](docs/tutorials/calibrex_check.md#html-report); a real one, Livox Avia and
JPEG camera: [FAST-LIVO `hku2`](docs/tutorials/calibrex_check.md#fast-livo-hku1-and-hku2-jpeg-camera-and-livox-custommsg)).

<p align="center">
  <img alt="calibrex check on pooled KITTI development drives: the vendor tf is inconclusive, a +1 degree yaw error injected into velo_link makes lidar-vehicle and lidar-wheel_odometry fail (yaw 1.31 deg against a 0.5 deg tolerance)" src="docs/assets/readme-check-hero.svg" width="900">
</p>

<p align="center">
  <img alt="A yaw error swept from -3 to +3 degrees into the deployed velo_link transform with the real calibrex check verdict at each step" src="docs/assets/calibrex-check-yaw-sweep.gif" width="100%">
</p>

<p align="center"><sub><b>A sweep of injected errors.</b> Not a calibration running: a yaw
error from −3° to +3° is injected into the deployed <code>velo_link</code> transform and
each step is one real <code>calibrex check</code> run. Errors of about 1° or more turn
lidar-vehicle to <code>fail</code>. Even at 0° the vendor transform is about 0.3° from the
estimate, and the overall verdict stays <code>inconclusive</code> because imu-vehicle
cannot judge on KITTI.</sub></p>

Demo: the KITTI raw development drives (0005, 0009, 0014, 0015, 0022) pooled into
one bag, with `velo_link` of the deployed tf turned about its parent's z axis
([script](tools/check_tf_injection_demo.py), first run about 6 minutes, the other
variants seconds):

| deployed tf | overall | lidar-vehicle | lidar-wheel_odometry | ins-lidar | imu-vehicle |
|---|:---:|---|---|---|---|
| vendor (KITTI calibration) | `inconclusive` | pass, partial | pass, partial | pass, partial | inconclusive |
| `velo_link` yaw +1 deg | **`fail`** | **fail** (yaw 1.31 deg vs 0.5) | **fail** (yaw 1.31 deg vs 0.5) | pass, partial | inconclusive |
| `velo_link` yaw +3 deg | **`fail`** | **fail** (yaw 3.31 deg vs 0.5) | **fail** (yaw 3.31 deg vs 0.5) | pass, partial | inconclusive |

```text
pair                  verdict                           |delta|/tolerance                                    unchecked
lidar-vehicle         fail (partial: pitch, yaw only)   pitch 0.505/0.5 deg [warn]; yaw 1.31/0.5 deg [fail]  roll
imu-vehicle           inconclusive                      -                                                    roll, pitch, yaw
ins-lidar             pass (partial: roll, pitch only)  roll 0.114/0.5 deg; pitch 0.0567/0.5 deg             yaw, x, y, z
lidar-wheel_odometry  fail (partial: pitch, yaw only)   pitch 0.503/0.5 deg [warn]; yaw 1.31/0.5 deg [fail]  roll
overall verdict: fail                                    (velo_link yaw +1 deg)
```

Read it honestly: every vehicle pair has partial coverage (roll is not observable
from planar driving, and ins-lidar cannot see yaw), so a `pass` covers only the
judged axes. The vendor run is `inconclusive`, not `pass`, because the INS
velocities are too noisy for imu-vehicle to judge anything on KITTI; and the vendor
pitch (0.496 deg) sits right at the 0.5 deg tolerance floor. The two LiDAR-motion pairs read the same
odometry, so they agree by construction. Only the 1 and 3 degree yaw errors are
injected here; the numbers are the development drives, not a held-out claim.

[Tutorial](docs/tutorials/calibrex_check.md) ·
[demo summary](docs/assets/calibrex_check_demo/summary.md) ·
[HTML report of the +1 deg run](docs/assets/calibrex_check_demo/check_yaw1.html)
(download and open; GitHub shows HTML as source).

## Did the rig change between recordings? `calibrex drift`

Two or more bags of the **same rig**, in recording order:

```bash
calibrex drift day1/ day2/ day3/ --pairs imu-lidar --output drift/ --html drift.html
```

Each bag is estimated (the estimator cache makes a re-run cheap; `drift/<bag>/bag_estimate.json`)
and every axis the data **observed** in at least two bags is tested for consistency: pairwise
differences against `max(3 sigma, floor)` (the minimum detectable change of the axis type) and a
chi-square homogeneity test. Per pair the verdict is `stable`, `drift` (with the deviating bag
named when three or more bags allow it, and the size of the change) or `inconclusive`; exit
status 1 on `drift` (`--fail-on`). Result: `drift/calibration_drift.json`,
`slac.calibration_drift/v0.1`. A `stable` verdict means no change larger than the reported
minimum detectable change was found. Per-pair clock offsets are compared too (see
[the drift page](docs/tutorials/calibrex_drift.md)).

## Pre-registered SOTA audits

Calibrex may call a method state of the art only for a claim that a frozen
audit marks `supported`. The claim, scoring, held-out data, and thresholds are
committed **before** the held-out data is scored, each piece of evidence is a
digest-pinned artifact, and refuted audits stay on the
[SOTA leaderboard](docs/benchmarks/sota_leaderboard.md). Standings as of
2026-10-22:

| Pair | Standing | Scope of the audited claim | Details |
|---|:---:|---|---|
| `imu-lidar` | supported 2, refuted 1 | Livox MID360 against LI-Init (GPL, run in a container): rotation and clock offset (4/4 gates), and the full extrinsic in a second round (4/4). The first full-extrinsic round was refuted (0/8) and stays listed. | [MID360 IMU-LiDAR](docs/benchmarks/mid360_imu_lidar.md) |
| `lidar-vehicle` | supported 1 | Motion-only LiDAR-to-vehicle rotation against KITTI's `calib_imu_to_velo` on eight unseen drives (3/3 gates). Pitch and yaw only; roll stays unobservable. | [KITTI LiDAR-vehicle](docs/benchmarks/kitti_lidar_vehicle.md#pre-registered-audit-supported) |
| `lidar-lidar` | refuted | NTU VIRAL (two Ouster OS1-16): refuted 2/4. Accuracy gates pass, but the method does not beat scan-to-scan and cross-recording consistency fails (1.143, bound 1.0). GrandTour (Hesai XT-32 → MID360 on ANYmal): refuted 2/6. Same-time scans align within 35 mm on every mission, but cross-mission consistency fails (1.52) and an L1-like sparse target is inconclusive on 2 of 4 missions. GrandTour v2 refuted, 4/5 gates. | [NTU VIRAL LiDAR-LiDAR](docs/benchmarks/ntu_viral_lidar_lidar.md#pre-registered-audit-refuted), [GrandTour LiDAR-LiDAR](docs/benchmarks/grand_tour_lidar_lidar.md#result-refuted-2-of-6-gates), [GrandTour v2](docs/benchmarks/grand_tour_lidar_lidar_v2.md) |
| `camera-imu` | supported 1, refuted 2 | Hilti 2022 forward cameras (cam0, cam1) against Kalibr, third round (7/7 gates): on five unseen recordings every axis the method judged was within 0.53 deg and every clock offset within 0.47 ms. The first two rounds (6/7, 5/7) required every axis constrained and stay listed. | [Hilti camera-IMU](docs/benchmarks/hilti_camera_imu.md#pre-registered-audit-v3-supported-7-of-7-gates) |
| `camera-camera` | refuted | Hilti 2022 against Kalibr: refuted 4/6. Every scored pair was within 0.33 deg, but a 1 deg turn of a camera was flagged in only 70 percent of the trials. | [Hilti camera SOTA audits](docs/benchmarks/hilti_camera_sota.md#camera-camera-refuted-4-of-6-gates) |
| `camera-lidar` | refuted 5 | `calibrex check`'s per-axis verdicts. v6 (Argoverse 2, the second-LiDAR rule now also requiring the sizes to agree): refuted 7/9 on 120 unseen train logs. It flagged the published calibration on 2 of 111, judged every baseline axis within 1.05 deg and flagged 83 % of 3 deg turns, but one turned run flagged roll with a reading 4.15 deg from the truth (gate 2.5), and one 3 deg yaw turn was judged right. v5 (Argoverse 2, `--camera-lidar-lidar-agreement-deg 0.5`, confirming flags with the second LiDAR): refuted 7/9 on 120 unseen logs. It flagged the published calibration on 3 of 104, judged no 3 deg turn right and flagged 82 % of them, but one log judged roll 1.5 deg off with both LiDARs agreeing (gate 0.75), and one turned run judged yaw 3.85 deg off (gate 2). v4 (Argoverse 2, `--camera-lidar-edge-agreement-deg 0.5`): refuted 7/9 on 150 unseen logs. It flagged the published calibration on 8 of 136 and flagged 85 % of 3 deg turns, but one log judged roll 2.0 deg off (gate 1.25) and one 3 deg turn was judged right. KITTI v2: refuted 8/9 on 18 unseen drives of four other days. It never flagged a day's calibration, every judged axis was within 0.45 deg, and all 72 turns about judged axes were flagged; one turned run judged an axis 1.503 deg off (gate 1.5). v1: refuted 5/9 on 23 drives of 2011_09_26, where it flagged KITTI's calibration on three. | [v6](docs/benchmarks/camera_lidar_v6_candidates.md#result-refuted-7-of-9-gates), [v5](docs/benchmarks/camera_lidar_v5_candidates.md#result-refuted-7-of-9-gates), [v4](docs/benchmarks/camera_lidar_v4_candidates.md#result-refuted-7-of-9-gates), [v2](docs/benchmarks/kitti_camera_lidar_v2_check.md#results-refuted-8-of-9-gates), [v1](docs/benchmarks/kitti_camera_lidar_check.md#results-refuted-5-of-9-gates) |
| `ins-lidar` | refuted | KITTI + Boreas, 6/8 gates: eight estimated rotation axes within 0.286 deg and all eight 1 deg controls detected, but one KITTI recording has no observable rotation axis. A second audit gated per judged axis is refuted 7/8: all 17 estimated axes within 0.373 deg, but only 9 of 21 KITTI axes estimated. | [v1](docs/benchmarks/ins_lidar_rotation_v1.md), [v2](docs/benchmarks/ins_lidar_rotation_v2.md) |
| the other four target pairs | no_claim | Native methods exist, but no audited claim yet. | [Leaderboard](docs/benchmarks/sota_leaderboard.md) |

A `supported` standing is scoped to its declared data, reference and quantities; it
is not a general accuracy claim. Held-out data is reserved per pair, and a
spent split cannot be reused for a second claim. The machine-readable
standings are in
[`sota_leaderboard.json`](docs/assets/sota_leaderboard.json).

```bash
calibrex sota audit protocol.yaml --output audit.yaml   # exit 0 only for supported
```

## Calibration coverage

All eleven target sensor pairs have a native method. "Audit standing" is the
standing on the [leaderboard](docs/benchmarks/sota_leaderboard.md).

| Pair | Native command | Public data used | Audit standing |
|---|---|---|:---:|
| camera (focal lengths) | `calibrex check` (`camera-focal`), `calibrex camera-imu focal` | Hilti 2022; TUM-VI (dev room1; audit on room2–room6) | **supported** (1) |
| camera ↔ IMU | `calibrex camera-imu rotation` | Hilti 2022 (dev exp21, exp07; audits on exp01-exp04, exp15-exp23 and exp05-exp18) | **supported** (1) / refuted (2) |
| camera ↔ camera (stereo) | `calibrex check --pairs camera-camera` (rectified row offsets, rotation only; [tutorial](docs/tutorials/calibrex_check.md#camera-camera-a-stereo-pairs-rotation)) | Hilti 2022 (dev exp01, exp21; audit on twelve recordings) | refuted |
| camera ↔ LiDAR | `calibrex check` / `estimate` / `drift` (targetless edge alignment, rotation only; [results](docs/benchmarks/camera_lidar_check.md)), `calibrex camera-lidar ...`, `calibrex demo kitti-lidar-camera-evidence` | KITTI raw (37 dev drives; audits on 23 and 18 drives) and Hilti 2022 (check), KITTI-shaped fixture, A2D2, ACFR | refuted |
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
behind adapters. See [calibration methods](docs/concepts/calibration_methods.md)
for solver-level detail, and the per-pair pages:
[IMU-LiDAR](docs/benchmarks/mid360_imu_lidar.md),
[LiDAR-vehicle](docs/benchmarks/kitti_lidar_vehicle.md),
[LiDAR-lidar](docs/benchmarks/ntu_viral_lidar_lidar.md),
[camera-IMU](docs/benchmarks/hilti_camera_imu.md),
[INS-LiDAR](docs/benchmarks/kitti_ins_lidar.md),
[LiDAR-wheel](docs/benchmarks/lidar_wheel_odometry.md),
[GNSS-LiDAR](docs/benchmarks/rtk_slam_gnss_lidar.md),
[GNSS-IMU](docs/benchmarks/rtk_slam_gnss_imu.md).

<p align="center">
  <img src="docs/assets/lidar-calibration-coverage.svg" alt="Calibrex LiDAR calibration coverage map" width="100%">
</p>

## Public-data gallery

<table>
  <tr>
    <td colspan="3">
      <img src="docs/assets/a2d2-camera-lidar-overlay.gif" alt="A2D2 real camera and LiDAR projection overlay" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="3">
      <sub><b>Real A2D2 camera × LiDAR:</b> front-left camera frames with real
      camera-view LiDAR returns. A2D2 distributes these points pre-registered into
      the camera view, so this is visual evidence—not independent extrinsic
      accuracy.</sub>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <img src="docs/assets/calibration-evidence-demo.gif" alt="Livox public solid-state LiDAR calibration evidence" width="100%">
    </td>
    <td width="33%">
      <img src="docs/assets/a2d2-multilidar-evidence-demo.gif" alt="A2D2 public front multi-LiDAR calibration evidence" width="100%">
    </td>
    <td width="33%">
      <img src="docs/assets/a2d2-front-rear-evidence-demo.gif" alt="A2D2 public front-rear LiDAR calibration evidence" width="100%">
    </td>
  </tr>
  <tr>
    <td><sub><b>Livox Horizon ↔ Horizon</b><br>Known-bad controls and holdout point-to-plane evidence.</sub></td>
    <td><sub><b>A2D2 front pair</b><br>Fixed-rig metadata and support accounting.</sub></td>
    <td><sub><b>A2D2 front ↔ rear</b><br>A longer baseline with different overlap behavior.</sub></td>
  </tr>
  <tr>
    <td>
      <img src="docs/assets/calibrex-motion-calibration-loop.gif" alt="Calibrex simultaneous localization and calibration on TIERS Indoor02 real moving-platform data" width="100%">
    </td>
    <td>
      <img src="docs/assets/online-calibration-loop.gif" alt="TIERS LidarsCali real online solid-state LiDAR calibration" width="100%">
    </td>
    <td>
      <img src="docs/assets/livox-before-after-calibration.gif" alt="Livox real point cloud calibration before and after refinement" width="100%">
    </td>
  </tr>
  <tr>
    <td><sub><b>TIERS moving platform</b><br>A Velodyne VLP-16 motion map supports online Ouster OS1 calibration, with 106 of 108 batches accepted by holdout gates.</sub></td>
    <td><sub><b>TIERS LidarsCali online</b><br>Real Livox Horizon ↔ Avia batches replayed through the online gate.</sub></td>
    <td><sub><b>Livox before → after</b><br>Real Horizon PCD returns through the native registration refinement replay; the public pair has no transform ground truth.</sub></td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="docs/assets/livox-time-offset-sweep.gif" alt="TIERS real solid-state LiDAR time offset sweep" width="100%">
    </td>
    <td><sub><b>TIERS time-offset sweep</b><br>Real VLP-16 ↔ Livox Horizon candidate probes. The plot reports the algorithmic +40 ms estimate and re-optimized train/holdout RMSE; the public sequence has no independent clock ground truth.</sub></td>
  </tr>
</table>

<p align="center">
  <sub>Every gallery asset is generated from public raw data. Dataset source,
  protocol, parameters, and digests are recorded in
  <a href="docs/assets/readme-gif-gallery.json"><code>readme-gif-gallery.json</code></a>.</sub>
</p>

## Evidence pipeline quickstart

For a first look at `calibrex check`, run [`calibrex demo check`](#try-it-in-one-minute).
This section is the separate evidence pipeline (`calibrex calibrate` results, reports and
provenance bundles).

Run the complete evidence path without ROS or a dataset download. The command
evaluates the bundled deterministic KITTI-shaped LiDAR-camera fixture, writes a
schema-valid result and review report, and verifies a digest-bound provenance
bundle:

```bash
python -m pip install calibrex

calibrex demo kitti-lidar-camera-evidence \
  --output-dir outputs/kitti-lidar-camera-evidence \
  --strict-assessment
calibrex validate outputs/kitti-lidar-camera-evidence/result.yaml
calibrex verify outputs/kitti-lidar-camera-evidence/bundle.json
```

Open `outputs/kitti-lidar-camera-evidence/report.html` to inspect the projection
evidence and known-bad perturbation probes. The checked fixture detects 16 of
24 mandatory perturbation cases and passes all seven falsification-policy gates
in under one minute in the clean Windows wheel smoke test. This verifies the
pipeline and evidence contracts; it is not a real-sensor accuracy claim or a
standalone camera-LiDAR calibration algorithm. Supply an officially downloaded
KITTI raw sequence with `--dataset-path` when evaluating real data.

To render and validate a committed result from a source checkout:

```bash
git clone https://github.com/rsasaki0109/Calibrex.git
cd Calibrex
python -m pip install .

calibrex validate examples/precomputed/result.yaml --json
calibrex render examples/precomputed/result.yaml \
  --format evidence-card \
  --output outputs/quickstart/evidence-card.svg
calibrex render examples/precomputed/result.yaml \
  --output-dir outputs/quickstart
```

Before configuring a solve, diagnose a recording and save the result for
review or CI:

```bash
calibrex doctor recording.mcap \
  --output outputs/doctor.json \
  --json
calibrex validate outputs/doctor.json
```

`doctor` infers supported dataset types, reports missing optional dependencies,
data coverage and degeneracy warnings, and suggests compatible evidence
workflows. Running it without a path retains the lightweight environment check.

Run the same evidence gates on every calibration change:

```yaml
- uses: actions/checkout@v5
- uses: rsasaki0109/Calibrex@v0.7.4
  with:
    candidate: calibration/candidate.yaml
    baseline: calibration/baseline.yaml
```

The action writes a GitHub Step Summary, fails on `FAIL` or `INCONCLUSIVE` by
default, and exposes schema-valid evidence, comparison, SVG, and
`calibration-ci.json` artifacts. See [Calibration CI](docs/tutorials/calibration_ci.md).

Tried it on your rig? Share a sanitized result or a useful failure case in
[Discussions](https://github.com/rsasaki0109/Calibrex/discussions/61).
If the evidence-first workflow earns a place in your calibration stack,
consider starring Calibrex so other robotics teams can find it.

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
limitations, and reproducible provenance](docs/benchmarks/ethz_hand_eye_opencv.md).

## Solid-state LiDAR quickstart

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
  [public-dataset tutorial](docs/tutorials/public_datasets.md#tiers-lidarscali-ros-1-bag-livox-horizon--avia).
  On the checked run the selected offset was **+40 ms** and train RMSE changed
  from **0.0957 m to 0.0240 m**, with **0.0242 m** holdout RMSE. This is an
  algorithmic estimate under the declared holdout: the public sequence has no
  independent clock ground truth.
- **Synthetic truth gate.** A deterministic benchmark recovers a known
  extrinsic and **+30 ms** clock offset and rejects a fixed-clock known-bad
  control (`tools/run_solid_state_synthetic_benchmark.py`). It verifies solver
  mechanics, not real-sensor accuracy. See the
  [YAML artifact](docs/assets/solid-state-synthetic-benchmark-v01.yaml) and
  [report](docs/assets/solid-state-synthetic-benchmark-v01.md).
- **Public cross-dataset benchmark.** Paired solver variants are compared on
  the same capture windows, temporal holdouts, and sampling seeds. In the v0.3
  matrix, adaptive wins 23/27 replicates with mean improvement 47.70%
  (bootstrap 95% CI [34.43, 59.99]%); AgRob Modular-e stays a visible
  counterexample (5/9, mean −1.34%). The public-only v0.4 candidate scores
  **27/27** replicates: adaptive wins **25/27**, mean improvement **57.20%**
  (95% CI **[45.69, 67.43]%**), and 9 of 54 variant artifacts hit the declared
  `max_iterations` category. See the
  [v0.3 report](docs/assets/solid-state-cross-dataset-benchmark-v03.md),
  [v0.4 report](docs/assets/solid-state-cross-dataset-benchmark-v04.md), and
  [train-only selection note](docs/assets/solid-state-cross-dataset-benchmark-v04-train-selection.md).
  These are ground-truth-free temporal-holdout results, not an absolute
  accuracy or SOTA claim.

Full commands for every step are in the
[solid-state public benchmark runbook](docs/tutorials/solid_state_public_benchmark.md).
The independent physical-metrology packet remains an optional future path and
is checked in as a planned template, not a result:
[YAML](docs/assets/solid-state-metrology-evaluation-v01.yaml) and
[report](docs/assets/solid-state-metrology-evaluation-v01.md).

<details>
<summary><b>What is implemented in the current alpha?</b></summary>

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

See the [calibration methods](docs/concepts/calibration_methods.md) and
[changelog](CHANGELOG.md) for solver-level detail and limitations.

</details>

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

## Why evidence?

Most calibration tools stop after producing a transform. Calibrex asks the
next question: **what evidence would falsify this transform?**

Calibrex is an open-source, ROS-independent Python toolkit that turns candidate
extrinsics, time offsets, and trajectories into evidence backed by **holdout
metrics, known-bad controls, observability checks, and reproducible provenance**.
It ships native solvers for every sensor pair listed below, plus adapters for
Kalibr, Open3D, and Autoware, and it reports `pass`, `warn`, `fail`, or
`inconclusive` instead of optimizer convergence or a single training residual.

| A matrix gives you | Calibrex adds |
|---|---|
| One estimated transform | Candidate, reference, and selected estimates kept separate |
| One training residual | Train/holdout metrics and temporal stability |
| Optimizer convergence | Known-bad perturbation challenges |
| A covariance matrix | Rank, weak directions, and degeneracy warnings |
| A screenshot | Schema-valid artifacts with input and producer provenance |
| A result file | A digest-locked evidence bundle that can be verified later |

```mermaid
flowchart LR
    A[Sensor data] --> B[Candidate calibration]
    B --> C{Evidence gates}
    C -->|Holdout| D[Generalization]
    C -->|Known-bad| E[Falsification]
    C -->|Observability| F[Weak directions]
    D --> G[PASS / WARN / FAIL]
    E --> G
    F --> G
    G --> H[HTML + schema-valid sidecars]
```

## See the evidence at a glance

The card below is not a hand-authored mockup. It is rendered from a
schema-valid [`result.yaml`](examples/precomputed/result.yaml), bound to the
source file by SHA-256, and committed with machine-readable provenance inside
the SVG.

<p align="center">
  <img src="docs/assets/readme-evidence-card.svg" alt="Calibrex evidence card showing holdout metrics, observability, schema status, and source provenance" width="100%">
</p>

Generate the same artifact from any Calibrex result:

```bash
calibrex render result.yaml \
  --format evidence-card \
  --output evidence-card.svg
```

### Compare candidates without hiding incompatibilities

This generated table compares the validated quickstart result with a declared
5° yaw / 0.15 m known-bad control. The amber protocol state is intentional:
these compact example results do not declare a shared evidence protocol, so
Calibrex shows the metric deltas but refuses to call the comparison compatible.

<p align="center">
  <img src="docs/assets/readme-comparison-table.svg" alt="Calibrex comparison table contrasting an accepted result and a known-bad candidate, with protocol compatibility and source digests" width="100%">
</p>

```bash
calibrex compare \
  examples/precomputed/result.yaml \
  examples/precomputed/known_bad_result.yaml \
  --format evidence-table \
  --left-label accepted \
  --right-label "known bad" \
  --output comparison-table.svg
```

## Outputs you can inspect and verify

```text
result.yaml                  calibrated values + run provenance
├── report.html              portable human-readable report
├── metrics.json             train / holdout measurements
├── evidence.json            protocols, summaries, and known-bad cases
├── assessment.json          PASS / WARN / FAIL policy decision
├── observability.json       rank and weak directions
├── degeneracy.json          failure modes and limitations
├── protocol.json            declared evaluation contract
├── policy.json              falsification thresholds
├── transforms.json          typed transform provenance
├── bundle.json              artifact SHA-256 manifest
└── verification.json        materialized bundle verification
```

```bash
calibrex evidence result.yaml --output evidence.json
calibrex assess evidence.json
calibrex verify bundle.json
calibrex compare reference.yaml candidate.yaml --enforce-compatible
```

`render` never claims to recompute metrics. Cached inputs remain marked as
cached, raw-input verification remains visible, and incompatible protocols are
not silently ranked together.

## Install

Calibrex is on [PyPI](https://pypi.org/project/calibrex/):

```bash
python -m pip install calibrex
```

Each release also attaches the same wheel and sdist to its
[GitHub Release](https://github.com/rsasaki0109/Calibrex/releases/tag/v0.7.4), and the
repository head can be installed for changes that are not released yet:

```bash
python -m pip install "https://github.com/rsasaki0109/Calibrex/releases/download/v0.7.4/calibrex-0.7.4-py3-none-any.whl"
python -m pip install "git+https://github.com/rsasaki0109/Calibrex.git"
```

Development checkouts and optional backends remain explicit:

```bash
python -m pip install -e ".[dev]"
python -m pip install -e ".[open3d]"
```

The core package stays ROS-independent. ROS bags are read through typed data
adapters, and GPL or ecosystem-specific tools (for example LI-Init, used only
as an audit baseline in a container) stay behind optional adapter or
subprocess boundaries.

## Reproduce the README visuals

The evidence card is deterministic and bound to its source result:

```bash
calibrex render examples/precomputed/result.yaml \
  --format evidence-card \
  --output docs/assets/readme-evidence-card.svg

calibrex compare \
  examples/precomputed/result.yaml \
  examples/precomputed/known_bad_result.yaml \
  --format evidence-table \
  --left-label accepted \
  --right-label "known bad" \
  --output docs/assets/readme-comparison-table.svg
```

The public-data GIF gallery has its own schema-valid manifest:

```bash
python tools/generate_calibration_evidence_gif.py --readme-gallery
```

Tests fail if the committed evidence card drifts from its validated source.

## Design principles

- Keep the sensor-agnostic core ROS-independent.
- Treat dataset calibration as reference evidence, not absolute truth.
- Require evaluation for calibration behavior changes.
- Record provenance for every generated result.
- Keep GPL and ecosystem tools behind adapters or subprocess boundaries.
- Preserve schema stability and evaluation quality over short-term convenience.

## Documentation

- [Documentation site](https://rsasaki0109.github.io/Calibrex/)
- [The workflow: estimate, check, drift](docs/tutorials/workflow.md)
- [SOTA leaderboard](docs/benchmarks/sota_leaderboard.md)
- [Batched trajectory evaluation: measured CPU API ratios and complete evidence](docs/benchmarks/screw_batched_evaluation.md)
- [Exact gyro clock derivatives and retained convergence limits](docs/benchmarks/screw_gyro_clock.md)
- [LiDAR-IMU shared-rotation performance](docs/benchmarks/lidar_imu_shared_rotations.md)
- [CUDA odometry in joint LiDAR-IMU calibration](docs/benchmarks/cuda_joint_lidar_imu.md)
- [CUDA spatial pruning and bulk tree capture](docs/benchmarks/cuda_spatial_pruning.md)
- [Fused CUDA normal preparation](docs/benchmarks/cuda_normal_preparation.md)
- [Asynchronous CUDA normal preparation](docs/benchmarks/cuda_normal_overlap.md)
- [Rejected CUDA spatial interval experiment](docs/benchmarks/cuda_interval_pruning.md)
- [Batched probabilistic Camera–LiDAR refinement](docs/benchmarks/probabilistic_pose_batching.md)
- [Selective runtime loading: 2.58x complete refinement CLI, 3.83x validation](docs/benchmarks/lazy_runtime_loading.md)
- [Optional compiled PNG decoding for camera–LiDAR calibration](docs/benchmarks/png_luminance_decoding.md)
- [Parallel empirical Camera–LiDAR uncertainty refits](docs/benchmarks/empirical_refit_workers.md)
- [Compiled safe YAML loading for calibration artifacts](docs/benchmarks/compiled_yaml_loading.md)
- Benchmark pages: [MID360 IMU-LiDAR](docs/benchmarks/mid360_imu_lidar.md) ·
  [KITTI LiDAR-vehicle](docs/benchmarks/kitti_lidar_vehicle.md) ·
  [NTU VIRAL LiDAR-LiDAR](docs/benchmarks/ntu_viral_lidar_lidar.md) ·
  [Hilti camera-IMU](docs/benchmarks/hilti_camera_imu.md) ·
  [KITTI INS-LiDAR](docs/benchmarks/kitti_ins_lidar.md) ·
  [LiDAR-wheel odometry](docs/benchmarks/lidar_wheel_odometry.md) ·
  [RTK-SLAM GNSS-LiDAR](docs/benchmarks/rtk_slam_gnss_lidar.md) ·
  [RTK-SLAM GNSS-IMU](docs/benchmarks/rtk_slam_gnss_imu.md) ·
  [ETHZ hand-eye](docs/benchmarks/ethz_hand_eye_opencv.md) ·
  [ETHZ robot-world](docs/benchmarks/ethz_robot_world_hand_eye.md)
- [SLAC concept](docs/concepts/slac.md)
- [Calibration methods](docs/concepts/calibration_methods.md)
- [Solid-state LiDAR calibration](docs/concepts/solid_state_lidar.md)
- [Frame conventions](docs/concepts/frame_conventions.md)
- [Public datasets](docs/tutorials/public_datasets.md)
- [Your own data](docs/tutorials/your_own_data.md) · [Browser calibration](docs/tutorials/browser_calibration.md)
- [Open3D adapter](docs/tutorials/open3d_slac.md)
- [LiDAR-camera adapter](docs/tutorials/lidar_camera_adapter.md)
- [License boundaries](docs/concepts/license_boundaries.md)
- [Support](SUPPORT.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

[Apache-2.0](LICENSE). If you use Calibrex in research, see
[`CITATION.cff`](CITATION.cff).
