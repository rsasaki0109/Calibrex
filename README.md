<h1 align="center">Calibrex</h1>

<p align="center">
  <strong>Estimate it, check it, watch it drift.</strong><br>
  The sensor calibration of your robot, from ROS 2 and ROS 1 bags, with honest per-axis verdicts for
  LiDAR, IMU, camera, GNSS, and vehicle.
</p>

<p align="center">
  <img alt="Montage: with the camera's calibration turned 3 degrees the LiDAR points miss a cyclist and a van on KITTI and calibrex check fails; with KITTI's own calibration they land on them and it passes. A second LiDAR snaps onto the first one's map, a MID-360 sweep bent by rotation is straightened by the gyro, camera and gyro turn rates lock together. In simulation, a radar's velocity arrows leave its path at 10 degrees off and two LiDARs' walls double at 4, each failing and then passing once corrected, and 25 of 25 checks are right" src="docs/assets/calibrex-montage.webp" width="100%">
</p>

<p align="center">
  <sub>Real recordings: KITTI, NTU VIRAL and Hilti 2022 start from an error put in on purpose, and the
  RTK-SLAM sweep is bent by the sensor's own motion. The radar, the two LiDARs seen from above and
  the 25-cell sweep are simulated.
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

<p align="center" lang="ja">
  <b>日本語</b>:
  <a href="https://rsasaki0109.github.io/Calibrex/getting_started_ja/">はじめに</a> ·
  <a href="https://rsasaki0109.github.io/Calibrex/app/simulate.html?lang=ja">シミュレーター</a> ·
  使い方
  (<a href="https://rsasaki0109.github.io/Calibrex/tutorials/calibrex_check_ja/">check</a>,
  <a href="https://rsasaki0109.github.io/Calibrex/tutorials/estimate_ja/">estimate</a>,
  <a href="https://rsasaki0109.github.io/Calibrex/tutorials/calibrex_drift_ja/">drift</a>) ·
  <a href="https://rsasaki0109.github.io/Calibrex/app/check.html?lang=ja">ブラウザで bag をチェック</a>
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

For a larger simulated recording with a known truth, see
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
- **The first run is slow** for LiDAR and camera pairs, from minutes to half an hour. Start
  with `--max-duration-s 120` and `--pairs`. The estimates are cached, so a re-check of the
  same recording takes seconds ([measured times](docs/getting_started.md)).
- **With an AI coding agent** (Claude Code), the repository's
  [`calibrex-check` skill](.claude/skills/calibrex-check/SKILL.md) walks it through these
  steps on your bag, and forbids it from tuning thresholds or calibrations until a check
  passes.
- **`inconclusive` is not a pass.** It means the recording could not judge that pair; the
  `next steps` block at the end of the output says what to try.
- **`pass (partial: roll, pitch only)`** vouches for the named axes only.
- **Camera pairs** need OpenCV: `pip install 'calibrex[opencv]'`.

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

When a lever-arm axis is not observable, `check` and `estimate` name the rotation that the recording
lacks, or how much more of the same motion would be enough
([what makes a lever arm observable](docs/concepts/translation_observability.md)).

### Your bag format

rosbag2 (`.db3`), ROS 2 MCAP and ROS 1 `.bag` are read as they are, with no conversion and no ROS
installation; the format is detected from the file. Some compression formats and JPEG / PNG camera
images need an extra. The formats, the sensor messages and the Autoware packets:
[bag formats and messages](docs/tutorials/bag_formats.md).

**In your browser, no install:** the [bag check page](https://rsasaki0109.github.io/Calibrex/app/check.html) runs `check` and
`estimate` on your own rosbag2 without uploading it, and the
[calibration simulator](https://rsasaki0109.github.io/Calibrex/app/simulate.html) shows how a wrong extrinsic looks.

<p align="center">
  <a href="https://rsasaki0109.github.io/Calibrex/sim/"><img alt="The browser calibration simulator: a camera and LiDAR rig with a 4 degree pitch error in the deployed extrinsic; the LiDAR's depth edges slide off the image's outlines, and calibrex check fails pitch" src="docs/assets/calibrex-simulator.gif" width="100%"></a>
</p>

<p align="center"><sub>Real <code>calibrex check</code> runs on simulated data
(<a href="docs/assets/calibrex-simulator.json">provenance</a>).</sub></p>

## Estimate a calibration when there is none

```bash
calibrex estimate my_bag/ --output est/ --html est.html     # add --tf rough.yaml for a prior
calibrex check other_bag/ --tf est/frames.yaml              # verify on a different recording
```

`estimate` writes `frames.yaml`, ROS 2 static transforms and URDF joints. An axis that the data did
not observe is marked `NOT MEASURED` when a `--tf` prior supplies it. Without a prior, the frame is
left out and listed under `next steps`.

- `camera-imu` and `camera-lidar` need the camera intrinsics: a `CameraInfo` topic or a Kalibr
  camchain. Without one, [calibrate them live](docs/tutorials/intrinsics_guide.md).
- `lidar-lidar` and `camera-lidar` start from a rough `--tf`. `camera-imu` and the vehicle pairs
  measure rotation only, so they take the lever arm from it.

What each file holds, the checkerboard option and results on real data:
[Estimate a calibration](docs/tutorials/estimate.md).

## Check a deployed calibration

```bash
calibrex check my_bag/ --output check.json --html check.html     # reads /tf_static; add --tf rig.urdf to override
```

`check` compares the extrinsics deployed on the robot with what the recording says, and judges each
axis against the estimate and its uncertainty: `pass`, `warn`, `fail` or `inconclusive`. It also
checks the estimates against each other, and names the axes it could not judge. Vehicle pairs are
opt-in with `--vehicle-frame base_link`.

<p align="center">
  <img alt="calibrex check on pooled KITTI development drives: the vendor tf is inconclusive, a +1 degree yaw error injected into velo_link makes lidar-vehicle and lidar-wheel_odometry fail (yaw 1.31 deg against a 0.5 deg tolerance)" src="docs/assets/readme-check-hero.svg" width="900">
</p>

Look at the images in the `--html` report before you trust a camera-LiDAR `warn` or `fail`: the edge
alignment can prefer a wrong rotation, and the picture shows which calibration puts the points on
their objects. [Tutorial](docs/tutorials/calibrex_check.md) ·
[the run above, in full](docs/tutorials/calibrex_check.md#the-1-degree-demo) ·
[demo summary](docs/assets/calibrex_check_demo/summary.md) ·
[HTML report of the +1 deg run](docs/assets/calibrex_check_demo/check_yaw1.html)
(download and open; GitHub shows HTML as source).

## Did the rig change between recordings? `calibrex drift`

```bash
calibrex drift day1/ day2/ day3/ --pairs imu-lidar --output drift/ --html drift.html
```

Give two or more bags of the **same rig**, in recording order. Per pair the verdict is `stable`,
`drift` (with the size of the change, and the bag that moved when three or more bags allow it) or
`inconclusive`. `stable` means that no change larger than the reported minimum was found.
[How it decides](docs/tutorials/calibrex_drift.md).

## Real data, honest verdicts

Weak excitation, failed controls and refuted audits are reported, not hidden. Calibrex calls a method
state of the art only when an audit whose thresholds were frozen **before** the held-out data was
scored marks the claim `supported`. Refuted audits stay listed:

### Pre-registered SOTA audits

| Pair | Standing |
|---|---|
| `camera` (focal lengths) | supported |
| `camera-imu` | supported |
| `imu-lidar` | supported |
| `lidar-vehicle` | supported |
| `camera-camera` | refuted |
| `camera-lidar` | refuted |
| `ins-lidar` | refuted |
| `lidar-lidar` | refuted |
| `lidar-wheel_odometry` | refuted |
| `gnss-imu` | no_claim |
| `imu-vehicle` | no_claim |

A `supported` standing covers only its declared data, reference and quantities; it is not a general
accuracy claim, and a pair can also have refuted audits. The scope of each claim is on the
[SOTA leaderboard](docs/benchmarks/sota_leaderboard.md). The
[results overview](docs/benchmarks/overview.md) has the native method and data of each pair, sample
verdicts, the hand-eye benchmark against OpenCV and the solid-state LiDAR results.

## Why evidence?

Most calibration tools stop after producing a transform. Calibrex asks the next question: **what
evidence would falsify this transform?** It tests on held-out data, injects known-bad
calibrations, checks which axes the motion makes observable, and records the provenance of every
result. `calibrex calibrate` results can be rendered, compared, bundled and verified, and a GitHub
Action runs the same gates on every calibration change:
[the evidence pipeline](docs/tutorials/evidence_pipeline.md) ·
[calibration CI](docs/tutorials/calibration_ci.md).

More recordings, rendered by the code: [the gallery](docs/gallery.md).

## Install

Calibrex is on [PyPI](https://pypi.org/project/calibrex/):

```bash
python -m pip install calibrex
```

Each release also attaches the same wheel and sdist to its
[GitHub Release](https://github.com/rsasaki0109/Calibrex/releases/tag/v0.7.5), and the
repository head can be installed for changes that are not released yet:

```bash
python -m pip install "https://github.com/rsasaki0109/Calibrex/releases/download/v0.7.5/calibrex-0.7.5-py3-none-any.whl"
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

## Design principles

- Keep the sensor-agnostic core ROS-independent.
- Treat dataset calibration as reference evidence, not absolute truth.
- Require evaluation for calibration behavior changes.
- Record provenance for every generated result.
- Keep GPL and ecosystem tools behind adapters or subprocess boundaries.
- Preserve schema stability and evaluation quality over short-term convenience.

## Documentation

[Documentation site](https://rsasaki0109.github.io/Calibrex/)

| | |
|---|---|
| Start | [Get started](docs/getting_started.md) ([日本語](docs/getting_started_ja.md)) · [The workflow](docs/tutorials/workflow.md) · [Your own data](docs/tutorials/your_own_data.md) · [Browser calibration](docs/tutorials/browser_calibration.md) |
| Commands | [Estimate](docs/tutorials/estimate.md) · [Check](docs/tutorials/calibrex_check.md) · [Drift](docs/tutorials/calibrex_drift.md) · [Bag formats](docs/tutorials/bag_formats.md) · [Evidence pipeline](docs/tutorials/evidence_pipeline.md) |
| Results | [Overview](docs/benchmarks/overview.md) · [SOTA leaderboard](docs/benchmarks/sota_leaderboard.md) · [Gallery](docs/gallery.md) · [Public datasets](docs/tutorials/public_datasets.md) |
| Concepts | [Calibration methods](docs/concepts/calibration_methods.md) · [Lever-arm observability](docs/concepts/translation_observability.md) · [Frame conventions](docs/concepts/frame_conventions.md) · [SLAC](docs/concepts/slac.md) · [Solid-state LiDAR](docs/concepts/solid_state_lidar.md) |
| Adapters | [Open3D](docs/tutorials/open3d_slac.md) · [LiDAR-camera](docs/tutorials/lidar_camera_adapter.md) · [License boundaries](docs/concepts/license_boundaries.md) |
| Project | [Support](SUPPORT.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) |

Tried it on your rig? Share a sanitized result or a useful failure case in
[Discussions](https://github.com/rsasaki0109/Calibrex/discussions/61).
If the evidence-first workflow earns a place in your calibration stack,
consider starring Calibrex so other robotics teams can find it.

## License

[Apache-2.0](LICENSE). If you use Calibrex in research, see
[`CITATION.cff`](CITATION.cff).
