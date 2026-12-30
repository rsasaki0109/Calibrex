# Get started

[日本語](getting_started_ja.md)

Calibrex tells you whether the sensor calibration on your robot is still right, by comparing it
with a recording. A **calibration** here is where each sensor sits relative to the others: its
rotation (roll, pitch, yaw) and its position (x, y, z). You need Python 3.10 or later. You do not
need ROS.

**Where to start:**

| You have | Start with | Takes |
|---|---|---|
| Nothing yet, just looking | [The simulator in your browser](app/simulate.html) (no install), or [the demo](#2-see-a-pass-and-a-fail) | a minute |
| A bag **and** a calibration (`/tf_static`, URDF, Kalibr, FAST-LIO config) | [Check your own bag](#check-a-recording) | seconds to plan, minutes to run |
| A bag but **no** calibration | [Estimate one](#no-calibration-yet) | minutes |
| Several bags of the same robot | [`calibrex drift`](tutorials/calibrex_drift.md) | minutes per bag |
| A rosbag2, but you cannot install anything | [The bag check page](app/check.html): the files never leave your browser | minutes |

## 1. Install { #install }

```bash
python -m pip install calibrex
calibrex doctor        # is everything there?
```

If your recording has cameras, install `'calibrex[opencv,images]'` instead: `camera-imu` and
`camera-focal` need OpenCV, and compressed images need Pillow.

## 2. See a pass and a fail

```bash
calibrex demo check    # simulated data, no download, a few seconds
```

It writes a small simulated IMU + 4D radar bag and checks it twice. With the true mounting the
check passes. With the same mounting turned 4 deg in pitch it fails. The line to look at is the
`radar-imu` row of the `pairs` table (shown here one axis per line):

```text
radar-imu  fail   |delta|/tolerance
                  roll  0.0096/0.501 deg
                  pitch 4.31/0.5 deg [fail]
                  yaw   0.025/0.613 deg
```

Read it as: the deployed **pitch** is 4.31 deg away from what the recording says, and 0.5 deg would
have been acceptable. Roll and yaw are fine. The demo also writes HTML reports and prints where they
are. The data is simulated, so it shows how to read the output, not how accurate Calibrex is.

To see the same on a real car recording (about 650 MB to download from KITTI's server, then about
a minute):

```bash
calibrex demo kitti-check
```

## 3. Check your own bag { #check-a-recording }

**First, look.** This takes seconds, and lists which sensor pairs can be checked, why the others
cannot, and roughly how long a run takes:

```bash
calibrex check my_bag/ --plan
```

**Then, check** the first two minutes and write a report to open in a browser:

```bash
calibrex check my_bag/ --max-duration-s 120 --html check.html
```

The calibration is read from the bag's `/tf_static`. If the bag has none, pass the file you already
use. It can be a URDF, a Kalibr `camchain-imucam.yaml`, a FAST-LIO or FAST-LIVO config, or a
`frames.yaml`:

```bash
calibrex check my_bag/ --max-duration-s 120 --tf rig.urdf --html check.html
```

To give the report to someone else, add `--redact-paths`: every file path keeps only its last part.
`--report-lang ja` writes the report in Japanese. Both work for `calibrex estimate` and `calibrex drift` too. They need
a version after 0.7.5: 0.7.5 answers `unrecognized arguments`.

!!! note "The first run is slow, the next ones are not"
    LiDAR and camera pairs register every scan or track every frame: 8.5 min for 40 s of Hesai
    LiDAR + IMU and 28 min for 180 s of Livox MID360 with the lever arm, on a shared CPU
    ([measurements](tutorials/calibrex_check.md#runtime-after-the-speed-up)). The estimates are
    cached, so checking another calibration against the same recording takes seconds. To finish
    sooner, name the pairs you care about: `--pairs imu-lidar`.

### No calibration yet?

Estimate one from a bag, then check it on **another** recording. A check on the same recording would
only show that the estimate fits the data it came from.

```bash
calibrex estimate my_bag/ --plan      # seconds: what can be estimated
calibrex estimate my_bag/ --output est/ --html est.html
calibrex check other_bag/ --tf est/frames.yaml --html check.html
```

`est/` then holds `frames.yaml`, ROS 2 static transforms and URDF joints.

**If `est/frames.yaml` is missing**, the recording did not give all six axes of any sensor. That is common:
several pairs measure only the rotation. Give rough values for the rest and estimate again:

```bash
calibrex check my_bag/ --plan --write-frames-template rough.yaml   # a file to fill in
calibrex estimate my_bag/ --tf rough.yaml --output est/ --html est.html
```

Replace every `TODO` in `rough.yaml` (measure x, y, z with a ruler; the quaternion `[0, 0, 0, 1]` means "not
turned") and change `schema_version` as the file says. What the recording measures replaces your values. The rest is
marked `NOT MEASURED`, never written as measured. `lidar-lidar` and `camera-lidar` start from these values,
so for them the rotation must be right to within a few degrees.

## 4. Read the result

| Verdict | Meaning | What to do |
|---|---|---|
| `pass` | Every axis it could judge agrees with the recording | Nothing |
| `pass (partial: roll, pitch only)` | Only the named axes were judged | Do not count on the other axes |
| `warn` | An axis is beyond its tolerance | Check another recording |
| `fail` | An axis is beyond **twice** its tolerance | Check another recording; if it fails there too, estimate a new value |
| `inconclusive` | The recording could not judge it. **This is not a pass** | Usually record more motion; `next steps` says which |
| `skipped` | A topic, a frame or the calibration is missing | `next steps` says what is missing |

Always read the `next steps` block at the end of the output: it names the option to add or the motion
to record.

Words you will meet:

- **pair**: two sensors checked against each other, such as `imu-lidar`.
- **axis**: one of roll, pitch, yaw, x, y, z. Each gets its own verdict.
- **lever arm**: the position (x, y, z) of one sensor relative to another.
- **observable**: the motion in the recording is enough to measure that axis. Driving straight, for
  example, says nothing about some of them
  ([why, and what motion helps](concepts/translation_observability.md)).

## If you are stuck

| You see | Do this |
|---|---|
| `bag not found` or `no bag in this directory` | Give the rosbag2 directory (the one with `metadata.yaml`), a `.db3` or `.mcap` file, or a ROS 1 `.bag` file |
| `no calibration found` | Add `--tf FILE`, or run `calibrex estimate`. `--write-frames-template frames.yaml` writes a file naming the bag's sensor frames for you to fill in |
| A topic is `UNMAPPED` | Its frame name is not in the calibration: add `--frame-map /imu=imu_link` with your names |
| `no_vehicle_frame` | Only for ground vehicles: add `--vehicle-frame base_link` with your frame name |
| Everything is `inconclusive` | Record a minute or two with turns about every axis you want judged; a robot standing still or driving straight is not enough |
| It takes too long | Add `--max-duration-s 60` and `--pairs` with one pair |
| Something else | `calibrex doctor`, then [open an issue](https://github.com/rsasaki0109/Calibrex/issues) with the command and its output |

## Your bag format

The bag is read as it is, with no conversion and no ROS installation. The format is detected from
the file: rosbag2 (`.db3`), ROS 2 MCAP (chunks `none`, `zstd`, `lz4`) and ROS 1 `.bag` (chunks
`none`, `bz2`, `lz4`). Some compressed bags need an extra package
([details](tutorials/calibrex_check.md#supported-input-formats)).

**Autoware bags** record raw Velodyne packets. `tools/velodyne_scan_to_pointcloud2.py` (in the
repository) writes a derived bag with one point cloud per sensor, after which `lidar-lidar` gives
real verdicts ([the Autoware section](tutorials/calibrex_check.md#autoware-all-sensors-bag1)).

## Next steps

- [The workflow: estimate, check, drift](tutorials/workflow.md): the three commands end to end, with
  real outputs.
- [Check a deployed calibration](tutorials/calibrex_check.md): the full reference of `check`.
- [Calibrate a camera's intrinsics](tutorials/intrinsics_guide.md) with live guidance.
- [Calibration CI](tutorials/calibration_ci.md): gate a pipeline on the verdict.
- [Browser calibration](tutorials/browser_calibration.md): an IMU against a trajectory, no install.
- [GPU acceleration](tutorials/gpu_acceleration.md) and
  [public datasets](tutorials/public_datasets.md).
- [SOTA leaderboard](benchmarks/sota_leaderboard.md): what is, and is not, claimed. Calibrex is alpha
  research software.
