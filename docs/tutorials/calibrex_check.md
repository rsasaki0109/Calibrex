# Check a deployed calibration (`calibrex check`)

[日本語(使い方のまとめ)](calibrex_check_ja.md)

`check` is the second of three chained commands: [`calibrex estimate`](workflow.md#1-estimate-no-calibration-yet)
produces a calibration when there is none, `check` judges it on another recording, and
[`calibrex drift`](calibrex_drift.md) compares recordings over time. [The workflow page](workflow.md)
shows them together; this page is the full `check` reference.

Status: **Phase D** (rig closure, HTML report, the 1 degree demo) on top of **Phase C2** (imu-lidar, lidar-lidar, camera-imu, camera-lidar, camera-camera, the GNSS pairs gnss-lidar and
gnss-imu, and the opt-in vehicle pairs lidar-vehicle, imu-vehicle, ins-lidar,
lidar-wheel_odometry). The command reads the
calibration deployed on a robot, works out which sensor pairs a bag can audit,
and, without `--plan`, runs the existing native estimator of each wired pair and
judges the deployed (candidate) transform against it: `pass`, `warn`, `fail` or
`inconclusive` per pair, with the per-axis numbers behind it. Every pair is
wired; `camera-focal` judges the deployed focal lengths rather than an
extrinsic (see [camera-focal](#camera-focal-the-deployed-focal-length)), and
`camera-lidar` judges the camera-LiDAR **rotation** only
(see [camera-lidar](#camera-lidar-targetless-edge-alignment)), and so does
`camera-camera` for a stereo pair
(see [camera-camera](#camera-camera-a-stereo-pairs-rotation)).

```bash
calibrex check my_bag/ --plan --output check.json                 # fast: what could be checked
calibrex check my_bag/ --tf rig.urdf --output check.json          # run the estimators, judge
calibrex check my_bag/ --pairs imu-lidar,camera-imu --max-duration-s 120 --output check.json
calibrex check my_bag/ --tf rig.urdf --vehicle-frame base_link --plan  # ground vehicle
calibrex validate check.json
calibrex check my_bag/ --tf rig_v2.urdf --output check_v2.json   # same bag, other candidate: cache hit
calibrex check my_bag/ --tf rig.urdf --no-cache --output check.json  # recompute everything
```

## Supported input formats

`check`, `estimate` and `drift` take the bag as a path and detect the format from the file (magic
bytes, then extension; a directory is read through its `metadata.yaml`):

| Input | Chunk / file compression | Needs |
| --- | --- | --- |
| rosbag2 directory or bare `.db3` (sqlite3) | none; per-message `zstd` / `lz4` | `calibrex[rosbag2-compression]` for compressed messages |
| rosbag2 directory or bare `.mcap` (ROS 2, CDR) | chunks `none`, `zstd`, `lz4` (frame format, as `mcap` and `ros2 bag` write it); a file-compressed `.mcap.zstd` is streamed | `calibrex[rosbag2-compression]` for `zstd` / `lz4` |
| ROS 1 `.bag` (v2.0) | chunks `none`, `bz2`, `lz4` | nothing for `none` / `bz2`; `calibrex[rosbag1-lz4]` for `lz4` |

A ROS 1 bag is read from its index (topics, types and per-topic counts without a scan; chunks
that hold none of the requested topics are never decompressed; a bag whose recording was cut off
and has no index is scanned instead). Its messages are rewritten from the ROS 1 wire format into
the ROS 2 CDR layout the estimators already read, driven by the `message_definition` stored in
each connection record, so any message type is readable and the decoded data is byte-identical
to a rosbag2 conversion of the same bag. A latched ROS 1 `/tf_static` is read like a ROS 2 one.
The estimators use the same message types as before (`sensor_msgs/Imu`, `PointCloud2`, `Image`,
`CompressedImage`, `CameraInfo`, `NavSatFix`, `nav_msgs/Odometry`, `geometry_msgs/TwistStamped`,
`tf2_msgs/TFMessage`, Livox `CustomMsg`). A file-compressed sqlite3 bag (`.db3.zstd`) is not read
directly: decompress it first (`zstd -d`).

### Compressed camera images

The camera pairs (`camera-imu`, `camera-focal`, `camera-lidar`, `camera-camera`) read a
`sensor_msgs/CompressedImage` topic (JPEG or PNG, as image_transport's `compressed` plugin
writes it) when the camera has no raw `sensor_msgs/Image` topic. When both are recorded, the
raw topic is read. Decoding needs Pillow (`pip install 'calibrex[images]'`); OpenCV
(`calibrex[opencv]`) is used when Pillow is missing. Without either, the pair is skipped
`unsupported_sensor` with that install hint. `compressedDepth` topics hold depth maps and are
never read as a camera.

* **Topics.** `<topic>/compressed` stands for its raw topic. The `CameraInfo` of
  `/cam/image_raw/compressed` is `/cam/camera_info`, `image_rect*/compressed` is rectified, and
  a Kalibr camchain whose `rostopic` is `/cam/image_raw` maps the compressed topic to its camera.
* **Pixels.** Gray uses the weights of a raw `rgb8` / `bgr8` image, and a 16-bit PNG keeps its
  high byte, as `mono16` does. A lossless PNG therefore gives exactly the raw topic's result;
  tests check this on the synthetic `camera-lidar` and `camera-camera` bags. A JPEG adds its
  compression error. On the synthetic `camera-lidar` bag at quality 90, the true extrinsic
  still passed and a 3° pitch error still failed. The decoder and its version are part of the
  estimator cache key, because two JPEG decoders can differ by a gray level.
* **Real data.** One Argoverse 2 validation log (`02678d04`, development data) was converted
  twice: decoded `mono8` images (1.14 GB) and its source JPEGs unchanged on
  `/camera/image_raw/compressed` (219 MB, see [Converting an Argoverse 2 sensor
  log](#converting-an-argoverse-2-sensor-log)). `calibrex check --pairs camera-lidar` gave the
  same result on both, to the last bit: `pass`, roll 0.00°, pitch −0.10°, yaw +0.15°, each
  with the same std, in 12 s each. The two bags' gray images can differ by one level (the
  converter's `mono8` is Pillow's `L`), which did not move the search's optimum.

`--plan` is unchanged and runs no estimator. Without `--output` the estimator
artifacts go to `./calibrex_check_evidence/`.

## Candidate calibration

Candidate extrinsics come from the bag's `/tf_static` (the latest transform per
child frame; a child that appears under two different parents is an error) and
from any number of `--tf FILE` options. A file overrides `/tf_static` for the
same child frame (explicit user input wins), and the override is listed in the report. Two files that
define the same frame differently are rejected. Every source is recorded with
its SHA-256 (for `/tf_static`, the hash of the raw messages read).

| `--tf` format | Notes |
| --- | --- |
| URDF | Fixed joints only (`origin xyz` and `rpy`, ROS fixed-axis convention). Run xacro first. |
| `slac.check_frames/v0.1` YAML | `frames: [{name, parent, translation_m, rotation_quat_xyzw}]` as `T_parent_name`, plus optional `topic_frames` and `role_frames` hints. |
| Kalibr camchain-imucam | `camN.T_cam_imu` is inverted to `T_imu_cam`. The IMU frame is named `imu`; camera frames take their `rostopic` as name, which also maps the topic to its frame. |
| RTK-SLAM `calib.yaml` | Camera as Kalibr; `lidarN.T_lidar_imu` is read as the repository reads it (LiDAR points into the IMU frame); the GNSS antenna CAD offset becomes a `gnss_antenna` frame with identity rotation. `base_center` is not turned into a vehicle frame. |
| Hilti `lidar_calibration.yaml` | `sensors: {name: {parent, extrinsics: {quaternion, translation}}}`. The quaternion order is x, y, z, w (the identity `imu` entry is `[0, 0, 0, 1]`). |
| FAST-LIO-family config (FAST-LIO, FAST-LIO2, Point-LIO, FAST-LIVO, FAST-LIVO2) | `extrinsic_R`, `extrinsic_T` under `mapping` (FAST-LIVO2: `extrin_calib`) are the LiDAR in the IMU frame, `T_imu_lidar`; the frames are named `imu` and `lidar`, and `common.lid_topic`, `imu_topic` map the topics to them, so a Livox bag whose LiDAR and IMU share one header frame needs no `--frame-map` (unless another source defines that frame). FAST-LIVO's `Rcl`, `Pcl` (under `camera` or `extrin_calib`) map LiDAR points into the camera, `T_cam_lidar`; the camera frame is named after `img_topic`. The camera's intrinsics come from FAST-LIVO's camera file (next row), a Kalibr camchain, which may hold `intrinsics` and `rostopic` without `T_cam_imu`, or `CameraInfo`. With `extrinsic_est_en: true` the file holds FAST-LIO's initial value, not the refined one. |
| FAST-LIVO camera file (vikit `Pinhole`) | `cam_width`, `cam_height`, `cam_fx`, `cam_fy`, `cam_cx`, `cam_cy` and the radial-tangential `cam_d0`-`cam_d3` (`cam_d4`). The file names no topic, so it gives the intrinsics of the camera of a FAST-LIVO config given with it (one camera file per FAST-LIVO camera). They are scaled to the recorded images when those keep the aspect ratio (`f' = k f`, `c' = k (c + 0.5) - 0.5`); FAST-LIVO's own `scale` is not applied. |

Transforms follow `T_parent_child`. A pair named `A-B` carries `T_A_B` composed
through the tree.

### A tf written in the other direction

`check` reads every transform as `p_parent = T p_child`. Some datasets and tools store the
inverse, `p_child = T p_parent`. With mountings close to multiples of 90° that moves the rotation
between two sensors by only a degree or so, and looks like a bad calibration. When a pair warns or
fails, `check` also tries the transforms of each source inverted, and says so in the `next steps`
if they then agree with the recording:

```text
lidar-lidar: the transforms of frames.yaml may be written in the other direction: inverted, they
agree with this recording. Before changing the calibration, check that each one maps child points
into the parent frame (p_parent = T p_child)
```

It says this only when roll, pitch and yaw of the pair are all judged, every judged axis is within
its tolerance with the transforms inverted, no other pair they touch disagrees, and the squared
errors fall at least nine times. The verdict and the result file do not change. A pair with fewer
judged rotation axes gets no such hint, even when the direction is wrong. That is common for
`imu-lidar`. When it warns or fails like this and `--pairs` left out a pair of LiDARs, the
`next steps` give the command that also runs `lidar-lidar`, which may tell. On 120 s of the five
GrandTour missions below (post hoc), `imu-lidar` alone warned on four with the wrong direction, and all
four got this step; with the right direction none did. The command was run on one of them, and named
the direction. The step also appears when `imu-lidar` judged no axis at all, as on the fifth mission:
the LiDARs need no IMU to be checked against each other. There `lidar-lidar` judged all six axes, but
the IMU's own mounting stays untested.

Measured post hoc, with criteria written before the first run. The first rule also accepted pairs
with fewer judged rotation axes, and gave a wrong hint on 43 of the 3,367 stored check results that
warn or fail (1.3 %, over the limit of 1 %); the rule above was chosen after seeing that:

| Measured on | Hint given |
| --- | --- |
| Five spent GrandTour missions, `lidar-lidar`, tf in the wrong direction | 5 of 5 |
| The same missions, tf in the right direction (all pass) | 0 of 5 |
| Stored check results that warn or fail, nearly all with an injected error | 21 of 3,367 (0.6 %), all wrong |
| Simulated mountings, all rotation axes judged, tf inverted | 3,000 of 3,000 |
| The same, one sensor 1-5° and 5-20 cm off instead | 0 of 3,000 |

A hint for pairs with one or two judged rotation axes was tried and **not adopted** (post hoc). It took
the unjudged axes as correct and pooled the judged ones over all pairs. Simulated wrong hints stayed
under 1 %, and the stored results still gave 21. Real `imu-lidar` runs failed it: they judge little
more than roll and pitch. Asking for three axes that move, it gave no hint on two missions with the
wrong direction. Asking for two, it gave one on 1 of 3 further missions, where the criteria asked for
all 3. It never appeared for the right direction.

The criteria, the scripts and the results are in
[`docs/assets/tf_direction`](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/tf_direction).

### A result from another calibration tool

`calibrex external-run import-sensor-calib-tas` turns a
[sensor_calib_tas](https://github.com/UniBwTAS/sensor_calib_tas) result into a
`slac.check_frames` file. sensor_calib_tas writes no calibration file. After the
optimization it publishes each sensor's pose in its reference sensor's frame in two
places:

* static transforms `reference -> <sensor frame>_calibrated` on `/tf_static`;
* the latched `EstimatedPoses` message on `~/sensor_poses`.

The importer reads either one: a bag recorded through the session, or the output of
`ros2 topic echo` saved as YAML. In the bag case it takes the latest
`*_calibrated` transform per sensor; in the YAML case, the last message's `poses`. The
`poses_in_vehicle_coordinate_system` field uses another axis convention and is not
read. Each sensor keeps its own frame name, so the file overrides the deployed
calibration for those frames on a driving bag:

```bash
calibrex external-run import-sensor-calib-tas tas_session/ --output tas.yaml
calibrex check drive/ --tf tas.yaml --output check_tas.json
```

The file's `provenance` names the tool, its license and the SHA-256 of the source.

* **The reference sensor.** Its own pose is not part of the result; it keeps the
  deployed one.
* **Cycles.** If the deployed tree has the reference sensor below a calibrated sensor,
  re-parenting that sensor makes a cycle, and the check refuses the tree.

## Topic roles and frames

Topics are classified by message type: `lidar` (PointCloud2, Livox CustomMsg),
`imu`, `camera` (Image, CompressedImage), `gnss` (NavSatFix), `odometry`,
`twist` and `tf_static`. Odometry and twist topics are labelled `wheel` or `ins`
from tokens in their name, otherwise `unknown`; `--topic-kind TOPIC=wheel|ins`
(repeatable) sets the kind explicitly, is recorded in the topic's notes and in
`options.topic_kinds`, and must name an odometry or twist topic of the bag.

Each sensor topic is mapped to a tree frame in this order: `--frame-map
TOPIC=FRAME`; the first message's `header.frame_id` when it is in the tree (for
odometry, `child_frame_id`); a topic hint from a calibration file; a role
default from a calibration file (only when the role's remaining topics are one
sensor). Topics that stay unmapped are listed. Several topics that map to the
same frame (for example a PointCloud2 and a CustomMsg of one LiDAR) are one
sensor.

## Pairs

Candidates: `imu-lidar`, `lidar-lidar`, `camera-imu`, `camera-focal`, `camera-lidar`,
`camera-camera`, `gnss-lidar`, `gnss-imu`, `lidar-vehicle`, `imu-vehicle`, `ins-lidar`,
`lidar-wheel_odometry`, `radar-imu`. A pair is `planned` when both frames are in the tree and
connected and the topics exist. Otherwise it is `skipped` with a reason code:

| Code | Meaning |
| --- | --- |
| `missing_topic` | no topic for a required role (or fewer than two LiDARs for `lidar-lidar`, two cameras for `camera-camera`); for `camera-camera`, also no two images within 2 ms of each other |
| `no_candidate_calibration` | the bag has no `/tf_static` and no `--tf` was given |
| `no_vehicle_frame` | `--vehicle-frame` was not given, so vehicle pairs are not checked |
| `frame_not_in_tree` | a sensor topic maps to no frame, or to a frame the tree lacks |
| `frames_not_connected` | the two frames are in different trees |
| `no_shared_view` | `camera-camera`: under the candidate, the second camera sees less than 5% of the first one's view, so the two are not a stereo pair |
| `degenerate_frames` | two sensors of a pair (or a sensor and `--vehicle-frame`) are stamped in the same frame, typically streams already transformed into `base_link`; the candidate would be the identity by construction, so the pair is not run (use `--frame-map` or `--tf` to name the physical sensor frames) |
| `method_not_wired` | no check method exists for the pair yet (none is unwired in this version; kept for older artifacts) |
| `not_selected` | a wired pair that `--pairs` or `--camera` left out |
| `unsupported_sensor` | the sensor cannot be read by the estimator: a LiDAR that is neither `PointCloud2` nor a Livox `CustomMsg` (for example raw Velodyne packets), a LiDAR without a per-point time field only when `--lidar-lidar-deskew`, `--gnss-lidar-deskew` or `--imu-lidar-deskew` is forced to `constant_velocity`/`gyro` (by default such clouds run as rigid scans), a `CompressedImage` camera without Pillow or OpenCV to decode it, a camera slower than 4 Hz for `camera-imu` and `camera-focal` |
| `missing_intrinsics` | `camera-imu`, `camera-lidar` and `camera-camera` need intrinsics: a Kalibr camchain given with `--tf`, or a `CameraInfo` topic next to the image topic |
| `missing_dependency` | `camera-imu` needs OpenCV (`pip install 'calibrex[opencv]'`); `gnss-imu` needs this check's own `gnss-lidar` and `imu-lidar` results; `camera-focal` needs this check's own `camera-imu` result for the same camera (selected, solved, not failed, rotation std at most 0.5 deg about every axis) |

A run can also leave a pair `inconclusive` with one of `estimator_error` (the
estimator raised; the message is recorded and the other pairs still run),
`estimator_failed` (no solution, or the estimator failed its own held-out check,
so its estimate is not a reliable yardstick) or `no_judgeable_axes` (every axis
was unobservable).

## camera-imu: tracking rate

`camera-imu` tracks features from image to image and compares the camera's rotation
with the gyro over intervals of at most 0.25 s (the rotation solver's `max_step_s`). It
tracks every `N`-th image, with `N` chosen from the camera's frame rate (the median
interval of its first 41 header stamps) so that tracked images are about 0.1 s apart:
`N = round(rate / 10 Hz)`, at least 1. The 40 Hz Hilti cameras keep the stride of 4 that
their results were obtained with; a 20 Hz camera gets 2 and a 10 Hz camera tracks every
image. The pair's notes say which stride ran. A camera slower than 4 Hz cannot give a
0.25 s interval and is skipped (`unsupported_sensor`). `camera-focal` reuses the same
stride. Before this rule the stride was always 4, which left a 10 Hz camera no interval at
all (see [FAST-LIVO `hku1` and `hku2`](#fast-livo-hku1-and-hku2-jpeg-camera-and-livox-custommsg)).

### A camera outside the bag (`--camera-source`)

When the camera was recorded on its own (a phone, an action camera, a separate capture
PC) and only the IMU is in the bag, give the camera with `--camera-source NAME=PATH`:

```bash
calibrex check imu_bag/ --tf camchain.yaml --pairs camera-imu,camera-focal \
  --camera-source cam0=recording/cam0/data        # an image folder
calibrex check imu_bag/ --tf camchain.yaml --camera-source cam0=front.mp4   # a video
calibrex check imu_bag/ --tf camchain.yaml --camera-source cam0=front.mp4@1520530308.2
```

- **`NAME`** is the camchain camera (`cam0`) or the camera's frame. The camera's
  intrinsics and `T_cam_imu` come from `--tf` as for a camera in the bag. It shows up in
  the topic list as `/external/NAME`.
- **An image folder** gets its capture times from a `data.csv` next to it or in its
  parent (EuRoC/ASL: `#timestamp [ns],filename`), a `timestamps.csv`, or the file names
  (an integer stem is nanoseconds, a decimal stem seconds).
- **A video** gets its frame times from the video's own presentation times, starting at 0.
- **The clock.** The camera's clock need not be the IMU's. Check finds the offset by
  correlating the camera's rotation speed with the gyro's. Speed does not depend on the
  mounting, so this works before `T_cam_imu` is known. The camera-IMU fit then refines the
  remainder, reported as the pair's time offset.
  - The search refuses rather than guesses:
    - when the speeds correlate below 0.5 (too little rotation, or not the same rig);
    - when another offset more than 1 s away fits almost as well (a motion that repeats).
    The pair is then `inconclusive`, and `@SECONDS` gives the offset by hand
    (camera time + SECONDS = IMU time).
- **Which pairs.** Only `camera-imu` and `camera-focal` read an external camera, because
  only they can place its clock on the IMU's. `camera-lidar` and `camera-camera` skip it
  with `unsupported_sensor`.

Checked on TUM-VI room1 (spent), from its EuRoC export: the IMU written to a bag of its
own, the two cameras as image folders and as 20 fps MPEG-4 videos.

| Camera input | Clock offset found | Expected | camera-imu, cam0 (roll / pitch / yaw error) |
| --- | --- | --- | --- |
| the bag's own image topic | - | - | 0.010 / 0.097 / 0.147 deg, pass |
| image folder, same clock | +0.004 s | 0 | 0.010 / 0.097 / 0.147 deg, pass |
| image folder, clock 12.345 s behind | +12.349 s | +12.345 s | 0.010 / 0.097 / 0.147 deg, pass |
| video (times from 0) | +1520530308.203 s | first frame at 1520530308.199 s | 0.147 / 0.124 / 0.052 deg, pass |

- The folder runs reproduce the bag run to the last digit, both cameras and camera-focal
  included (cam0 fx scale 0.9996).
- The speeds correlated at 0.97–0.98, against 0.52 for the next best offset.
- The video is a little worse: its compression, and frame times on a uniform 20 fps
  grid instead of the camera's own stamps. camera-focal judged only fx on cam0 from it.

#### Rolling-shutter cameras

A rolling-shutter camera (most phones and action cameras) exposes its rows one after
another, so a frame taken while turning is skewed. Give the readout time, from the first
row to the last, in the camchain camera's entry:

```yaml
cam0:
  camera_model: pinhole
  intrinsics: [868.1, 881.6, 987.9, 529.8]
  resolution: [1920, 1080]
  readout_s: 0.0316698        # or Kalibr's per-row line_delay (s), times the height
```

`camera-imu` and `camera-focal` then use the readout, whether the camera is in the bag
or outside it:
- Frame times move from the first row to mid-frame.
- Every tracked feature is moved from its row's exposure time to mid-frame, at the
  frame pair's own rotation rate (no gyro enters), and the pair's rotation is fitted
  again (twice).

Without `readout_s` the camera is treated as global shutter, as before. `camera-lidar`
and `camera-camera` ignore it.

#### A real separate camera: the LiU GoPro-IMU dataset

The [GoPro-IMU dataset](https://www.cvl.isy.liu.se/en/research/datasets/gopro-imu-dataset/)
(Ovrén and Forssén, Linköping University; CC BY-SA 4.0) is the case this option is for:
- a GoPro Hero 3+ filming 1080p at 29.97 fps (wide FOV, rolling shutter, 31.7 ms readout);
- a separate MPU-9250 IMU logging at 1000 Hz on its own clock;
- per sequence, the authors' time offset and IMU-to-camera rotation (from a spline
  visual-inertial fit), used here as the reference.

Each IMU went into a bag of its own and each `video.mp4` was the external camera. The
camera model is the dataset's atan (FOV) model with a distortion centre, given in a
camchain as `distortion_model: atan`, `distortion_coeffs: [gamma, wc_x, wc_y]`. Each
sequence was run twice: without and with the GoPro's readout in the camchain
(`readout_s: 0.0316698`, see [Rolling-shutter cameras](#rolling-shutter-cameras)).

| Sequence | Length | Clock vs reference, without / with readout | Rotation error vs reference (roll / pitch / yaw), without | with readout | camera-imu with readout |
| --- | ---: | ---: | --- | --- | --- |
| apple3 (handheld) | 30 s | +5.7 / -9.3 ms | -0.02 / -0.34 / 0.02 deg | 0.08 / -0.10 / -0.08 deg | inconclusive |
| barn3 (handheld) | 45 s | +21.7 / +6.4 ms | 0.28 / -0.67 / -0.62 deg | 0.28 / -0.31 / -0.41 deg | inconclusive |
| rccar_barn1 (RC car) | 32 s | +13.8 / -1.7 ms | -1.00 / -0.77 / 0.04 deg | -1.02 / -0.33 / -0.00 deg | warn, partial: roll 1.02 deg over 0.88 |
| playground1 (bodycam) | 32 s | +15.1 / -0.6 ms | -3.14 / -0.71 / 0.10 deg | -2.86 / -0.91 / -0.04 deg | inconclusive |
| playground3 (bodycam) | 38 s | +30.8 / +6.6 ms | -4.25 / 3.88 / 2.49 deg | -3.31 / 3.90 / 1.48 deg | inconclusive |

- **The clock is found on every sequence**, on clocks 130 to 480 s apart. The rotation
  speeds correlated at 0.64–0.89 (next best 0.28–0.55).
  - Without the readout, the found offset is 6 to 31 ms later than the authors' (mean
    +17 ms). Half the readout is 16 ms: the authors stamp a frame at its first row,
    and a whole-frame rotation belongs to mid-frame.
  - With the readout, check moves frame times to mid-frame and the differences are -9 to
    +7 ms (mean 0).
- **The rotation is mostly not judged.** These recordings are 30–45 s, four to six
  10 s windows, so the stds stay over the 0.3 deg bound. Check says so, and asks for
  50 s or more of the same motion ([why 50](../benchmarks/hilti_camera_imu.md#post-hoc-how-long-a-recording-must-be)).
  - Without the readout, rccar_barn1 passed on pitch only (0.77 deg, std 0.29).
  - With it, rccar_barn1's roll std fell below the bound, and check warns at 1.02 deg
    from the authors' rotation. The authors' rotation is reference evidence, not ground
    truth.
- **The readout explains the clock, not most of the rotation bias.** Unrolling the rows
  cut the total rotation error on all five sequences:
  - 0.34 to 0.16 deg (apple3);
  - 0.96 to 0.58 deg (barn3);
  - 1.26 to 1.08 deg (rccar_barn1);
  - 3.23 to 3.00 deg (playground1);
  - 6.27 to 5.33 deg (playground3).

  The fast bodycam sequences stay 3–5 deg off, at a reported std of 0.3–1.2 deg. Their
  cause is not found. None was judged, so no wrong verdict came out, but a longer fast
  bodycam recording could be judged with a bias several times its std.

## radar-imu: a 4D radar's Doppler against the IMU

`radar-imu` audits the **rotation** of `T_radar_imu` with no target, from a 4D radar that
reports each return's Doppler (radial) velocity.
- **Which topic.** A `sensor_msgs/PointCloud2` topic whose first message has a float
  Doppler field gets the `radar` role instead of `lidar`. The field names tried, in order:
  `v_doppler_mps`, `doppler`, `Doppler`, `radial_velocity`, `v_r`, `vr`, `velocity`.
- **The method.**
  - Each scan gives the radar's own velocity: a static return in direction `u` closes at
    `-u . v`, and a robust fit over the scan's returns (RANSAC, then least squares)
    gives `v` in the radar frame. Returns that disagree, a passing car for example, are
    left out.
  - The IMU gives the same velocity's changes. Between scans 1 s apart, within 10 s
    windows, the gyro-integrated attitude and the accelerometer must explain how the
    radar's velocity turned and grew.
  - The rotation and a constant clock offset are searched. The lever arm, accelerometer
    bias, a gyro-bias correction and each window's gravity are solved alongside, in
    closed form.
  - The gyro bias starts from a still start of the recording (at least 1 s), or from
    zero.
- **What is judged.** Roll, pitch and yaw as for `camera-imu`: an axis is judged when its
  std is at most 0.5 deg and held-out windows detect a 1 deg turn about it, both ways
  on average. The clock offset is reported, not judged. The lever arm is a note, not
  judged.
- **What to expect.** On the development recordings only the rotation about the radar's
  `z` axis was judged; roll and pitch stayed unchecked. Record a minute or more of motion
  that turns the rig about every axis while it moves.

```bash
calibrex check radar_imu_bag/ --tf frames.yaml --pairs radar-imu --fail-on partial
```

Development (spent) on Doer & Trommer's ICINS 2021 radar-inertial recordings: a TI
IWR6843AOP radar and an ADIS16448 IMU, nine hand-held and quadcopter bags of 75–390 s,
with the authors' calibration as the candidate.
- **The reference.** It never failed. It passed on 4 bags (yaw judged), warned on 1
  (carried_1, yaw 0.61 deg against a 0.50 deg tolerance) and was inconclusive on 4.
- **3 deg turns.** No turned candidate passed with full coverage. Every judged turned
  axis failed (yaw on 5 bags); roll and pitch were not judged.
- **The clock and the lever arm.** The clock offset came out 8.9–12.5 ms on every bag,
  about half the 18.5 ms radar frame. The lever arm came out within 3 cm of the
  authors'.

The pre-registered evaluation on the unseen IROS 2021 archive
([`doer_radar_imu_preregistration.yaml`](../benchmarks/doer_radar_imu_preregistration.yaml))
is refuted, on coverage.
- No wrong verdict was given.
- On recordings of 84–206 s, 8 of 9 bags judged no axis and came out `inconclusive`.
- Results: [radar-imu](../benchmarks/radar_imu.md).

A second pre-registered audit on longer recordings (JGN 2022, 219–368 s, three radars
per bag) supported honesty, coverage and detection.
- Yaw was judged on 7 of 12 cases, and every judged 3 deg yaw turn failed.
- The authors' calibration was never failed. It warned on 4 cases, its yaw 0.5–1.2 deg
  off.
- Roll and pitch were never judged: read only yaw from this pair.

## camera-lidar: targetless edge alignment

`camera-lidar` audits the **rotation** of `T_camera_lidar` (the camera optical frame, `z`
forward, to the LiDAR frame) from the data alone: no board, no extra motion. It needs an
image topic (`sensor_msgs/Image`, or a `CompressedImage`, see [Compressed camera
images](#compressed-camera-images)), a `PointCloud2` of a spinning multi-beam LiDAR, and
intrinsics from a `CameraInfo` topic next to the image or from a Kalibr camchain (`--tf`), the
same sources as `camera-imu`; `--camera TOPIC` selects one camera. OpenCV is not needed.

* **Objective.** The LiDAR points on the near side of a depth discontinuity along a beam should
  project onto image edges (the objective of Levinson and Thrun, RSS 2013, implemented
  independently). The image edge response is the gradient magnitude spilled outward with an
  inverse-distance falloff; beams are recovered from point elevation, so clouds without a
  `ring` field work.
* **Estimate.** Up to 48 synchronized frames (one scan per second, spread over `--max-duration-s`
  when given) are pooled and a deterministic coordinate search maximises the objective from the
  **candidate**. A scan is paired with the nearest image to the time its visible points were
  measured when the cloud has a per-point time field, else to its header stamp.
* **Std and observability.** The std of each rotation axis is a leave-one-block-out jackknife
  over six contiguous blocks of frames. Each axis has a known-bad control: the fit of the other
  blocks must score higher than the same fit turned by 2 deg on that axis, in both directions,
  on the held-out block (one-sided t over blocks at least 2). An axis whose control is missed, or
  whose std exceeds 0.5 deg, is `unobservable` and not judged. Then the usual rule applies
  (`max(3 std, 0.5 deg)`, fail beyond twice that).
* **Translation is never judged.** The objective sees translation only as parallax, which
  scales with 1/depth; on the Hilti and KITTI recordings of the
  [camera-lidar benchmark](../benchmarks/camera_lidar_check.md) its estimate differed from the
  reference by up to 11 cm with a reported std of 1-2 cm. `x`, `y`, `z` are therefore listed in
  `unchecked_axes` (reason `unobservable`) on every run, and a translation error of 5 cm is not
  detected. `--tf` translation is kept as is by `calibrex estimate`. To judge the translation,
  record a checkerboard and use [`--board`](#camera-lidar-with-a-checkerboard-board).
* **Starts at the candidate.** Like `lidar-lidar` the estimate depends on the candidate: it is
  cached under a key that includes it (a different candidate on the same bag recomputes), and
  `calibrex estimate` runs it only when a `--tf` prior connects the two frames (rotation within a
  few degrees; the camera frame must be the optical frame). `calibrex drift` needs nothing extra.
* **Rig motion.** A scan and its image are not measured at the same time, and on a moving rig
  the LiDAR has turned and moved in between. When the bag has an odometry or twist topic
  (rotation and translation) or else an IMU (rotation only) whose frame is connected to the
  LiDAR in the frame tree, every point is moved to the image time with that velocity, each by
  its own time when the cloud has a per-point time field. The evidence records the source and
  the move (`motion_compensation`); `--camera-lidar-motion none` keeps scans as recorded.
  The twist is read as REP 105 defines it (an odometry twist in its `child_frame_id`, a twist
  message in its header frame); a driver that publishes a world-frame velocity there moves the
  points wrongly, so turn the motion off for such a bag.
  Evaluated on KITTI with real and emulated unsynchronized pairings in the
  [benchmark](../benchmarks/camera_lidar_check.md), where it helped in all but one pairing.
* **What it cannot see.** Without a connected velocity topic, scans are rigid snapshots, and
  without a per-point time field the rolling sweep is not compensated;
  intrinsics are taken as correct (an intrinsics error reads as an extrinsic error); a scene
  without depth discontinuities and image edges (a plain corridor, a distant skyline) leaves every
  axis `unobservable` and the pair `inconclusive`. A scene whose LiDAR edges, moved a few
  degrees, land on stronger image edges can give a confident wrong rotation; check a `warn` or
  `fail` against the [overlay images](#html-report) of `--html`. A solid-state LiDAR has no beams: its depth
  edges are taken among the angular neighbours of each return instead, which was evaluated only
  on static Livox Avia recordings ([benchmark](../benchmarks/camera_lidar_check.md)).
* **Evidence.** `slac.camera_lidar_edge/v0.1` (`edge_alignment` in the evidence directory): the
  start and estimated transform, per DoF the value, jackknife std, status and control, the
  objective at both, the frames and edge counts, the camera, the options and the provenance.

Real-data results (Hilti 2022 `cam0` with the Hesai PandarXT-32 and KITTI development drives
against their reference calibrations) are in the [camera-lidar benchmark](../benchmarks/camera_lidar_check.md):
the reference was never failed (8 of 8 runs), and 23 of 27 rotation errors of 1, 3 and 5 deg
were flagged `warn` or `fail`; the rest were `inconclusive` or passed with the axis listed as
unchecked or too coarse. Runtime on a first run: 20-100 s, most of it reading the bag; a repeat
with the same candidate is a cache hit. A gross error on one axis (about 5 deg) can leave
that axis unchecked, so read `unchecked_axes` next to a `pass`.

### camera-lidar with a checkerboard (`--board`)

For the translation, record a checkerboard held still at a dozen poses in view of both sensors
(about two seconds per pose, tilted up and down as well as left and right, within about 6 m;
or stop the rig at a dozen places in front of a fixed board) and give its inner corners and
square size:

```bash
calibrex check board_bag/ --pairs camera-lidar --board 7x5x0.08
```

`camera-lidar` then runs the [checkerboard method](../benchmarks/board_camera_lidar.md) instead
of edge alignment: the images find the still poses, the LiDAR scans of each are accumulated, and
the board's plane as each sensor sees it gives `T_camera_lidar` (OpenCV needed:
`pip install 'calibrex[opencv]'`). It starts from the candidate, but its estimate does not
depend on it within the crop margins (a candidate off by 10 cm gives the same estimate). All six
axes are judged by the usual rule, each std a leave-one-pose-out jackknife; an axis the poses
do not observe, such as the vertical translation when the board was only turned left and
right, is listed in `unchecked_axes` with that reason. On a synthetic recording with nine
poses (x std about 1.2 cm, so a tolerance of 3.4 cm), the true candidate passes, a candidate
6 cm off in x warns and one 10 cm off fails (`tests/unit/test_board_camera_lidar_bag.py`).
The evidence is `slac.board_camera_lidar/v0.1` (`board_planes`): the board, each pose with its
plane residuals, and the axes. `calibrex estimate --board` measures the same pair on a bag with
no calibration yet.

## camera-focal: the deployed focal length

`camera-focal` audits the **intrinsics**, not an extrinsic. It reuses the
`camera-imu` tracking idea: a rotation about the camera y axis moves features by
`fx_true * theta`, which the tracker reads as `theta * fx_true / fx_used`
(`fy` for the x axis; the optical axis does not depend on the focal length and
is the control). Regressing the camera's angular rates on the gyro's, with the
camera-IMU rotation, clock offset and gyro bias fixed, gives the scale
`s = f_estimate / f_candidate` per focal length (`fx` from the y-axis ratio,
`fy` from the x-axis ratio). Target-free; same estimator as
`calibrex camera-imu focal`.

Decisions:

* **Candidate.** The deployed `fx`, `fy` of the Kalibr camchain (`--tf`) or the
  `CameraInfo` topic, the same intrinsics `camera-imu` uses. The candidate
  extrinsic of the pair is not used.
* **Judgement.** `|s - 1|` against `tolerance = max(k * std_s, floor)`, `k =
  --sigma-k` (3), floor `--focal-scale-floor` (default 0.005, a fraction: 0.5 %).
  `pass` within the tolerance, `fail` beyond twice it, else `warn`; the pair is
  the worst of `fx`, `fy`. The floor is the documented agreement of the Hilti
  forward cameras with Kalibr (within 0.5 %, [benchmark](../benchmarks/hilti_camera_imu.md));
  a smaller floor would flag Kalibr itself. The std
  [covers the scatter between recordings](../benchmarks/hilti_camera_imu.md#post-hoc-the-focal-scales-std-fits). In practice `k * std` (1.1-1.4 % on
  the usable cameras) dominates and the floor only binds for a very precise run.
* **Unchecked focal lengths.** A component whose ratio std exceeds the
  estimator's 0.005 bound is `unchecked` (`unobservable`); if the optical-axis
  control ratio is not 1 within 3 std (something besides the focal length scales
  the rotations) both are `unchecked` (`control_not_detected`). If the estimator
  fails its own held-out check the pair is `inconclusive` (`estimator_failed`).
  Coverage is `partial` when one of the two is unchecked.
* **Record.** Not a rotation or translation axis: the pair carries an optional
  `focal_scale` record (`components[]` with candidate and estimated px, `scale`,
  `scale_std`, `scale_error`, `tolerance`, `status`, `detectable_error`,
  `detects_perturbation`; `unchecked[]`; the optical-axis ratio; the floor).
  `axes` and `unchecked_axes` stay empty and `compared_transform` is absent;
  `slac.calibration_check/v0.1` only gained optional fields. The pair is not an
  edge of the closure graph.
* **Dependency.** Like `gnss-imu`, it consumes this run's `camera-imu` result
  for the same camera: skipped `missing_dependency` (with the reason) if
  `camera-imu` was not selected (`--pairs`, `--camera`), was skipped or failed,
  produced no rotation, failed its own held-out check, or has a rotation std
  above 0.5 deg about any axis (a rotation error `d` mixes rate between camera
  axes by about `sin d`, 0.9 % at 0.5 deg: the size of the floor).
  It uses `camera-imu`'s **estimated** rotation, clock offset and gyro bias
  (what the standalone CLI takes from the rotation artifact), not the candidate
  extrinsic: the estimate is what the data support, and a wrong candidate
  rotation would leak rate between axes and masquerade as a focal error.
* **Cache.** The artifact depends on the candidate only through the focal length
  that normalizes the tracked features (the scale `s` absorbs it to first order),
  never on the candidate extrinsic. It is cached (`camera_focal_scale`) under the
  bag digest, topics, the full camera model (so a different deployed focal or
  distortion re-tracks), frame stride, `--max-duration-s`, the estimator options
  and the `camera-imu` estimate (rotation, offset, bias; not its digest, which
  moves with the candidate). A hit rewrites only the provenance digest of the
  rotation artifact to this run's `camera-imu` evidence. Verdict thresholds and
  the candidate extrinsic never miss. A deliberately wrong focal length changes
  the camera model, so it recomputes `camera-imu` and `camera-focal`.
* **Lens or gyro.** `s` divides the camera's rate by the gyro's, so a gyro whose scale
  is 1 % off about one axis looks like a 1 % wrong `fx` or `fy`, on every camera that turns
  about that axis. When the pair warns or fails, the next steps name the gyro axis and
  look at the cameras that *face along* it: a turn about the optical axis needs no focal
  length. If they read the same error (same sign, at least half as large and 2 std from 1), the step points to the
  gyro; if they read 1, and differ from the scale by more than 3 std, to the focal length.
  Otherwise, or without such a camera, it says that the run cannot tell. The verdict does
  not change. On [Hilti's exp21](../assets/camera_focal_gyro_cause/exp21_five_cameras.json) with its five
  cameras, `fy` warns at -0.9 % and -1.0 % on the two forward cameras, and the left and right ones read
  -0.5 % about the same gyro axis: it points to the gyro.
* **Detection power.** `detectable_error = tolerance + |s - 1|` (a fractional
  focal error, no re-solve); `detects_perturbation` compares it with a 1 %
  probe.
* **Cost.** The tracking is repeated (it is not shared with `camera-imu`):
  about 80-130 s per camera on 153 s of Hilti exp21; 0.02 s from the cache.

### Results on Hilti exp21 (development recording)

Deployed focal lengths from Kalibr (`calib_3_cam*-camchain-imucam.yaml`), full
153 s, defaults (k = 3, floor 0.5 %). "+1 %" and "+3 %" re-run the whole check
with `fx`, `fy` of a camchain copy scaled by 1.01 and 1.03 (known-bad). Scale
`s` is `estimate / deployed` with its jackknife std; `-` marks a focal length
that was `unchecked` (std over 0.005).

| Camera | Deployed (Kalibr) | fx scale | fy scale | Verdict | +1 % | +3 % |
| --- | --- | --- | --- | --- | --- | --- |
| cam0 | pass (partial: fy only) | - (std 0.0064) | 0.9950 +- 0.0047 | `pass` | `inconclusive` (std over bound) | `inconclusive` |
| cam1 | pass | 1.0010 +- 0.0037 | 0.9936 +- 0.0040 | `pass` | `warn` (fy 0.9807) | `fail` (fy 0.9630) |
| cam2 | inconclusive | - (0.0060) | - (0.0098) | `inconclusive` (`no_judgeable_axes`) | `warn` (fx 0.9818) | `inconclusive` (`estimator_failed`; fx 0.9611 would be `fail`) |
| cam3 | inconclusive | - (0.0127) | - (0.0054) | `inconclusive` (`estimator_failed`: held-out disagreement) | `inconclusive` | `inconclusive` |
| cam4 | inconclusive | - (0.0080) | - (0.0098) | `inconclusive` (`no_judgeable_axes`) | `inconclusive` | `inconclusive` |

* Only cam1 (both) and cam0 (fy) are judgeable on the deployed intrinsics, the
  forward cameras that the estimator's own benchmark documents as usable. The
  side and down cameras keep scattering by 1-2 % and are not judged: the pair
  says `inconclusive` rather than passing them.
* **Known-bad.** The +3 % error flips cam1 from `pass` to `fail`; +1 % flips it
  to `warn`. cam2 flips to `warn` at +1 % but at +3 % the estimator fails its own
  held-out check, so the pair is `inconclusive` (the estimate on the judged
  component is 4 % off, but the check refuses to call it). cam0, cam3 and cam4
  stay `inconclusive` under the perturbation: they are not constrained well
  enough to see it.
* **Detectable error** on the judgeable components: 1.2-1.9 % (tolerance
  1.1-1.4 % plus the observed error). A 1 % focal error is therefore at the edge:
  it was flagged on cam1 (`warn`) and cam2 because the estimate of the perturbed
  run happened to land beyond the tolerance, not because it is guaranteed; a 3 %
  error is flagged. Read a `pass` as "no focal error larger than about 1.5 %".
* **Equivalence.** The check's `camera-focal` evidence equals
  `calibrex camera-imu focal` on the same bag, camera, intrinsics and the check's
  own `camera-imu` evidence as `--rotation`: ratios, stds, held-out ratios,
  focal estimates, policy and options are bit-identical on all five cameras.
* **Runtime** (full 153 s, 8 cores, two jobs in parallel): `camera-imu` 84-164 s
  and `camera-focal` 80-130 s per camera (about 3-4.5 min together); re-check
  with another candidate or `--sigma-k`: 0.03 s each from the cache, 2.8 s wall.
* exp07 was not run; exp01-exp04 are held out and were not touched.

## camera-camera: a stereo pair's rotation

`camera-camera` is planned for every two cameras whose frames the candidate tree
connects, with `T_first_second` (the first camera's frame sorts first). It needs both
cameras' intrinsics (a Kalibr camchain with `--tf`, or `CameraInfo` topics). Without a
gyro, the image pairs must be taken within 2 ms of each other (a hardware-synchronised
pair), and the check uses the images alone:

1. Up to 48 image pairs, one per second, are rectified with the candidate, so that a
   scene point lands on the same row of both images when the candidate is right.
   Equidistant (fisheye), radial-tangential and undistorted pinhole models are
   supported.
2. Textured patches are matched between the rectified images. A wrong candidate
   rotation shifts the right image's rows in a pattern that names it:
   * a turn about the baseline shifts every row;
   * one about the optical axis tilts the rows across the image;
   * one about the vertical axis bends them towards the corners.

   A term in disparity absorbs a vertical baseline component.

   Rows are searched ±4 px. A candidate more than about 0.7 deg off (at 350 px) moves
   them further, and a turn about the vertical axis moves far points to negative
   disparity. So a coarse measurement comes first: ±12 rows, disparities from −30 px,
   and fewer patches. If it reads more than 0.2 deg, the rectification is re-centred on
   the estimate and measured again, up to three times. The reported error composes the
   re-centring turn (`recentred_by_deg` in the evidence) with the final measurement,
   and the control turns the re-centred rectification.

   A term in the row also absorbs a vertical scale mismatch. A focal length or
   distortion slightly off in either camera makes one rectified image a little taller
   than the other.
   * **Why it needs care.** Where the matched patches sit on one side of the image
     (cameras 90 deg apart), this term is almost the same as a turn about the vertical
     axis.
   * **How it is fitted.** The images' estimate of it is combined with a prior (0.3%,
     about a pixel at 350 px). The rotation is fitted with the result removed.
   * **What it costs.** What the prior leaves uncertain goes into each axis's std
     (`scale_std_deg`) but not into the observability gate.
   * **What the evidence records.** `row_scale_ratio` and its std.
3. The fit's error is reported about the first camera's x, y and z axes as roll, pitch
   and yaw, in the check's convention (`rotvec(R_candidate R_estimate^T)`). Each axis
   has a block-jackknife std over frames and a control: the candidate is turned
   0.2 deg about the axis and the estimate must follow. The std is the spread within
   the frames analysed. On Hilti, other parts of the same recording move a side pair's
   reading by about 1.5 times its std. That cannot change a verdict: an axis is judged
   only with a std of at most 0.1 deg, so its tolerance is always the 0.5 deg floor
   (3 x 0.1 < 0.5).

The translation is not judged, and `calibrex estimate` does not export the pair. The
evidence is a `slac.stereo_rotation/v0.1` artifact.

**Unsynchronised cameras.** When an IMU is connected to the first camera in the
candidate tree, its gyro gives the rig's rotation at every pair.

* **Pairing.** Each image is paired with the other camera's nearest image within
  30 ms.
* **What a gap does.** A pair stamped `g` apart, while the rig turns at `omega`, sees
  the relative rotation turned by `omega (g + t)`, where `t` is the cameras' clock
  offset.
* **The fit.** Each pair is rectified for the turn over its stamped gap. The rotation
  error and `t` are then fitted together.
* **The report.** The clock offset is reported, not judged, as the pair's `time_offset`
  with its jackknife std. The rotation axes are judged as before.

On a hardware-synchronised bag with a gyro, it measures the offset as about zero.

On Hilti, `tools/stereo_timing_injection.py` makes timing errors of known size from the
synchronised bags (48 pairs each):

| scenario | `exp01` | `exp21` |
| --- | --- | --- |
| synchronised | offset −0.04 ± 0.15 ms, `pass` | offset +0.14 ± 0.11 ms, `pass` |
| right camera's stamps 5 ms late (true offset −5 ms) | −4.87 ± 0.22 ms, `pass` | −4.93 ± 0.16 ms, `pass` |
| right image one 40 Hz frame (25 ms) later, stamped so | −0.4 ± 1.5 ms, `pass` | +0.5 ± 1.2 ms, `pass` |

* **A 25 ms gap costs precision.** With the gap, the rotation's jackknife std grows to
  0.07 to 0.08 deg about the vertical axis, from 0.01 to 0.03 deg. The readings move by
  up to 0.12 deg from the synchronised ones, within 1.5 std.
* **Without the gyro, the same pairs fail to observe that axis.** On `exp01`, turning at
  up to 85 deg/s, the vertical axis goes unobserved and the result is `warn`. The
  injected 25 ms pairs are rectified for each pair's own turn for this reason: at
  85 deg/s the turn moves rows beyond the matcher's search.
* **Without a gyro, unsynchronised images are skipped** as `missing_topic` (no two
  images within 2 ms).

On Hilti 2022's alphasense cam0 and cam1 (equidistant, Kalibr camchain, 48 pairs):

```bash
calibrex check exp01_head.bag --tf calib_3_cam0-1-camchain-imucam.yaml --pairs camera-camera
```

| recording | camchain | roll / pitch / yaw error (deg) | verdict |
| --- | --- | --- | --- |
| `exp01` | the dataset's | +0.054 / +0.051 / +0.005 | `pass` |
| `exp01` | cam1 turned 1 deg about cam0's y | +0.048 / +1.010 / +0.008 | `fail` (pitch) |
| `exp21` | the dataset's | −0.121 / −0.030 / −0.015 | `pass` |
| `exp21` | cam1 turned 1 deg about cam0's y | −0.098 / +0.895 / −0.030 | `warn` (pitch) |

* **All three axes are observed** on every run: jackknife std 0.002 to 0.06 deg, and
  control responses 0.69 to 1.12.
* **The turn about the vertical axis is the weakest.** Here that axis is pitch, about
  cam0's y. On `exp21` the 1 deg turn reads 0.895 deg, just short of the 1.0 deg that
  fails at the default 0.5 deg floor.
* **The floor sets what the check calls drift.** The dataset camchain's own errors
  (roll: −0.12 deg on `exp21`, +0.05 deg on `exp01`) are far below the default floor.
  They are the per-recording rotation between the cameras measured in
  [Hilti fisheye stereo falsification](../benchmarks/hilti_fisheye_stereo_falsification.md#the-vertical-offset-the-cameras-relative-pitch-different-per-recording).
  With `--rotation-floor-deg 0.1`, `exp21`'s roll would read `warn` and `exp01`'s would
  still pass. The floor is a policy choice.
* **Run time** is under a minute per pair on these recordings (40 to 50 s for
  cam0–cam1). It was 1.5 to 6 minutes before the patch matcher was vectorised.
* **The other alphasense cameras** (cam2 to cam4) are not in this camchain, so their
  pairs are skipped as `frame_not_in_tree`. Their own camchains bring them in (below).

**All five alphasense cameras.** Hilti publishes a camchain per camera: cam0 and cam1
look forward, cam2 down, and cam3 and cam4 to either side. Giving all four files with
`--tf`, plus `lidar_calibration.yaml`, plans 10 camera pairs and 5 `camera-imu` pairs:

```bash
calibrex check exp21_head.bag --pairs camera-camera,camera-imu \
    --tf calib_3_cam0-1-camchain-imucam.yaml --tf calib_3_cam2-camchain-imucam.yaml \
    --tf calib_3_cam3-camchain-imucam.yaml --tf calib_3_cam4-camchain-imucam.yaml \
    --tf lidar_calibration.yaml
```

| pair | shared view | `exp01` | `exp21` |
| --- | --- | --- | --- |
| cam0–cam1 | 94% | `pass` (roll, pitch, yaw) | `pass` (roll, pitch, yaw) |
| cam0–cam2 | 14% | `inconclusive` | `pass` (yaw) |
| cam0–cam3 | 30% | `pass` (roll, pitch, yaw) | `pass` (pitch, yaw) |
| cam0–cam4 | 34% | `pass` (roll, yaw) | `pass` (roll, yaw) |
| cam1–cam2 | 16% | `inconclusive` | `pass` (roll, yaw) |
| cam1–cam3 | 33% | `pass` (roll, pitch, yaw) | `pass` (roll, pitch, yaw) |
| cam1–cam4 | 31% | `pass` (roll, pitch, yaw) | `pass` (roll, yaw) |
| cam2–cam3 | 12% | `inconclusive` | `inconclusive` |
| cam2–cam4 | 12% | `inconclusive` | `inconclusive` |
| cam3–cam4 | 0% | skipped, `no_shared_view` | skipped, `no_shared_view` |

The shared view is the share of the first camera's view the second also sees, under the
candidate, at 10 m. Judged axes are in brackets.

With the re-centred rectification and the scale term (2026-10-14), 29 camera-pair axes
are judged on the two recordings, against 27 originally. The side pairs' pitch is
what changed:

* **The re-centring measured the side pairs' pitch.** A linear fit about the candidate
  had attenuated it. It then read cam3's pitch about 0.38 deg off on both recordings.
  It also showed cam0–cam4 and cam1–cam4 disagreeing by about 0.5 deg: `exp01`
  cam0–cam4 `warn` at −0.56 deg, cam1–cam4 at −0.02 deg.
* **That disagreement was a vertical scale mismatch read as a turn, not a camera off**
  ([benchmark](../benchmarks/hilti_fisheye_stereo_falsification.md#the-vertical-scale-of-side-pairs-2026-10-14)).
  * Refitted with a scale term, cam1–cam4's pitch std grows from 0.06 to 0.47 deg:
    the two are degenerate for that pair.
  * On a synthetic pair 60 deg apart, a 0.5% fy error reads as −0.66 deg of pitch.
* **With the scale term and its prior:**
  * cam0–cam4's `exp01` pitch fails its control (response 1.72) and is unjudged. The
    `warn` is gone.
  * cam1–cam4 reads −0.10 ± 0.19 deg, of which 0.18 deg is the scale.
  * cam3's pitch reads +0.24 ± 0.06 and +0.32 ± 0.10 deg on `exp01` (cam0–cam3,
    cam1–cam3) and +0.24 ± 0.19 deg on `exp21`.
  * A 1 deg turn of cam3 still fails both cam3 pairs.

* **Only cam0–cam1 is a dependable stereo pair.**
  * Every other pair shares 12 to 34% of its view, at the edges of both fisheye images.
  * There the gates leave many axes unjudged, and the control responses scatter from
    0.25 to 2.9.
  * Which axes are judged changes between the two recordings.
* **Where an axis is judged on both recordings, the readings stay well below the 0.5 deg
  floor, but not within their own std.** cam1–cam3's roll reads −0.10 deg on `exp01`
  and +0.21 deg on `exp21`, about six times the jackknife std. Two effects explain it
  ([split-half test](../benchmarks/hilti_fisheye_stereo_falsification.md#the-other-camera-pairs-within-and-between-recordings-2026-10-13)):
  * **cam1 itself turned.** cam0–cam1's roll changed by 0.18 deg between the
    recordings. That alone predicts +0.18 deg of cam1–cam3's change. It is not a bias
    at the image edges.
  * **The std is the spread within the frames analysed.** On another part of the same
    recording, a side pair's reading moves by about 1.5 times its std, by up to
    0.19 deg on a judged axis.
* **`camera-imu` judges every camera against the IMU.**
  * All ten runs pass, except `exp21` cam1 at `warn` (pitch +0.51 deg against a
    0.5 deg tolerance). cam0 reads +0.49 deg on the same recording.
  * Its clock offsets, 1.5 to 2.0 ms across cameras and recordings, agree in size and
    sign with Kalibr's `timeshift_cam_imu` in the same camchains (1.7 to 1.9 ms; both
    use `t_imu = t_cam + dt`), an independent measurement:

| camera | offset, `exp01` (ms) | offset, `exp21` (ms) | Kalibr (ms) |
| --- | --- | --- | --- |
| cam0 | +1.78 ± 0.38 | +1.97 ± 0.09 | +1.91 |
| cam1 | +1.87 ± 0.13 | +1.92 ± 0.10 | +1.90 |
| cam2 | +1.81 ± 0.26 | +1.51 ± 0.29 | +1.94 |
| cam3 | +1.68 ± 0.37 | +1.62 ± 0.13 | +1.81 |
| cam4 | +1.62 ± 0.10 | +1.66 ± 0.13 | +1.71 |

The run takes about 9 minutes per recording on a shared 4-core machine (568 s on
`exp01`, 543 s on `exp21`). The pairs' run times sum to 530 and 481 s, against 1132
and 1026 s before the patch matcher and the camera's pure-rotation RANSAC were
vectorised and the IMU was read once per run. Every pair's errors and stds are the
same to 1e-11 deg.

## Vehicle pairs are opt-in

`lidar-vehicle`, `imu-vehicle`, `ins-lidar` and `lidar-wheel_odometry` rest on
ground-vehicle motion (`ins-lidar` needs only an INS, but is grouped with them).
A `base_link` frame alone does not say the rig is a ground vehicle (on a
hand-held rig it is just the IMU body frame), so `lidar-vehicle`, `imu-vehicle`
and `lidar-wheel_odometry` are skipped with `no_vehicle_frame` unless you pass
`--vehicle-frame <frame>`. If that frame is not in the tree the pairs are
skipped with `frame_not_in_tree`. The artifact records `vehicle_frame` (absent
when not given).

## Clock offsets beyond the search

<div class="cx-visual"><video controls muted playsinline preload="none" poster="../../assets/clock_offset_video/poster.jpg" aria-label="Clock offsets in 30 seconds: the turn rates of a LiDAR and an IMU do not line up, sliding one by 810 ms aligns them, roll, pitch, yaw and y still pass while x and z are not judged, and an IMU that reads about 1 for gravity is recognized as recording g"><source src="../../assets/clock_offset_video/calibrex-0.7.4-en.mp4" type="video/mp4"></video></div>

<p class="cx-caption">30 seconds, silent, on real recordings: RTK-SLAM Dataset (CC BY 4.0), its IMU stamps moved by
800 ms on purpose (run with 0.7.3), and FAST-LIVO (a 0.7.4 build). Later versions convert an IMU in g by themselves.
Japanese: <a href="../../assets/clock_offset_video/calibrex-0.7.4-ja.mp4">日本語版</a>.
<a href="../../assets/clock_offset_video/provenance.json">Provenance</a>.</p>

The rotation estimators fit the clock offset within a narrow range around zero: ±100 ms for
`imu-lidar` and `camera-imu`, ±200 ms for `ins-lidar`. When the true offset lies further out,
such a fit can settle on a wrong value, with a small std and a mounting up to 180 deg off.

`check` therefore first compares the two sensors' angular rates at every offset within ±1 s
(`offset_scan` in the evidence). When the best one is past half of the range, the fit searches
the same width around it instead of around zero (`search_centre_s`).

| The scan's best offset | `time_offset` | Axes |
| --- | --- | --- |
| within the range | as fitted | judged |
| beyond the range, up to ±1 s | as fitted; its note asks you to check the time synchronization | judged at that offset |
| cannot tell | `unobservable`, the note says why | x, y, z unjudged; roll, pitch, yaw too when the candidate offsets give mountings over 1 deg apart |

"Cannot tell" has three causes:

- **Another offset fits about as well**: under 2 sigmas between the best offset and the best one
  a range's width away, over 5 s blocks. Record longer, with more turns that do not repeat.
- **The rates agree best beyond ±1 s.** A coarser scan looks as far as ±5 s, where the recording
  is long enough.
- **Even the best offset explains less than half of the motion** (`explained_share`), and it is
  not near zero. The true one may lie further out, or the sensors did not record the same motion.
  LiDAR odometry can also be too noisy, as on a walking robot. So before it gives up for this
  reason, `imu-lidar` corrects the sweeps with the gyro at that offset, runs the odometry once more
  and scans again. The offset is taken if it stays the same and now explains at least 60 %.

`gnss-imu` and `camera-focal` reuse these estimates, so they are skipped when the scan cannot tell.

**Limit:** an offset beyond ±5 s can still be missed when the motion repeats, such as steady
walking. `gnss-lidar` and `radar-imu` have no such scan; in simulation neither reported a far
offset as estimated. When `gnss-lidar`'s offset stops at the edge of its ±200 ms search, x, y and
z are left unjudged.

[How often it is right, simulated and on real recordings](../benchmarks/clock_offset_search.md).

## Phase C1: vehicle pairs

| Pair | Needs in the bag | Estimator | Compared transform | Judged axes |
| --- | --- | --- | --- | --- |
| `lidar-vehicle` | a `PointCloud2` LiDAR | `slac.vehicle_frame_rotation` on LiDAR odometry (non-holonomic motion) | `T_vehicle_lidar` (planner `T_lidar_vehicle` inverted) | roll, pitch, yaw |
| `imu-vehicle` | an IMU in frame F and an `ins` Odometry/Twist topic expressed in F | same solver on the INS's own body-frame velocity and angular rate | `T_vehicle_imu` | roll, pitch, yaw |
| `ins-lidar` | an `ins` `nav_msgs/Odometry` (pose) and a `PointCloud2` LiDAR | trajectory hand-eye `slac.ins_lidar_hand_eye` | `T_ins_lidar` | roll, pitch, yaw, x, y (z only with a prior: unchecked) |
| `lidar-wheel_odometry` | a `PointCloud2` LiDAR and a `wheel` Odometry/Twist topic | `slac.lidar_wheel_odometry` (speed `linear.x`, yaw rate `angular.z`) | `T_wheel_lidar` | roll, pitch, yaw (lever, speed scale and clock offset are in the evidence, not judged) |

* **LiDAR odometry** is the one the KITTI runners use (`scan_to_scan_odometry`,
  default options, sweeps registered as rigid snapshots). A per-point time field
  is neither needed nor used, so KITTI-style clouds work; the three LiDAR pairs
  share one odometry pass per run. A silence of more than 1 s in the stream
  starts an independent segment: odometry is not chained across it, motions and
  blocks never span it. This is how several recordings in one bag are pooled.
* **`lidar-wheel_odometry` compares means over the same interval.** Each LiDAR
  motion is set against the wheels' mean speed and yaw rate over that interval,
  not their interpolated value at its middle. Wheel noise is smallest halfway
  between two samples, which drew the clock offset there.
  The offset is searched within ±300 ms. A coarse ±1 s scan of the yaw rate looks
  further: when the best match lies outside the search, or the offset stops at its
  edge, the offset is `unobservable` and roll and pitch are left unjudged. A short
  recording may not tell, and the note then says so: record longer, with more turns.
* **`imu-vehicle` does not use the raw IMU.** A gyro and accelerometer carry no
  velocity; the estimator needs the INS's body-frame velocity and rate. It reads
  them from the `ins` topic's twist (Odometry twist is in `child_frame_id`), and
  the topic must map to the same frame as the IMU, otherwise the pair is skipped
  (`unsupported_sensor`; no INS topic at all is `missing_topic`).
* **`ins-lidar`** takes the pose track of an `ins` `nav_msgs/Odometry`; a twist
  cannot supply it (`unsupported_sensor`).
* An axis the drive does not constrain, or whose held-out known-bad control was
  not detected, is listed as unchecked and the pair is `partial`; a prior-only
  axis is unchecked as well. Every estimate is independent of the candidate, so
  the estimator artifacts are cached.
* The verdict rule is unchanged (`check/verdict.py`).

### Converting a KITTI raw drive

```bash
calibrex convert kitti-raw 2011_09_26_drive_0022_sync --calib-dir 2011_09_26 --output kitti_0022_bag
calibrex check kitti_0022_bag --vehicle-frame base_link --topic-kind /oxts/twist=wheel \
  --pairs lidar-vehicle,imu-vehicle,ins-lidar,lidar-wheel_odometry --output check.json
```

Several drives of one calibration may be given; they share one bag, with the
minutes between them as stream gaps. Topics and frames:

| Topic | Type | Frame | Content |
| --- | --- | --- | --- |
| `/velodyne_points` | `PointCloud2` | `velo_link` | x, y, z, intensity (float32). **No per-point time field**: KITTI raw has none and none is invented, so `imu-lidar` runs on rigid scans (no deskew; see "Clouds without per-point time") |
| `/oxts/imu` | `Imu` | `imu_link` | OXTS body-frame `wx..wz`, `ax..az`; no orientation |
| `/oxts/fix` | `NavSatFix` | `imu_link` | OXTS lat/lon/alt. KITTI's GNSS solution is at the OXTS unit; the antenna lever arm is not published |
| `/oxts/odometry` | `Odometry` | `odom` to `imu_link` | the INS pose as in `kitti_oxts_pose_world_imu` (Mercator, origin at each drive's first packet) and, in the twist, the **body-frame** velocity and rate |
| `/oxts/twist` | `TwistStamped` | `base_link` | the same body-frame velocity and rate, as a wheel-odometry **proxy** (KITTI has no wheel odometry). By name it reads as an INS topic, so declare it with `--topic-kind /oxts/twist=wheel` |
| `/tf_static` (transient local) | `TFMessage` | | `base_link` to `imu_link` (identity); `imu_link` to `velo_link` = inverse of `calib_imu_to_velo.txt` |

`--camera image_02` (any `image_NN`) also writes that camera, so `camera-lidar` can be
checked against the vendor calibration:

| Topic | Type | Frame | Content |
| --- | --- | --- | --- |
| `/camera/image_raw` | `Image` | `cam2_optical` | the rectified image as `mono8` luminance, stamped with `image_02/timestamps.txt` |
| `/camera/camera_info` | `CameraInfo` | `cam2_optical` | pinhole `K` from `P_rect_02`, no distortion (the images are rectified); one per image |
| `/tf_static` | | | adds `imu_link` to `cam2_optical` = `T_imu_velo * inv(T_cam2_velo)`, with `T_cam2_velo = [I \| K^-1 P[:,3]] R_rect_00 [R \| T]` of `calib_velo_to_cam.txt` and `calib_cam_to_cam.txt` |

OpenCV decodes the PNGs when installed; otherwise the standard-library decoder is used (slow).

KITTI's `vf, vl, vu` and `wf, wl, wu` are level-frame quantities
(level = `Ry(pitch) Rx(roll)` body); the converter rotates them back with each
packet's roll and pitch (`oxts_body_frame_motion`, the same function the KITTI
runners use) before declaring them in `imu_link`/`base_link`.

**`base_link` is defined as the OXTS/IMU frame**, KITTI's own convention (its
calibration files give sensors relative to the OXTS unit and no vehicle frame is
published). The vehicle pairs therefore report how far the sensor is from the
OXTS frame taken as the vehicle; the OXTS unit itself sits about 1 deg in roll
and 0.5 deg in pitch off the motion-defined vehicle frame
([KITTI LiDAR-vehicle](../benchmarks/kitti_lidar_vehicle.md)), so a candidate
with that definition is expected to sit near the pitch tolerance. The bag has a
`calibrex_conversion.json` sidecar (source drives and digests, command,
generator version and commit, frame and topic definitions). The db3 and
`metadata.yaml` follow the rosbag2 sqlite3 layout and are read back by
calibrex; they have not been opened with a ROS 2 install.

### Converting KITTI-360 perspective data

The `kitti-360` converter accepts the official split layout under one dataset
root: `calibration/`, `data_2d_raw/SEQUENCE/image_00/` (and optionally
`image_01/`), `data_3d_raw/SEQUENCE/velodyne_points/`, and
`data_poses/SEQUENCE/poses.txt`. Use `data_rect/` images and each stream's
original `timestamps.txt`; for `image_01`, `image_00/timestamps.txt` is also
needed to timestamp the published poses.

```bash
calibrex convert kitti-360 KITTI360_ROOT \
  --sequence 2013_05_28_drive_0000_sync --camera image_00 \
  --start-frame 0 --max-frames 600 --velodyne-time azimuth \
  --scan-period 0.1 --output kitti360_0000_bag
```

`--camera` supports the two perspective cameras, `image_00` (default) and
`image_01`. `--start-frame` is inclusive, and `--max-frames` is the numeric
frame window's length. It does not rename or renumber frames, and is not a
duration guarantee: 600 frames are only nominally 60 seconds. Missing images
and scans remain independent streams, with their actual frame IDs recorded.
Write the output outside the input dataset and calibration directories.
The selected-camera rectification and intrinsic-only projection follow the
[official perspective camera helper](https://github.com/autonomousvision/kitti360Scripts/blob/master/kitti360scripts/helpers/project.py).

| Topic | Content |
| --- | --- |
| `/camera/image_raw`, `/camera/camera_info` | Rectified `mono8` images and pinhole intrinsics in `cam0_optical` or `cam1_optical`. The physical stereo baseline is represented once in TF; CameraInfo uses `[K \| 0]`. |
| `/velodyne_points` | Original XYZ/intensity in `velo_link`, with float32 `time` offsets by default. The declared clockwise azimuth model is `-atan2(y,x)/(2*pi)*scan_period`, relative to a forward-facing mid-sweep header stamp. KITTI-360 does not provide measured per-point firing times. `--velodyne-time none` omits this field. |
| `/kitti360/odometry` | Published sparse `T_world_pose` rows in `kitti360_world`, child `imu_link`, stamped at the matching original image_00 frame ID. Translation and rotation finite differences supply approximate body-frame interval-average twists; their time spans are recorded. A singleton has zero twist with unknown uncertainty. |
| `/tf_static` | Transient-local `base_link -> imu_link` identity (the GPS/IMU pose frame), and `imu_link -> velo_link` and selected rectified camera from the official calibration chain. |

No pose interpolation, fabricated IMU packets, or scan motion compensation
is applied by the converter. The published poses are image/LiDAR/OXTS-aided
estimates, so they are **not independent INS evidence**. Sparse pose gaps can
make the finite-difference motion approximation poor. Twist covariance is
marked with a large unknown variance; the current camera-LiDAR motion loader
does not use that covariance to reject sparse intervals. Inspect the recorded
intervals before using this motion model for deskewing.

The `calibrex_conversion.json` sidecar records every consumed file's SHA-256,
the source sequence and selected IDs, the camera transform, time-model
assumptions, command, version and commit. Conversion is staged: invalid image
sizes, malformed scans, missing timestamps, and invalid poses/calibrations
leave a previous output bag untouched. `--overwrite` replaces only an
existing bag identified by `metadata.yaml`, or an empty output directory.

**Development status.** Synthetic split-layout fixtures named `0000` and `0002`
exercise both cameras, dropped scans, sparse poses, time fields, the bag reader,
and provenance. The official host is still blocked in the managed development
environment (HTTP 403), so real-data conversion on spent `0000`/`0002` and ROS 2
playback remain unverified. This command is not evidence for a camera-LiDAR
SOTA claim. No unread KITTI-360 sequence has been converted or used to choose
thresholds; the access investigation is [PR #235](https://github.com/rsasaki0109/Calibrex/pull/235).

### Converting an Argoverse 2 sensor log

The `av2` converter reads one log directory of the Argoverse 2 sensor dataset:
`calibration/`, `city_SE3_egovehicle.feather`, `sensors/lidar/*.feather` and
`sensors/cameras/CAMERA/*.jpg`. Feather files need `pyarrow`, and JPEG decoding
needs Pillow. Install both with `pip install 'calibrex[av2]'`.

```bash
calibrex convert av2 av2/sensor/val/LOG_ID --camera ring_front_center \
  --lidar up_lidar --output av2_bag
```

| Topic | Content |
| --- | --- |
| `/camera/image_raw`, `/camera/camera_info` | `mono8` images and the per-log pinhole intrinsics in `CAMERA_optical`, with zero distortion. The official `av2-api` projects with `K` alone, so the images are treated as undistorted. The source `k1..k3` are recorded in the sidecar only. With `--image-format jpeg`, the source JPEG files are written unchanged as `sensor_msgs/CompressedImage` on `/camera/image_raw/compressed` instead, about a fifth of the size (219 MB instead of 1.14 GB on one validation log). |
| `/velodyne_points` | One LiDAR's points (`laser_number` 0–31 for `up_lidar`, 32–63 for the upside-down `down_lidar`), moved from the distributed ego frame back into that sensor's frame. By default each sweep is a snapshot at its timestamp, with no `time` field, as `av2-api` moves a whole sweep with one ego pose. `--point-time offset_ns` keeps each point's offset as a `time` field, for comparison only. |
| `/av2/odometry` | `city_SE3_egovehicle` in `av2_city`, child `imu_link`. The body twist is a finite difference over the poses about 0.05 s either side. |
| `/tf_static` | `base_link -> imu_link` identity (the egovehicle frame), and `imu_link -> velo_link` and `imu_link -> CAMERA_optical` from `egovehicle_SE3_sensor.feather`. |

The sensor frame matters. `calibrex check` recovers LiDAR beams from each
point's elevation, which a merged ego-frame cloud does not preserve: the ego
origin is about 1.6 m below the sensors, and two LiDARs are mixed. On one
validation log, the ego-frame cloud gave 113 apparent beams, and no rotation
axis passed its held-out control. The `up_lidar` cloud in its own frame passed
all three. `--start-s` and `--max-seconds` select a time window, in seconds
from the first sweep. The sidecar records every consumed file's SHA-256, the
log ID and split, the LiDAR and lasers, both transforms and the time model.

**Development status.** Synthetic logs cover both LiDARs, the TF chain, both
point-time modes, the twist, windows and errors. One validation log
(`02678d04-cc9f-3148-9f95-1ba66347dff9`) was converted, and `calibrex check
--pairs camera-lidar` passed the vendor calibration with all three rotation
axes judged (±0.1°). A first development batch over 30 validation logs used
the distortion coefficients and per-point offsets. It flagged the vendor
calibration on 12 of 28 scored logs. Probes on four of them showed that both
choices changed verdicts. Reading `av2-api` then showed that its projection
uses neither, so the converter now follows `av2-api`. That log is development data. Argoverse 2 is the
[v4 candidate](../benchmarks/camera_lidar_v4_candidates.md), and this run is
not evidence for a claim.

### Phase C1 results on KITTI raw (development drives only)

Drives 0005, 0009, 0014, 0015, 0022 of 2011_09_26, converted to bags; candidate
= the vendor `calib_imu_to_velo` as `/tf_static`, `base_link` = OXTS frame.
Drives 0027 to 0059 were not used. Defaults (`k = 3`, floors 0.5 deg).
Entries are `|delta| / tolerance` in degrees; `[w]`/`[f]` mark warn/fail.

**Bag path against the KITTI-text path.** For `lidar-vehicle`, `imu-vehicle` and
`ins-lidar`, on all five single drives and on the five pooled in one bag, the
bag run reproduces the text CLI (`calibrex lidar-vehicle kitti`, `imu-vehicle
kitti`, `ins-lidar kitti`, same drives): rotation, every DoF value, every std
and every held-out control statistic differ by exactly 0 (bit-identical; the
INS pose is written as the quaternion the text path builds its matrix from, so
no round trip enters). `lidar-wheel` differs on purpose: the text wheel proxy
uses the level-frame `vf` and `wu`, the bag declares the body-frame speed and
yaw rate. Rotation differences: 0.031 deg (0005), 0.021 (0009), 0.009 (0022),
0.028 (0014), 0.024 (pooled), and 0.84 deg on 0015 where roll is unobservable
(std 2.9 deg) and so moves with any input change. With the text path run on
the body-frame proxy (`tools/compare_check_kitti_text.py --body-frame-wheel`) the
difference is exactly 0 on 0005, 0022 and 0015. These differences predate two
`check`-only settings, the 0.5 m/s speed gate and the interval mean of the
wheels, so `lidar-wheel` no longer reproduces the text path exactly.

**Verdicts** (tolerances 0.50 deg unless noted):

| Bag | `lidar-vehicle` | `imu-vehicle` | `ins-lidar` | `lidar-wheel_odometry` |
| --- | --- | --- | --- | --- |
| 5 drives pooled | pass, partial: pitch 0.50/0.50, yaw 0.31; roll unchecked | inconclusive | pass, partial: roll 0.11, pitch 0.06; yaw, x, y, z unchecked | pass, partial: pitch 0.49/0.50, yaw 0.31; roll unchecked |
| 0005 (15 s) | inconclusive | pass, partial: pitch 0.18; roll, yaw unchecked (yaw control not detected) | inconclusive | pass, partial: pitch 0.27, yaw 0.50/0.50 |
| 0009 (44 s) | pass, partial: yaw 0.26 | inconclusive | inconclusive | pass, partial: yaw 0.26 |
| 0014 | pass, partial: pitch 0.34, yaw 0.17 | pass, partial: pitch 0.47, yaw 0.05 | inconclusive | pass, partial: pitch 0.34, yaw 0.17 |
| 0015 | inconclusive | pass, partial: pitch 0.41 | inconclusive | pass, partial: yaw 0.30 |
| 0022 (~80 s) | pass, partial: pitch 0.45 | inconclusive | pass, partial: roll 0.14, pitch 0.08 | pass, partial: pitch 0.45 |

The overall verdict is `inconclusive` on every bag at baseline: no pair is
fully covered, and `imu-lidar` was `skipped` (`unsupported_sensor`, as expected
for a cloud without per-point time; today it is skipped for the 10 Hz OXTS IMU,
which the estimator's 20 Hz gyro-coverage rule cannot use). `imu-vehicle` is `inconclusive` whenever its
axes have std above 0.1 deg, which is most single drives. The pooled
`lidar-vehicle` pitch error (0.50 deg) is the known OXTS-versus-vehicle offset
of the `base_link = imu_link` definition, sitting on the tolerance; it is not a
conversion error.

**Known-bad candidates**, +1 and +3 deg yaw on `velo_link` (rotation about the
`imu_link` z axis, `tools/make_check_frames_perturbation.py`, passed with `--tf`):

| Bag | +1 deg | +3 deg |
| --- | --- | --- |
| pooled | `lidar-vehicle` fail (yaw 1.31 [f], pitch 0.51 [w]); `lidar-wheel` fail (yaw 1.31 [f]); **`ins-lidar` pass (yaw unchecked)**; overall fail | same with yaw 3.31 [f]; `ins-lidar` still pass |
| 0009 | `lidar-vehicle` and `lidar-wheel` fail (yaw 1.26 [f]) | yaw 3.26 [f] |
| 0014 | both fail (yaw 1.17 [f]) | yaw 3.17 [f] |
| 0005 | `lidar-wheel` fail (yaw 1.50 [f]); `lidar-vehicle` inconclusive | yaw 3.50 [f] |
| 0015 | `lidar-wheel` fail (yaw 1.30 [f]); `lidar-vehicle` inconclusive | yaw 3.29 [f] |
| **0022** | **no flip**: `lidar-vehicle` and `lidar-wheel` pass, partial (pitch only, yaw unchecked) | **no flip** |

`imu-vehicle` is unaffected by the LiDAR mount, as it should be. A flip needs
the yaw axis to be observable: on 0022 the drive is long but yaw is unchecked
(std 0.11 deg, above the 0.1 deg observability limit), so a 3 deg error passes
with `coverage: partial`. A `pass (partial)` verdict says nothing about the
unchecked axes, and `ins-lidar` never saw the yaw error on any bag because yaw
is unchecked there. These are limits of 15 to 80 s drives; the pooled
`lidar-vehicle` and `lidar-wheel` do see it.

**Runtime** (8-core shared machine; the numbers marked "alone" ran with nothing
else active). Drive 0022 alone, no cache: 116 s wall clock (LiDAR odometry
101 s for `lidar-vehicle`, `ins-lidar` 11 s, `lidar-wheel` 1 s, `imu-vehicle` 0 s),
peak 196 MB. Pooled five drives with two jobs in parallel: 389 s. The two known-bad
re-judgements of each bag: 3 s (cache). The odometry pass is shared by the three
LiDAR pairs; the KITTI text CLIs repeat it per command
(0022: 106 s + 110 s + 234 s + 362 s for the four CLIs).

## Verdicts (Phase B)

| Pair | Estimator | Compared transform | Judged axes |
| --- | --- | --- | --- |
| `imu-lidar` | `imu-lidar` rotation (gyro against LiDAR odometry) and, unless `--no-imu-lidar-translation`, lever arm (accelerometer) | `T_lidar_imu` (the planner's `T_imu_lidar` inverted) | roll, pitch, yaw, x, y, z |
| `lidar-lidar` | map registration, started at the candidate | `T_first_second` | roll, pitch, yaw, x, y, z |
| `camera-imu` | targetless camera rotation against the gyro | `T_cam_imu` | roll, pitch, yaw |
| `camera-lidar` | targetless edge alignment of image and LiDAR depth edges, started at the candidate | `T_camera_lidar` | roll, pitch, yaw (those whose held-out control is detected; x, y, z are never judged) |
| vehicle pairs | see [Phase C1](#phase-c1-vehicle-pairs) | | |

Per axis `i` the estimator reports an estimate, a standard deviation `std_i`
(the larger of its analytic and jackknife values; `camera-imu` also
[pools the jackknife over its three axes](../benchmarks/hilti_camera_imu.md#post-hoc-a-steadier-std)) and whether the axis is
`estimated` or `unobservable`. Only estimated axes are judged; the rest are
listed as `unchecked_axes` with the reason.

* `delta_i` is candidate minus estimate. For rotations it is the component of
  `rotvec(R_candidate R_estimate^T)` about the axes of the compared transform's
  parent frame, in degrees; this is the convention the estimators report `std`
  in. For translations it is the difference of the components, in metres.
* `tolerance_i = max(k * std_i, floor)`, with `k = --sigma-k` (3),
  rotation floor `--rotation-floor-deg` (0.5 deg) and translation floor
  `--translation-floor-m` (0.02 m). Each axis records which one dominated
  (`tolerance_source`).
* Axis: `pass` if `|delta_i| <= tolerance_i`, `fail` if `|delta_i| > 2 * tolerance_i`,
  otherwise `warn`.
* Pair: `fail` if any judged axis fails, else `warn` if any warns, else `pass`.
  `inconclusive` when no axis could be judged, the estimator did not solve, or
  it failed its own held-out check. The estimator's clock offset is reported
  (`time_offset`) but not judged.
* Overall: the worst pair verdict in the order `fail > warn > inconclusive > pass`.
  Skipped pairs do not count. If no pair ran the overall verdict is
  `inconclusive`, never a silent pass. The exit status is 1 when the overall
  verdict is at least `--fail-on` (default `fail`; `never` always exits 0). `--fail-on
  partial` also exits 1 on a `pass` that left axes unchecked (see Coverage).

The estimator is told nothing about the candidate except, for `lidar-lidar`, its
starting value (the solver is local, so a candidate outside its capture range
shows up as a failed held-out check, not as a large `delta`); for the other two
pairs the estimate is independent of the candidate. The estimator's own
`reference` fields carry the candidate, so each evidence artifact also holds its
`error_to_reference`.

### Coverage

A pair is `partial` when any rotation axis, or any translation axis the
estimator attempted, is unchecked: because it is unobservable, or because the
estimator's own known-bad control on that axis was not detected on held-out data
(`control_not_detected`; the estimate is then not trusted as a yardstick). The
table prints `pass (partial: roll only)`, the pair record carries
`coverage: partial`, and the summary counts `partial_pairs`. A run whose pairs
all pass but some are partial keeps the overall verdict `pass`, and the CLI
prints a warning; a `pass` covers only the judged axes.

For an unchecked rotation axis of `camera-imu` or `imu-lidar`, the next steps say whether
other motion would help. An error about one axis does not show in rotation about that axis,
only about the other two, so check reads the IMU and reports the RMS rotation rate about
each axis of the frame the errors are given in:

- if the rig hardly rotated about the other two axes (both under 5 deg/s RMS, a
  heuristic), it names the rotation to add;
- if it did, it says that motion is not what is missing and that another recording of the
  same length is not expected to help. A longer one may narrow the axis, but
  [may not be enough](../benchmarks/grand_tour_imu_lidar.md#does-a-longer-recording-help).
  TUM-VI's corridor4 is such a case: pitch is unchecked at
  34 and 27 deg/s about x and z, about what room1 has (42 and 26) with every axis judged.

With the default `--fail-on fail` such a run exits 0. In CI, or wherever nobody reads
the warning, use `--fail-on partial`. It exits 1 on a partial pass and on anything
`inconclusive` or worse, so an axis the bag could not judge is never silently passed.
On TUM-VI's corridors, a T_cam_imu 2 deg wrong in pitch passed this way on 4 of 10
camera runs, because pitch was unchecked on those recordings
([audit](../benchmarks/hilti_camera_imu.md#result-camera-imu-check-honesty-supported-detection-refuted)).
The price: a correct calibration on such a recording also exits 1, because the bag
cannot vouch for that axis.

### What error could this bag detect?

Every judged axis records a detection-power self-test that re-solves nothing.
If the candidate were wrong by a further `e` on that axis, either sign, the
error would be `delta_i + e`; it is flagged (beyond tolerance) for both signs
exactly when `e > tolerance_i + |delta_i|`. That bound is recorded as
`detectable_error` (degrees or metres), and for rotation axes
`detects_perturbation` says whether a `--detection-probe-deg` (1) error would
have been flagged. A bag whose axes carry `detectable_error` of 0.8 deg catches
1 deg errors; one with 2 deg cannot, and a `pass` from it only means "no
error larger than that was seen".

### Estimator cache

The `imu-lidar` and `camera-imu` estimates do not depend on the candidate: the
candidate is only compared with the estimate afterwards. `calibrex check`
therefore caches each estimator's artifact in `--cache-dir` (default
`$XDG_CACHE_HOME/calibrex/check`, i.e. `~/.cache/calibrex/check`) under a key of

* the bag digest (the one recorded in the check artifact),
* the estimator (`imu_lidar_rotation`, `imu_lidar_translation`,
  `camera_imu_rotation`),
* every estimator option: topics, per-point time field, acceleration unit,
  `--max-duration-s`, camera intrinsics, and all solver / windowing options, and
* the calibrex version, plus the git revision (and a digest of uncommitted
  changes) when it runs from a source checkout.

Changing any of these misses the cache. The lever-arm artifact is keyed on the
same ingredients plus its own options (it is solved from the cached rotation).
Re-checking a bag against another candidate, or with other `--sigma-k` or floor
values, then costs seconds: a hit rewrites only the candidate-dependent
`reference_value` / `error_to_reference` of the cached artifact for the current
candidate, so the evidence artifact still describes this check. A hit is flagged
in the check artifact (`pairs[].evidence_from_cache`, `evidence[].from_cache`),
and `runtime_s` is then the lookup, not the estimator. `lidar-lidar` starts its
solver at the candidate, so its result is not candidate-independent and is not
cached. `gnss-lidar` is cached the same way (the fit uses the candidate only as
the reference it is compared with afterwards; the key holds the NavSatFix topic,
the GNSS filter settings, the per-point time field, the span and all windowing
and solver options, and a hit rebases the reference fields). `gnss-imu` is a
cheap composition of the run's own results and is recomputed each time.
`--no-cache` recomputes everything and writes nothing; `calibrex check`
never deletes cache entries (remove the directory to clear it).

### Runtime controls

`calibrex check` reports progress on stderr: the pair (`pair i/N`), the stage, scans
processed / total with elapsed time and an ETA when the total is known, and
`[cache hit]` when an estimate was reused. On a terminal it is one updating line; when
stderr is redirected or with `--json` it is one line per event. `--quiet` turns it off.
The result on stdout is unchanged; the verdict column is coloured only on a terminal
with `NO_COLOR` unset.

`--gnss-max-duration-s S` sets the span for `gnss-lidar` (and so the GNSS input
of `gnss-imu`) separately from `--max-duration-s`: the antenna lever arm needs
minutes of RTK-fixed windows, `imu-lidar` a couple of minutes (see Phase C2).
When a lever-arm axis (the translation of `imu-lidar` or `gnss-lidar`) is
unobservable, `next steps` says which rotation the recording lacked and how
much more of the same motion would reach the bound (the same text is stored as
`unchecked_axes[].excitation`); see
[what makes a lever arm observable](../concepts/translation_observability.md).
`--pairs a,b` restricts pairs; `--camera TOPIC` restricts `camera-imu` to one
image topic (or camera frame); `--max-duration-s S` analyses the first `S`
seconds of each sensor stream (images, scans, IMU samples within that window;
the IMU is read 10 to 20 s further, for clock offsets, or in full when its clock does not
overlap that window);
`--scan-memory-mb MB` bounds the memory that keeps decoded LiDAR scans across
the estimator's passes (default 2048; `0` re-reads the bag every pass);
`--acceleration-unit` is `auto` by default: whether an IMU records m/s² or g (Livox
`livox_ros_driver2` writes g) is told from the gravity in its samples, for each IMU, and a
pair that converted g says so. An IMU that shows 1 g in neither unit is read as m/s², and
the pair says that this is assumed. Only the `imu-lidar` lever arm and `radar-imu`
use the unit. `mps2` or `g` states it for every IMU of the run. When the gravity then shows
the other unit, `imu-lidar` leaves x, y and z unjudged (the rotation comes from the gyro and
is still judged), `radar-imu` is `inconclusive`, and `next steps` names the option to pass.
Progress is printed to stderr.

LiDAR support: `PointCloud2` with a per-point time field. The field (`offset_time`,
`t`, `time`, `timestamp`, ...) and its meaning (offset in seconds, absolute
seconds as Hesai writes it, absolute nanoseconds as Livox writes it) are
detected from the first message by comparing its values with the header stamp. A
LiDAR without such a field runs as rigid scans in `imu-lidar`, `lidar-lidar` (reference
cloud) and `gnss-lidar` (see "Clouds without per-point time"): an undeskewed scan on a
moving platform is a biased yardstick, so the larger floors and the record's
`deskew: none` say so.

Every LiDAR pair also reads a Livox `CustomMsg` topic (`livox_ros_driver`,
`livox_ros_driver2`, `livox_interfaces`; ROS 1 bags too) when the LiDAR has no
`PointCloud2` topic. A `PointCloud2` is preferred when both are recorded. Its
`offset_time` (nanoseconds after `timebase`) is the per-point time, read as seconds
after the header stamp, as the Livox drivers and FAST-LIO stamp a scan at its start.
Points at the origin (no return) are dropped. Tests check that a `CustomMsg` carrying
the same points as a `PointCloud2` gives the same `camera-lidar` result and the same
LiDAR odometry. On real data, two FAST-LIVO recordings were checked with it (see
[FAST-LIVO `hku1` and `hku2`](#fast-livo-hku1-and-hku2-jpeg-camera-and-livox-custommsg)).

## Phase C2: GNSS pairs

| Pair | Needs in the bag | Estimator | Compared | Judged axes |
| --- | --- | --- | --- | --- |
| `gnss-lidar` | `NavSatFix` topic and a PointCloud2 LiDAR (per-point time deskews; without it, rigid scans) | windowed variable projection of GNSS positions against deskewed LiDAR odometry (`slac.gnss_lidar_lever_arm/v0.1`) | antenna position in the LiDAR frame (translation of `T_lidar_gnss`) | x, y, z |
| `gnss-imu` | the same, plus `imu-lidar` (rotation and lever arm) in the same run | composition of the three artifacts as `calibrex gnss-imu compose` does (`slac.gnss_imu_lever_arm/v0.1`) | antenna position in the IMU frame (translation of `T_imu_gnss`) | x, y, z |

The roll, pitch and yaw of both pairs are listed as **unchecked** with the reason
that an antenna has no defined orientation (the RTK-SLAM CAD offset is a point,
with identity rotation assumed). `gnss-imu` needs `gnss-lidar` and `imu-lidar`
selected and solved in the same run (it is skipped with `missing_dependency`
otherwise, also when either failed its held-out check), and it needs the
`imu-lidar` lever arm, so `--no-imu-lidar-translation` skips it.

**GNSS from the bag.** `calibrex.data.navsatfix_track` builds the estimator's
track from the `NavSatFix` topic; no `rtk.txt` is needed.

* *Time*: the header stamp. On RTK-SLAM it equals `rtk.txt`'s timestamp, and the
  LiDAR scans use the same clock, so no offset is applied. (The estimator also
  fits a clock offset; it is reported, not judged.)
* *Position*: latitude, longitude and the altitude **above the WGS84 ellipsoid**,
  which is what the ENU conversion uses (RTK-SLAM's `/gnss/fix` altitude equals
  `rtk.txt`'s `height` to the millimetre).
* *Quality*: `NavSatFix.status` cannot tell RTK-fixed from RTK-float. RTK-SLAM's
  driver publishes RTK-fixed as `0` and everything else (`rtk.txt` status 1 and
  2) as `-1`; a fix is usable when `status >= 0` **and** its 3-D standard
  deviation is at most 0.15 m, so ordinary single-point GPS is not mistaken for
  RTK.
* *Standard deviation*: `sqrt(trace(position_covariance))`, which reproduces
  `rtk.txt`'s `blt_std` exactly (ratio 1.0000, max difference 0). With
  `position_covariance_type` 0 (unknown) the covariance is not used: only
  `GBAS` (2) fixes are kept, with a 5 cm std, and the count is recorded.
* A bag with no usable fixes (KITTI `/oxts/fix` carries a 0.74 m covariance)
  makes the pair `skipped` (`unsupported_sensor`) with the counts in the reason.

**Candidate and caching.** The fit does not use the candidate (it is compared
afterwards), so it is cached; see the estimator cache above. The planner's
candidate is `T_gnss_lidar`; the estimate is its inverse's translation, which
for the RTK-SLAM calibration equals `rtk_slam_reference_lever_arm` exactly.

### Phase C2 results on RTK-SLAM

Rig: Livox MID360 on a hand-held pole, candidate = `calib.yaml` (CAD antenna
offset, MID360 manual IMU position), `--max-duration-s 120` for `imu-lidar`.
All four sequences were already spent for claims; these are validation runs. Only
the first minutes of each sequence have long RTK-fixed stretches (construction:
about 220 s, then 4 % fixed; stadtgarten seq1: 54 %, seq2: 40 %).

**Equivalence with the `rtk.txt` path.** The same windows, the same code, GNSS
from `/gnss/fix` against `rtk.txt` (`calibrex gnss-lidar rtk-slam --max-seconds`),
same scans (cut at the same seconds):

| Run | Windows | x | y | z | time offset |
| --- | ---: | --- | --- | --- | --- |
| stadtgarten_seq2, 600 s: `rtk.txt` | 29 | 4.937 cm ± 1.65 | -0.224 cm ± 0.41 | 3.945 cm ± 5.49 | -23.69 ms ± 8.7 |
| stadtgarten_seq2, 600 s: bag | 29 | 4.949 cm ± 1.61 | -0.227 cm ± 0.42 | 3.949 cm ± 5.51 | -23.80 ms ± 8.6 |
| construction_seq1, 240 s: `rtk.txt` | 17 | 4.087 cm ± 2.42 | 0.348 cm ± 1.46 | 7.522 cm ± 4.32 | 6.39 ms ± 21.6 |
| construction_seq1, 240 s: bag | 17 | 4.070 cm ± 2.43 | 0.337 cm ± 1.45 | 7.519 cm ± 4.33 | 6.41 ms ± 21.6 |

The estimates differ by at most 0.17 mm, 0.1 % to 2 % of their std. The ENU
positions of the common fixes agree to 0.3 mm rms in height (`rtk.txt` rounds
height to 1 mm) and exactly in the horizontal, and the stds are identical. The
only data difference: seq2's bag path drops 10 of 3541 fixes whose covariance
std exceeds 0.15 m although the driver reports them fixed (3531 used). The
policy status and the held-out residual (2.20 against 2.21 cm) agree as well.

**Verdicts against the CAD antenna offset** (`--gnss-max-duration-s` as stated):

| Bag, spans | `gnss-lidar` | `gnss-imu` | Estimator evidence |
| --- | --- | --- | --- |
| stadtgarten_seq2, `imu-lidar` 120 s, gnss 900 s (whole bag) | pass, partial: y 0.28 / 2.0 cm; x, z unchecked | pass, partial: y 0.73 / 2.9 cm; x, z unchecked | 37 windows; x 5.13 +/- 1.04 cm (just over the 1 cm bound), z 4.0 +/- 4.1 cm |
| stadtgarten_seq1, `imu-lidar` 120 s, gnss 600 s | **warn**, partial: x 2.15 / 2.0 cm; y, z unchecked | inconclusive (`no_judgeable_axes`) | 45 windows; x 5.55 +/- 0.64 cm; y 1.4 cm and z 1.3 cm std over the bound |
| construction_seq1, gnss 240 s | inconclusive (`no_judgeable_axes`) | not run | 17 windows; x std 2.4 cm |
| KITTI 0009 (`/oxts/fix`) | skipped (`unsupported_sensor`) | skipped (`missing_dependency`) | the OXTS covariance is 0.74 m (not RTK); the cloud's missing per-point time no longer matters, it would run as rigid scans |

On a candidate that is the dataset's own CAD calibration, `gnss-lidar` finds the
antenna **1.7 to 2.2 cm further out in x** on both sequences (seq1 5.55 cm,
seq2 5.13 cm, CAD 3.4 cm). The 2 cm translation floor sits right at that
discrepancy, so seq1 is a `warn`; the benchmark page already notes this as a
tension to resolve (the antenna phase centre is poorly defined by CAD). Read it
as the check not being able to separate a CAD rounding from a miscalibration at
2 cm, not as a miscalibrated rig. `gnss-imu` adds the `imu-lidar` lever arm's
uncertainty (x std 1.2 cm, y 1.8 cm on seq1, both over its bound), which is why
it judges only y on seq2 and nothing on seq1. Time offsets are reported, not
judged, and none is observable.

**Known-bad antenna offsets** (the CAD offset moved in a `--tf` copy of
`calib.yaml`; the estimates are re-used from the cache, 3 s per run):

| Perturbation | seq1 `gnss-lidar` | seq2 `gnss-lidar` / `gnss-imu` |
| --- | --- | --- |
| baseline | warn (x 2.15 cm [w]) | pass / pass (y only) |
| x +5 cm | warn (x 2.85 cm [w]) | **pass / pass, x unchecked** |
| x +15 cm | **fail** (x 12.9 cm [f]) | **pass / pass, x unchecked** |
| y +5 cm | not run (y is unchecked at baseline) | **fail** (y 5.3 cm [f]) / **warn** (y 4.3 cm [w]) |
| y +15 cm | not run | **fail** (15.3 cm) / **fail** (14.3 cm) |
| z +5 cm, z +15 cm | pass/warn unchanged: z unchecked | pass / pass: z unchecked |

The detectable error (tolerance + current delta, in the artifact as
`detectable_error`) is what the data can see: x 4.2 cm on seq1, y 2.3 cm
(`gnss-lidar`) or 3.7 cm (`gnss-imu`) on seq2. An axis the estimator leaves
unconstrained detects nothing: **z (std 1.3 to 4 cm) is never checked on these
bags, and x on seq2 sits just over the bound**, so a `pass (partial)` here says
nothing about them. The estimator's own 5 cm control is detected on every lever-arm axis
(delta chi-square 30 to 220; the 20 ms clock-offset control is not on seq2), but the check judges only axes whose reported std is
at most 1 cm.

**Runtime** (8-core shared machine, two jobs in parallel): `gnss-lidar` on
seq2's 900 s took 9.5 min and on seq1's 600 s 14 min (odometry runs only on the
RTK-fixed stretches; construction's 240 s took 5 min); `imu-lidar` 120 s with its lever arm took 21 to 27 min,
which is why the two pairs get separate spans. `gnss-imu` costs 0 s;
re-checking with another candidate costs 3 s.

Choosing the spans: the lever arm needs about 30 or more 10 s windows inside
RTK-fixed stretches, which on these sequences means 600 to 900 s of recording;
the first 240 s of construction (17 windows) are not enough for any axis.

## Phase D: closure, HTML report and the 1 degree demo

### Rig closure

Each pair is judged against the *candidate* on its own. Closure adds a
candidate-free test: the run's own estimates form a graph of frames, and every
loop of it must multiply to the identity.

- **Edges** are the per-pair estimates `T_parent_child` (rotation, and translation
  where the estimator reports it) with the estimator's per-axis std. Two methods
  estimating the same frame pair (lidar-vehicle and lidar-wheel_odometry both give
  `R_vehicle_lidar`) are parallel edges; lidar-vehicle, imu-vehicle and ins-lidar
  form a cycle through the vehicle, IMU and LiDAR frames.
- **Derived estimates are excluded.** `gnss-imu` is composed from this run's
  gnss-lidar and imu-lidar results, so it is not independent evidence. It is listed
  as `derived` in `closures.edges`. An estimate with no observed axis is `unusable`.
- **Loops** are a fundamental cycle basis of the remaining graph: a spanning forest,
  then one loop per other edge. The forest takes the best-observed estimates first
  (most axes observed, then the smallest std). Loops that share a member are
  correlated.
  - A loop is judged only on axes all its members observe, so the choice of forest
    decides what can be checked.
  - On Hilti's five cameras, a forest in pair order went through the IMU. Every loop
    then included two `camera-imu` estimates with unjudged pitch, and no loop could
    check the camera pairs' pitch.
- **Error and std.** The closure error is `rotvec` of the loop product in degrees
  (and the translation of the loop product in metres, only if every member estimates
  it), in the axes of the loop's first frame. The std is propagated to first order
  assuming independent members, which is optimistic when members share an input: the
  three vehicle pairs that use LiDAR motion read the same LiDAR odometry, and a loop
  with two of them carries a note saying so.
- **Verdict.** The rule of the pairs: `tolerance = max(sigma_k * std, floor)`, pass
  within 1x, fail beyond 2x. A closure axis is judged only if every member observes
  everything that enters it (an unobserved member axis with a first-order weight above
  0.05 makes the axis `unchecked`).
- **Overall verdict.** A failing loop raises `overall_verdict` to at least `warn`,
  never to `fail`. A closure contains no candidate: it says the estimators disagree
  with each other, which makes their verdicts less trustworthy, not that the candidate
  is wrong. A `warn` loop is reported but does not change the overall verdict.

The result is the optional `closures` field (`edges`, `loops` with members,
per-axis judgements, unchecked axes and notes, and the worst loop `verdict`).
Without a loop (fewer than two independent estimates sharing frames) it is empty.

On the pooled KITTI development bag (drives 0005, 0009, 0014, 0015, 0022) the one loop is
lidar-wheel_odometry against lidar-vehicle: pitch -0.0003 deg, yaw +0.004 deg, `pass`; roll is
unchecked because neither estimate observes it. That is small because both read the same LiDAR
odometry, so it is a weak test of the odometry itself. The cycle through imu-vehicle and
ins-lidar does not form: imu-vehicle is `inconclusive` on KITTI (its std is over the bound,
the 10 Hz INS velocities are noisy), hence `unusable`, and ins-lidar does not observe yaw. The
documented
[KITTI closure](../benchmarks/kitti_lidar_vehicle.md#ins-vehicle-calibrex-imu-vehicle-kitti)
(LiDAR-vehicle composed with KITTI's `calib_imu_to_velo` against INS-vehicle, within
(-0.03, -0.03, +0.09) deg) uses estimates `calibrex check` refuses to judge for the same
reason, so it stays a separate, benchmark-level statement.

On Hilti's all-camera runs, the forest now picks the camera pairs, so two or three
loops on each recording are camera-only:

| recording | judged loop axes | pitch checked in loops | verdict |
| --- | --- | --- | --- |
| `exp01` | 12 | 2 | `pass` |
| `exp21` | 10 | 4 | `pass` |

* **Through the IMU only (before), `exp01`.** The loops judged pitch once.
* **With the camera loops, before the scale term (2026-10-13).**
  * One loop, cam1–cam4–cam0–cam3, missed by −0.51 deg in pitch (`warn`).
  * That miss was the cam0–cam4 / cam1–cam4 disagreement, which the scale term since
    explained (camera-camera section).

### Which frame the errors point to

Closure asks whether the estimates agree with each other. Attribution asks something
else: when the pairs read rotation errors against the candidate, which single frame's
candidate explains them? A rig with five cameras and an IMU has 15 pairs but only six
frames. One camera knocked out of place shows up in every pair it belongs to, and
nowhere else.

- **Model.** Suppose only frame `f`'s candidate is off, by a small rotation `w` about
  `f`'s own axes and, where pairs estimate translation, a shift `u` along them. Then,
  to first order:
  - each pair with `f` as child reads rotation `R_parent_child w` and translation
    `R_parent_child u`;
  - each pair with `f` as parent reads rotation `-w` and translation
    `t_parent_child × w - u`: the parent's turn swings the child's origin on its lever
    arm, the candidate's `t_parent_child`;
  - every other pair reads zero.
- **Fit.** For every frame of each connected group of pairs, `w` (and `u` when the
  group has translation) is fitted by weighted least squares on the observed axes. Its
  chi-square is compared with the hypothesis that nothing is off. The pairs are the
  same independent estimates as closure: derived and inconclusive pairs and
  `camera-focal` are left out. A translation error is `t_candidate - t_estimate` along
  the parent's axes, as the verdicts read it.
- **Weights.** An axis's std counts at least as the floor over `sigma_k`: 0.5 / 3 =
  0.17 deg for rotation and 0.02 / 3 = 6.7 mm for translation by default. A pair is
  judged against `max(sigma_k std, floor)`, so attribution works at the verdicts'
  resolution. The floor also absorbs what the std leaves out: on Hilti, other parts of
  one recording move a camera pair's reading by about 1.5 times its std.
- **Directions the pairs barely see.** A direction of a frame's turn and shift that
  the pairs pin down worse than the floors (measured in floors, so degrees and metres
  compare) is not fitted, and an own axis lying mostly along such directions is
  reported as `null`. A frame no translation pair reaches has its shift `null` on
  every axis; without any translation pair in the group the shift is absent.
- **Status.** At significance 0.01:
  - `consistent`: nothing-off fits.
  - `attributed`: exactly one frame explains the errors. Its fit is acceptable, its
    move is significant, and no other acceptable frame comes within the critical value
    of one frame's move of its chi-square: 11.3 (3 dof) for a turn, 16.8 (6 dof) when
    the group observes translation.
  - `ambiguous`: several frames do. A frame seen by a single pair cannot be told from
    its partner.
  - `unexplained`: no single frame does. More than one candidate is off, or the
    estimates disagree.
- **What it cannot tell.** A bias shared by every pair through one frame reads as that
  frame turned (or moved). When all `camera-imu` pairs carry a common error, "the IMU's
  candidate" and "a bias of the camera-IMU estimator" look the same. A shift seen by a
  single translation pair cannot be told from its partner's.
- **Effect on verdicts.** None: the report is informational. It is the optional
  `rotation_attribution` field (`groups`, each with every frame's hypothesis: turn
  about and shift along its own axes, their stds, chi-square, dof, p-value; the field
  keeps its name for schema stability). The text and HTML reports show each group's
  status and summary, and the HTML table the best frame's turn and shift.

**On Hilti 2022** (the all-camera run above: 10 `camera-camera` and 5 `camera-imu`
pairs, six frames):

| recording | pairs used (axes) | nothing off | status | best single frame |
| --- | --- | --- | --- | --- |
| `exp01` | 10 (26) | χ² 19.4, p 0.82 | `consistent` | (cam2, the IMU and cam3 within 2 χ²) |
| `exp21` | 12 (25) | χ² 46.1, p 0.006 | `attributed` | the IMU, turned (+0.32 ± 0.18, +0.19 ± 0.09, +0.41 ± 0.08) deg: χ² 14.3 on 22 dof, p 0.89 |

* **`exp01`: consistent.** The errors fit a candidate with nothing off at the
  verdicts' resolution.
* **`exp21`: the IMU.** The `camera-imu` pairs read up to 0.5 deg (cam0 pitch
  +0.49, cam2 yaw −0.44, cam1 pitch +0.51 at `warn`). Seen through each camera's axes,
  one common turn of the IMU explains them all. The next best frame, cam1, is 23 χ²
  worse.
  * The pairs cannot tell the IMU's candidate from a bias shared by the
    camera-IMU estimates.
  * Fitted with all five cameras and finer windows, the IMU's turn about its z axis
    (vertical in use) is about 0.4 deg on both `exp01` and `exp21`. The other
    components move with the motion
    ([Hilti camera-IMU](../benchmarks/hilti_camera_imu.md#rig-and-motion-parts-on-exp01-and-exp21)).
* **cam1's 0.18 deg turn between the recordings** (see the camera-camera section) is
  below the verdicts' resolution here, so it is not named.
  * With the std alone as weight (no floor), no single frame fits: the scene
    dependence exceeds the std.
* **A 1 deg turn of cam3 is named.** The test turns cam3's camchain 1 deg about cam3's
  own y axis, on `exp01`.
  * cam0–cam3 and cam1–cam3 `fail` with pitch +1.26 ± 0.15 and +1.38 ± 0.13 deg.
  * Attribution names cam3, turned (+0.05 ± 0.10, +1.32 ± 0.12, −0.06 ± 0.10) deg:
    χ² 13.5 on 23 dof, against 140 with nothing off.
  * Before the rectification was re-centred, those pairs failed to estimate, and the
    turn went unseen. With the scale term fitted freely (no prior), the pitch was
    unjudged and the turn went unseen again.


**Translation on Hilti `exp21`.** The run uses the first 40 s, `imu-lidar` with the
lever arm, and the two `camera-imu` pairs of the cam0–cam1 camchain. It took 495 s.

* **The baseline is `consistent`.** `imu-lidar` compares `T_lidar_imu`, so its
  translation is along the LiDAR's axes. Only y is observed (−16 ± 10 mm); x and z are
  unchecked. With 6 rotation axes and that one translation axis, the group is
  `consistent` (χ² 14.9 on 7 axes, p 0.04).
* **A 5 cm shift is pinned to the pair, not to one frame.** The test moves the
  LiDAR's candidate 5 cm along IMU x, which is the LiDAR's −y.
  * `imu-lidar` then reads `warn` (y +34 ± 10 mm).
  * Attribution is `ambiguous` between the IMU and the LiDAR, each moved 3.4 cm.
  * The cameras are ruled out (χ² 14.3 and 22.9 on 4 and 5 dof).
* **Why it stays ambiguous.** A shift seen by one translation pair cannot be told from
  its partner's. A second translation pair through one of the two frames, such as
  `lidar-lidar` or `gnss-lidar`, would separate them; this rig has none.
* **Speed.** The shifted run re-used the cached estimates and took 31 s.
* **Synthetic rigs.** Every case is covered: a LiDAR moved, an IMU turned with LiDARs
  1.2 m away (named as the IMU turned, not the LiDARs moved), a frame turned and moved,
  two frames moved, and a shift below the floor
  (`tests/unit/test_check_attribution.py`).

### HTML report

```bash
calibrex check my_bag/ --tf rig.urdf --output check.json --html check.html
calibrex render check.json --html check.html     # re-render a saved artifact
```

One self-contained page (no scripts, no external assets, light and dark): the overall
verdict banner, a table of the judged pairs (verdict, coverage, `|error| / tolerance` per
axis, unchecked axes with reasons, detectable error, evidence file with SHA-256 and a link
relative to the report), the skipped pairs with reasons, the closure loops, the candidate frame
tree, and the provenance (bag digest and its scope, candidate sources, command, version).

**Camera-LiDAR overlays.** With `--html`, every `camera-lidar` pair that ran also writes two
images to the evidence directory. Each draws the first synchronized scan on its image,
coloured by depth (red near, blue far): one under the deployed candidate and one under the
estimate it was compared with. The scans recorded within 0.25 s of it (at most four) are
added to it, so that a non-repetitive LiDAR's sparse rosette fills in. Each is registered
onto the drawn scan with the check's point-to-plane scan registration, from the identity.
A neighbour is left out unless that registration converged with an RMS residual of at most
0.1 m and enough correspondences. The pair's notes say how many were added. Registration
needs no motion model, so the result holds for a handheld rig too. The combined points are
then paired and moved to the image time exactly as the estimator does it. The images are
JPEG with Pillow, or PNG from the standard library
without it, at most 960 px on the longer side. They are listed as evidence with their
SHA-256 (`schema_version` `image/jpeg` or `image/png`, roles `overlay_candidate` and
`overlay_estimate`). The report embeds each one only while its file still matches that
digest. Without `--html` nothing is drawn, and the evidence list is unchanged.

The overlays are for telling a real calibration error from a false optimum of the edge
objective. Under a right calibration the points sit on the objects they hit. On the Argoverse 2
development log `0fb7276f` the check fails the vendor calibration, with roll (the camera's
x axis) off by +3.0°. Under the candidate, the points sit on the box truck and the parked
sedan ahead. Under the estimate, every point moves down and the sedan's points fall onto the
road in front of it. The vendor calibration is therefore the better one, as the
[v4 investigation](../benchmarks/camera_lidar_v4_candidates.md) found with the log's
annotated cuboids.

### The 1 degree demo

<p align="center">
  <img alt="A yaw error swept from -3 to +3 degrees into the deployed velo_link transform with the real calibrex check verdict at each step" src="../../assets/calibrex-check-yaw-sweep.gif" width="100%">
</p>

<p align="center"><sub><b>A sweep of injected errors.</b> Not a calibration running: a yaw
error from −3° to +3° is injected into the deployed <code>velo_link</code> transform and
each step is one real <code>calibrex check</code> run. Errors of about 1° or more turn
lidar-vehicle to <code>fail</code>. Even at 0° the vendor transform is about 0.3° from the
estimate, and the overall verdict stays <code>inconclusive</code> because imu-vehicle
cannot judge on KITTI.</sub></p>

Demo: the KITTI raw development drives (0005, 0009, 0014, 0015, 0022) pooled into
one bag, with `velo_link` of the deployed tf turned about its parent's z axis
([script](https://github.com/rsasaki0109/Calibrex/blob/main/tools/check_tf_injection_demo.py), first run about 6 minutes, the other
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

`tools/check_tf_injection_demo.py` turns `velo_link` of the KITTI pooled bag by +1 and +3
degrees about its parent's z axis and runs `calibrex check` on each. Outputs, with absolute paths
shortened, are in `docs/assets/calibrex_check_demo/`. The estimator cache key includes a content hash
of the estimation source (not repository state, and not the CLI, report or progress code), so editing the
estimators invalidates the cache but commits and presentation edits do not; the first variant costs
about
6 minutes and the others seconds.

## Clouds without per-point time (rigid scans)

`imu-lidar` normally deskews every sweep with the cloud's per-point time field
(a LiDAR constant-velocity pass, then up to five gyro-deskew passes and a
feedback check). Many clouds have no such field: Autoware concatenated clouds,
depth-camera clouds, KITTI Velodyne, many drivers. Those used to end
`unsupported_sensor`. `--imu-lidar-deskew` now chooses (`lidar-lidar` and
`gnss-lidar` have the same switch, see "lidar-lidar and gnss-lidar on rigid
scans" below):

| Mode | Behaviour |
| --- | --- |
| `auto` (default) | per-point time field present: gyro deskew (unchanged, bit-identical); absent: **rigid scans** |
| `gyro` | requires the field; skips the pair (`unsupported_sensor`) without it |
| `none` | forces rigid scans, even when the field exists (used to measure the bias) |

A cloud that has a time field is never silently run rigid: `auto` only falls
back when the field is missing, and the pair record says which mode ran
(`deskew: gyro | none`, plus a note in the table).

**Rigid scans** treat every point as stamped at the scan's header stamp: one
odometry pass, no constant-velocity or gyro deskew, no feedback check. The
`slac.imu_lidar_rotation/v0.1` artifact records `options.deskew: none`, one
`rigid_none` pass and the limitations below; the gyro-mode artifact is unchanged.
Two consequences are documented rather than corrected:

* the motion during a sweep is not compensated, so the rotation rates (and the
  lever arm) are biased in proportion to how fast the rig turns;
* the header stamp may mark the start, the middle or the end of the sweep
  depending on the driver, and the clock offset absorbs that constant, so the
  reported time offset includes about half a sweep (about 50 ms for a 10 Hz
  LiDAR) of stamp convention. It is reported, never judged.

### Measured bias

Same bag, same window, the check run with `--imu-lidar-deskew gyro` and `none`
(the gyro result is the reference for the bias; neither is ground truth).
`delta` is the rigid estimate minus the gyro estimate, in the sensor axes of the
estimator. Runtimes are wall-clock on a shared, oversubscribed 8-core machine.

| Recording | Axis | gyro estimate (std) | rigid estimate (std) | delta |
| --- | --- | ---: | ---: | ---: |
| RTK-SLAM construction_seq1, first 180 s (hand-held Livox, 18 windows) | roll | -0.224 (0.057) deg | -0.426 (0.269) deg | -0.20 deg |
| | pitch | 0.031 (0.038) deg | 0.038 (0.220) deg | +0.01 deg |
| | yaw | -0.199 (0.045) deg | -0.639 (0.335) deg, not observable | -0.44 deg |
| | time offset | 10.1 ms | 61.3 ms | +51.2 ms |
| | lever arm | x 43 mm, z -43 mm (estimated), y not observable | not observable (std 21-26 mm) | - |
| | runtime | 38.8 min | 8.4 min | |
| Hilti exp21, first 40 s (hand-held Hesai PandarXT-32, 4 windows) | roll | -179.924 (0.068) deg | -179.873 (0.671) deg | +0.05 deg |
| | pitch | 0.122 (0.126) deg | 0.187 (0.600) deg | +0.07 deg |
| | yaw | -89.498 (0.193) deg | -88.975 (0.671) deg | +0.52 deg |
| | time offset | 1.8 ms | 49.7 ms | +47.9 ms |
| | lever arm | z 60 mm (std 3 mm) | not observable (std 40-135 mm) | - |
| | runtime | 14.6 min | 1.9 min | |
| MID360 driving (rosbag2_2024_04_16-14_17_01, first 120 s, vehicle, 12 windows; API run, no reference calibration) | roll | -0.376 (0.131) deg | -0.256 (0.181) deg | +0.12 deg |
| | pitch | 0.127 (0.142) deg | 0.026 (0.187) deg | -0.10 deg |
| | yaw | 0.679 (0.426) deg | 0.610 (0.513) deg | -0.07 deg |
| | time offset | 2.6 ms | 53.6 ms | +51.0 ms |
| | runtime | 32.7 min | 5.3 min | |
| Synthetic rotating rig (unit test; pure rotation, 0.3 and 1.0 x the base motion, sweep 0.1 s) | roll / pitch / yaw error against the truth | at most 0.10 deg | at most 0.10 deg | none beyond the gyro result's own error |
| | time offset | 7.6 / 11.9 ms | 57.3 / 62.1 ms | +49.7 / +50.2 ms |

What the measurements say:

* The rotation bias of rigid scans against the gyro deskew is **at most 0.52 deg**
  on the two hand-held recordings (yaw is the worst axis on both), 0.12 deg on the
  driving recording and about 0.1 deg or less on the synthetic rig. Every
  estimate on the driving recording is within the gyro-mode std of the gyro one,
  so it is not distinguishable from the gyro result there; fast hand-held motion
  is where the bias shows. It is also much smaller than the
  error of the LiDAR constant-velocity deskew that the gyro mode starts
  from (RTK-SLAM yaw after that first pass: -2.8 deg against -0.2 deg at
  the end), because the rigid scan does not impose a motion model at all.
* The clock offset moves by +48 to +51 ms, about half a 0.1 s sweep, on all
  three LiDARs, consistent with header stamps at the start of the sweep.
* The reported standard deviations grow 3.5 to 10 times on the hand-held
  recordings and 1.2 to 1.4 times on the vehicle (jackknife, not analytic): the
  windows that deskewing makes consistent are noisier without it. Hilti's four
  windows leave every axis unobservable; the lever arm is not observable on
  either recording in rigid mode. That, not the bias, is what limits the verdict.
* Bias is not a std: the rigid yaw offsets (0.44, 0.52 deg) are 3 to 10 times the
  gyro-mode std of the same axis (0.045, 0.19 deg). Reading a rigid-scan estimate
  at gyro-mode resolution would therefore mis-judge. Bias grows with rotation
  rate; the hand-held recordings turn faster than a vehicle does.

### Policy

Chosen from those numbers:

* **Rotation floor 1.5 deg for rigid scans** (`--rigid-scan-rotation-floor-deg`,
  default 1.5; the global `--rotation-floor-deg` 0.5 still applies when it is
  larger). 1.5 deg = the largest measured bias (0.52 deg) plus three times the
  largest std that is still called estimated (0.3 deg), rounded up, so a bias of
  the measured size cannot turn a good calibration into a `warn`. The tolerance
  of such an axis is `max(3 std, 1.5 deg)` and `tolerance_source` says `floor`.
* **Axes are called estimated at std <= 0.3 deg** (0.1 deg in gyro mode, a fifth
  of its floor; the same ratio to the 1.5 deg floor), and the estimator's own
  known-bad control is 1.5 deg (not 1 deg) so it must detect a shift as large as
  the floor. An axis whose control is not detected is unchecked
  (`control_not_detected`), as in gyro mode.
* Translation keeps its normal floor; in practice the rigid lever arm is
  unobservable, so the translation axes are listed as unchecked.
* The time offset is reported with the stamp-convention caveat and never judged.
* What a pass means changes: with the 1.5 deg floor a rigid-scan `pass` cannot
  resolve a 1 deg error (`detects_perturbation: false` in the record); it can
  resolve about 2 to 3 deg and larger. The detection power is in the table.

Because rigid mode costs a fraction of the gyro runtime (one odometry pass), the
estimate is also cached like the gyro one (its cache key includes the deskew
mode, so the two never mix).

### Result on Koide `indoor_easy_01` and `indoor_easy_02`

These bags used to end `unsupported_sensor` for `imu-lidar`. The "LiDAR" is a
**depth camera** (`/points2/decompressed`, plain x/y/z, `depth_camera_link`), not a
spinning LiDAR, so this is a depth-camera-IMU check on a hand-held rig, and the
median held-out rate residual is high (0.07 to 0.09 rad/s, against 0.01 for the
LiDARs above). Zero-config run, rigid scans selected automatically:

| Sequence | Verdict | Judged, `|delta|` / tolerance | Unchecked | Runtime | Held-out rate residual (median) |
| --- | --- | --- | --- | ---: | ---: |
| `indoor_easy_01` | `pass (partial: roll, pitch, yaw only)` | roll 0.08/1.5, pitch 0.66/1.5, yaw 0.07/1.5 deg | x, y, z (std 38, 30, 24 mm, `unobservable`) | 5.3 min | 0.069 rad/s |
| `indoor_easy_02` | `pass (partial: roll, pitch, yaw only)` | roll 0.32/1.5, pitch 0.29/1.5, yaw 0.40/1.5 deg | x, y, z (std 18, 25, 28 mm, `unobservable`) | 6.9 min | 0.091 rad/s |

Reported std 0.19 to 0.29 deg on every judged axis; the detectable error
(tolerance plus the candidate's error) is 1.6 to 2.2 deg. Peak memory 2.3 GB with
the default scan budget.

The IMU-camera extrinsic from `/tf_static` agrees with the estimate to within
0.7 deg on every axis, and the pair is `pass (partial: roll, pitch, yaw only)`;
the lever arm is not observable. A deliberate +1 deg yaw error on
`imu_link` (`tools/make_check_frames_perturbation.py ... imu_link 1`) is
**not detected** (`pass`, yaw 0.94 / 1.5): that is the stated resolution of
rigid scans, not a failure to look. +2 deg and +3 deg give `warn` and +4 deg
gives `fail` on `indoor_easy_01`; each known-bad re-check is served from the
cache in about 4 s. Autoware `all-sensors-bag1` is unchanged: `imu-lidar` is
still skipped `degenerate_frames` (cloud and IMU are both in `base_link`).

### lidar-lidar and the clocks

`lidar-lidar` matches both clouds at their stamps, so while the rig turns, a clock offset
passes for a mounting error. The pair therefore also fits the target's clock offset within
+/-200 ms, refitting the extrinsic for each candidate, and reports it as `time_offset`.

- **It changes no verdict.** The axes, their stds and the policy still trust the stamps.
- **The note.** From 20 ms and three stds the report names the offset and the axis it moves
  most: "The target's stamps look 96 ms early, and the axes trust them: with that corrected,
  the yaw error reads -0.02 deg instead of -0.70."
- **Sweeps are taken out when both clouds have per-point times.** A scan read as one rigid
  cloud can look late or early with perfect clocks. When both clouds have the field, the fit
  places every point at its own capture time (`sweep_corrected` in the evidence). Otherwise
  the note says to check the stamping as well as the clocks.

Simulated dual-LiDAR rig (10 Hz snapshots, `calibrex.check.simulate`, one run each):

| Recording | True offset | Yaw error put on the mounting | Reported offset | Yaw error (axes / offset corrected) | Verdict |
|---|---:|---:|---:|---:|---|
| 10 s | 0 ms | 0 deg | -6.6 +/- 21.4 ms, unobservable | -, no note | `pass` |
| 10 s | 100 ms | 0 deg | 96.1 +/- 10.3 ms | -0.70 / -0.02 deg | `warn` |
| 20 s | 0 ms | 2 deg | 1.1 +/- 3.4 ms | -, no note | `fail` |
| 20 s | 50 ms | 1 deg | 45.2 +/- 5.3 ms | +0.65 / +0.99 deg | `inconclusive` |

With sweeps instead of snapshots (each scan takes 0.1 s, and every point has its time; true
offset 0):

| Second LiDAR | Recording | Offset, scans read as rigid | Offset, points at their own times |
|---|---|---:|---:|
| spinning | 10 s, seed 1 | -36.8 +/- 9.0 ms, false note | -7.0 +/- 8.0 ms |
| spinning | 10 s, seed 3 | -17.9 +/- 10.1 ms | -7.9 +/- 6.0 ms |
| solid-state, 70 deg view | 20 s, seed 1 | 37.2 +/- 3.5 ms, false note | 12.9 +/- 4.3 ms |

Two spinning LiDARs mostly cancel, because each sweeps all directions; a LiDAR that looks one
way does not. In 23 swept recordings with matching clocks the corrected fit raised no note.

**By default the estimate does not use the target's times.** The map also holds the reference
scans as given; only the odometry behind it is deskewed. On these rigs the sweep moves the
axes by up to 0.13 deg and 1.1 cm, inside the tolerances (0.5 deg, 2 cm or more).

`--lidar-lidar-deskew both` corrects the estimate as well: every map and target point goes
where the odometry was at its capture time. It needs the time field in both clouds and skips
the pair without them. Estimate errors on the simulated rig with 0.1 s sweeps (one run each,
largest rotation and translation error over the judged axes):

| Second LiDAR | Recording | `auto` | `both` |
|---|---|---:|---:|
| spinning | 10 s, seed 1 | 0.06 deg, 0.72 cm | 0.07 deg, 0.07 cm |
| spinning | 20 s, seed 0 | 0.06 deg, 0.67 cm | 0.09 deg, 0.10 cm |
| solid-state | 20 s, seed 0 | 0.12 deg, 1.07 cm | 0.02 deg, 0.19 cm |
| solid-state | 20 s, seed 1 | 0.13 deg, 0.96 cm | 0.01 deg, 0.12 cm |
| solid-state | 20 s, seed 2 | 0.12 deg, 1.12 cm | 0.01 deg, 0.13 cm |

- It does not make more axes observable. The solid-state LiDAR leaves pitch (sometimes roll)
  unjudged on 20 s in this room with sweeps, with corrected sweeps and with snapshots alike.
- It is off by default because it moves the estimate that verdicts rest on, and real
  recordings show little gain. [Post hoc on five GrandTour
  missions](../benchmarks/grand_tour_lidar_lidar_dev.md#post-hoc-checks-sweep-correction-and-clock-note)
  the held-out residual fell on all five, but a check without map or odometry preferred the
  corrected mounting on one mission and could not tell the two apart on the other four.
- The clock note was tested there too, on 30-60 s parts: it named a known 100 ms shift in 32
  of 40 runs and a 50 ms shift in 12 of 20, and it stayed silent in all 20 with the stamps as
  recorded.
- **When the recording cannot tell, the report says so:** "A clock offset under about 160 ms
  would not show in this recording". A rig that stands still or barely turns gives the fit
  nothing to go on, and more data of that kind does not help: record while the rig turns. All
  8 missed 100 ms shifts above get this text.

A 50 ms offset on 10 s of data is missed or underestimated (19 and 25 ms in two prototype
runs). The probe adds roughly half to all of the
pair's runtime again on these short simulated rigs; its samples and points are capped, so the
share falls on long recordings. The `lidar_lidar_extrinsic` evidence file holds the fit as
`clock_offset_probe`.

### lidar-lidar and gnss-lidar on rigid scans

Both pairs used the per-point time field for exactly one thing: the constant-velocity
deskew inside LiDAR odometry (`IncrementalScanOdometry`). Neither pair reads it
anywhere else, so a cloud without the field is a defensible input, not a missing
one, and the same switch exists for each:

| Pair | What the time field deskews | Rigid mode |
| --- | --- | --- |
| `lidar-lidar` | only the **reference** LiDAR's odometry, hence the map (the target scans are registered as given in both modes, so the target needs no time field at all, and `calibrex check` no longer asks for one) | `--lidar-lidar-deskew auto\|constant_velocity\|none` |
| `gnss-lidar` | the LiDAR odometry that the GNSS track is compared with | `--gnss-lidar-deskew auto\|constant_velocity\|none` |

`auto` (default) deskews with the field when the cloud has it (the default path
is unchanged, bit-identical: the artifact options and the cache key differ only
when rigid mode is chosen, and `options.deskew: none` plus one extra limitation
are recorded only then) and runs rigid scans when it is absent; `none` forces
rigid scans; `constant_velocity` requires the field and skips the pair without
it. The pair record says which mode ran (`deskew: constant_velocity | none`;
`gnss-imu` says `none` when either of its inputs ran rigid). `--imu-lidar-deskew`
and `--rigid-scan-rotation-floor-deg` are unchanged and apply to `imu-lidar` only.

**Measured bias** (rigid minus constant-velocity deskew; same bag, window and
candidate; neither is ground truth; the runs were made two at a time on a shared
8-core machine, so the runtimes are indicative):

| Recording | DoF | deskewed (std) | rigid (std) | rigid - deskewed |
| --- | --- | ---: | ---: | ---: |
| `lidar-lidar`: NTU VIRAL tnp_01, first 240 s (239 samples; dev recording) | roll | 90.028 (0.108, unobservable) deg | 90.098 (0.106) deg | +0.070 deg |
| | pitch | -0.525 (0.053) deg | -0.567 (0.048) deg | -0.042 deg |
| | yaw | 179.810 (0.031) deg | 179.784 (0.037) deg | -0.026 deg |
| | x / y / z | -510.5 / -44.0 / 52.5 (4.4 / 9.8 / 5.7) mm | -511.2 / -48.9 / 53.5 (6.2 / 8.4 / 4.4) mm | -0.7 / -4.9 / +1.1 mm |
| | runtime, held-out chi-square control | 10.9 min | 10.0 min; every control detected except roll (delta chi-square -685) | |
| `gnss-lidar`: RTK-SLAM stadtgarten_seq2, GNSS span 900 s (hand-held MID360, 37 / 36 windows) | x | 51.3 (10.4, unobservable) mm | 48.6 (18.4) mm | -2.7 mm |
| | y | -2.8 (5.5) mm | 38.8 (13.7) mm | **+41.5 mm** |
| | z | 39.9 (40.8, unobservable) mm | 34.7 (22.3) mm | -5.3 mm |
| | time offset | -23.4 (12.1, unobservable) ms | +40.8 (4.5) ms | +64.2 ms |
| | runtime | 12.3 min | 10.0 min | |
| `gnss-lidar`: RTK-SLAM stadtgarten_seq1, GNSS span 600 s (45 / 46 windows) | x | 55.5 (6.4) mm | 51.3 (10.8) mm | -4.2 mm |
| | y | -18.7 (13.6, unobservable) mm | 7.7 (11.8) mm | +26.4 mm |
| | z | 75.1 (13.2, unobservable) mm | 65.3 (21.6) mm | -9.8 mm |
| | time offset | -20.7 (13.3, unobservable) ms | +44.7 (2.2) ms | +65.5 ms |
| | runtime | 15.7 min | 12.1 min | |

What the numbers say:

* **lidar-lidar is nearly insensitive.** The rigid reference odometry moves every
  DoF by at most 0.07 deg and 4.9 mm, inside the deskewed run's own std on all
  axes but roll (which is unobservable there), and the stds do not grow. This is
  one slow platform (NTU VIRAL's UAV on tnp_01) and only the reference side is
  affected; a fast platform was not measured and the bias grows with speed.
* **gnss-lidar is not.** On the hand-held pole, the rigid odometry shifts the
  lever arm's y by 26 and 42 mm (5 to 8 times the deskewed std) in the same
  direction on both sequences, and the stds grow 1.7 to 2.5 times on the axes
  that were estimated when deskewed (seq2 x, y; seq1 x). Rigid scans are the
  right answer only when there is no per-point time; they are a coarse yardstick.
* The time offset moves by +64 to +66 ms, about two thirds of a 0.1 s sweep (the
  header stamp convention), and is reported, never judged.
* Rigid runs were only 8 to 23 % faster, not several times faster as for
  `imu-lidar`: here the deskew passes are cheap next to the registration itself.

**Policy** (stated, not tuned per recording):

* `lidar-lidar`: bias at most 0.07 deg and 5 mm with unchanged stds, so the
  observability thresholds (0.1 deg, 0.02 m) and the known-bad controls (1 deg,
  0.05 m) keep their defaults. Floor = largest measured bias + 3 x the largest
  rigid std measured on an estimated axis, rounded up: rotation 0.07 + 3 x 0.106 =
  0.39, so **0.5 deg** (equal to the default floor, it relaxes nothing);
  translation 0.0049 + 3 x 0.0084 = 0.030 m, **0.03 m** (default 0.02 m). The
  judge's own `3 x std` tolerance still applies on top (`max(3 std, floor)`).
* `gnss-lidar` (and `gnss-imu`, which composes it): estimated at std <= **0.02 m**
  (0.01 m deskewed; rigid stds measured 11 to 22 mm), the estimator's own
  known-bad control **0.11 m**, translation floor **0.11 m** = 41.5 mm + 3 x
  22 mm (the largest rigid std on an estimated axis) = 0.108 m, rounded up. The rotation axes are never judged for GNSS.
  A rigid `gnss-lidar` pass therefore resolves antenna-offset errors of about
  0.11 m and larger (`detectable_error`); it cannot separate a CAD rounding
  from a miscalibration at 2 cm as the deskewed run can on seq1.
* Constants live in `calibrex.check.estimators`
  (`LIDAR_LIDAR_RIGID_*`, `GNSS_LIDAR_RIGID_*`); the CLI flags select the mode only.

**Verdicts under the policy** (`--lidar-lidar-deskew none` / `--gnss-lidar-deskew
none`, the dataset's own candidate and known-bad antenna offsets in a `--tf` copy
of `calib.yaml`; the estimate is cached, so each known-bad re-check took 3 to 4 s):

| Recording, candidate | Deskewed (default path) | Rigid |
| --- | --- | --- |
| NTU tnp_01 `lidar-lidar`, nominal body-transform frames | fail: pitch 0.525/0.5 [w], y 0.074/0.029 [f], z 0.0575/0.02 [f]; roll unchecked | fail: pitch 0.567/0.5 [w], y 0.079/0.03 [f], z 0.059/0.03 [w]; roll unchecked; detectable pitch 1.07 deg, yaw 0.72 deg, x 41 mm, y 109 mm, z 89 mm |
| stadtgarten_seq2 `gnss-lidar`, CAD offset | pass (partial: y 0.0028/0.02 m); x, z unchecked | pass (partial: x 0.015/0.11, y 0.039/0.11 m); z unchecked; detectable x 0.125, y 0.149 m |
| seq2, antenna y +15 cm | **fail** (y 15.3 cm) | warn (y 0.111/0.11 m) |
| seq2, antenna x +15 cm | pass, x unchecked | warn (x 0.135/0.11 m) |
| stadtgarten_seq1 `gnss-lidar`, CAD offset | warn (partial: x 0.0215/0.02 m); y, z unchecked | pass (partial: x 0.017/0.11, y 0.008/0.11 m); z unchecked; detectable x 0.127, y 0.118 m |
| seq1, antenna y +15 cm | not judged (y unchecked) | warn (y 0.142/0.11 m) |
| seq1, antenna x +15 cm | **fail** (x 12.9 cm) | warn (x 0.133/0.11 m) |

Reading it: a rigid `gnss-lidar` cannot tell a 15 cm antenna error from a 11 cm
one and never reaches `fail` below 22 cm; it also hides the 2 cm CAD-versus-estimate
tension that the deskewed run reports on seq1. In exchange it judges y and x on
recordings where the deskewed run left them unobservable (seq1 y, seq2 x), which
is how a 15 cm error becomes a `warn` there instead of nothing. For `lidar-lidar` the
rigid verdict on tnp_01 reproduces the deskewed pitch and y calls and softens z
from `fail` to `warn`, because its tolerance floor (3 cm) is above the deskewed
run's 2 cm. Nothing here claims rigid mode matches the deskewed path on fast
platforms: tnp_01 is a slow UAV and was the only `lidar-lidar` recording measured.

## Phase B results on real recordings

All runs are on development or already-spent recordings (Hilti exp21, NTU VIRAL
tnp_01, RTK-SLAM construction_seq1); none touches a held-out recording. The
candidate is each dataset's own deployed calibration. "Known-bad" rows add a
deliberate yaw error to the candidate and re-judge the same bag. Defaults:
`k = 3`, floors 0.5 deg and 0.02 m. Runtimes are wall-clock on a shared 8-core
machine that was oversubscribed during these runs, so read them as upper
bounds.

| Recording / pair | Candidate | Verdict | Per-axis `|delta|` / tolerance | Unchecked | Runtime |
| --- | --- | --- | --- | --- | ---: |
| Hilti exp21, cam0 / IMU | Kalibr `calib_3_cam0-1` | `pass` | roll 0.19/0.50, pitch 0.33/0.50, yaw 0.25/0.50 deg | - | 5.8 min |
| Hilti exp21, cam1 / IMU | Kalibr `calib_3_cam0-1` | `pass` | roll 0.15/0.50, pitch 0.33/0.50, yaw 0.19/0.53 deg | - | 5.8 min |
| Hilti exp21, cam0 / IMU | known-bad, +1 deg yaw | `fail` | roll 0.19/0.50, pitch 0.33/0.50, **yaw 1.25/0.50** deg | - | 3.2 min |
| Hilti exp21, cam0 / IMU | known-bad, +3 deg yaw | `fail` | roll 0.18/0.50, pitch 0.34/0.50, **yaw 3.25/0.50** deg | - | 3.3 min |
| Hilti exp21 (first 40 s), IMU / Hesai PandarXT-32 | `lidar_calibration.yaml` | `pass (partial: roll only)` | roll 0.12/0.50 deg | pitch (std 0.13 deg), yaw (0.19 deg) | 25 min |
| Hilti exp21 (full 153 s, with lever arm), IMU / Hesai | `lidar_calibration.yaml` | not run to completion | stopped after 2.5 h; see Cost | - | - |
| NTU tnp_01 (first 240 s), horz / vert LiDAR | design `T_Body2Lidar` | `fail` | pitch 0.52/0.50 (warn), yaw 0.19/0.50, x 0.011/0.020, **y 0.074/0.029, z 0.058/0.020** | roll (std 0.11 deg) | 34 min |
| NTU tnp_01 (first 240 s) | known-bad, +1 deg yaw | `fail` | same, **yaw 1.19/0.50** (fail) | roll | 34 min |
| NTU tnp_01 (first 240 s) | known-bad, +3 deg yaw | `fail` | same, **yaw 3.19/0.50** (fail) | roll | 34 min |
| RTK-SLAM construction_seq1 (first 180 s), IMU / LiDAR | `calib.yaml` | `pass (partial: roll, pitch, yaw, z only)` | roll 0.22/0.50, pitch 0.03/0.50, yaw 0.20/0.50 deg; z 0.001/0.020 m | x (`control_not_detected`), y (std 14 mm) | 94 min |
| RTK-SLAM construction_seq1 (first 180 s) | known-bad, +1 deg yaw, rotation only | `warn` | yaw **0.80/0.50** (warn), roll 0.22, pitch 0.03 | - | 87 min |
| RTK-SLAM construction_seq1 (first 180 s) | known-bad, +3 deg yaw, rotation only | `fail` | yaw **2.80/0.50** (fail), roll 0.22, pitch 0.04 | - | 86 min |

What the table shows, including what does not look good:

* **Known-bad flips.** On cam0 the verdict goes `pass` to `fail` at +1 deg (the
  yaw error is 0.25 deg at baseline, so the added 1 deg exceeds twice the 0.5 deg
  floor). On RTK-SLAM the rotation axes pass at baseline and the yaw axis goes
  `pass` (0.20 deg) to `warn` (0.80 deg) at +1 deg and `fail` (2.80 deg) at +3 deg.
  On NTU the yaw axis flips `pass` to `fail` at +1 deg; the pair was already
  `fail` from translation, so the pair verdict does not move there. The
  non-perturbed axes keep their baseline numbers to within 0.01 deg, as they should.
* **The NTU design transform fails.** The deployed `T_Body2Lidar` values are
  rounded design numbers; the registration puts the second LiDAR 7.4 cm and
  5.8 cm away in y and z, and 0.5 deg in pitch, with standard deviations of
  1 cm or less, and the held-out chi-square rises by about 22,700 when the
  design value replaces the estimate. This matches the documented development
  result (about 0.5 deg of pitch and 5 cm in y and z, see the
  [NTU LiDAR-LiDAR benchmark](../benchmarks/ntu_viral_lidar_lidar.md)). No
  independent measurement says which is right; the check says the data do not
  support the design values at the stated accuracy. The estimator's own policy is
  `inconclusive` (roll is unobservable), and roll is left unchecked.
* **RTK-SLAM is a partial pass.** The first run judged x as a `warn` (3.2 cm
  against 2.8 cm). The estimator's own known-bad 20 mm shift on x was not
  detected on held-out windows, so x is now left unchecked with reason
  `control_not_detected` (the same evidence, re-judged), and the pair is `pass`
  with partial coverage. The y axis was not constrained. The clock offset
  (10.1 ms) is reported, not judged. The +1 and +3 deg rows were rotation only
  and are unaffected.
* **Detection power.** At baseline every judged rotation axis has a
  `detectable_error` between 0.53 and 0.83 deg, except the NTU pitch axis
  (1.03 deg, because the candidate is already 0.52 deg off): a 1 deg error on
  any other axis would have been flagged. The floors dominate the tolerances: at
  0.5 deg the rule cannot see errors much below that, whatever the estimator's
  `std`.
* **Hesai works, but one axis is not a full check.** The Hesai `timestamp`
  field (float64 absolute seconds) is detected and read as absolute seconds. On
  the first 40 s of exp21 only roll cleared the 0.1 deg observability bound, so the
  pair is `pass` on a single axis and lists pitch and yaw as unchecked. Read the
  `unchecked` column: a `pass` covers only the axes that were judged. The
  per-axis rule is applied exactly as stated; whether a pair that judged fewer
  than all rotation axes should be reported differently is an open question.
* **Cost.** The LiDAR estimators dominate. IMU-LiDAR runs one odometry pass
  plus up to five gyro-deskew refinement passes and a feedback check, each pass
  about 0.4 s per scan on these streams: 180 s of Livox data took 87 to 94 minutes
  and 40 s of Hesai data (58,000 points per scan) took 25 minutes on a loaded
  machine, and a full 153 s Hesai run with the lever arm was stopped after 2.5
  hours (as first measured; see below for the current cost). The cost does not
  scale well with the window, so bound it with `--max-duration-s`, `--pairs` and
  `--no-imu-lidar-translation`. LiDAR-LiDAR took 34 minutes for 240 s.
  Camera-IMU took 3 to 6 minutes for 153 s.

### Runtime after the speed-up

The table above was measured before the estimator cache and the odometry
speed-ups. The IMU-LiDAR estimator spends its time in the odometry passes (one
constant-velocity pass, up to five gyro-deskew passes and a feedback check, each
registering every scan). A profile of the first 15 to 25 s showed where it went:
voxel downsampling (`np.unique` over rows) 17 to 41 %, the per-point gyro
rotation model of the deskew 15 to 29 %, reading the whole IMU topic once for
the rotation and twice more for the lever arm 11 to 27 % (the SQLite reader
fetched every topic's payload), normals, KD-tree and registration the rest.
Three changes that leave every output **bit-identical** (compared artifact by
artifact: 0 differences outside provenance) removed most of it: a faster
voxel key, the gyro rotation computed once per scan and from one shared start
orientation, and an SQL topic filter plus one IMU read per run. Decoded scans
are also kept in memory across passes (`--scan-memory-mb`). The remaining
cost is the registration itself, which the gyro-deskew iteration needs: its
yaw estimate moves by 0.5 deg in the second pass and still by 0.06 to 0.1 deg
in the fifth (reported std 0.05 to 0.2 deg) before it settles, so fewer passes or a coarser voxel do not reproduce the estimate and
the check does not offer a "fast" mode. Same recordings, same machine (shared,
loaded), same options:

| Recording / run | Before | After (first run) | Re-check with another candidate (cache hit) |
| --- | ---: | ---: | ---: |
| Hilti exp21 first 40 s, IMU / Hesai, rotation | 25.4 min | 8.5 min | 3 s |
| RTK-SLAM construction_seq1 first 180 s, rotation + lever arm | 94 min | 28 min | 3 s |
| RTK-SLAM, known-bad +1 deg yaw (`warn`) | 87 min | 3 s (cache) | - |
| RTK-SLAM, known-bad +3 deg yaw (`fail`) | 86 min | 3 s (cache) | - |
| Hilti exp21 cam0 / IMU first 60 s, camera-IMU | - | 32 s | 3 s (+1 deg yaw: `pass` to `warn`) |

The estimator artifacts of the first runs equal the earlier ones in every field
but provenance, and the cache-served runs reproduce the earlier +1 and +3 deg
verdicts and per-axis numbers (roll, pitch and yaw errors agree to 1e-15; the
reference fields are recomputed for the candidate, so they differ from a fresh
solve only in the last bit). Peak memory was 0.75 GB (Hilti) and 1.2 GB (RTK-SLAM)
with the default scan budget.

### Threads

A later profile, on 42 s of a hand-held Hesai XT32 with its IMU (Snail-Radar
20230921/data4, 601 scans), ran on one core for 281 s:

| Stage | Share of the time |
| --- | ---: |
| nearest-neighbour queries of the registration | 44 % |
| normals of the local map (their neighbour queries, covariances, eigenvectors) | 29 % |
| the registration's own solve | 8 % |
| gyro deskew | 6 % |
| voxel downsampling | 6 % |
| KD-tree builds | 4 % |
| reading scans and the IMU, everything else | 3 % |

The estimator registers the same scans eight times: one constant-velocity pass, five
gyro-deskew passes, the feedback check and the lever-arm pass.

A KD-tree query answers each point on its own, so it can use every CPU without changing
a result. `calibrex check`, `estimate` and `drift` now do (`--threads N`; `--threads 1`
is the old behaviour):

| `--threads` | First run | Estimate |
| --- | ---: | --- |
| 1 | 281 s | reference |
| 2 | 261 s | identical |
| 4 (every CPU of that machine) | 224 s | identical |

"Identical" means the evidence files are equal byte for byte but for `created_at`. The
thread count is not a method option: it is not written to the artifact and is not part of
the cache key.

What is left is sequential by construction. Each scan is registered against a map built
from the scans before it, so a pass cannot be split without changing its result, and
each gyro pass needs the rotation and clock offset of the pass before it. Of the eight
passes only the last two (feedback check and lever arm) could run side by side.

Running those two side by side was measured and not built. Its ceiling on that machine is
about 11 %: two whole checks at once, on two threads each, took 253 s, against 220 s for
one check on four threads, so a pair of passes would take about 32 s together instead of
55 s one after the other. Reaching it needs the lever-arm pass to start from a rotation
artifact that is not finished yet (its policy status waits for the feedback check), and
two passes sharing the scan store and the progress display. That is more moving parts in
the estimator the IMU-LiDAR claims rest on than 11 % is worth.

## Real bags with /tf_static

The zero-config path (no `--tf`, candidate read from the bag's `/tf_static`) was
first exercised only on synthetic bags and our own KITTI conversions. These are
third-party ROS 2 bags that ship their own `/tf_static`, run with calibrex 0.5.0
plus the fixes listed below. Nothing here is a benchmark: none of these bags
yields a `pass`, `warn` or `fail`, and that is the honest result. Licenses were
not shipped with the local copies and were not verified; check each source before
redistributing anything. No data from these bags is committed.

Bugs found by this exercise (all fixed, with unit tests):

- **CameraInfo with end padding.** Autoware's CDR `CameraInfo` carries 3 trailing
  zero bytes (alignment padding after the final `uint8`); the decoder rejected it
  (`payload has 3 trailing byte(s)`) and `camera-imu` ended `estimator_error` on
  every camera. Zero padding to a 4-byte multiple is now accepted for `CameraInfo`
  and `Image`; any other tail is still rejected.
- **Draco-encoded cloud picked as the LiDAR.** Koide's `/points2/compressed` is a
  Draco blob typed `sensor_msgs/msg/PointCloud2`, sorted before its decompressed
  twin, so the estimator tried to read it as points (garbage, `invalid value
  encountered in cast`). Topics whose first message is not a raw point array are
  now recorded with `ignored_reason` (optional topic field) and fill no sensor slot.
- **Identity candidates presented as a check.** Autoware's concatenated cloud and
  its IMU are both stamped in `base_link`, so `imu-lidar` and the vehicle pairs
  planned an identity transform `base_link`/`base_link`. They are now skipped with
  the new reason code `degenerate_frames` (an added enum value; the artifact
  stays `slac.calibration_check/v0.1`).

### Autoware `all-sensors-bag1`

- **Origin.** `migrated/autoware_data/all-sensors-bag1` (Autoware sample data, a
  real vehicle; sqlite3, 36.5 s). No license file accompanies the local copy;
  not verified.
- **Frame tree.** `/tf_static` (1 message) gives 14 frames, one root `base_link`:
  `base_link` > `sensor_kit_base_link` > {`camera_{left,right,top}/camera_link` >
  `.../camera_optical_link`, `gnss_ins_link`, `velodyne_{front,left,right}_base_link`
  > `velodyne_*`}. Sensor frame ids are found in the tree except `/gnss/fix`
  (`POS_REF`).
- **Ignored gracefully.** The applanix custom messages and `VelodyneScan` packets
  have no sensor role and are not listed; `/tf` (dynamic) is not used.
- **Topic mapping.** The cameras map by header to their `camera_*/camera_link`
  frames (not the optical frames; the check composes through the tree either way).
  The concatenated cloud and the IMU map to `base_link`. `/gnss/fix` is
  `UNMAPPED`.

| Pair | Plan (`--vehicle-frame base_link`) | Result |
| --- | --- | --- |
| `imu-lidar` | skipped `degenerate_frames` (both in `base_link`) | (before the fix: `unsupported_sensor`, no per-point time) |
| `camera-imu` x3 | planned (camera link / `base_link`) | inconclusive, `no_judgeable_axes`: roll/pitch/yaw std 15-46 deg over 36 s |
| `camera-focal` | planned | `method_not_wired` when this run was made; with `camera-focal` wired it is skipped `missing_dependency` (camera-imu is inconclusive) |
| `gnss-lidar`, `gnss-imu` | skipped `frame_not_in_tree` (`POS_REF`) | with `--frame-map /gnss/fix=gnss_ins_link`: before, skipped `unsupported_sensor` (cloud has no per-point time); now planned and run on rigid scans, ends `inconclusive` (`estimator_failed`: too few GNSS-covered windows in 36 s), 13 s |
| `lidar-vehicle`, `imu-vehicle` | skipped `degenerate_frames` | (before the fix: `lidar-vehicle` inconclusive in 98 s, no axis constrained) |
| `lidar-lidar`, `ins-lidar`, `lidar-wheel_odometry` | skipped `missing_topic` | - |

Runtime: plan 2.7 s; all three `camera-imu` pairs 67 s (OpenCV, intrinsics from
`CameraInfo`); a repeat with a changed candidate 28 s.

**Known-bad.** A `--tf` file turning `camera_left/camera_link` by +1 degree about
its z axis leaves `camera-imu` for that camera `inconclusive`
(`no_judgeable_axes`), the same as the deployed candidate. The verdict does not
flip because the estimator constrains no axis on 36 s of driving; the check
refuses to judge rather than passing or failing. Whether the verdict would flip on a longer
recording was not tested.

Limitations: the 36 s bag is too short for the camera and GNSS estimators; the
concatenated cloud has no per-point time, so `imu-lidar` is degenerate (cloud and IMU both in `base_link`), `lidar-lidar` has one cloud, and `gnss-lidar` (rigid scans, with `--frame-map`) has too little RTK-grade coverage in 36 s; because
the cloud and the IMU are in `base_link`, the physical Velodyne and IMU
extrinsics are not checkable from this bag at all. The IMU "frame" of
`camera-imu` is `base_link`, i.e. the check compares the camera with the
already-rotated IMU stream.

#### Update: raw Velodyne packets give per-sensor clouds and a LiDAR-LiDAR verdict

The same bag holds the raw packets of the three Velodynes
(`/sensing/lidar/{front,left,right}/velodyne_packets`, `velodyne_msgs/msg/VelodyneScan`,
10 Hz, 364 scans each; front is a VLP-16, left and right are VLP-32C) next to the
concatenated cloud. The packets are stamped in the sensors' own frames
(`velodyne_front`, ...) and carry the per-firing time, which removes two of the blockers
above: the cloud is no longer "already in `base_link`" and it has per-point time.
`calibrex check` plans a `VelodyneScan` topic as an ignored `lidar` with a conversion
hint; `tools/velodyne_scan_to_pointcloud2.py` (decoder `calibrex.data.velodyne_packets`,
ROS-independent, from the VLP-16, VLP-32C, HDL-64E and VLS-128 manuals; an HDL-64E or a
VLS-128 needs its `db.xml` or ROS YAML calibration via `--calibration`) writes a derived
bag whose clouds are in the sensor frames:

```bash
python tools/velodyne_scan_to_pointcloud2.py all-sensors-bag1 aw_points \
    --drop /sensing/lidar/concatenated/pointcloud
calibrex check aw_points --vehicle-frame base_link --plan
```

The plan then lists `imu-lidar` (`base_link` / `velodyne_{front,left,right}`, the IMU is
stamped in `base_link`, so the extrinsic is the physical sensor-kit-to-Velodyne mount),
`lidar-lidar` x3 and `lidar-vehicle` x3 as `planned`.

**Decoder verification** (`tools/validate_velodyne_decode.py`). One scan per sensor is
decoded, transformed with the bag's `/tf_static` and compared with the concatenated
`base_link` cloud 0.04 s away (nearest neighbour, points with a reference within 0.5 m,
95 to 96 % of them; the cloud is cropped, and 2.7 m/s over 0.04 s is 11 cm if the scans
were not the same):

| Sensor | Median | 90th percentile | within 2 / 5 / 10 cm | median per ring |
| --- | ---: | ---: | --- | ---: |
| front, VLP-16 | 0.03 cm | 2.1 cm | 0.90 / 0.92 / 0.95 | 0 to 0.21 cm |
| left, VLP-32C | 1.8 cm | 11.8 cm | 0.53 / 0.78 / 0.88 | 0.4 to 2.4 cm |
| right, VLP-32C | 3.1 cm | 13.5 cm | 0.32 / 0.68 / 0.85 | 0.4 to 4.2 cm |

The VLP-16 reproduces the cloud to sub-millimetre (the concatenated cloud is the same
scan). Fitting each VLP-32C laser's azimuth offset and elevation to the concatenated cloud
returns the manual's constants within 0.06 deg for all 32 lasers (elevation to 0.01 deg),
with a common azimuth bias of -0.06 deg on the left and +0.06 deg on the right: opposite
signs, so it is a difference between the `/tf_static` yaw and the one used to build the
cloud, not a decoder constant (1 mrad at 25 m is 2.5 cm, the residual above). The sensor
frame axes are Autoware's (x forward, y left), not the manual's (x right, y forward):
decoding with the manual's axes gives a median of 1 to 1.5 m against the cloud, so the
decoder emits Autoware's axes by default. These Autoware figures were measured before
the VLP-32C decoder applied the head's turn between laser pairs inside a block (below);
the bag is not public, so they were not re-measured.

**Packet formats and their reference clouds.** Kitware's LidarView test recordings
(Apache-2.0, `python3 tools/download_public_dataset.py lidarview_velodyne`, about 210 MB
under `data/public`) pair Velodyne pcaps with the frames LidarView decoded from them.
`tools/validate_velodyne_decode.py --pcap X.pcap --reference X_1.vtp ...` decodes the
packets of each frame and reports, for every reference point, the distance to the
nearest decoded point, plus the per-point time against LidarView's. Over frames 1 to 3
of each recording:

| Recording | Packet format | Median | 90th percentile | Points within 1 mm | Time deviation |
| --- | --- | ---: | ---: | ---: | ---: |
| `VLP_16_Single` | VLP-16 strongest (0x22) | 0.051 mm | 0.22 to 0.31 mm | 98 % | 0.25 us |
| `VLP_16_Dual` | VLP-16 dual (0x22) | 0.166 mm | 0.49 to 0.50 mm | 99 % | 0.26 us |
| `VLP_32c_Dual` | VLP-32C strongest (0x28) | 0.053 mm | 0.22 mm | 99 to 100 % | 0.26 us |
| `HDL_64_Single` | HDL-64E single, LidarView's `HDL_64.xml` | 0.000 mm | 0.000 mm | 100 % | 0.34 us |
| `HDL_64_Dual` | HDL-64E dual, same calibration | 0.000 mm | 0.000 mm | 100 % | 0.20 us |
| `HDL_128` | VLS-128 strongest (0xA1), laser table read from frame 0 (see below) | 0.000 mm | 0.000 mm | 99 % | 0 us at the 2.666 us cycle |

The time deviation is the median difference from LidarView's per-point stamp (whole
microseconds) after removing its convention: LidarView stamps an HDL-64E point relative
to the packet's last firing (288 us, or 172.8 us in dual return, after the first). The
`VLP_32c_Dual` recording is single return despite its name. The VLP-32C median was
1.2 mm before the decoder applied the head's turn between the 2.304 us laser pairs of a
55.296 us block. Two caveats apply to the HDL-64E. Its positions follow LidarView's
correction model, and the manual's two-point distance interpolation (`distCorrectionX/Y`,
applied by the ROS driver) differs by a few centimetres. Its single-return packets do
not say whether they hold the strongest or the last return.

The VLS-128 needs more care because its reference does not come with its calibration.
LidarView's `HDL_128` recording (2019) is a VLS-128 whose reference frames were decoded
with a calibration file that is no longer published. Its 128 (elevation, azimuth offset)
pairs are those of LidarView's `Alpha_Prime.xml` (which the ROS driver's `VLS128.yaml`
also holds), in another channel order, with channel 38 at (0, 0). So the comparison
above reads that channel order back from frame 0 and checks frames 1 and 2 against it:
banks, 4 mm units, the azimuth advance inside a firing sequence and LidarView's
0.01 deg rounding all match exactly (median 0.000 mm over 185 000 points per frame).
The laser table itself is not tested by this recording. The firing cycle changed with
firmware 5.2.3.0 from 2.666 us to 2.89 us. The decoder uses 2.89 us; LidarView stamped
this recording with 2.666 us, and with that cycle every point's time matches its
reference up to one constant. With 2.89 us the per-point times differ by up to about
13 us (0.05 deg of turn at 600 rpm), and the positions are the same either way. Decoded
with `Alpha_Prime.xml` as published, this recording's surfaces come out flatter than
with the 2019 channel order: the residual of a plane through 12 neighbours has a median
of 8.5 mm against 9.9 mm, and a 75th percentile of 12.7 mm against 19.5 mm. That
suggests the published file fits this unit and the 2019 reference used another one.
Give a VLS-128 its own calibration.

Every other format is refused with its name, by `velodyne_scan_to_pointcloud2.py` and in
the `calibrex check` plan:

- HDL-32E (0x21) and VLP-16 Hi-Res (0x24). Earlier versions decoded both as a VLP-16;
  their elevations differ.
- VLP-32A/B (0x23). LidarView's `VLP_32c_Single` recording is one; decoded with VLP-32C
  constants it misses LidarView's cloud by an 11 mm median.
- Velarray, VLP-32C and VLS-128 dual return, and an HDL-64E or a VLS-128 without its
  calibration.

`VelocityReport` (header and three float32) was verified on the 873 real messages of
`migrated/autoware_data/sample-rosbag` (`autoware_vehicle_msgs`; 30 s, 0 to 13.1 m/s). That
bag has no `/tf_static`, so `calibrex check` cannot run on it without a `--tf` file.

Result of running it (36.5 s, current main, converted bag with Autoware axes):

| Pair | Result |
| --- | --- |
| `lidar-lidar` front / left (rigid scans, 193 s) | **`pass` (partial: roll, pitch, yaw, x, z)**: roll / pitch / yaw 0.10 / 0.014 / 0.022 deg of 0.5, x 0.022 of 0.028 m, z 0.014 of 0.02 m; `y` unchecked (its 5 cm control was not detected) |
| `lidar-lidar` front / right | **`pass` (partial: roll, pitch, yaw, y, z)**: 0.13 / 0.034 / 0.035 deg, y 0.002 m, z 0.016 m; `x` unchecked |
| `imu-lidar` front (rotation only) | `inconclusive`, `no_judgeable_axes`: roll / pitch / yaw std 7.3 / 3.8 / 6.1 deg, plus the motion reason below |
| `imu-lidar` left, right; `lidar-lidar` left / right; `lidar-vehicle` x3; `gnss-lidar` | not run (about 4 to 25 min per pair on rigid scans); the first two are expected to be inconclusive for the motion reason below |

The LiDAR-LiDAR verdicts need no rotation about every axis because the two LiDARs are
rigid on the same vehicle: the relative pose of two sensors is observable from straight
driving over structure. The IMU and GNSS pairs need the vehicle's own rotation, which this
drive does not have. From the bag itself: the IMU runs at 100 Hz, the integrated gyro
rotation over the 36.5 s is at most 1.5 deg about z (peak 0.9 deg/s) and a few degrees
about x and y (vibration), and the NavSatFix path is a straight 97 m diagonal at about
2.7 m/s. `calibrex check` now says so: for `imu-lidar` and `camera-imu` ending
`no_judgeable_axes` the reason ends with "recording too short or too static: 37 s with
integrated IMU rotation x ... y ... z ...; need about 60 s or more and turns or tilts
about the IMU ... axis (at least ~10 deg)", or 50 s for `camera-imu` (a heuristic computed from the recording's own
gyro).

**Known-bad control (real data).** A `--tf` file perturbing the left or right Velodyne
(`tools/make_check_frames_perturbation.py`, about the parent z axis; `lidar-lidar`
estimates served from the cache) turns the verdict from `pass` to `fail`:

| Candidate | `lidar-lidar` verdict | Judged axis |
| --- | --- | --- |
| deployed `/tf_static`, front / left | `pass` | yaw 0.022 of 0.5 deg |
| left +1 deg yaw | `fail` | yaw 1.02 of 0.5 deg |
| left +3 deg yaw | `fail` | yaw 3.02 of 0.5 deg |
| left +5 cm x (parent frame) | `fail` | x 0.072 of 0.028 m |
| deployed `/tf_static`, front / right | `pass` | yaw 0.035 of 0.5 deg |
| right +3 deg yaw | `fail` | yaw 3.03 of 0.5 deg |

The deployed sensor-kit extrinsics are therefore consistent with the data to a few hundredths
of a degree for these two LiDAR pairs on this recording.

What to do: record at least 60 s that includes a left and a right turn (a slalom or
figure-eight) with the cameras seeing texture; then the same command applies unchanged.

Other items that block Autoware vehicle pairs on this bag: `/vehicle/status/velocity_status`
is an `autoware_auto_vehicle_msgs/VelocityReport` topic with 0 messages (the check now
decodes `VelocityReport` as wheel speed and yaw rate, additively, but has no data here);
the applanix `ins_solution_49` topic is a custom message, not `nav_msgs/Odometry`, so
`ins-lidar` has no INS topic.

### Koide hard-localization `indoor_easy_01` and `indoor_easy_02`

- **Origin.** `koide_hard_localization/sequences/indoor_easy_0{1,2}` (Koide's hard
  point-cloud localization dataset, hand-held; sqlite3, 139 s). License not
  recorded with the local copy; not verified. The directory also holds a
  zero-byte `indoor_easy_0N_0.db3`; the real storage is the file named by
  `metadata.yaml`.
- **Frame tree.** `/tf_static` (2 messages) gives 6 frames, root `camera_base`:
  `camera_base` > {`camera_body`, `camera_visor`, `depth_camera_link`} and
  `depth_camera_link` > {`imu_link`, `rgb_camera_link`}. `/imu` maps to
  `imu_link` and both clouds to `depth_camera_link`.
- **Clouds.** `/points2/decompressed` is a plain x/y/z `PointCloud2`;
  `/points2/compressed` is Draco and is ignored (`ignored_reason`).

| Pair | Plan | Result |
| --- | --- | --- |
| `imu-lidar` | planned (`imu_link` / `depth_camera_link`) | before: skipped `unsupported_sensor` (no per-point time field); now runs on rigid scans, see "Clouds without per-point time" |
| `lidar-vehicle` (`--vehicle-frame imu_link`) | planned | not run (hand-held rig) |
| `imu-vehicle` | skipped `degenerate_frames` | - |
| others | skipped `missing_topic` | - |

Re-checked on current main (rigid scans, `indoor_easy_01`): `imu-lidar` is `pass (partial:
roll, pitch, yaw only)` (0.08 / 0.66 / 0.06 deg of 1.5), and a `--tf` file turning `imu_link`
by +3 deg about z (`tools/make_check_frames_perturbation.py`) gives `warn` (yaw 2.94 / 1.5
deg), the known-bad control worsening the verdict on real data. This is the only bag in this
section with a verdict.

Both sequences give the same plan (2.4-2.6 s). Limitation: the "LiDAR" is a depth
camera cloud without per-point time, so the IMU-LiDAR estimator, which deskews
each scan, cannot run in its normal mode; the rigid-scan result is in "Clouds without
per-point time" above.

### Aqua `beach_pond_ros2` (plan only)

- **Origin.** `aqua_localization/mbes_slam/beach_pond_ros2` (an underwater
  multibeam-sonar SLAM recording, converted to MCAP/ROS 2 from
  `seaward.science/files/pos-datasets/bag/beach_pond.tar.gz`; 9474 s). License not
  recorded locally; not verified.
- **Frame tree.** `/tf_static` (1 message) gives 14 frames, root `base_link`
  (`norbit`, `ustrain_imu`, `gps_port`, `gps_stbd`, `wassp`, `nortek_dvl`,
  `rbr_ctd`, `gantry`, ...). The MCAP + `/tf_static` path works end to end: all
  sensor topics map by header (`/norbit/detections` to `norbit`, both IMU topics
  to `ustrain_imu`, `/nav/sensors/navsat/ubx_pos/fix` to `gps_stbd`).
- **Plan** (unchanged on current main). `imu-lidar` (`ustrain_imu` / `norbit`), `gnss-lidar` (`gps_stbd` /
  `norbit`) and `gnss-imu` are `planned`; `ins-lidar` and `lidar-wheel_odometry`
  are skipped `missing_topic` and name `/nav/processed/odometry` as an odometry
  topic of unknown kind (`--topic-kind`); the rest are skipped. Plan time 2.9 s on
  a 9474 s bag.
- **Limitation.** The role comes from the message type, so the sonar
  `PointCloud2` counts as a "lidar" and the plan lists pairs that make no physical
  sense for a sonar. No estimator was run on it.

### FAST-LIVO `hku1` and `hku2`: JPEG camera and Livox `CustomMsg`

The first real recordings with a `CompressedImage` camera and a Livox `CustomMsg` LiDAR
are two handheld FAST-LIVO sequences, from the ROS 2 MCAP conversion on Hugging Face
(`DapengFeng/MCAP`, `FAST-LIVO/hku1` and `FAST-LIVO/hku2`, 128 s and 105 s). They hold a
Livox Avia (`/livox/lidar`, `livox_ros_driver/msg/CustomMsg`, 10 Hz), its built-in IMU
(`/livox/imu`, 200 Hz) and two hardware-triggered 1280 x 1024 JPEG cameras
(`/left_camera/image/compressed`, `/right_camera/image/compressed`, 10 Hz). There is no
`CameraInfo`, no TF, and the image `frame_id` is empty. Both are development data for the
tool, not evidence for a claim.

The candidate is FAST-LIVO's own configuration: `config/avia.yaml` (`Rcl`, `Pcl` for the
left camera, and `extrinsic_T` with `R = I` for the LiDAR in the IMU frame), plus
`config/camera_pinhole.yaml`. Those intrinsics are for 640 x 512 and were doubled for the
full-size JPEGs. The camera went into a Kalibr camchain whose `rostopic` is the raw
`/left_camera/image`, which also maps the compressed topic to its camera. The LiDAR went
into a `slac.check_frames` file. The LiDAR and the IMU share the header frame
`livox_frame`, so the IMU is mapped explicitly:

```bash
calibrex check hku2 --tf fastlivo_camchain.yaml --tf fastlivo_frames.yaml \
  --frame-map /livox/imu=imu --html check.html
```

FAST-LIVO's own `config/avia.yaml` and `config/camera_pinhole.yaml` can now be given
directly. The config names the frames `imu`, `lidar` and `left_camera/image` and maps
`/livox/lidar` and `/livox/imu` to them, so no `--frame-map` is needed; the camera file's
640 x 512 intrinsics are scaled x2 to the 1280 x 1024 JPEGs:

```bash
calibrex check hku2 --tf avia.yaml --tf camera_pinhole.yaml --html check.html
```

On `hku2` this gives the same `camera-lidar` and `imu-lidar` results as the hand-built files
(`imu-lidar` roll −1.06, pitch −1.00, yaw +0.21 deg, clock offset 7.1 ms; `camera-lidar`
roll −0.20, pitch 0.05, yaw 0.25 deg, from the same 63131 edge points).

`calibrex estimate hku2 --tf avia.yaml --tf camera_pinhole.yaml --pairs
imu-lidar,camera-lidar --output est` writes the measured rotations back in FAST-LIVO's own
terms, `est/fast_lio_extrinsics.yaml`. Its `extrinsic_R` carries the IMU turn `imu-lidar`
found (off-diagonal terms of 0.017-0.018, about 1 deg); `extrinsic_T` and the camera's
position stay `avia.yaml`'s and are marked NOT MEASURED: the 2-minute handheld recording
did not observe the lever arm (the y std is 5.1 cm against the 1 cm bound, and x and z
need more rotation than it has).

| Pair | `hku1` | `hku2` |
| --- | --- | --- |
| `camera-lidar` | `pass`: roll 0.25, pitch 0.05, yaw 0.10 deg (tolerance 0.5) | `pass`: roll 0.20, pitch 0.05, yaw 0.25 deg |
| `imu-lidar` | `fail`: IMU turned by roll −1.02, pitch −0.78, yaw +0.24 deg (± 0.03-0.04); clock offset 6.9 ms | `fail`: roll −1.06, pitch −1.00, yaw +0.21 deg (± 0.03-0.04); clock offset 7.1 ms |
| `camera-imu` | `fail`: about the optical axis (the IMU's forward axis) −1.07 ± 0.18 deg; the other axes 0.16 and −0.44 deg; clock offset 12.2 ms | `warn`: about the optical axis −0.82 ± 0.12 deg; the other axes 0.11 and −0.15 deg; clock offset 12.3 ms |
| closure `camera-imu` + `imu-lidar`⁻¹ + `camera-lidar`⁻¹ | `pass` (0.37, 0.27, 0.15 deg) | `warn` on one axis (0.68 deg; the other two within 0.01 deg) |
| which frame | the IMU alone: roll −1.04 ± 0.12, pitch −0.52 ± 0.13, yaw +0.34 ± 0.12 deg (p 0.15) | no single frame (p 0.004) |

The `camera-imu` rows are with the frame-rate stride of [camera-imu: tracking
rate](#camera-imu-tracking-rate). With the earlier fixed stride of 4 it could not estimate on
`hku2`: tracked images were 0.4 s apart, longer than any interval it compares with the gyro.

- **`camera-lidar` passes on both.** It read the JPEG topic through the camchain's raw
  topic, and the CustomMsg scans with their `offset_time`. A single 0.1 s scan of the
  Avia's rosette is sparse. The overlay adds the two following scans, registered to it (the
  drawn scan is the recording's first, so it has no earlier neighbours). With them, near
  points cover the bushes in front, and far ones the building and the trees.

<div align="center" markdown="1">

![calibrex check --html on FAST-LIVO hku2: one Livox Avia scan plus two registered neighbours, drawn through FAST-LIVO's own camera-LiDAR calibration on the left JPEG camera image and coloured by depth; the rosette's loops land on the bushes in front (red) and on the building and trees behind (green and blue)](../assets/calibrex_check_fastlivo/hku2-overlay-candidate.jpg)

</div>
<div align="center" markdown="1">

<sub>The <code>--html</code> overlay of <code>hku2</code> under FAST-LIVO's own
calibration, which passes (roll −0.20, pitch 0.05, yaw 0.25 deg against 0.5; x, y, z not
judged). Written by <code>calibrex check</code> 0.6.0, unchanged; digests and the command are in
[`overlay.json`](../assets/calibrex_check_fastlivo/overlay.json). Data:
FAST-LIVO via <code>DapengFeng/MCAP</code>, CC BY-NC 4.0 (non-commercial).</sub>

</div>

- **Both IMU pairs find the IMU rolled about 1 deg about its forward axis.** `imu-lidar`
  measures it against the LiDAR and `camera-imu` against the camera, which `camera-lidar`
  finds aligned with the LiDAR. These are two independent yardsticks, and they agree on both
  recordings: −1.02 and −1.06 deg from the LiDAR, −1.07 and −0.82 deg from the camera.
  FAST-LIVO's `R = I` is the Avia's design alignment, not a calibration. A built-in IMU
  rolled by about 1 deg is the simplest reading.
- **The IMU's pitch is not settled.** `imu-lidar` reads −0.78 and −1.00 deg about the IMU's
  y axis, and `camera-imu` −0.4 and 0.1 deg about the matching camera axis. On `hku1` the
  rig closes and the IMU alone explains every pair (pitch −0.52 deg). On `hku2` the two IMU
  pairs differ by 0.68 deg on that axis, and no single frame explains them. One of the
  methods is biased there on this sensor; these recordings cannot say which.
- **`camera-focal` stays `inconclusive`** on `hku2`: the focal-length ratio stds (0.013 and
  0.006) exceed the 0.005 bound on a 10 Hz handheld recording.
- Each run took about 10-12 min, mostly `imu-lidar`. Tracking needs OpenCV.

**Half-recording screen of the IMU pitch (stopped, unresolved).** One screen was run on
`hku2` with its rule fixed in advance. The bag was split at its middle into two halves of
about 52.6 s, and `imu-lidar`, `camera-imu` and `camera-lidar` were run on each. The rule:
a method whose IMU-pitch reading moves by more than 0.3 deg between the halves, while the
other's moves by less, is the less stable one on that axis; otherwise the question stays
open and the screen stops.

| Half | `imu-lidar` IMU pitch | `camera-imu`, matching axis | closure |
| --- | --- | --- | --- |
| first | −1.01 ± 0.10 deg | +0.10 ± 0.15 deg | `warn` on that axis (0.71 deg) |
| second | −0.91 ± 0.06 deg | not judged (unobservable) | `pass` on the two judged axes |

`imu-lidar` moved by 0.10 deg. `camera-imu` could not be measured on the second half, so
the rule did not resolve the question, and the screen stopped there. Every half still shows
the IMU rolled by about 1 deg about its forward axis.

### Newer College 2021 `math-easy`: four JPEG cameras, Ouster OS0-128, ROS 1 lz4

A second rig: the Newer College 2021 handheld collection (Ouster OS0-128 and Alphasense
cameras, Hugging Face `ori-drs/newer_college_dataset`, CC BY-NC-SA 4.0), recording
`2021-04-07-13-52-31_1-math-easy.bag` (1.84 GB, 37.8 s). It is a ROS 1 bag with lz4
chunks, which need `calibrex[rosbag1-lz4]`. It holds:

- four 720 x 540 mono JPEG cameras at 30 Hz (`/alphasense_driver_ros/camN/compressed`);
- the Alphasense IMU (200 Hz) and the Ouster IMU (100 Hz);
- `/os_cloud_node/points` (`PointCloud2`, 10 Hz, frame `os_sensor`).

There is no `CameraInfo` or TF. The candidate comes from the dataset's Kalibr camchain for
cam0 and cam1 (equidistant), whose `rostopic` names the raw topics. The LiDAR comes from
`os_imu_lidar_transforms.yaml`, as a `slac.check_frames` file: `os_sensor` in the Alphasense
IMU frame, and the Ouster IMU in `os_sensor`. cam3 and cam4 have no calibration and stay
unmapped. All thirteen planned pairs ran in 24 min:

| Pair | Result |
| --- | --- |
| `camera-camera` cam0 / cam1 | `pass`: every rotation axis within 0.04 deg |
| `camera-lidar` cam0 | `warn`: roll 0.50 (tolerance 0.5), pitch 0.40, yaw 0.25 deg |
| `camera-lidar` cam1 | `pass`: pitch 0.35 deg judged; roll and yaw tolerances wider (1.38, 0.79 deg) |
| closure cam0-LiDAR + cam1-LiDAR + cam0-cam1 | `pass` |
| which frame | `os_sensor` alone: roll +0.20, pitch +0.40, yaw −0.38 deg (± 0.11-0.14), x −1.8 cm |
| `imu-lidar`, Alphasense IMU | `pass` on the x lever arm only; rotation not constrained (std 0.15-0.20 deg) |
| `imu-lidar`, Ouster IMU | `pass` on pitch only (0.28 deg) |
| `camera-imu`, four camera / IMU pairs | `inconclusive`: no axis's known-bad control was detected |
| `camera-focal`, four pairs | `inconclusive` (ratio stds 0.006, above the 0.005 bound) |

- **Every input path ran on this rig:**
  - the ROS 1 lz4 bag;
  - the JPEG topics, matched to the camchain through their raw topic names;
  - the 30 Hz cameras, tracked every third image (about 10 Hz);
  - the 128-beam cloud.
- **The camera / LiDAR calibration is consistent.** The stereo pair passes, the two
  camera-LiDAR estimates close against it, and a single frame (the Ouster sensor) explains
  them. Its 0.2-0.4 deg is near the edge-alignment floor of 0.5 deg. The reference mixes
  CAD values with Kalibr results.
  The cam0 overlay shows the roofline, the tower and the windows of the building under the
  points.
- **37.8 s is too short for the IMU pairs.** Almost no rotation axis of `imu-lidar` or
  `camera-imu` is constrained, and the check says so axis by axis rather than judging.
  Longer collections of this dataset (for example the 119 s `stairs`) would be needed.

### Remaining gaps

- The Autoware bag's raw Velodyne packets (see "raw Velodyne packets" above) give real
  `lidar-lidar` verdicts (front / left and front / right `pass`, a perturbed tf `fail`);
  the IMU and GNSS pairs stay `inconclusive` because the 36 s drive is straight and a
  recording with turns is needed.
- Per-point time is optional: `imu-lidar`, `lidar-lidar` and `gnss-lidar` run clouds
  without it as rigid scans (see "Clouds without per-point time"). The Autoware
  concatenated cloud has none: `imu-lidar` is skipped `degenerate_frames` there,
  `lidar-lidar` has one cloud, and `gnss-lidar` (with `--frame-map`) is
  `inconclusive` on 36 s of data. No real bag here newly became judgeable.
- No bag here has the length or motion to give a verdict: the real-bag verdict
  tables remain the Phase B/C results above.
- None of these bags had a `CompressedImage` camera or a Livox `CustomMsg` LiDAR. The
  check now reads both (see [Compressed camera images](#compressed-camera-images) and
  "LiDAR support" under [Runtime controls](#runtime-controls)), but neither has been
  exercised on these bags.
- Sensor-class is not inferred beyond the message type (sonar counts as LiDAR).

## Plan and run a bag in the browser

**[Open the bag check page](../app/check.html)** to run `calibrex check` on your own bag
without installing anything. It is the same code as the command line
(`calibrex.check.browser` calls `build_calibration_check` and `build_bag_estimate`), running
under [Pyodide](https://pyodide.org) in a Web Worker. In two steps:

1. **Plan.** The candidate sources and the frame tree it read, each sensor topic with its role,
   frame and frame source (and why a topic was ignored), and every sensor pair as *can be
   checked* or skipped with its reason code (`calibrex check --plan`). A pair that a
   run would skip for its data (an IMU or camera that is too slow, no accurate GNSS fix) is
   marked *would be skipped* and left unticked.
2. **Run in the browser.** Pick the pairs, a duration cap (default 60 s of the bag) and a mode,
   and the pair estimators run in the worker, with a progress bar per pair and per scan
   (the `CheckProgress` events of the run, posted from the worker).
   *Check* judges the candidate (from `/tf_static` or the `--tf` file you dropped) and shows
   the per-axis verdicts as the same HTML report as `--html`, with downloads of the
   `slac.calibration_check/v0.1` JSON and the report. *Estimate* measures the frames from the
   data (`calibrex estimate`) and offers `frames.yaml` and the other exports for download.
   Every result lists the equivalent CLI command; the artifact notes that it was computed in
   the browser on the first N seconds.

```bash
calibrex check my_bag --tf rig.urdf --vehicle-frame base_link --max-duration-s 60 --output check.json --html check.html
```

### What runs in the browser

The estimators import numpy, scipy and the bag readers only (OpenCV is imported lazily, by
the camera pairs). Pyodide 0.27.2 ships numpy, scipy, pydantic, PyYAML, sqlite3, zstandard
and `opencv-python` 4.10, so every pair can run; the table lists the practical limits.

| Pair | Needs | In the browser |
|---|---|---|
| `lidar-vehicle`, `ins-lidar` | scan-to-scan LiDAR odometry (numpy, scipy `cKDTree`) | Runs, matches the CLI on KITTI (below). The slow ones: about 2x the native time. |
| `imu-vehicle` | INS twist only (numpy, scipy) | Runs in seconds; matches the CLI on KITTI to better than 1e-6. |
| `lidar-wheel_odometry` | wheel twist plus LiDAR odometry | Matches the CLI on KITTI `k0015` with `--topic-kind /oxts/twist=wheel` (1e-8). |
| `imu-lidar` | native registration, gyro / map evidence (numpy, scipy) | Matches the CLI on Koide `indoor_easy_01` (4.4 GB bag, 1e-8) and on RTK-SLAM `construction_seq1` (13 GB bag, 5e-7). Slow: keep the cap small. |
| `lidar-lidar` | map registration (numpy, scipy) | Matches the CLI exactly on NTU VIRAL `tnp_01` (a 22 GB bag read through WORKERFS). |
| `gnss-lidar` | LiDAR odometry plus the GNSS track | Matches the CLI on KITTI and on RTK-SLAM. |
| `gnss-imu` | composes `gnss-lidar` with `imu-lidar` (needs both to solve a lever arm) | Gives the CLI's `missing_dependency` skip on a 30 s RTK-SLAM slice; a solved composition needs the full imu-lidar run (about 90 min natively) and was not run in the browser. |
| `camera-imu`, `camera-focal` | OpenCV (`opencv-python` 4.10, 50 MB, loaded on demand) | Same verdicts as the CLI on Hilti exp21 (estimates differ by up to 0.18 deg, see below; OpenCV 4.10 against the CLI's 4.14). Use the Camera field for a multi-camera bag. |
| `camera-lidar` | numpy, scipy (no OpenCV); Pillow, loaded on demand, for compressed images | Matches the CLI on the KITTI demo bag (`calibrex demo kitti-check`) to better than 1e-12, and on a synthetic bag with PNG images. |
| `camera-camera` | OpenCV, as for `camera-imu` | Matches the CLI on a synthetic stereo bag (1e-9); not compared on real data in the page. |
| `radar-imu` | numpy, scipy | Matches the CLI on the `calibrex demo check` bag (2e-7). |

Limits that apply to all of them:

- **Memory.** Each Python WebAssembly runtime has a 32-bit address space. The browser run
  reuses decoded scans up to 512 MiB in total (`ScanStore`; the CLI default is 2 GiB),
  split into 256 MiB per worker when two are requested. Two workers each load Python and its
  packages and each have a separate read-ahead cache (up to 32 MiB). The bag is never loaded
  whole: sqlite and the MCAP reader pull it through WORKERFS, 1 MiB at a time.
- **Streaming.** Every estimator reads the bag as a stream and stops at the duration cap; with
  a cap of 0 the whole bag is read, which can take very long.
- **Speed.** Wasm runs the numeric code about 2x slower than native. Run the whole bag with
  the CLI.
- **CPU parallelism.** Check mode offers one worker (the default, lower memory) or two
  independent Python workers. Dependent pairs stay together: `gnss-imu` with selected
  `imu-lidar`/`gnss-lidar` inputs, and `camera-focal` with `camera-imu`. Vehicle pairs that
  reuse LiDAR odometry also stay together. Rig closure and rotation attribution are rebuilt
  from all original float64 estimates. No sensor frames are dropped or duration caps changed.
  Estimate mode and checks with only one independent group use one worker. This works on
  GitHub Pages without special response headers. It does not enable Python threads or GPU
  computation. The estimator disk cache remains off.
  While the second worker prepares, the first starts a pair group. Whichever becomes free
  first takes the other group, so a short check need not wait for Python to start a second
  time. An idle second runtime may finish loading for a later check; if its startup fails,
  the first worker continues. Choose two workers for longer or repeated checks with multiple
  independent groups. Reported wall time includes any additional startup the check waited
  for, file access and report assembly. `execution` in the page's run payload records
  requested/used workers, runtime count, the worker assigned to each partition,
  partitions, timings, scan-cache budgets and allocated Wasm linear memory (not peak RSS).
  Cancel or failure of an active pair check terminates all runtimes belonging to the run.
  The wheel builder records its content digest for a URL cache key; both browser pages
  fetch a fresh manifest. A protocol cache key on Worker URLs keeps older workers without
  request IDs from being reused after deployment.
- **Not available.** ROS 1 `.bag` files, `lz4`-compressed MCAP chunks and the verdict options
  (`--k`, floors); `--topic-kind` is the Topic kinds box and `--camera` the Camera field. If the
  browser itself cannot run a pair (an estimator error or a missing package) the page shows
  the exact `calibrex check ... --pairs NAME` command to run it locally.

Verified on a KITTI drive (`k0015`, 545 MB `.db3` picked through the file input, vehicle frame
`base_link`, first 15 s): the browser and `calibrex check --max-duration-s 15` give the same
verdicts (`warn`; `lidar-vehicle`, `imu-vehicle` warn, `ins-lidar` pass, `gnss-lidar`
inconclusive) with the same numbers to better than 1e-5 relative (`lidar-vehicle` and
`imu-vehicle` to better than 1e-6). The browser took 88 s and the CLI 46 s.

Verified on real bags, with the same duration cap in the page (headless Chrome, files picked
through the file input) and in `calibrex check --no-cache` (OpenCV 4.14 and numpy 2.5 natively,
Pyodide 0.27.2 in the page). The machine was shared and heavily loaded during these runs
(load average 20 to 40), so the runtimes are only indicative. "Max rel. diff" is over every
numeric field of the two `slac.calibration_check/v0.1` artifacts (runtimes and paths excluded).

| Bag, pair(s), cap | Verdict browser / CLI | Max rel. diff | Browser / CLI runtime | Browser peak memory |
|---|---|---|---|---|
| KITTI `k0015`, `lidar-wheel_odometry` (`--topic-kind /oxts/twist=wheel`), 15 s | warn / warn | 1e-8 | 49 s / 45 s | not measured |
| Koide `indoor_easy_01` (4.4 GB `.db3`), `imu-lidar`, 70 s | inconclusive / inconclusive | 2e-8 | 592 s / 381 s | 1.3 GB (CLI 2.2 GB) |
| NTU VIRAL `tnp_01` (22 GB `.db3`, `--tf` design `T_Body2Lidar`), `lidar-lidar`, 30 s | fail / fail | 0 (identical) | 199 s / 127 s | 1.1 GB |
| RTK-SLAM `construction_seq1` (13 GB `.db3`, `--tf calib.yaml`), `imu-lidar`, `gnss-lidar`, `gnss-imu`, 30 s | inconclusive, inconclusive, skipped / same | 5e-7 | 2057 s / 905 s | 2.4 GB |
| Hilti exp21 (16 GB `.db3`, `--tf` camchain, Camera `/alphasense/cam0/image_raw`), `camera-imu`, `camera-focal`, 30 s | inconclusive (`camera-imu` pass, partial: pitch, yaw; `camera-focal` inconclusive) / same | 1.0 (estimates, see below) | 863 s / 62 s | not measured |

Notes on the rows:

- The RTK-SLAM and Koide slices are too short for a verdict (`no_judgeable_axes`): the
  comparison is of the estimates, standard deviations and excitation figures, which agree.
  A longer cap gives a verdict but takes hours natively.
- Hilti `camera-imu`: the same verdict, but the estimated errors differ (pitch 0.370 against
  0.435 deg, yaw 0.175 against 0.005 deg, clock offset 2.31 against 2.03 ms, each within one
  to two standard deviations): the feature tracker of OpenCV 4.10 (Pyodide) is not bit-equal
  to 4.14. The CLI is deterministic (two runs gave the same numbers). Expect small differences
  on the camera pairs; they are not bit-reproducible across OpenCV builds.
- The RTK-SLAM bag also holds a Livox `CustomMsg` topic, but both runs used the
  `PointCloud2` `/livox/points`, so the browser decoding of `CustomMsg` is not exercised on
  real data.
- Peak memory is the largest Chrome renderer process sampled every 5 s (the tab's worker
  plus the page); it stays well under the 4 GB WebAssembly limit with the 512 MB scan budget.
- Non-finite numbers (an unobservable `rate_ratio_std` of `inf`) are `null` in the browser
  JSON, because `JSON.parse` rejects `Infinity`; the CLI artifact keeps `Infinity`.

### The rest of the page

- **Data stays in the page.** Dropped files are never uploaded.
- **Large bags.** The files are mounted with Emscripten WORKERFS, which serves reads from
  your file on demand (with a 1 MiB read-ahead), so a multi-gigabyte `.db3` is never copied
  into memory. A 4 GB `.db3` plans in a few seconds. For an `.mcap`, also add its
  `metadata.yaml`; without it the whole file is scanned for its channels. `zstd`-compressed
  MCAP chunks work; `lz4` chunks need the command line.
- **Inputs.** The bag's `metadata.yaml` and storage file(s) (or a whole folder, or a bare
  `.mcap`), optional `--tf` calibration files of the formats above, an opt-in vehicle frame
  ([why](#vehicle-pairs-are-opt-in)) and `--frame-map TOPIC=FRAME` lines. The sample button
  plans a 266 KB synthetic bag (`tools/build_check_sample_bag.py`).
- **Cancel.** Python cannot be interrupted mid-run, so Cancel restarts the worker (a few
  seconds); the plan is kept.

`tools/check_browser_check_page.mjs` drives the page in headless Chrome (the sample, in plan,
check and estimate modes, or your own files with `--run`) and `tools/check_browser_page.mjs`
runs its Python calls under Pyodide in Node. Manual verification on a real bag:

```bash
python tools/build_browser_wheel.py && python -m http.server 8124 --directory docs &
node tools/check_browser_check_page.mjs --bag my_bag/metadata.yaml --bag my_bag/my_bag_0.db3 \
    --vehicle-frame base_link --run --cap 15 --out /tmp/checkpage
calibrex check my_bag --vehicle-frame base_link --max-duration-s 15 --no-cache --output native.json
```

### Experimental WebGPU objective batches

`docs/app/edge-gpu.js` and
`calibrex.solvers.browser_webgpu_edge_adapter.BrowserWebGpuEdgeObjective` provide
an explicit asynchronous development API for the offline camera–LiDAR edge
objective. The check page still runs its existing CPU estimators. This API scores
supplied candidate poses; it does not run the search, jackknife, held-out controls,
or produce a calibration verdict.

The adapter uploads every prepared image, point and weight once, evaluates all
candidate poses in order, and reads back one score per pose. Projection supports
pinhole, radial–tangential (including the rational denominator), and equidistant
distortion. The fixed denominator counts points outside the image as zero,
matching `EdgeObjective`. Batches larger than 64 poses are split without dropping
work. The portable limits are 128 MiB per storage buffer and 256 MiB of owned GPU
buffers; oversized inputs fail explicitly.

Load `edge-gpu.js` in the Pyodide Worker, then use the injected JavaScript runtime:

```python
from js import CalibrexEdgeGpu
from calibrex.solvers.browser_webgpu_edge_adapter import BrowserWebGpuEdgeObjective

gpu = await BrowserWebGpuEdgeObjective.create(
    prepared_frames, camera, candidate_transform, runtime=CalibrexEdgeGpu,
)
try:
    scores = await gpu.score_many(candidate_corrections)  # N by 6, degrees/metres
finally:
    gpu.close()
```

The boundary is asynchronous because WebGPU readback returns a Promise; it cannot
be substituted directly into a synchronous SciPy callback. This path uses no
shared memory or cross-origin isolation. It requires a browser with WebGPU in a
secure context (HTTPS or localhost). Missing GPU support, device loss, validation
errors, and timeouts propagate as errors; there is no hidden CPU fallback.
Closing an objective releases its device and buffers. See the
[WebGPU readback API](https://developer.mozilla.org/en-US/docs/Web/API/GPUBuffer/mapAsync)
and [pinned Pyodide buffer API](https://pyodide.org/en/0.27.2/usage/type-conversions.html#buffers).

Run the reproducible developer probe with an existing Playwright installation
and Chrome executable:

```bash
python tools/build_browser_wheel.py
python tools/prepare_browser_webgpu_edge_fixtures.py --out outputs/edge-fixtures
node tools/benchmark_browser_webgpu_edge.mjs \
  --fixture outputs/edge-fixtures/synthetic-48-frames.npz \
  --fixture outputs/edge-fixtures/synthetic-radtan.npz \
  --fixture outputs/edge-fixtures/synthetic-equidistant.npz \
  --out outputs/edge-probe --chrome /path/to/chrome
```

`--playwright-module` accepts an import specifier for an existing installation.
The fixture builder optionally accepts `--a2d2-root PATH` to an **already spent**
local A2D2 camera/LiDAR cache and adds `a2d2-spent.npz`. It prepares all matched
frames with the existing online input adapter, converts its camera axes to
optical axes, and freezes float32 inputs for both controls. Those registered
camera-view points cannot establish independent extrinsic accuracy. Nothing is
downloaded by the fixture builder. The bundled KITTI illustration has flat
images and is unsuitable for this objective benchmark.

The probe compares all 729 six-axis candidates against the same Pyodide NumPy
implementation, with absolute/relative score tolerances of `2e-6`/`2e-5` fixed in
the probe. It retains every score, the first batch including setup/upload/shader
compilation, and three alternating CPU/GPU repetitions including pose transfer
and readback. Python/package startup is recorded separately. Image decoding,
frame preparation and a complete calibration are outside these timings. Reported
GPU buffer allocation is not driver or process peak memory. Float32 score
agreement does not prove identical search decisions near ties; using this API in
the production solver still needs decision and end-to-end validation. The
experimental complete-estimator API below performs CPU confirmation and retains
the ordinary CPU check as the default.

Each new output directory preserves failed attempts. `report.json` records source,
wheel and fixture hashes and embedded fixture provenance; validate it with
`tools/schemas/browser_webgpu_edge_probe.schema.json`. The probe serves only its
frozen inputs on loopback and closes its server and Worker when finished. Adapter
names and driver details are never recorded.

### Experimental WebGPU calibration

`estimate_from_frames_webgpu` runs the offline estimator from synchronized raw
images and point clouds to the existing `slac.camera_lidar_edge/v0.1` artifact:

```python
from js import CalibrexEdgeGpu
from calibrex.solvers.browser_webgpu_edge_adapter import estimate_from_frames_webgpu

artifact = await estimate_from_frames_webgpu(
    raw_frames, camera, candidate_transform,
    runtime=CalibrexEdgeGpu, options=options, provenance=provenance,
)
```

The CPU and asynchronous drivers use one search/evidence workflow. Each
coordinate neighborhood and each axis profile can be evaluated as a batch;
dependent line-search moves remain sequential. Images and points stay in one
resident frame family, and frame masks select the original jackknife folds
without reuploading the images. This path supports at most 64 prepared frames
and the buffer limits above; unsupported inputs fail explicitly. Frame
selection, search bounds and budgets, profile-start adoption, jackknife fits,
held-out controls and the uncertainty floors retain their existing rules.

GPU values screen candidates using the batch probe's fixed precision criterion
(`2e-6 + 2e-5 * abs(CPU score)`). Every possible winner within the resulting
intervals is checked with the original CPU objective, in original order, so
first-occurrence ties are retained. The selected score, scalar search steps and
all held-out control scores use CPU arithmetic. A checked candidate outside its
precision interval aborts the run. These intervals are an empirical screen,
not a universal bound on every device or unseen input; full decision parity
still needs validation on the intended workload.

The artifact records work counts, the precision criterion, allocation and timing
diagnostics under `options.experimental_scoring`, along with backend lineage and
its precision limitation. The ordinary result schema is unchanged. GPU errors
propagate, cancellation releases owned resources, and insufficient samples
return an inconclusive artifact before acquiring a device. The check page and
CLI continue to use their synchronous CPU estimators.

CPU image preparation also uses a rounded max-frontier identity: composing wider
maximum filters reduces the default twenty spill filters to five. Every
float32 multiplication is retained in order, preserving the original pixels;
replacing those multiplications with a power would change rounding. The
Gaussian filters, image scaling and background subtraction are unchanged.

Run the complete-estimator development probe from a checkout:

```bash
python tools/build_browser_wheel.py
python tools/prepare_browser_webgpu_calibration_fixtures.py --out outputs/calibration-fixtures
node tools/benchmark_browser_webgpu_edge.mjs --calibration \
  --fixture outputs/calibration-fixtures/synthetic-raw-12-rotation.npz \
  --fixture outputs/calibration-fixtures/synthetic-raw-12-six-dof.npz \
  --fixture outputs/calibration-fixtures/synthetic-raw-48-rotation.npz \
  --out outputs/calibration-probe --chrome /path/to/chrome
```

The generator reuses the repository's distinct ray-cast test scenes, with raw
images, clouds and provenance in pickle-free NPZ files. It downloads no data and
makes no real-data accuracy claim. The default selection policy is applied to
both estimators, including its ordinary rejection of repeated views.

Report version `calibrex.browser_webgpu_calibration_probe/v0.2` separates ordinary
API timings from instrumented decision replays. Both include preparation, all
search starts, jackknife, controls and artifact construction, with a new GPU
context on every GPU run. It retains complete artifacts and compares decision
traces, candidate budgets and all calibration fields, excluding only declared
backend diagnostics and lineage. Three paired repeats alternate CPU/GPU order;
initial API-session timings include setup but need not have an empty driver
cache. Runtime/package startup and NPZ loading are reported separately, and bag
decoding is outside this probe. `--profile-cpu` adds an auxiliary profile outside
the measured runs. The report schema is
`tools/schemas/browser_webgpu_calibration_probe.schema.json`; regenerate it with
`python tools/browser_webgpu_calibration_probe.py --schema PATH`.

Small batches can lose to the CPU because initialization and readback dominate.
Even eliminating repeated uploads does not establish a useful whole-estimator
gain. This API remains opt-in for development; the objective-only batch ratios
above must not be presented as complete calibration speedups.

### Rechecking Camera-LiDAR candidates

The browser Worker keeps a 128 MiB LRU of image and LiDAR depth edges. Rechecking
the same recording with another TF candidate can reuse this preprocessing. The
first request starts empty. Every input array byte, shape, dtype, layout and
preprocessing setting is bound to its key; changed images, points or settings
are recomputed. Camera intrinsics, candidate visibility, repeated-view selection,
every search start, jackknife and held-out control run again. The cache holds no
calibration result and writes no files. It disappears with the Worker.

Native callers can explicitly share the same bounded cache:

```python
from calibrex.evaluation.camera_lidar_edge import estimate_from_frames
from calibrex.evaluation.edge_preparation_cache import EdgePreparationCache

cache = EdgePreparationCache(max_bytes=128 * 1024 * 1024)
for candidate in candidate_transforms:
    artifact = estimate_from_frames(
        raw_frames, camera, candidate, options=options, provenance=provenance,
        preparation_cache=cache,
    )
cache.clear()
```

The experimental WebGPU API also accepts `preparation_cache`. The CLI retains
its existing behavior. Returned arrays are independent writable copies. The
budget covers retained arrays plus a conservative metadata charge; caller arrays,
returned copies and computations in flight are outside it. Zero disables reuse,
oversize entries are bypassed, and array subclasses retain their original
uncached preprocessing so that extra semantics such as masks are preserved.
`clear()` prevents computations already in
flight from repopulating entries. Diagnostic counters remain cumulative.

Measure three distinct candidates with the unchanged full estimator:

```bash
node tools/benchmark_browser_webgpu_edge.mjs --preparation-reuse \
  --baseline-ref d050acca2ded92938ceacf0149a053917e21f54c \
  --fixture outputs/calibration-fixtures/synthetic-raw-12-rotation.npz \
  --fixture outputs/calibration-fixtures/synthetic-raw-12-six-dof.npz \
  --fixture outputs/calibration-fixtures/synthetic-raw-48-rotation.npz \
  --out outputs/preparation-probe --chrome /path/to/chrome
```

Build the browser wheel and the raw fixtures with the commands above first.
This CPU probe uses one Worker and needs neither a GPU nor cross-origin
isolation. Three alternating pairs each start with a new empty cache and report
the first request, the next two reused requests and their three-request sum.
Cache construction and final clear are included in the sum. Ordinary API timings
include all preparation, search, jackknife, controls and artifact validation;
inter-call reporting, imports, runtime startup, NPZ loading and bag decoding
are outside those intervals. Separate untimed replays compare every objective
array, pose, score and decision against the captured baseline module. Complete
artifacts differ only in the independently checked source commit. Every attempt
and synthetic-input lineage is retained; this makes no real-data accuracy claim.

Validate `report.json` with
`tools/schemas/browser_edge_preparation_probe.schema.json`. Regenerate this
schema with `python tools/browser_edge_preparation_probe.py --schema PATH`.
The same Python tool accepts `--out NEW_DIR --fixture PATH` for a native CPU
comparison against the specified `--baseline-ref`.

### Image preparation for repeated views

Serial preparation can omit image filtering when a near-identical image is
certifiably non-flat and its spinning-LiDAR view is rejected. The cloud, candidate
visibility and repeated-view checks retain their order and rejection reasons.
Solid-state views still receive the complete response when retained. Uncertain
images and native parallel preparation follow the complete image path.

The certificate uses every raw pixel, the last kept image's gradient percentile,
and a conservative bound for the existing Gaussian/Sobel operations. It applies
to ordinary uint8 images and exact power-of-two block downscales; unusual arrays
or filter settings keep the full calculation. Gaussian intermediate precision is
documented in the [SciPy filter notes](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html#notes).
The run owns the previous reference and current working image snapshots, and
the gradient percentile accompanies a cached response. Calibration artifacts and options
retain their existing schemas.

An optional synthetic control contains 48 distinct observations at eight stable
layouts, with small image/range noise within each layout. It exercises rejection
of near-identical views. Moving recordings, or isolated large pixel changes,
may receive no reduction. Generate this control and compare the previous
implementation with the same 128 MiB cache in both versions:

```bash
python tools/prepare_browser_webgpu_calibration_fixtures.py \
  --out outputs/repeated-view-fixtures --stationary-control
node tools/benchmark_browser_webgpu_edge.mjs --preparation-reuse --baseline-cache \
  --baseline-ref 4251f9b974ffcd0886388f193ca7330043e5203a \
  --fixture outputs/repeated-view-fixtures/synthetic-raw-12-rotation.npz \
  --fixture outputs/repeated-view-fixtures/synthetic-raw-48-rotation.npz \
  --fixture outputs/repeated-view-fixtures/synthetic-raw-48-stationary-control.npz \
  --out outputs/repeated-view-probe --chrome /path/to/chrome
```

The native Python probe also accepts `--baseline-cache`. This mode requires a
baseline that explicitly supports the runtime cache, records that both sides
use it, and emits `calibrex.browser_edge_preparation_probe/v0.2`. Validate it with
`tools/schemas/browser_edge_preparation_probe_v2.schema.json`; generate that
schema with `python tools/browser_edge_preparation_probe.py --baseline-cache
--schema PATH`. The original mode and v0.1 schema remain available. The timing
scope and separate exact decision replays are the same as above.

### Request metadata and report loading

Each browser plan, check or estimate request reuses one parsed rosbag metadata document
when its freshly read content matches. The scope owns a copy and limits its
retained entry to 1 MiB, including the text and parsed object graph. Every return
value is independent, including nested collections. The entry is released when
the request finishes or fails; large or unusual documents use ordinary parsing.

The metadata file is read on every access, so same-size edits and restored file
timestamps are observed. Bag digests continue to read the actual input. This
request scope and the caller-owned image/depth cache have separate lifetimes;
calibration results, options and provenance retain their existing schemas.

Visualization exports load their renderer when it is first requested. A browser
check HTML report loads its own renderer and dependencies. Existing imports such
as `from calibrex.visualization import render_html_report` return the original
functions with their signatures and type hints.

Evaluate these changes with complete Worker requests, including bag reads,
calibration and report generation. Keep package startup separate and record it
too. The calibration API probe above omits metadata planning and HTML imports,
so it does not measure the complete effect of these request-level changes.

### Exact score reuse during calibration

The synchronous camera–LiDAR edge solver keeps at most 1024 exact pose scores
within one workflow. Only internal objectives with owned, read-only numeric
snapshots and an immutable standard camera qualify. Keys preserve every bit of
all six float64 pose parameters; no rounding or score approximation is applied.
The solver retains candidate order, first-occurrence ties, line-search steps,
all jackknife fits and held-out controls. Caller-owned objectives and custom or
mutable camera settings use their original scoring method.

Weak references keep the cache from extending an objective's lifetime. Entries
are released on completion or error and never cross calibration calls. Changed
inputs and candidates therefore build fresh objectives. This scope is separate
from the image/depth preparation cache and the browser metadata scope above.
Measure complete Worker requests and startup as well as score-call reductions;
fewer numeric evaluations alone do not establish an application speedup.

## Artifact

`--output` writes `slac.calibration_check/v0.1`: the bag path with a digest
(`metadata.yaml` in full; storage files by name, size and first 64 MiB, the
same scope used by other bag-based artifacts), candidate sources, topics with
roles and frames, the frame tree, per-pair records with the candidate
transform, status and reason, a summary, and provenance. A run adds, as
optional fields: `options` (thresholds and runtime controls), `evidence_dir`,
`overall_verdict`, and per pair `compared_transform`, `axes`, `unchecked_axes`,
`time_offset`, `estimator*`, `runtime_s`, `evidence` (each with `from_cache`)
and `evidence_from_cache`; `options.topic_kinds` records `--topic-kind`.

Each estimator's own schema'd artifact (`slac.imu_lidar_rotation/v0.1`,
`slac.imu_lidar_translation/v0.1`, `slac.lidar_lidar_extrinsic/v0.1`; for the vehicle pairs
`slac.vehicle_frame_rotation/v0.1`, `slac.ins_lidar_hand_eye/v0.1`,
`slac.lidar_wheel_odometry/v0.1`) is written
to `<output stem>_evidence/<pair>_<sensors>[_role].yaml`, referenced from the
pair by relative path and SHA-256 (`evidence`; `evidence_artifact` repeats the
first path). Those files hold the per-DoF estimates, jackknife and known-bad
controls, and policy status.

`--html FILE` writes the self-contained verdict report (see [HTML report](#html-report)).
