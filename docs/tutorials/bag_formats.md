# Bag formats and messages

`check`, `estimate` and `drift` read the bag as it is, with no conversion and no ROS installation;
the format is detected from the file:

| Your bag | Notes |
|---|---|
| rosbag2 directory or `.db3` (sqlite3) | per-message `zstd` / `lz4` needs `calibrex[rosbag2-compression]` |
| ROS 2 MCAP (`.mcap`) | chunks `none`, `zstd` or `lz4` |
| ROS 1 `.bag` | chunks `none`, `bz2` or `lz4` (`calibrex[rosbag1-lz4]` for `lz4`) |

## Damaged and unusual files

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

When some topics of a `.mcap` file are asked for, the summary at
the file's end says which chunks hold them, and the others are not read (so their CRCs
are not checked either). In an uncompressed chunk without a CRC, which is what `ros2 bag record`
writes unless told otherwise, only the messages of those topics are read, by the chunk's own
message index. A chunk that is compressed or has a CRC is read whole. Its small messages (up to 4 KB, such as IMU and
odometry) are then kept in memory, up to 32 MB for a file, so that the next reader of those topics does not
expand the images and clouds around them again. The summary is used only when it lists every channel and
chunk and its own CRC fits; otherwise the file is read from its start.
`calibrex check` lists the topics from it too. In Python, `list_rosbag2_connections(path)` reads
the whole file and checks every CRC, and `check_data=False` uses the summary.

## Sensor messages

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
[recorded in the tutorial](calibrex_check.md#fast-livo-hku1-and-hku2-jpeg-camera-and-livox-custommsg).

`calibrex check my_bag/ --plan` prints which sensor pairs the bag can be checked for, and why the
others are skipped, without running an estimator. Vehicle pairs are opt-in with
`--vehicle-frame base_link`. Details: [supported input formats](calibrex_check.md#supported-input-formats).

## Autoware bags

Autoware's all-sensors sample records raw `velodyne_msgs/VelodyneScan` packets
and, as a point cloud, only one concatenated cloud in `base_link`. Calibrex decodes the packets
(VLP-16 and VLP-32C, single return) with `tools/velodyne_scan_to_pointcloud2.py` (in the repository), which writes a
derived bag with one `PointCloud2` per sensor, and reads `autoware_auto_vehicle_msgs/VelocityReport`
as wheel speed. On that bag (36.5 s, a straight drive) `lidar-lidar` gives a real `pass` for the
deployed `/tf_static` and `fail` for +1 / +3 deg and +5 cm perturbations; the IMU and GNSS pairs
stay `inconclusive` because a straight drive excites no rotation, and the output says how much
recording and turning would. See [the Autoware section](calibrex_check.md#autoware-all-sensors-bag1).

## In your browser, no install

The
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
  <a href="https://rsasaki0109.github.io/Calibrex/sim/"><img alt="The browser calibration simulator: a camera and LiDAR rig with a 4 degree pitch error in the deployed extrinsic walks a hall; the LiDAR's depth edges projected with the deployed extrinsic (red) slide off the image's outlines while the true extrinsic's (teal) sit on them, and calibrex check fails pitch, measuring 4.00 degrees; the rig orbits at real size with the camera's true and deployed views; a sweep of the pitch error from 0 to 10 degrees passes at 0, fails from 1.67 degrees and is not judged at 10 degrees" src="../../assets/calibrex-simulator.gif" width="100%"></a>
</p>

<p align="center">
  <sub>Real <code>calibrex check</code> runs in the
  <a href="https://rsasaki0109.github.io/Calibrex/app/simulate.html">simulator page</a> on
  simulated data (<code>tools/simulator_gif.py</code>; provenance in
  <code>docs/assets/calibrex-simulator.json</code>).</sub>
</p>
