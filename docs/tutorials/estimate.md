# Estimate a calibration (`calibrex estimate`)

[日本語](estimate_ja.md)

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
  <img alt="The calibrex estimate HTML report for Koide indoor_easy_01: imu-lidar partial, roll pitch and yaw observed with standard deviation bars, x y z greyed as unobservable and from prior, NOT MEASURED, and the exported frame tree" src="../../assets/calibrex-estimate-report.png" width="640">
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
how to move the board next: [Camera intrinsics with live guidance](intrinsics_guide.md);
`calibrex intrinsics rotate` estimates them without a target, from the camera turned in place:
[Camera intrinsics without a target](intrinsics_rotate.md); pass the result with
`--intrinsics`: [From intrinsics to extrinsics](intrinsics_to_extrinsics.md)).
For the camera-LiDAR translation, record a checkerboard held still at a dozen poses and run
`calibrex estimate BAG --board 7x5x0.08` (inner corners and square size; `calibrex check
--board` judges a deployed one): all six axes, each with its std and whether the poses observed it
([camera-LiDAR from a checkerboard](../benchmarks/board_camera_lidar.md), development).

When `imu-lidar` leaves a rotation axis unobserved, a note warns that the std can be too small if the rig
walks or rides a bike. Yaw scattered about twice its std on
[GrandTour's walking robot](../benchmarks/grand_tour_imu_lidar.md#a-wider-reported-std-not-adopted) and about
three times on [Snail-Radar's e-bike](../benchmarks/snail_lidar_imu.md#post-hoc-does-the-reported-std-fit).
On its SUV, and on four long recordings carried by hand, the std fitted. The note cannot tell how the rig
moved, and it stays silent when every rotation axis is observed.

Real-data results, with the splits, exact commands and the failures (Hilti camera-IMU, Koide
imu-lidar, KITTI vehicle pairs, RTK-SLAM GNSS pairs):
[`calibrex estimate` on real data](../benchmarks/estimate_real_data.md).
