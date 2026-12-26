# Gallery

## Calibrex on real recordings

<table>
  <tr>
    <td width="50%"><img alt="Two Ouster LiDARs on NTU VIRAL: the second LiDAR's scans move from a perturbed extrinsic to the calibrex estimate and snap onto the first LiDAR's map; the median point-to-plane residual drops from 19.1 cm to 4.4 cm" src="../assets/lidar-lidar-snap.gif" width="100%"></td>
    <td width="50%"><img alt="A hand-held Livox MID360 sweep at 180 deg/s: the raw 0.1 s sweep is bent by the rotation, and gyro deskewing with the calibrex IMU-LiDAR estimate straightens the ground and the poles" src="../assets/mid360-deskew.gif" width="100%"></td>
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
    <td><img alt="Hilti 2022 exp21: gyro rates rotated into the camera frame and camera rates from tracked features start misaligned and lock together as rotation, time offset and gyro bias move to the calibrex estimate; the final frame compares with Kalibr" src="../assets/camera-imu-lock.gif" width="100%"></td>
    <td><img alt="The KITTI rig frame tree from /tf_static: the velo_link axes rotate with the injected yaw (drawn eight times larger) and turn red as calibrex check fails lidar-vehicle" src="../assets/calibrex-check-rig.gif" width="100%"></td>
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
  <img alt="calibrex check --pairs camera-lidar on KITTI drive 0005: the LiDAR points projected through the vendor camera-LiDAR calibration land on the cyclist and the bollards and the pair passes; turning the camera tf 3 degrees about its y axis shifts them off the objects and the pair fails on pitch (3.00 degrees against a 0.50 degree tolerance); x y z are never judged" src="../assets/calibrex-check-camera-lidar.gif" width="100%">
</p>

<p align="center">
  <sub><b>Camera ↔ LiDAR, rotation only</b> (KITTI development drive 0005). Two real
  <code>calibrex check --pairs camera-lidar</code> runs: the vendor calibration <b>passes</b>
  (roll and pitch judged), the same calibration turned +3° about the camera y axis <b>fails</b>
  (pitch 3.00° against 0.50°). The frames in between only slide the overlay; they are not check
  results.</sub>
</p>

<p align="center"><sub>Every frame is rendered from a real recording by Calibrex's own code; generators, input digests and licenses are in <a href="../assets/readme-data-gifs.json"><code>readme-data-gifs.json</code></a>.</sub></p>

## Public-data gallery

<table>
  <tr>
    <td colspan="3">
      <img src="../assets/a2d2-camera-lidar-overlay.gif" alt="A2D2 real camera and LiDAR projection overlay" width="100%">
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
      <img src="../assets/calibration-evidence-demo.gif" alt="Livox public solid-state LiDAR calibration evidence" width="100%">
    </td>
    <td width="33%">
      <img src="../assets/a2d2-multilidar-evidence-demo.gif" alt="A2D2 public front multi-LiDAR calibration evidence" width="100%">
    </td>
    <td width="33%">
      <img src="../assets/a2d2-front-rear-evidence-demo.gif" alt="A2D2 public front-rear LiDAR calibration evidence" width="100%">
    </td>
  </tr>
  <tr>
    <td><sub><b>Livox Horizon ↔ Horizon</b><br>Known-bad controls and holdout point-to-plane evidence.</sub></td>
    <td><sub><b>A2D2 front pair</b><br>Fixed-rig metadata and support accounting.</sub></td>
    <td><sub><b>A2D2 front ↔ rear</b><br>A longer baseline with different overlap behavior.</sub></td>
  </tr>
  <tr>
    <td>
      <img src="../assets/calibrex-motion-calibration-loop.gif" alt="Calibrex simultaneous localization and calibration on TIERS Indoor02 real moving-platform data" width="100%">
    </td>
    <td>
      <img src="../assets/online-calibration-loop.gif" alt="TIERS LidarsCali real online solid-state LiDAR calibration" width="100%">
    </td>
    <td>
      <img src="../assets/livox-before-after-calibration.gif" alt="Livox real point cloud calibration before and after refinement" width="100%">
    </td>
  </tr>
  <tr>
    <td><sub><b>TIERS moving platform</b><br>A Velodyne VLP-16 motion map supports online Ouster OS1 calibration, with 106 of 108 batches accepted by holdout gates.</sub></td>
    <td><sub><b>TIERS LidarsCali online</b><br>Real Livox Horizon ↔ Avia batches replayed through the online gate.</sub></td>
    <td><sub><b>Livox before → after</b><br>Real Horizon PCD returns through the native registration refinement replay; the public pair has no transform ground truth.</sub></td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="../assets/livox-time-offset-sweep.gif" alt="TIERS real solid-state LiDAR time offset sweep" width="100%">
    </td>
    <td><sub><b>TIERS time-offset sweep</b><br>Real VLP-16 ↔ Livox Horizon candidate probes. The plot reports the algorithmic +40 ms estimate and re-optimized train/holdout RMSE; the public sequence has no independent clock ground truth.</sub></td>
  </tr>
</table>

<p align="center">
  <sub>Every gallery asset is generated from public raw data. Dataset source,
  protocol, parameters, and digests are recorded in
  <a href="../assets/readme-gif-gallery.json"><code>readme-gif-gallery.json</code></a>.</sub>
</p>

## Reproduce the visuals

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
