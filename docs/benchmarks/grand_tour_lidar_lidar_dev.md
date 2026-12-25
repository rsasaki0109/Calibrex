# GrandTour LiDAR-LiDAR (development)

This page records the first real-data run of the per-point trajectory mode of
`calibrex lidar-lidar`. That mode was written for a sparse, non-repetitive LiDAR on a
legged robot (see [the Go2 tutorial](../tutorials/unitree_go2_lidar_lidar.md)).

It is **development on spent data**. No claim is pre-registered and no SOTA claim is
made. The dataset's calibration is a reference, not ground truth.

## Data

- **Source:** [GrandTour](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset),
  from ETH Zurich RSL. License MIT on Hugging Face. Recorded on an ANYmal D quadruped with
  the Boxi sensor payload.
- **No public Go2 recording fits.** None was found with the L1 and a second LiDAR.
  [ForEnt](https://zenodo.org/records/18824718) (Go2 + MID360) records only
  `/utlidar/robot_odom` from the L1, not its clouds; its zip listing and bag metadata were
  read by HTTP range.
- **Pairs.** Reference: Hesai XT-32. Targets:
    - Livox MID360, mounted upside-down, non-repetitive: the closest analogue of a Go2 L1;
    - Velodyne VLP-16 on the ANYmal body, as a control pair.
- **Development mission.** It was chosen by a metadata-only rule: among the missions with
  Hesai, Livox and Velodyne points, the smallest `hesai_points.tar` + `livox_points.tar`.
  That is `2024-11-02-17-43-10`: 226 s, 2,259 Hesai and 2,265 Livox scans. The tar SHA-256
  values are in [`input_sha256.txt`](../assets/grand_tour_lidar_lidar/input_sha256.txt).
- **Unread missions.** Every other mission's sensor data is unread. Their
  `metadata/tf.yaml` was read for 13 missions; the static tf is identical in all of them.
- **Conversion.** `tools/grand_tour_zarr_to_rosbag2.py` converts the Zarr groups to a
  ROS-free rosbag2. Hesai per-point `time` is absolute seconds, Livox absolute nanoseconds,
  Velodyne an offset (`--point-time-encoding absolute_s`,
  `--target-point-time-encoding absolute_ns` / `offset_s`).
- **Reference.** `inv(T_box_hesai) T_box_target`, from the groups' `transform` attributes
  (the dataset's static tf, chained through `base` for the Velodyne).

```bash
calibrex lidar-lidar ros2 WORK/bag \
  --reference-topic /hesai_points --point-time-field time --point-time-encoding absolute_s \
  --target-topic /livox_points --target-point-time-field time \
  --target-point-time-encoding absolute_ns \
  --body-transforms T_box_hesai_points.yaml T_box_livox_points.yaml \
  --target-motion reference_trajectory --time-offset-search 0.1 0.01 \
  --registration-query-workers 4 --dataset-family grand_tour --dataset-license MIT \
  --output hesai_livox.yaml
```

## Results

Every run passes. In every run:

- all six DoFs are estimated;
- held-out blocks detect every 1 deg / 5 cm control;
- 225 samples (150 train, 75 held out).

Reported std is the larger of the analytic and the 8-group block jackknife value.

### Hesai → Livox MID360

| Run | roll | pitch | yaw | x | y | z | held-out median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rigid_nearest` | −179.893° ± 0.013 | −0.003° ± 0.018 | −89.889° ± 0.030 | 0.000 m ± 0.003 | 0.003 m ± 0.002 | 0.099 m ± 0.001 | 18.8 mm |
| `reference_trajectory` | −179.888° ± 0.018 | 0.000° ± 0.011 | −89.874° ± 0.026 | 0.001 ± 0.003 | 0.013 ± 0.005 | 0.099 ± 0.001 | 16.3 mm |
| `reference_trajectory`, offset estimated | −179.887° ± 0.017 | 0.001° ± 0.012 | −89.877° ± 0.024 | 0.001 ± 0.003 | 0.012 ± 0.004 | 0.099 ± 0.001 | 16.2 mm |

- **Clock offset.** Estimated at −7 ± 12 ms (jackknife), with the profile minimum inside
  the ±0.1 s window. The Livox and Hesai clocks agree: no offset needs correcting.
- **Per-point placement.** Placing each point along the reference trajectory lowers the
  robust residual sigma from 26.6 mm to 23.5 mm and the held-out median from 18.8 mm to
  16.3 mm. The extrinsic moves by at most 0.02 deg and 1 cm (y).
- **Against the dataset tf.** The tf differs by about 0.5 / 0.9 / 0.4 deg and
  −25 / −26 / +22 cm. The held-out chi-square rejects it by 1.5 million.
  The [IMU-LiDAR rotation](grand_tour_imu_lidar.md) differs from the tf in a consistent way.

### Hesai → Velodyne VLP-16 (control)

| Run | roll | pitch | yaw | x | y | z | held-out median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rigid_nearest` | 0.035° ± 0.019 | −0.187° ± 0.015 | 88.667° ± 0.044 | 0.008 m ± 0.003 | 0.695 m ± 0.006 | −0.110 m ± 0.001 | 24.2 mm |
| `reference_trajectory` | 0.029° ± 0.020 | −0.186° ± 0.014 | 88.641° ± 0.031 | 0.004 ± 0.001 | 0.689 ± 0.003 | −0.111 ± 0.001 | 20.6 mm |

The tf differs here by 1.7 deg of yaw and 33–50 cm.

## The dataset tf does not align the released clouds

!!! warning "Correction, 2026-12-25"
    We read the dataset tf in the wrong direction. Inverted, it aligns the released clouds as well as our
    estimate does ([details](grand_tour_imu_lidar.md#the-direction-of-the-dataset-tf)). The "Dataset tf" numbers
    and the conclusions of this section, and the comparisons with the tf above, are for the wrong direction.

An odometry-free check, `tools/grand_tour_same_time_alignment.py`, takes single scans
10 ms apart: no map and no trajectory. It moves each target scan by each candidate and
measures it against the Hesai scan.

| Target scan | Estimate: median point-to-plane | Dataset tf: median point-to-plane |
| --- | ---: | ---: |
| Livox 0, 500, 1000, 1500, 2000 | 14–29 mm | 131–254 mm |
| Velodyne 0, 500, 1000, 1500, 2000 | 17–33 mm | 198–278 mm |

[Livox](../assets/grand_tour_lidar_lidar/same_time_livox.json),
[Velodyne](../assets/grand_tour_lidar_lidar/same_time_velodyne.json).

What the check does and does not show:

- **The fitted extrinsics align the released clouds; the tf does not.** The tf misses by a
  decimetre or more in every scan checked.
- **It is not one wrong Hesai entry.** The Livox→Velodyne relation implied by the two
  estimates is Hesai-free. It still differs from the tf by 1.6 deg and 0.77 m.
- **The cause is not found.** The Hesai clouds are sensor-centred: the ring elevation
  angles are constant to 0.004–0.009 deg about the origin. The MID360 driver config in
  `leggedrobotics/grand_tour_box` applies no extrinsic.
- **It is not a clock offset.** The estimated offset is −7 ± 12 ms.
- **Open.** Whether the released point frames or the tf entries differ from what their
  names say remains open. It is a question for the dataset's maintainers.

So the dataset tf cannot serve as a reference for a lidar-lidar audit on GrandTour until
this is resolved. An audit would need either:

- the maintainers' answer;
- a reference that the same-time check accepts.

## Post hoc: check's sweep correction and clock note

*Post hoc*, on the development mission and the four spent v1 missions. It changes no verdict.
`calibrex check` ran on Hesai → MID360 with the development estimate above as the candidate,
once as by default (`auto`) and once with `--lidar-lidar-deskew both`, which places every map
and target point at its own capture time. There is no ground truth for the mounting here.

Two criteria for `both` were fixed before any result was read: a lower held-out residual on
at least 4 of 5 missions, and a smaller spread across missions (one rig) on at least 4 of 6
axes. Both hold.

| Mission (first 200 s) | Held-out median, `auto` → `both` | Same-time scans, `auto` → `both` | Scans where `both` is lower |
| --- | ---: | ---: | ---: |
| 2024-11-02-17-43-10 | 19.3 → 14.5 mm | 21.2 → 21.3 mm | 17/40 |
| 2024-11-03-07-52-45 | 23.9 → 22.5 mm | 23.5 → 23.4 mm | 23/40 |
| 2024-11-04-13-07-13 | 27.7 → 23.9 mm | 29.5 → 29.1 mm | 21/40 |
| 2024-11-11-12-42-47 | 36.5 → 31.0 mm | 27.3 → 25.9 mm | 37/40 |
| 2024-11-14-13-45-37 | 27.5 → 24.4 mm | 31.4 → 31.5 mm | 21/40 |

| Spread over the five missions (max − min) | roll | pitch | yaw | x | y | z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `auto` | 0.10° | 0.22° | 0.51° | 1.0 cm | 1.8 cm | 2.6 cm |
| `both` | 0.04° | 0.22° | 0.41° | 0.8 cm | 1.1 cm | 2.2 cm |

- **The held-out residual also falls because the map is sharper,** not only because the
  mounting is better. So a third check was added after seeing those results: 40 pairs of
  single scans per mission, without map or odometry. It prefers the `both` mounting clearly on
  one mission and cannot tell the two apart on the other four.
- **Verdicts agree:** all ten runs pass. `auto` left y unjudged on 2024-11-14-13-45-37;
  `both` judged all six axes.
- `both` therefore stays opt-in.

**The clock note.** The MID360's stamps and point times were moved by ±100 ms, a known error:

| Recording used | Note shown | Estimated size of the shift |
| --- | ---: | ---: |
| 30 s, shifted | 8 of 10 | 54–133 ms |
| 100 s, shifted | 10 of 10 | 82–129 ms |
| 30 s, as recorded | 0 of 5 | up to 14 ms |
| 200 s, as recorded | 1 of 5 | up to 39 ms |

- The two misses (−68 ± 31 and −54 ± 22 ms) had a std too large to report an offset.
- The one note without a shift says 33 ± 9 ms on 2024-11-04-13-07-13. It is probably a false
  alarm: the first 30 s of that recording read 1 ± 4 ms, and 40 s parts from 40 s on read
  36 ± 17, −7 ± 16, −2 ± 6 and −15 ± 11 ms. One fixed offset does not explain these. The
  reported std is then too small.

**Cause and fix.** The probe thinned the target scans to 25,000 points in all, so on a long
recording the cost of each candidate offset was noisy, and three of those costs set the
minimum. With 100,000 points the same 200 s reads 3 ± 7 ms. `check` now keeps 100,000 points
and fits five candidates. That setting was chosen among nine on four windows per mission, so
it was then compared with the old one on four other windows per mission (30–60 s each):

| Shift | Runs | Note shown, before → after | Median error, before → after |
| --- | ---: | ---: | ---: |
| none | 20 | 1 → 0 | 12 → 8 ms |
| 50 ms | 20 | 9 → 12 | 10 → 8 ms |
| ±100 ms | 40 | 26 → 32 | 11 → 8 ms |

- Notes that were wrong by more than 30 ms: 5 before, none after.
- The misses have a std too large to report an offset.
- Each run is in
  [`clock_probe_thinning.json`](../assets/grand_tour_lidar_lidar/post_hoc/clock_probe_thinning.json).
  The tables above this one show the probe before the fix.

**Why 100 ms is missed.** The 8 misses fall in 4 of the 20 windows. In three of them the robot
stands nearly still: 0, 13 and 20% of the samples move at over 0.1 m/s or 5 deg/s, against 62%
or more in every other window. In the fourth it moves, but 6 of 30 samples carry 80% of the
information on the offset. Moving a still scan in time changes nothing, so the data cannot show
the shift. Splitting the jackknife by information instead of time found 33 of 40 at 100 ms, but
at 50 ms 27 of 40 instead of 29 (from saved costs, both signs), so it was not adopted.

`check` now says so in the report instead: "A clock offset under about 160 ms would not show in
this recording". All 8 misses get this text; each run is in
[`clock_probe_notes.json`](../assets/grand_tour_lidar_lidar/post_hoc/clock_probe_notes.json).

Every run is in
[`check_deskew.json`](../assets/grand_tour_lidar_lidar/post_hoc/check_deskew.json), and the ten
200 s estimates are the `*_check_auto.yaml` and `*_check_both.yaml` files next to it. They come
from `tools/grand_tour_check_deskew.py`.

## What this does not show

- That the per-point mode helps a sparse L1. The MID360 here gives about 12,000 points per
  scan, ten times an L1, so accumulation was not needed (`--target-accumulate-scans 1`).
  That gain is shown only on synthetic data.
- Cross-mission reproducibility, the gate the NTU VIRAL audit failed. It needs more
  missions, read only under a pre-registration.

## Artifacts

[`docs/assets/grand_tour_lidar_lidar/`](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/grand_tour_lidar_lidar):

- the five lidar-lidar artifacts (schema-valid, with provenance);
- the conversion summaries;
- the same-time checks;
- the input SHA-256 values.
