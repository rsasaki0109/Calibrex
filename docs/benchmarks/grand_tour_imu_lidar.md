# GrandTour IMU-LiDAR: the dataset tf and the gyro deskew

`imu-lidar` agrees with the GrandTour calibration on a walking robot: every judged axis is within 0.42°
of the dataset tf, against a tolerance of 0.5°. **The tf must be read in the direction below.**

!!! warning "Correction, 2026-12-25"
    Earlier versions of this page said that the tf is off by 0.5-0.8° in roll or pitch, and later that at
    least three of its entries are off. **Both were wrong.** We had read the transforms in the wrong
    direction. The same mistake is behind "the dataset tf does not align the released clouds" on the
    [LiDAR-LiDAR pages](grand_tour_lidar_lidar_dev.md).

This is *post hoc* work on spent recordings: five missions of one robot. It changes no audit verdict.
The dataset tf is a reference, not ground truth.

## The direction of the dataset tf

An entry of `metadata/tf.yaml` names a `base_frame_id` and a `child_frame_id`. We took it as the pose of
the child in the base, `p_base = T p_child`, as in ROS. The data say the opposite, `p_child = T p_base`:

| Measured against the tf | As we read it | Inverted |
| --- | ---: | ---: |
| Hesai - Livox, translation (registration) | 42 cm off | 1.4 cm off |
| Hesai - Livox, rotation (registration) | 1.05° | 0.19° |
| STIM320 - Livox IMU, rotation (gyros alone) | 1.45° | 0.08° |
| Hesai - STIM320, rotation (LiDAR odometry and gyro) | 0.88° | 0.33° |
| Judged axes of `imu-lidar` within 0.5° | 2 of 9 | 9 of 9 |
| 24 pairs of same-time Hesai and Livox scans, median point to plane | 55-280 mm | 14-43 mm |

The last row uses the check of the [LiDAR-LiDAR page](grand_tour_lidar_lidar_dev.md#the-dataset-tf-does-not-align-the-released-clouds)
on the five missions; our own estimate leaves 13-43 mm on the same scans. Rotations close to a multiple of
90° hide the mistake: inverting them changes them by a degree or so, not by a right angle.

The GrandTour tools read the tf in the right direction since 2026-12-25. The recorded audits ran before
that, from the commits that their pre-registrations name.

**What stays open.**

- The direction is inferred from the data. We found no statement of it in the dataset card. We checked
  the tf on Hugging Face only, not the one in the ROS bags.
- The gyro of the CPT7 stays 0.9° from the inverted tf, by the same rotation against the STIM320 and the
  Livox IMU. The tf gives it the identity in the sensor box, so its gyro axes may simply
  not be the axes of the box.
- The Velodyne sits on the robot, not on the box. Its position now fits within 3 cm, but 1.7° of yaw
  remain.

[Results](../assets/grand_tour_imu_lidar/tf_direction.json); scripts:
[the comparison](../assets/grand_tour_imu_lidar/tf_direction.py.txt),
[the same-time scans](../assets/grand_tour_imu_lidar/tf_direction_same_time.py.txt) and
[a stand-alone check from the public files](../assets/grand_tour_imu_lidar/check_tf_gyros.py.txt). Also the
[gyro fits](../assets/grand_tour_imu_lidar/gyro_pairs.json) ([script](../assets/grand_tour_imu_lidar/gyro_pairs.py.txt)) and the
[odometry runs](../assets/grand_tour_imu_lidar/results.json) ([script](../assets/grand_tour_imu_lidar/gyro_loop.py.txt)).

## The Hesai cloud is not distorted

This was tested when the tf still seemed wrong, on the same five missions and with the limits written down
before the runs. It holds without the tf.

**The rings are straight.** The spin axis fitted to the rings lies within 0.004° of the cloud's z axis in
every mission (20 scans each), and the elevation of a ring varies by 0.06° (std) at most.

**Every part of the cloud gives the same answer.** 30 pairs of same-time scans per mission, taken where
the robot was calmest, register the Livox cloud to one part of the Hesai cloud at a time. The table
shows the difference from the tf as it was first read (the wrong direction), as the mean of the five
missions. Only the agreement between the rows matters:

| Part of the Hesai cloud | roll | pitch |
| --- | ---: | ---: |
| all | -0.45° | -0.86° |
| front / back | -0.43° / -0.45° | -0.85° / -0.92° |
| left / right | -0.48° / -0.44° | -0.86° / -0.87° |
| lower / upper rings | -0.44° / -0.46° | -0.87° / -0.83° |
| nearer / farther than 8 m | -0.45° / -0.44° | -0.86° / -0.86° |

No part moves by more than 0.06° from the whole cloud on average, or 0.15° in any one mission. The
limit was 0.25°.

**The test sees such a distortion.** Bending the front half by 1.2° takes pitch to 0.08° from the tf, and
bending the left half by 0.9° takes roll to 0.03°. The halves then disagree with the whole by 0.83° and
0.46°. The second bend was added after the first run, where the bend had gone the wrong way.

[Results](../assets/grand_tour_imu_lidar/hesai_distortion.json); scripts:
[the rings](../assets/grand_tour_imu_lidar/hesai_geometry.py.txt) and
[the parts](../assets/grand_tour_imu_lidar/hesai_subsets.py.txt).

## More deskew passes: not adopted

`imu-lidar` corrects the sweeps with the gyro and estimates again, up to five times. It stops when the
rotation moves by less than its own std. On a walking robot that std is large, so it can stop early.
Two prototypes went on: up to ten passes (A), and up to eight with extrapolation between them (B).

| | Present | A | B |
| --- | ---: | ---: | ---: |
| Judged axes, of 15 | 9 | 9 | 10 |
| Spread of yaw between missions | 1.28° | 0.87° | 0.89° |
| Spread of pitch between missions | 0.11° | 0.13° | 0.13° |

- The condition set before the runs was more judged axes *and* better agreement. A judges no more,
  and the one axis that B gains has a std that crosses the 0.1° limit from pass to pass.
- Mission 2024-11-11 has no judged axis after ten passes either.
- A second condition, no judged axis over 0.5° from the dataset tf, failed for all three with the tf
  read in the wrong direction. Read in the right one, it holds for the present rule.
- On 60 s of RTK-SLAM `construction_seq1`, the only other recording tried, the count stays at two.

[Results](../assets/grand_tour_imu_lidar/results.json); scripts:
[the passes](../assets/grand_tour_imu_lidar/deskew_passes.py.txt) and
[the second method](../assets/grand_tour_imu_lidar/gyro_loop.py.txt).

## Why yaw is seldom judged

In 120 s of the same five missions, `imu-lidar` judges only roll and pitch, and on one mission nothing.
Yaw is judged when its reported std is at most 0.1°. **The limit should not be loosened: the yaw std is
too small, not too large.**

Hesai with the STIM320, 120 s per mission, right tf:

| | roll | pitch | yaw |
| --- | ---: | ---: | ---: |
| Reported std (rms) | 0.11° | 0.09° | 0.35° |
| Spread of the estimate between missions | 0.13° | 0.09° | 0.65° |

The spread does not depend on the tf. Five missions are few, so the ratio of 1.8 for yaw is rough. The
Livox gives the same ratio, but shares the IMU and the motion.

To find the cause, the odometry ran again with the sweeps corrected at the tf rotation, so that the
estimate could not feed back into it. The limits were written down before these runs.

| Possible cause | Result |
| --- | --- |
| Too little motion | No. With 240 s and independent errors, yaw would have a std of 0.06-0.09° |
| Errors that follow the motion | Yes. Yaw from 20 s pieces scatters 1.5-9 times its std on four of five missions |
| Feedback through the sweep correction, and too few passes | In part. On the same windows the spread of yaw falls from 0.65° to 0.31° |
| A sweep bent by linear acceleration | Hardly. A term for it removes about a quarter of the squared yaw error; the limit was half |
| Jitter of single scans treated as independent errors | Not shown. Weighting for it takes the spread over 240 s from 0.27° to 0.25°; the limit was 1.3 times less |

Fixing the correction at the tf also pulls the result toward the tf, by the feedback of 0.12-0.29 that the
runs report, so the third row overstates the gain.

With 240 s, all windows and the correction fixed at the tf, the yaw std is under 0.1° on three of five
missions, and yaw is then within 0.31° of the tf. `check` itself does not reach that (next section).

[Results](../assets/grand_tour_imu_lidar/yaw_std.json),
[criteria](../assets/grand_tour_imu_lidar/yaw_std_criteria.md); scripts:
[the odometry](../assets/grand_tour_imu_lidar/yaw_std_odometry.py.txt),
[the pieces and the acceleration](../assets/grand_tour_imu_lidar/yaw_std_pieces.py.txt) and
[the weighting](../assets/grand_tour_imu_lidar/yaw_std_weighting.py.txt).

## Does a longer recording help?

A little, but not enough here. `check` used to say of an axis like this yaw that "recording the same way
again is not expected to help". The same five missions ran again through `check --pairs imu-lidar`
(STIM320 and Hesai, right tf) with 240 s instead of 120 s; 2024-11-03 has only 184 s. The rule was written
down before the runs: change the text if a third of the axes that got it are judged, or if the rms of
their reported std falls to 0.8 times or less.

| Axis with that text at 120 s | Reported std, 120 s | 240 s | Judged at 240 s |
| --- | ---: | ---: | --- |
| 2024-11-02 yaw | 0.27° | 0.15° | no |
| 2024-11-04 yaw | 0.13° | 0.11° | no |
| 2024-11-14 yaw | 0.19° | 0.12° | no |
| 2024-11-11 roll | 0.19° | 0.27° | no |
| 2024-11-11 pitch | 0.15° | 0.17° | no |
| 2024-11-11 yaw | 0.66° | 0.49° | no |

The rms falls to 0.79 times, just inside the rule, so the text now says that a longer recording may narrow
the axis but may not be enough. On 2024-11-11 the longer run is worse: two axes widen, and yaw ends 2.2°
from the tf with a std of 0.49°. The limit of 0.1° keeps that estimate from being judged.

[Results](../assets/grand_tour_imu_lidar/longer_recording.json),
[criteria](../assets/grand_tour_imu_lidar/longer_recording_criteria.md); scripts:
[the bags](../assets/grand_tour_imu_lidar/longer_recording_bag.py.txt) and
[the runs](../assets/grand_tour_imu_lidar/longer_recording_check.py.txt).

## A wider reported std: not adopted

Since the yaw std is too small, four ways to widen it were tried. The five missions were cut into 22 pieces
of 60 s and 9 of 120 s (Hesai with the STIM320), and each piece was estimated the way `check` does it. All
pieces share one mounting, so the distance of a piece from the weighted mean of all, divided by its reported
std, should have an rms near 1. No tf is used. The rule was written down before the runs: 0.7-1.3 for yaw
and 0.6-1.3 for roll and pitch at both lengths, and at most a tenth of the good judged axes lost.

| Reported std | yaw, 60 s | yaw, 120 s | Good judged axes lost, 60 s | 120 s |
| --- | ---: | ---: | ---: | ---: |
| As now | 2.26 | 1.85 | - | - |
| Divided by 1 - feedback | 1.76 | 1.44 | 6 of 13 | 1 of 11 |
| Jackknife widened for the few groups (Student's t) | 1.96 | 1.72 | 2 of 13 | 0 of 11 |
| Both | 1.54 | 1.34 | 6 of 13 | 3 of 11 |
| Feedback, and the change of the last pass | 1.60 | 1.41 | 6 of 13 | 4 of 11 |

"Good" means within 0.25° of the mean. None of the four brings yaw under 1.3 at either length, and at
60 s all four lose too many good axes, so the reported std stays as it is. **Read a yaw std from a walking robot
as about half of the real one.** `calibrex estimate` says so when `imu-lidar` leaves a rotation axis
unobserved.

The limit of 0.1° does most of the work meanwhile. Of the 25 axes judged in these pieces, none is more than
0.30° from the mean, while the axes left unjudged are up to 6° away. Only two of the 25 are yaw, so this
says little about yaw itself. Pitch is also too narrow: 1.47 at 60 s and 1.42 at 120 s. On the four
RTK-SLAM recordings, carried by hand, no way of widening would have lost an axis.

[Results](../assets/grand_tour_imu_lidar/wider_std.json),
[criteria](../assets/grand_tour_imu_lidar/wider_std_criteria.md); scripts:
[the pieces](../assets/grand_tour_imu_lidar/wider_std_pieces.py.txt) and
[the candidates](../assets/grand_tour_imu_lidar/wider_std_candidates.py.txt).

### Smaller jackknife blocks: not adopted either

The std of `camera-imu` was [made to fit](hilti_camera_imu.md) by leaving out blocks of 5 s instead of
windows of 10 s, and by pooling the result over the three axes. The same was tried here on the same 22 and 9 pieces, with
the rule written down before the run.

| Reported std | yaw, 60 s | yaw, 120 s | Good judged axes lost, 60 s | 120 s |
| --- | ---: | ---: | ---: | ---: |
| As now | 2.48 | 1.72 | - | - |
| Pooled over the axes | 2.41 | 1.72 | 7 of 13 | 0 of 11 |
| Blocks of 5 s | 2.57 | 1.72 | 2 of 13 | 0 of 11 |
| Both, as `camera-imu` | 2.51 | 1.72 | 5 of 13 | 0 of 11 |

Yaw stays far above 1.3 in all of them, so nothing changes. That is what an error that the gait repeats in every
block would give: leaving out a block does not show it. This run does not prove that cause. At 120 s the blocks change
nothing at all: eight training windows make eight groups either way.

To save time, each piece got one odometry pass corrected with its stored estimate instead of up to five. The first
row therefore differs a little from the table above (2.26 and 1.85), within the limit set before the run.

[Results](../assets/grand_tour_imu_lidar/block_std.json),
[criteria](../assets/grand_tour_imu_lidar/block_std_criteria.md); scripts:
[the pieces](../assets/grand_tour_imu_lidar/block_std_pieces.py.txt) and
[the summary](../assets/grand_tour_imu_lidar/block_std_summary.py.txt).
