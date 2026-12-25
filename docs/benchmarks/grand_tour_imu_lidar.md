# GrandTour IMU-LiDAR: the dataset tf and the gyro deskew

`imu-lidar` disagrees with the GrandTour calibration by more than 0.5° in roll or pitch on a walking
robot. Two methods point to the same difference, so **the tf, not the estimate, is the likely
cause**. If `check` rejects the Hesai-STIM320 rotation of the tf, do not take it for a false alarm.

This is *post hoc* work on spent recordings: five missions of one robot, 180 s each. It ran the
odometry and rotation estimator behind `imu-lidar`, not whole `check` runs. The dataset tf is a
reference, not ground truth.

## The dataset tf against two methods

Rotation of the STIM320 IMU in the Hesai LiDAR, mean of the five missions, as the difference from
the dataset tf:

| Method | roll | pitch | yaw |
| --- | ---: | ---: | ---: |
| LiDAR odometry against the gyro, as `imu-lidar` does | 0.70° | -0.48° | -0.23° |
| Clouds and gyros, without LiDAR odometry | 0.58° | -0.77° | 0.40° |

The second method joins two measurements through the Livox MID360, which holds a LiDAR and an IMU:

- the Hesai and Livox clouds [registered to each other](grand_tour_lidar_lidar_dev.md#hesai-livox-mid360),
  which alone differ from the tf by 0.5° in roll and 0.9° in pitch;
- the rotation rates of the Livox IMU and the STIM320, fitted to each other.

It takes the Livox LiDAR and its IMU as aligned. `imu-lidar` on those two gives -0.10° roll and 0.06°
pitch on average, which fits, but only one of the five missions was sure of these axes.

On four of the missions, nine axes are judged. Against `check`'s tolerance of 0.5°:

| Mounting | Within | Beyond |
| --- | ---: | ---: |
| dataset tf | 2 | 7 |
| second method | 9 (0.35° at most) | 0 |

Yaw is weak: the two methods differ by 0.6°, mostly from mission 2024-11-11, where no axis is judged.

## Is the Hesai cloud distorted?

Both methods use the Hesai points, so a distortion inside that cloud could look like a wrong tf. **It is
not the cause.** Three tests on the same five missions, with the limits written down before the runs:

**The rings are straight.** The spin axis fitted to the rings lies within 0.004° of the cloud's z axis in
every mission (20 scans each), and the elevation of a ring varies by 0.06° (std) at most.

**Every part of the cloud gives the same answer.** 30 pairs of same-time scans per mission, taken where
the robot was calmest, register the Livox cloud to one part of the Hesai cloud at a time. The table
shows the difference from the tf, as the mean of the five missions:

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

**The tf also disagrees with itself without the Hesai.** The rotation between the Livox IMU and the
STIM320, from their gyros alone, differs from the tf by 1.33° in yaw and -0.39° in roll. The axes of a
low-cost gyro are not exactly square, which can explain a few tenths of a degree, but hardly 1.3°.

**What stays open.** A tilt common to all Hesai points cannot be told from another mounting. The tf
would not fit the released points in that case either, so the advice is the same.

[Results](../assets/grand_tour_imu_lidar/hesai_distortion.json); scripts:
[the rings](../assets/grand_tour_imu_lidar/hesai_geometry.py.txt) and
[the parts](../assets/grand_tour_imu_lidar/hesai_subsets.py.txt).

## Which entries of the tf are off?

**Not one entry: at least three of the four** for the CPT7, STIM320, Livox and Hesai. No two of them stand
to each other as the tf says, to 0.3°. Correcting a single entry would not repair it.

The rotation between two IMUs follows from their gyros alone. Difference from the tf on the axes of the
CPT7, which the tf uses as the frame of the sensor box; mean of the five missions:

| Pair | roll | pitch | yaw |
| --- | ---: | ---: | ---: |
| CPT7 – STIM320 | 0.65° | -0.12° | -0.49° |
| CPT7 – Livox IMU | 1.04° | -0.17° | 0.90° |
| STIM320 – Livox IMU | 0.39° | -0.05° | 1.39° |

The rule written down before the runs could name an IMU only if the other two agreed with the tf. They
do not, so it names none. The three fits close to 0.001°, and gyro axes that are not square come to
0.02-0.24° (largest for the Livox), less than the roll and yaw differences.

**The measured mountings are close to the nominal ones; the tf is not.** This was looked at after the
fits above. Each sensor sits on the box in steps of 90°. The table shows how far the tf and the
measurement lean from that, on the CPT7 axes:

| Sensor | tf: roll, pitch, yaw | measured: roll, pitch, yaw |
| --- | ---: | ---: |
| STIM320 (gyros) | -0.67°, 0.11°, 0.59° | -0.02°, 0.00°, 0.09° |
| Livox IMU (gyros) | -0.90°, 0.01°, -0.68° | 0.14°, -0.16°, 0.22° |
| Hesai (LiDAR odometry and STIM320) | -0.04°, 0.68°, 0.36° | -0.09°, 0.08°, -0.35° |
| Hesai (registered to the Livox) | -0.04°, 0.68°, 0.36° | 0.03°, -0.16°, 0.34° |

In roll and pitch every measurement is within 0.2° of the nominal mounting, by methods that do not know
it. The yaw of the Hesai is weak, as above. Why the tf leans the other way in each entry is a question
for the dataset's maintainers. The camera entries were not looked at.

[Results](../assets/grand_tour_imu_lidar/tf_entries.json); scripts:
[the pairs](../assets/grand_tour_imu_lidar/tf_entries_pairs.py.txt) and
[the nominal mounting](../assets/grand_tour_imu_lidar/tf_entries_nominal.py.txt).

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
- A second condition, no judged axis over 0.5° from the dataset tf, failed for all three. It says
  little, given the tf above.
- On 60 s of RTK-SLAM `construction_seq1`, the only other recording tried, the count stays at two.

[Results](../assets/grand_tour_imu_lidar/results.json); scripts:
[the passes](../assets/grand_tour_imu_lidar/deskew_passes.py.txt) and
[the second method](../assets/grand_tour_imu_lidar/gyro_loop.py.txt).
