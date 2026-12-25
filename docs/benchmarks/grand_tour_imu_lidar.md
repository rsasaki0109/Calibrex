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

**What stays open.** Both methods use the Hesai points, so a distortion inside that cloud would look
the same. Yaw is weak: the two methods differ by 0.6°, mostly from mission 2024-11-11, where no axis
is judged.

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
