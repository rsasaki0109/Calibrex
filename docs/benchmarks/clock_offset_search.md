# Clock offsets beyond the search

*Post hoc*, on simulations and on spent NCLT and TUM-VI recordings. No audit verdict changes.

The rotation estimators search the clock offset within ±100 ms (`imu-lidar`, `camera-imu`) or
±200 ms (`ins-lidar`, `gnss-lidar`). This page asks what happens when the true offset lies
further out, and tests the ±1 s scan that `check` now runs beside them
([what it changes in a report](../tutorials/calibrex_check.md#clock-offsets-beyond-the-search)).

## Real recordings: NCLT

A Segway robot, six spent sessions, first 30 minutes each. The stamps are moved by known amounts.
The `imu-lidar` rows fit the LiDAR odometry to the MS25 gyro. The `ins-lidar` rows fit it to
NCLT's 100 Hz odometry pose, a stand-in for an INS, on two 5-minute windows per session.

| | Offset outside, reported as estimated: before | Now | Offset inside, wrongly called outside | Offset inside, cannot tell |
| --- | ---: | ---: | ---: | ---: |
| `imu-lidar`, 5 min | 102/306 | 0/306 | 0/54 | 0/54 |
| `imu-lidar`, 1 min | 95/1530 | 4/1530 | 1/270 | 23/270 |
| `ins-lidar`, 5 min | 0/48 | 0/48 | 0/31 | 0/31 |

- "Before" leaves out fits that stopped at the edge of the search: `check` already called those
  `unobservable`.
- The four remaining misses are 11 ms beyond the edge, in one session.
- **Close to the edge the scan often cannot tell.** Runs with a true offset within 10 ms of the
  edge are not in the table. For `imu-lidar` they were unclear in 14 of 36 (5 min) and 116 of 180
  (1 min). NCLT's own offset is 73-99 ms here, so three of the six sessions as stamped are
  such a case.
- The LiDAR odometry is not motion-corrected, and there is no reference for the true offset: it
  is the unshifted fit plus the known shift.

## Real images: TUM-VI

`camera-imu` with 0.7.2, on five spent room sequences and one corridor (room2-room6, corridor4;
96-144 s each), both fisheye cameras of the hand-held rig. The images are tracked as `check` does
it, and the gyro stamps are moved by up to 0.8 s either way. The unshifted offsets are 0.0-0.5 ms.

| Recording used | Offset outside, reported as estimated: before | Now | Offset inside, wrongly called outside | Offset inside, cannot tell |
| --- | ---: | ---: | ---: | ---: |
| whole sequence | 5/96 | 0/96 | 0/36 | 0/36 |
| 60 s | 0/160 | 0/160 | 0/60 | 0/60 |
| 30 s | 1/248 | 0/248 | 0/93 | 8/93 |

- Whenever the scan gave an answer, it was within 10 ms, its step, of the true offset.
- **The mounting gains more than the offset.** With the stamps 150 ms off, the fit stopped at the
  edge. On whole sequences in four of the five rooms this left the mounting 2.0-4.9 deg off (16
  runs), with at least one axis's std inside the 0.3 deg limit. 0.7.1 did not leave rotation
  axes unjudged there; now they are.
- The 30 s runs that cannot tell come from one window of corridor4 and one of room5.
- Not covered: offsets within 40 ms of the edge, and the held-out checks of a full `check` run.

## Simulations

One minute each of five motions, three seeds each, true offsets up to 1.2 s.

| | Offset outside, up to 0.8 s, reported as estimated: before | Now |
| --- | ---: | ---: |
| `imu-lidar` | 27/180 | 0/180 |
| `ins-lidar` | 34/120 | 0/120 |
| `gnss-lidar` (no scan) | 0/120 | 0/120 |

- **Inside the search**, the scan raised no alarm on the hand-held, robot, car and walking
  motions. On one that only repeats it could not tell, or (9 of 27 `ins-lidar` runs) wrongly said
  outside. Such a motion does not hold the answer.
- **At 1.2 s, beyond the scan**, walking is still called inside in all 12 runs: its steps repeat.
- **`radar-imu`** needs no scan. In 22 runs with an offset outside (three motions), its std rose
  past the limit or the fit stopped at the edge.
- **`gnss-lidar`** crashed when its offset stopped at the edge and a fix fell on the end of a
  window. This is fixed. At the edge on a car the lever arm was up to 1.4 m off in x with a std
  of 0.1 m, for an offset 0.15 s beyond it. No axis was judged there, but `check` now leaves
  x, y and z unjudged at the edge whatever their std.

Records: [NCLT and simulations](../assets/clock_offset_search/results.json),
[TUM-VI](../assets/clock_offset_search/tumvi_camera_imu.json); the scripts are beside them.
