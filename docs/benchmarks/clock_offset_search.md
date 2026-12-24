# Clock offsets beyond the search

*Post hoc*, on simulations and on spent NCLT and TUM-VI recordings. No audit verdict changes.

The rotation estimators search the clock offset within ±100 ms (`imu-lidar`, `camera-imu`) or
±200 ms (`ins-lidar`, `gnss-lidar`) of zero. This page asks what happens when the true offset
lies further out, and tests the ±1 s scan that `check` runs first
([what it changes in a report](../tutorials/calibrex_check.md#clock-offsets-beyond-the-search)).

- **0.7.2** used the scan to leave such a recording unjudged.
- **After 0.7.2** the fit searches around the scan's offset, so the offset is estimated and the
  mounting judged.

## After 0.7.2: the fit searches around the scan's offset

The same recordings, moved by the same amounts and a few more. "Near the edge" is a true offset
within 10 ms of the edge of the old search. An offset error is against the unshifted fit plus the
known shift.

| | Near the edge, cannot tell: 0.7.2 | Now | Outside up to 0.8 s, cannot tell now | Offset error where estimated, median / max |
| --- | ---: | ---: | ---: | ---: |
| NCLT `imu-lidar`, 5 min | 14/36 | 0/36 | 0/306 | 2.8 / 10.7 ms |
| NCLT `imu-lidar`, 1 min | 116/180 | 3/180 | 34/1530 | 5.7 / 21.8 ms |
| NCLT `ins-lidar`, 5 min | 2/5 | 0/5 | 0/60 | 0.0 / 0.1 ms |
| TUM-VI `camera-imu`, whole | - | 0/24 | 0/96 | 0.0 / 0.0 ms |
| TUM-VI `camera-imu`, 60 s | - | 0/40 | 0/160 | 0.1 / 0.3 ms |
| TUM-VI `camera-imu`, 30 s | - | 3/62 | 18/248 | 0.2 / 1.4 ms |

- **The result no longer depends on the offset.** Errors are the same inside, near the edge and
  outside. What is left is how far a short window differs from the whole recording. The
  `ins-lidar` and whole-sequence rows compare the same data, so they only show this.
- 11 of the 1937 estimates from 1 min of NCLT are over 20 ms off (at most 22 ms), two of them with
  the offset inside the old search.
- Offsets inside the old search: 0/54 (5 min) and 6/270 (1 min) cannot tell on NCLT, against 0
  and 23 with 0.7.2; 6/93 on 30 s of TUM-VI, against 8.

**Beyond ±1 s** the scan alone can pick a wrong offset, and the fit would now judge the mounting
there. Two checks stop this, both set on the data of this section, so not tested on other data:

- a coarser scan as far as ±5 s, where the recording is long enough;
- a far offset must explain half of the motion. On NCLT and TUM-VI the true one explained 62% or
  more, and a wrong one the scan was sure of at most 44%.

With both, no shift of 1.15-9 s on NCLT or TUM-VI was taken for another offset. In simulation
(1.05-4 s, five motions) one run of 210 was: a motion that only repeats, 3 s off. Walking 9 s off
is still missed too, for its steps repeat.

Not covered: full `check` runs on moved recordings. Unit tests run the odometry, the deskew and
the held-out checks on simulated far offsets.

## 0.7.2: the scan as an alarm

The sections below are about 0.7.2; "now" means that version. Their scripts need its code.

### Real recordings: NCLT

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

### Real images: TUM-VI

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

### Simulations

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
[TUM-VI](../assets/clock_offset_search/tumvi_camera_imu.json),
[after 0.7.2](../assets/clock_offset_search/centred_results.json); the scripts are beside them.
