# Clock offsets beyond the search

*Post hoc*, on simulations and on spent NCLT, TUM-VI, FAST-LIVO, KITTI, RTK-SLAM, Hilti and
GrandTour recordings. No audit verdict changes.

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
there. Two checks stop this, both set on the data of this section and tested below on a
[walking robot](#a-walking-robot-the-two-checks-on-other-data):

- a coarser scan as far as ±5 s, where the recording is long enough;
- a far offset must explain half of the motion. On NCLT and TUM-VI the true one explained 62% or
  more, and a wrong one the scan was sure of at most 44%.

With both, no shift of 1.15-9 s on NCLT or TUM-VI was taken for another offset. In simulation
(1.05-4 s, five motions) one run of 210 was: a motion that only repeats, 3 s off. Walking 9 s off
is still missed too, for its steps repeat.

### A walking robot: the two checks on other data

A gait repeats, so a wrong offset can fit well. This runs the scan alone on five spent GrandTour
missions of a walking quadruped (172-407 s), whole and in pieces of 60 and 30 s. The STIM320 gyro
is moved by up to 20 s against two sensors: odometry from the Hesai LiDAR, and the gyro in the
Livox, integrated to 10 Hz poses.

| True offset beyond ±1 s: a wrong offset is taken | Hesai odometry | Livox gyro |
| --- | ---: | ---: |
| ±1 s scan without the two checks | 60/905 | 93/991 |
| with the ±5 s scan only | 3/905 | 2/991 |
| with the explained share only | 0/905 | 0/991 |
| **both, as `check` runs it** | **0/905** | **0/991** |

| True offset 0.09-0.8 s | Hesai odometry | Livox gyro |
| --- | ---: | ---: |
| sure, at the right offset | 179/252 | 265/276 |
| sure, at a wrong offset | 0/252 | 0/276 |
| right offset, left unjudged for its share alone | 46/252 | 4/276 |

- **No wrong offset was taken.** The largest share of a wrong one that the ±1 s scan was sure of is
  47%, close to the limit of 50%, so the limit should not be lowered.
- **The price is recordings left unjudged.** The odometry of a walking robot is noisy: the true
  offset explained as little as 36% of the motion on a whole mission, and less on some pieces, against
  62% or more on NCLT and TUM-VI. With LiDAR odometry, 73 of 252 moved runs stay unjudged. The limit
  applies to far offsets only, so sensors that share a clock are not affected by it.
- Runs of one piece at different shifts share its data, so there are far fewer independent cases
  than runs. The scan was run without the estimator and the held-out checks that follow it.

### A walking robot: sweeps corrected at the offset

Most of the 46 runs above that the share alone stops are repeats: they are 13 pieces, eight of them
of one mission, and some overlap. In versions after 0.7.4, `imu-lidar` does not give up there. It corrects the
sweeps with the gyro at the offset and mounting the scan found, runs the odometry again and
repeats the scan. The offset is taken if it stays the same and explains at least 60%.

| Offset the sweeps are corrected at | Taken | Median share before | after |
| --- | ---: | ---: | ---: |
| right one, stopped by its share alone | 11/13 | 37% | 85% |
| wrong one that the ±1 s scan alone was sure of | 0/60 | -15% | 9% |

- **A right offset explains far more after the correction**: 69-99% on the 11 pieces taken. The two
  others reach 16% and 48% and stay unjudged.
- **A wrong one gains too**, as the correction lends the odometry some of the gyro's motion: from 38%
  to 45% at most. So the limit is 60% here, not 50%. It was raised after seeing these results; the
  counts are the same with either.
- The 60 wrong offsets are a stress test. All but three are already stopped by the other
  checks, so the second pass would not run on them.
- "No wrong offset taken" and "at least half of the pieces settled" were written down as the
  conditions before the runs. The nine wrong offsets on whole missions were added afterwards.
- **It tells the offset, not yet the mounting.** Whole `check` runs on one mission (60 and 180 s) with
  the stamps moved by -300 ms now give -312 and -295 ms, where they could not tell before; unmoved
  it is -10 and -6 ms. But roll, pitch and yaw stay unjudged in all of these runs, moved or not: their
  std is over the limit of 0.1 deg (0.11-0.15 at best). The verdict is `inconclusive` either way.

### Whole `check` runs on moved recordings

The rows above fit the offset and the mounting alone. Here `calibrex check` runs from the bag to
the verdict, with the IMU or INS stamps moved in the bag, on four spent recordings: FAST-LIVO hku1
and hku2 (hand-held), and the first 600 scans of KITTI 2011_09_30_0028 and 2011_10_03_0027. Each
runs with the dataset's calibration, with the mounting measured on the unmoved recording, and with
that mounting turned 3 deg.

| Pair | Shifts | Verdict and axis statuses as unmoved, now | 0.7.2 | Largest change of an axis, now |
| --- | --- | ---: | ---: | ---: |
| `camera-imu` | +90, -300, +800 ms | 18/18 | - | 0.0004 deg |
| `imu-lidar` | +90, -300, +800 ms | 18/18 | 3/6 | 0.04 deg |
| `ins-lidar` | +190, -300, +600 ms | 21/21 | 6/19 | 0.0000 deg |

- **The measured mounting passes and the turned one fails** at every shift within ±1 s, on the
  axes that are judged. On KITTI 0028 roll is not observable, so a mounting turned about it
  passes with roll unchecked, moved or not; turned about pitch it fails.
- On KITTI 0027 moved by -300 ms, 0.7.2 left roll unchecked and passed the mounting turned 3 deg
  about it. It now fails.
- **Moved by 1.5 s**, no axis is judged in any of the 19 runs. The note gives the offset where the
  motions agree best, 1.50-1.52 s, and asks to check the time synchronization.
- The best offset explained 83-99.5% of the motion, well over the limit of half, which was not set
  on these recordings. No wrong offset came up here, so this does not test the limit from below.
- The offset is within 0.2 ms of the unmoved one plus the shift.

The runs with different mountings share one estimate, so there are only six estimates per pair
within ±1 s. The measured mounting passes the unmoved recording by construction. No x, y or z was
judged on these recordings; the next section covers them.

### The lever arm on moved recordings

`calibrex check --pairs imu-lidar` with 0.7.3, whole runs again, on three spent recordings where the
lever arm (x, y, z) can be measured at least in part: RTK-SLAM construction_seq1 and
stadtgarten_seq2 (first 240 s) and Hilti 2022 exp21 (first 40 s). The IMU stamps are moved by -300
and +800 ms, on two of them also by +90 ms. Each runs with the given calibration, with the mounting
measured on the unmoved recording, and with that mounting moved 10 cm along x or y.

| Mounting | Same verdict as unmoved | Same verdict and axis statuses |
| --- | ---: | ---: |
| given calibration | 7/8 | 6/8 |
| measured | 8/8 | 7/8 |
| measured, moved 10 cm | 7/8 | 7/8 |

- **Judged axes move by at most 3.3 mm**, less than their std (4-10 mm). With the unjudged axes it
  is 6.4 mm.
- **The mounting moved 10 cm fails whenever that axis is judged**, and the measured one passes.
- **A result close to a limit can change side.** Both cases behind the table are of this kind:
    - stadtgarten_seq2, given calibration, -300 ms: x is 23.3 mm off against a tolerance of
      21.2 mm, a `warn`. Unmoved it is 21.7 against 22.2 mm, a `pass`.
    - exp21, +800 ms: x and y are judged, with a std of 9.4 and 9.6 mm. Unmoved it is 11.1 and
      11.5 mm, over the 10 mm limit, so they stay unjudged.
- On exp21 unmoved, the mounting moved 10 cm along y passes, with y listed as unchecked. A `pass`
  covers the judged axes only.
- exp21 moved by 1.5 s: no axis is judged.

These are eight moved estimates from three recordings, and z was never judged.

**The acceleration unit.** Up to 0.7.4, `check` reads the IMU's accelerations as m/s² unless
told `--acceleration-unit g`. 0.7.3 does not notice a wrong unit; 0.7.4 leaves x, y and z
unjudged then and names the option to pass, and later versions tell the unit from the gravity in
the samples. FAST-LIVO's IMU records g, and the runs
of the previous section did not say so, which made their x, y and z meaningless; none was judged.
hku2 run again with the unit gives the same rotation and offset, and x, y and z are still
unobservable (std 13-27 mm). The three recordings here are in m/s².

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
[after 0.7.2](../assets/clock_offset_search/centred_results.json),
[whole `check` runs](../assets/clock_offset_search/check_moved_recordings.json),
[the lever arm](../assets/clock_offset_search/check_moved_lever_arm.json),
[the walking robot](../assets/clock_offset_search/gait_results.json),
[its corrected sweeps](../assets/clock_offset_search/resweep_results.json); the scripts are beside them.
