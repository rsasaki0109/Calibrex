# Changelog

## Unreleased

Highlights:

- **`camera-imu` and `camera-focal` are more accurate.** On TUM-VI the rotation error per image pair falls to a
  third, and a recording of about 50 s is enough where 60 s were asked for.
- **Results of these two pairs change.** An axis can go from judged to unchecked or back, and a verdict can change,
  so a CI gate can too. If you keep their results, run them again. The other pairs' estimates do not change.
- **`camera-focal` can now warn because of the gyro.** A gyro scale off by about 1 % looks like a wrong focal
  length. Read the next steps, which say what the run can tell, before you change a focal length.
- **Large recordings are read faster.** `--plan` on a large `.mcap` and `--max-duration-s` read only the parts they
  need: a 60 s `radar-imu` check of a synthetic 50 GB file fell from 41 to 8 s.
- **Japanese.** `--report-lang ja` writes the HTML reports in Japanese, the three browser pages have a language button,
  and there are guides to `check`, `estimate` and `drift`.
- **HTML reports you can pass on.** `--redact-paths` leaves out your folder names, and the reports fit a phone.

Result files are unchanged: 0.7.5 reads them and this version reads those of 0.7.5.

### Results that change

- `camera-imu` and `camera-focal` measure each image pair's rotation better:
  - Good rotations of near scenes or fast motion are no longer thrown away as degenerate. On TUM-VI's calibration
    recordings the largest error falls from 1.33 to 0.29 deg.
  - Each rotation is refit on every tracked feature instead of keeping the best five-point sample. On TUM-VI the
    error per image pair falls to a third. On seven TUM-VI and Hilti recordings all 42 axes are judged (35 before).
- `camera-imu`'s std is steadier, above all on short recordings: it leaves out 5 s blocks instead of 10 s windows
  and pools the result over the three axes. On the recordings tested, false alarms fell from 5 to 2 and more
  1 deg errors are caught.
- `camera-focal` can now warn on a gyro whose scale is off by about 1 %, as on Hilti's rig. The next steps say
  whether the gyro may be the cause (see below).

### Faster reading

- **Large `.mcap` files are read faster.** Where the file has its usual index, only the parts that hold the topics asked
  for are read. `--plan` gains most: on a 0.8 GB test file it fell from 9 to 2 s. The messages read are the same.
  In a file as `ros2 bag record` writes it (uncompressed, no CRC) the IMU is read without the images and clouds around
  it: a 60 s `radar-imu` check of a synthetic 50 GB file fell from 41 to 8 s and reads 0.5 GB instead of 52 GB.
- A check of several pairs on a **compressed `.mcap`** no longer expands the images and clouds again each time it reads
  the IMU or odometry: 15 s of KITTI took 24 s instead of 28 s, with the same results. A run whose time goes into
  LiDAR registration (`imu-lidar`) gains little.
- **`--max-duration-s` no longer reads the IMU to the end of the recording**, only 10 to 20 s past the span analysed.
  This helps most on long compressed `.mcap` and ROS 1 files. Verdicts and estimates were bit for bit the same on the
  recordings tested; the number of IMU samples written in the evidence is smaller, and the unit of the acceleration is
  told from the samples read.
- A bare `.mcap` file without `metadata.yaml` now tells its length from the statistics at its end, without reading the
  messages. `--plan` can then say that a recording is too short, and estimate the time from its length.

### Reports

- `--redact-paths` for `check`, `estimate`, `drift` and `render`: the HTML report keeps only the last part of
  every file path, so it can be given to someone else. The names of the bag and the files stay; links to
  files are left out.
- **HTML reports in Japanese.** `--report-lang ja` for `check`, `estimate`, `drift` and `render` writes the report in
  Japanese; without it the report is in English as before. Verdicts, pair, frame and topic names, commands, the JSON
  and the terminal output stay in English. A text nobody has translated yet is shown in English.
- `calibrex render` also renders a saved `calibration_drift.json`, without the recordings.
- The reports of `check`, `estimate` and `drift` fit a phone: each table row becomes a block whose cells name
  their column. On a wider screen nothing changes.
- They show the notes that only the text output or the JSON had: the acceleration unit, an external camera with
  its clock offset, and scans treated as rigid. `estimate` shows its notes under the axes instead of folded.
- `drift` shows each recording's full name and its estimate; names used to be cut at 16 characters.

### Browser pages and guides

- **Japanese guides to `calibrex check`, `estimate` and `drift`**: the pairs, how to record, how verdicts are decided,
  the skip reasons, how to fill in unobserved axes, and `--fail-on` for CI. The English pages stay the full reference.
  The README and the site's front page link to all Japanese pages at the top.
- The browser simulator is also in **Japanese**: a button in its header switches the page, its results and the 3D view,
  and a browser set to Japanese opens it that way (`?lang=ja` or `?lang=en` in a link decides). Command output stays
  in English; the downloaded report is in the page's language.
- The browser's **bag check page** is in Japanese too, with the same button: its texts, the demos, the plan, the
  progress and the reasons for a skipped or unchecked pair. The HTML report is in the
  page's language. Reasons nobody has translated yet, the text summary and the JSON stay in English.
- So is the browser's **IMU calibration page**. All three browser pages now have the language button.
- The browser simulator has a **Night view** switch: the same 3D scene on a dark background, with solid walls and
  boxes, and the camera rig's scan coloured by height. The bright view stays the default.
- The simulator's 3D view opens in **full screen**, with its controls and the camera's image. **Auto camera** circles
  the rig and rises over the whole scene, as in the videos; dragging the view takes over where it is.
- The [bag check page](https://rsasaki0109.github.io/Calibrex/app/check.html):
  - `radar-imu`, `camera-lidar` and `camera-camera` can be run. The plan said that they could be checked, but the
    list of pairs to run did not have them.
  - A bag without a calibration gets a link to estimate one, and an estimate offers only the pairs the bag has
    topics for.
  - A pair that a run would skip because of its data is marked and left unticked.
  - The command line is offered only for a pair the browser itself could not run, with the pairs it depends on.

### Next steps and notes

Verdicts and exit codes do not change through these.

- `check`:
  - When `camera-focal` warns or fails, cameras that face along the same gyro axis tell a gyro scale error from a
    wrong focal length. The steps name `fx` or `fy` and select `camera-imu` with it. They no longer suggest
    `calibrex estimate` for this pair or `camera-camera`, which it cannot estimate.
  - When a `camera-imu` axis cannot be judged on a short recording, about 50 s are asked for instead of 60 s.
    `imu-lidar` keeps 60 s.
  - `lidar-lidar` is advised when `imu-lidar` judged no axis, or warns or fails without judging every
    rotation axis, and `--pairs` left out a pair of LiDARs: `imu-lidar` alone cannot show that a tf is
    written in the other direction.
- `estimate`: when `imu-lidar` leaves a rotation axis unobserved, a note tells that the std can be too small if the
  rig walks or rides a bike.
- `drift`:
  - When four or more recordings of a `stable` `camera-imu` rotation split into two clear groups 0.2 deg or more
    apart, the groups are named: the sensor may have moved by less than `drift` can call a change.
  - When a rotation change of `imu-lidar` (on a rig that walks or rides a bike) or `camera-imu` is only just beyond
    the tolerance, the steps say that it may be scatter.
  - One command per deviating recording, with its path instead of its name.
- `drift` and `check` say which sensors they mean when a pair type ran more than once (two LiDARs).

### Fixes

Found by following the getting-started page from the start:

- `estimate` says that `frames.yaml` was not written, and how to give rough values for the axes the data do not
  measure. The page has that step too: it used to go on as if the file were always there.
- When a pair is skipped for its data (an IMU at 10 Hz, no RTK fix) or for another pair's result, the steps give that
  reason. They used to blame the sensor type or a missing package.
- `camera-imu` on a recording too short to judge asks for a longer one. It used to say that the estimator
  crashed and to ask for a shorter one.
- `--plan` says when a run would skip a pair because the IMU or the camera is too slow or no GNSS fix is accurate
  enough, and leaves the pair out of the run time. It used to promise minutes of work. It also says when the
  recording is too short for `camera-imu` to be judged.
- `check` that could run no pair says so, instead of that a pair could not judge any axis.

### Measurements

Nothing changes in the results through these.

- [Camera-IMU](docs/benchmarks/hilti_camera_imu.md): how long a recording must be; the std of `camera-imu` and
  `camera-focal` now fits the scatter between recordings; TUM-VI's cameras really moved by about 0.3 deg between the
  dataset's two days.
- [Drift](docs/benchmarks/drift_real_data.md): `drift` called a change on 1 of 325 pairs of recordings of a mounting
  assumed not to have moved, the yaw of an e-bike.
- Snail-Radar: the std of `imu-lidar` is too small on an e-bike (yaw about 3 times) and right on an SUV.
- GrandTour: seven ways to change the std of `imu-lidar` were tried and none adopted. Yaw on a walking robot
  still spreads about twice as much as reported.

### Videos

- `tools/sim_video.py` records a 3D video of the simulated rigs (camera + LiDAR, two LiDARs, radar + IMU, an empty
  corridor, a clock offset). It draws the simulator's own data and shows the verdicts of real checks on it. The
  docs home page and the Japanese getting-started page play it; the earlier screen recording is linked below it.
- The README's opening montage also shows two of these simulated scenes: a radar's velocity arrows leaving its path,
  and two LiDARs' walls doubling.
- `tools/social_video.py` cuts the 3D simulation into silent 19-second clips for social media: wide and tall, in English
  and Japanese.

## 0.7.5 - 2026-12-26

Highlights:

- **Easier first steps.** `calibrex` with no arguments asks what you have and prints the command for it.
  `check`, `estimate` and `drift` without a bag print examples, and a wrong bag path says where it looked.
- **`--plan` says what to do.** The pairs that can run come first, then one line for the sensors the bag
  does not have. `calibrex estimate --plan` now works on a bag with no calibration.
- **An IMU that records g needs no option.** `check` and `estimate` tell g from m/s² by the gravity in
  the samples. 0.7.4 left x, y and z of `imu-lidar` unjudged and asked for `--acceleration-unit g`.
- **`check` tells a far clock offset on a walking robot more often**, and says when the given tf may be
  written in the other direction.
- Update if your IMU records g, or if you check a LiDAR against an IMU on a walking robot. Axes that
  0.7.4 left unchecked can now be judged, so a CI gate can change its verdict: a wrong mounting that
  0.7.4 reported as unchecked can now fail.

Result files are unchanged: 0.7.4 and 0.7.5 read each other's.

- **Easier first steps.** `calibrex` with no arguments asks what you have (nothing, a bag, a bag and a
  calibration, several bags) and prints the command for it. `calibrex demo`, `check`, `estimate` and
  `drift` without their arguments print examples instead of the full usage. A wrong bag path says
  where it looked, and names the bags in the directory you gave. The exit status is still 2.
- `calibrex estimate --plan` plans what `estimate` runs. Before, on a bag with no calibration it
  reported every pair as skipped (`no_candidate_calibration`), although `estimate` runs most of them.
- `check` on a bag with no calibration says so in its first next step.
- `--plan` is shorter: the pairs that can run come first, the pairs of a sensor that the bag does not have
  are on one line, and `next steps` names each missing sensor once with the message type it expects.
  The `--json` and `--output` files still list every pair with its reason.
- Docs: the getting-started page is rewritten for a first visit: where to start, how to read a verdict,
  and what to do when stuck. It no longer says that `camera-lidar` is not cached. It is also in
  Japanese ([はじめに](docs/getting_started_ja.md)).
- Docs: the README is a third of its length. The details moved to the docs site: estimating, bag formats,
  the evidence pipeline, a results overview and a gallery. The SOTA table now matches the leaderboard:
  it listed `camera` and `lidar-wheel_odometry` as `no_claim`.
- `check` and `estimate` tell whether an IMU records acceleration in m/s² or g from the gravity in
  its samples, so an IMU in g needs no option. The pair says when it converted g. Before, x, y and z
  of `imu-lidar` stayed unjudged and `radar-imu` was `inconclusive` until the run was repeated with
  `--acceleration-unit g`. The new default is `--acceleration-unit auto`; a unit you state is still
  used as stated, and still reported when gravity contradicts it.
- `imu-lidar` can tell a far clock offset on a walking robot more often. When only the share of the
  motion that the offset explains is too low, the sweeps are corrected with the gyro at that offset
  and the scan is repeated, with a stricter limit of 60 %. On five spent GrandTour missions this
  settles 11 of 13 such pieces, and takes none of the wrong offsets tried (post hoc). It costs one
  more odometry pass, only in this case. In whole runs on one of these missions the offset is now
  reported, but the mounting stays unjudged, as it does with a shared clock.
  ([Results](docs/benchmarks/clock_offset_search.md#a-walking-robot-sweeps-corrected-at-the-offset))
- **Docs, correction: the GrandTour calibration is not off.** The audits and the notes on GrandTour read
  the dataset tf in the wrong direction. Inverted, it aligns same-time scans to 14-43 mm, not 55-280 mm,
  and every axis that `imu-lidar` judges is within 0.42° of it. No audit verdict changes; the v1 audit, run
  again from the right start, gives the same gates. The GrandTour tools
  (`tools/grand_tour_*.py`) now read it the right way. More gyro-deskew passes were tried and not adopted
  (post hoc).
  ([Results](docs/benchmarks/grand_tour_imu_lidar.md))
- Docs: the README and the site's home page open with an 18-second montage of real recordings (`tools/readme_montage.py`).
- `check` says in its next steps when the given tf may be written in the other direction: a pair warns
  or fails, and with the transforms of one source inverted every judged axis is within tolerance. It
  needs roll, pitch and yaw judged, and changes no verdict and no result file. On five spent GrandTour
  missions it appears for the wrong direction on all five and for the right one on none (post hoc).
  A hint for pairs with fewer judged rotation axes was tried and not adopted.
  ([Details](docs/tutorials/calibrex_check.md#a-tf-written-in-the-other-direction))
- Docs: why `imu-lidar` seldom judges yaw on a walking robot, and why its limit stays (post hoc).
  ([Results](docs/benchmarks/grand_tour_imu_lidar.md#why-yaw-is-seldom-judged))
- `check` no longer says flatly that recording the same way again will not help an unchecked rotation
  axis: a longer recording may narrow it, but may not be enough. Measured on five spent GrandTour
  missions (post hoc). ([Results](docs/benchmarks/grand_tour_imu_lidar.md#does-a-longer-recording-help))

## 0.7.4 - 2026-12-24

Highlights:

- **`check` and `estimate` notice an IMU that records acceleration in the other unit.** Some drivers,
  Livox's among them, write g instead of m/s². Without `--acceleration-unit g`, 0.7.3 computed the
  imu-lidar lever arm (x, y, z) from wrongly scaled accelerations and said nothing. Now those axes
  stay unjudged and `next steps` names the option to pass; the rotation is still judged.
- `radar-imu` uses the accelerometer too. With the wrong unit it is now `inconclusive` for that
  reason, where 0.7.3 gave another one.
- Update if you check a LiDAR or radar against an IMU. With the wrong unit, x, y and z that 0.7.3
  judged are now unchecked, so a CI gate with `--fail-on partial` can change its verdict.

Result files are unchanged: 0.7.3 and 0.7.4 read each other's.

- Docs: the two checks behind `check`'s far clock offsets, tested on a walking robot (post hoc). No
  wrong offset was taken in 1896 runs; with LiDAR odometry 73 of 252 moved runs stay unjudged.
- Docs: `check`'s verdict on the imu-lidar lever arm on real recordings with moved IMU stamps (post
  hoc). Judged axes move by at most 3.3 mm; a result close to a limit can change side. The page
  also says that 0.7.3 does not notice a wrong `--acceleration-unit`.
- `check` and `estimate` now notice an IMU whose acceleration is in the other unit (g or m/s²) than
  `--acceleration-unit` says. `imu-lidar` then leaves x, y and z unjudged and still judges the
  rotation, `radar-imu` is `inconclusive`, and `next steps` names the option to pass. Before, the
  lever arm was computed from wrongly scaled accelerations without a word.

## 0.7.3 - 2026-12-24

Highlights:

- **`check` judges the mounting even when the sensors' clocks are up to 1 s apart.** For imu-lidar,
  camera-imu and ins-lidar, 0.7.2 noticed such an offset but left the axes it moves unjudged.
  Now the offset is estimated, the axes are judged, and a note asks to check the time
  synchronization.
- **Offsets near +/-100 or +/-200 ms no longer leave most short recordings unjudged.** On 1-minute
  NCLT recordings with such an offset, 3 of 180 imu-lidar runs cannot tell, against 116 with 0.7.2
  (post hoc).
- **A wrong mounting is less likely to pass for lack of a judged axis.** On one KITTI recording
  with stamps moved by -300 ms, 0.7.2 passed a mounting turned 3 deg, with that axis unchecked. It
  now fails.
- Update if your sensors may not share a clock. Axes that 0.7.2 left unchecked can now pass or
  fail, so a CI gate can change its verdict.

Upgrade note: 0.7.3 reads older result files. 0.7.2 and older cannot read rotation evidence files
from 0.7.3's `check` that hold `explained_share` or `search_centre_s`.

- `check`'s imu-lidar, camera-imu and ins-lidar now estimate a clock offset of up to +/-1 s and
  judge the mounting there. Before, one beyond +/-100 or +/-200 ms was only noticed, and one near
  that edge often could not be told. The fit now searches around the offset that the wide scan
  finds; a note asks to check the time synchronization. On NCLT and TUM-VI with moved stamps the
  result no longer depends on the offset (post hoc). A recording whose best offset lies beyond
  +/-1 s, or explains too little of the motion, stays unjudged. Axes that were unchecked can now
  pass or fail. ([Results](docs/benchmarks/clock_offset_search.md))
- Evidence: `offset_scan` gains `explained_share` and `search_centre_s`, and its rival is now the
  best offset a search width away. 0.7.2 and older cannot read rotation evidence with these.
- Docs: whole `check` runs on two FAST-LIVO and two KITTI recordings with moved stamps, post hoc.
  Within +/-1 s the verdict and every axis status stay those of the unmoved recording (57 runs);
  at 1.5 s nothing is judged (19 runs).
  ([Results](docs/benchmarks/clock_offset_search.md#whole-check-runs-on-moved-recordings))
- Docs: 0.7.2's clock-offset scan for camera-imu, post hoc on real images (TUM-VI, moved stamps).
  No offset outside the search is reported as estimated in 504 runs, and none of 189 inside is
  wrongly flagged. ([Results](docs/benchmarks/clock_offset_search.md#real-images-tum-vi))

## 0.7.2 - 2026-12-24

Highlights:

- **`check` no longer trusts a clock offset it could not reach.** For imu-lidar, camera-imu and
  ins-lidar, a true offset beyond the search could end in a wrong one reported as estimated, with
  the mounting up to 180 deg off. The offset is now `unobservable`, and the axes it moves are left
  unjudged.
- **lidar-wheel_odometry says when a recording is too short to tell** the clock offset or which
  way up the LiDAR is, instead of picking the better match.
- **gnss-lidar no longer crashes** when its clock offset stops at the edge of its search.
- Update if your sensors may not share a clock. Some axes that 0.7.1 judged can now be unchecked,
  most often on short recordings or with an offset close to the edge of the search.

Upgrade note: 0.7.2 reads older result files. 0.7.1 and older cannot read rotation evidence
files from 0.7.2's `check` that hold a new field: `offset_scan`, `yaw_scan_offset_margin` or
`yaw_scan_up_margin`.

- `check`'s imu-lidar, camera-imu and ins-lidar notice a clock offset beyond their +/-100 or
  +/-200 ms search. The fit could settle on a wrong offset inside it, reported as estimated, with
  the mounting up to 180 deg off. A +/-1 s scan of the angular rates now finds this: the offset is
  then `unobservable`, and the axes it moves are left unjudged. Estimates do not change.
  - Post hoc on 5-minute NCLT windows with moved stamps, an imu-lidar offset outside the search is
    reported as estimated in 0 of 306 runs (before: 102). None of 54 inside is wrongly flagged.
    Within about 10 ms of the edge the scan often cannot tell.
    ([Results](docs/benchmarks/clock_offset_search.md))
  - gnss-imu and camera-focal, which reuse these estimates, are skipped in that case.
  - New optional evidence field: `offset_scan`. Older versions cannot read evidence files with it.
- `check`'s gnss-lidar leaves x, y and z unjudged when its clock offset stops at the edge of the
  search, as ins-lidar already did.
- Fixed: gnss-lidar could crash with "Interpolation times must be within the range" when its clock
  offset stopped at the edge of the search.
- `check`'s lidar-wheel_odometry says when a recording cannot tell whether the clock offset lies
  inside the search, or which way up the LiDAR is, instead of picking the better match. The offset
  is then `unobservable`, and the axes it could move are left unjudged, so a short recording can
  leave an axis unchecked that 0.7.1 judged. Without turns the wide scan is skipped.
  - Post hoc on 1-minute NCLT windows with moved stamps: an offset inside the search is wrongly
    reported as outside in 1 of 2148 runs (0.7.1: 120), and the LiDAR is upside wrong in 0 of 4296
    (0.7.1: 90). About one run in eight cannot tell the offset.
    ([Results](docs/benchmarks/lidar_wheel_odometry.md#post-hoc-short-recordings))
  - New optional evidence fields: `yaw_scan_offset_margin` and `yaw_scan_up_margin`.

## 0.7.1 - 2026-12-23

Highlights:

- **`check`'s lidar-wheel_odometry keeps the LiDAR the right way up.** With a large clock offset,
  a robot that swings quickly from side to side could get a roll 180 deg off. On the 10-minute
  NCLT windows tested this no longer happens; one minute of data can still be too short.
- **Its clock offset is closer on real recordings.** It no longer sticks to a 2 ms scan step, and
  an offset beyond the +/-300 ms search is reported as `unobservable`, with roll and pitch left
  unjudged.
- Update from 0.7.0 or earlier if you check a LiDAR against wheel odometry. No other pair changes.

Upgrade note: 0.7.1 reads older result files. 0.7.0 cannot read a lidar-wheel evidence file that
0.7.1 wrote, because of its new field `yaw_scan_time_offset_s`.

- Fixed: on a real recording, `check`'s lidar-wheel_odometry clock offset stayed on the 2 ms scan
  that starts its fit, and its std could read as zero. Unix stamps cannot resolve the solver's
  difference step; the fit now runs in time since the first wheel sample. 0.6.5 and 0.7.0 are
  affected; no other pair is. `calibrex lidar-wheel` and the frozen benchmarks are unchanged.
  - Post hoc on 30 minutes of six spent NCLT sessions, the offset is within 1.5 ms RMS of a
    fibre-optic gyro's (0.7.0: 2.4 ms, 0.6.5: 16.0 ms). One 5-minute window of 36 that read
    300 ms in 0.7.0 now reads 85 ms, near its session's others.
    ([Results](docs/benchmarks/lidar_wheel_odometry.md#post-hoc-the-clock-offset-before-and-after-two-fixes))
- Fixed: `check`'s lidar-wheel_odometry could turn the LiDAR upside down (180 deg) when the clock
  offset was large, even inside the search, on a robot that swings quickly from side to side. A
  +/-1 s yaw-rate scan now picks the offset and the way up together.
  - The same scan catches offsets beyond the +/-300 ms search: the offset is then `unobservable`,
    with the scan's value in its note (optional evidence field `yaw_scan_time_offset_s`), and
    roll and pitch are left unjudged.
  - Post hoc on 10-minute NCLT windows with moved stamps, no wrong offset is called estimated
    (0 of 216; the fit alone 28) and the LiDAR is upright in all 360 (19 wrong before). One minute
    of data can still mislead the scan.
    ([Results](docs/benchmarks/lidar_wheel_odometry.md#post-hoc-clock-offsets-beyond-the-search))

## 0.7.0 - 2026-12-23

Highlights:

- **A calibration simulator in the browser.** Set a mounting error and see whether the real
  `calibrex check` catches it, in 3D, with nothing to install:
  <https://rsasaki0109.github.io/Calibrex/sim/>. Camera-LiDAR, LiDAR-LiDAR and radar-IMU rigs,
  error sweeps, a solid-state LiDAR and clock offsets. All data there are simulated.
- **lidar-lidar no longer judges what the recording cannot show.** In a simulated empty
  corridor it passed judgement on the axis along it; that axis is now left unchecked. Some
  short recordings leave an axis unchecked that 0.6.5 judged.
- **Clock offsets are named.** lidar-lidar reports the offset between the two LiDARs and which
  axis it moves. No pair calls an offset estimated any more when it lies at the edge of the
  search.
- **An easier first run.** `check --plan` says how long the run will take, a failed check says
  what to do next, `estimate --plan` lists the work without doing it, and
  `calibrex demo kitti-check` tries it all on a real recording.
- **Published audits, refuted ones included.** Camera-LiDAR on Argoverse 2 (v4 to v6), LiDAR-LiDAR
  on GrandTour (v1, v2) and targetless intrinsics on TUM-VI were all refuted; each page says
  which gates failed.

Upgrading from 0.6.5:

- No command, option or schema version was removed. The two versions read each other's
  `calibration_check` files, unless the file uses an option or reason code new in 0.7.0,
  which 0.6.5 does not know.
- Verdicts can change on the same recording: lidar-lidar tolerances can grow and an axis can
  become unchecked, and a clock offset at the edge of its search is `unobservable` (ins-lidar
  then leaves x, y and z unjudged). `--fail-on partial` can fail where it passed before.
  - Post hoc, both versions on 30 s of five spent GrandTour missions: every estimate 0.7.0
    judges is the same, but it judges 23 of 30 axes instead of 27. Four overall verdicts are
    unchanged. On 2024-11-11 a `warn` on y and z became a `pass` that covers yaw and x only,
    so read which axes a pass covers, or use `--fail-on partial`
    ([runs](docs/assets/grand_tour_lidar_lidar/post_hoc/check_0_6_5_vs_0_7_0.json)).
- Python callers: `calibrex.check.estimators.time_offset_of` needs the search bound as a third
  argument, and `CheckRunOptions`, `RunControls`, `EdgeAlignmentOptions` and `MapSample` gained
  fields before existing ones, so pass their options by keyword.

### Check and estimate

- `calibrex check`'s lidar-lidar pair now also refits each estimate against the single
  nearest reference scan (map half window 0, where the reference odometry cancels). Each
  DoF's shift between the two windows counts in its reported std
  (`LIDAR_LIDAR_SENSITIVITY_HALF_WINDOW_SCANS`, the existing `std_systematic`). The block
  jackknife cannot see a bias the map window puts on every block alike, and before this a
  weakly constrained axis could be reported far too precisely.
  - Simulated: in an empty 80 m corridor, x along it was judged at 1.3 mm std with a
    2.7 cm bias. It is now unobservable (std 0.17 m), so the check leaves x unchecked and
    judges the other five axes.
  - Real data, post hoc on the four spent GrandTour v2 missions, estimator rerun with and
    without the shift at `check`'s settings: all 24 axes stay estimated and no axis status
    against the dataset tf changes. One tolerance of 24 grows (2024-11-18, y: 2.0 to
    2.3 cm); the largest reported stds are 7.6 mm and 0.078 deg.
    ([Results](docs/benchmarks/grand_tour_lidar_lidar_v2.md#post-hoc-the-map-window-shift-at-checks-settings))
  - On the five earlier spent missions the shift brought the worst cross-mission z
    deviation from 9.3 to 2.3 standard errors. One of them (2024-11-11, the biased
    estimate) shifts by 1.6 cm in y and 2.0 cm in z, so there the tolerances grow to about
    5-6 cm and z sits at the 2 cm observability bound. NTU VIRAL is not re-checked.
  - Simulated, furnished room: the spinning pair still judges all six axes at the floors.
    With the solid-state second LiDAR, a 10-20 s recording now leaves pitch unjudged
    (window shift 0.15 deg, over the 0.1 deg observability bound; its bias was 0.05 deg).
    A 40 s recording judges it again and fails a 1.5 deg pitch error.
  - Cost: one more refit per run (about 10 % more time in the simulator).
- `check`'s lidar-lidar pair reports the clock offset between the two LiDARs (`time_offset`,
  +/-200 ms search). Its axes and verdict still trust the stamps, but when the offset is clear
  the report says which axis it moves: on a simulated 10 s recording with a correct mounting
  and a 100 ms offset, yaw warns at 0.70 deg, and the note gives 0.02 deg with the offset
  corrected. A real 2 deg yaw error gets no such note.
  - When both clouds have per-point times, the fit places every point at its own capture
    time, so a scan's 0.1 s sweep is not taken for a clock offset. Simulated with matching
    clocks: a solid-state second LiDAR read 37 ms early as rigid scans and 13 ms (no note)
    with its point times. Without the times, the note says to check the stamping too.
  - Post hoc on the same missions with the Livox stamps moved by 100 ms: the note appeared in
    32 of 40 runs on 30-60 s. With the stamps as recorded it appeared in none of 20. An
    earlier setting that thinned the points harder gave false alarms (33 ms on a 200 s run).
  - The fit is in the pair's evidence as `clock_offset_probe` (optional schema field). The pair
    takes up to about twice as long on 10-20 s recordings.
- `check`'s lidar-lidar pair says when a recording cannot show a clock offset, and how large one
  could be there unseen, instead of only "reported only; not judged". On the five spent GrandTour
  missions (post hoc) this covers all 8 of the 40 runs with a known 100 ms shift that the note
  did not name: in most of them the robot stood nearly still. A rig standing still is no longer
  told that its offset may lie beyond the search.
- `--lidar-lidar-deskew both` corrects scan sweeps in the lidar-lidar estimate itself: every
  map and target point is placed at its own capture time. It needs per-point times in both
  clouds. On simulated 0.1 s sweeps the largest translation error fell from 0.7-1.1 cm to
  0.1-0.2 cm. Off by default: `auto` is unchanged.
  - Post hoc on five spent GrandTour missions (Hesai and MID360): the held-out residual fell
    on all five, but a map-free check preferred the corrected mounting on only one of them.
- `check`'s lidar-wheel_odometry pair estimates its clock offset without the pull towards
  points halfway between wheel samples: it compares each LiDAR motion with the wheels' mean over
  the same interval. On simulated drives with noisy 10-100 Hz wheels the RMS error fell from
  22 to 5 ms at car speed and from 23 to 13 ms at 1.2 m/s; rotation and speed scale are as
  accurate as before. Not yet measured on real wheel data.
  - A true 315 ms, beyond the +/-300 ms search, could stop short of the edge (293 ms) and read as
    estimated. All 72 simulated runs at 315 and 330 ms now read `unobservable`. Within about
    10 ms of the edge a noisy run can still read as estimated.
  - `calibrex lidar-wheel` and the frozen benchmarks keep the old comparison.
- Fixed: `check` no longer reports a clock offset as estimated when the fit stopped at the edge
  of its search. radar-imu, imu-lidar and camera-imu search +/-100 ms, ins-lidar and gnss-lidar
  +/-200 ms, lidar-wheel_odometry +/-300 ms. A true 120 ms read "100.0 +- 1.9 ms (estimated)";
  it is now `unobservable`, with a note that the true offset may be larger.
  - ins-lidar also leaves x, y and z unjudged then, since the offset the search cannot reach
    goes into them. On simulated motion with millimetre noise, a 210 ms offset moved the
    estimator's x by 6.5 cm with a 5 mm std, over three times its 2 cm tolerance.
  - lidar-wheel_odometry no longer crashes on an offset far beyond its search.
- `calibrex check` now opens its `next steps` with what to do about each pair that
  warned or failed. First, check another recording of the same rig, because a real error
  disagrees there too. If it does, estimate a new value with `calibrex estimate` and
  confirm it on the other recording. The commands reuse the run's bag and `--tf` files.
  A new user who saw `fail` on a public bag's own calibration could not tell what to do.
- `calibrex check --plan` now shows roughly how long the first run will take, per
  planned pair. It also says how to finish sooner: `--pairs` to leave out the slowest
  pair, or `--max-duration-s 60` to analyse only the first minute.
  - The figures were measured on a 4-core machine. imu-lidar takes about 5-13 s per
    second of recording, camera-imu and camera-focal about 0.5-1 s per second, and
    camera-lidar under a minute. Only the text report shows them; the artifact is
    unchanged.
  - The recording's length comes from rosbag2 `metadata.yaml`, the SQLite message
    table or the ROS 1 index. If none has it, it is guessed from the LiDAR message
    count at 10 Hz.
  - A new user's first check of a 105 s bag ran 14 minutes with no warning.
- Fixes from a second new-user walkthrough: a ROS 1 bag (Newer College `math-easy`), then
  `calibrex estimate` and a confirming `calibrex check`.
  - **Frame mapping.** A second IMU (or any second sensor of a role) is no longer mapped
    onto the role's default frame when another sensor already holds that frame. Before,
    after `--frame-map /alphasense_driver_ros/imu=imu`, the Ouster IMU was silently put
    in the Alphasense IMU's frame. Topics of the same sensor (same header frame) still
    share it.
  - **Intrinsics.** `--intrinsics CAMCHAIN` without a topic now also matches a
    camchain's raw `rostopic` to the bag's `/compressed` topic, as `--tf` camchains
    already did. Before, `estimate` ignored it and reported `missing_intrinsics`.
  - **Unreadable topics.** A sensor topic the check cannot read (for example lz4 chunks
    without `calibrex[rosbag1-lz4]`) now opens the next steps with the reason and the
    install command. Its pairs no longer say the bag lacks a topic.
  - **Self-confirmation.** `calibrex check` warns when a `--tf` file was estimated from
    the same recording: a pass there only shows that the estimate fits its own data.
  - **`calibrex estimate --plan`.** It lists the pairs an estimate would run and how
    long they would roughly take, without estimating. `--output` is then not needed. A
    30 s estimate of the ROS 1 bag had run 36 minutes before saying the recording was
    too short.
- First-run fixes from a new-user walkthrough (pip install, README only):
  - `calibrex public-datasets list` and `show` no longer crash outside a repository
    checkout. The catalog now ships with the package.
  - Below the overall verdict, `calibrex check` names the failing and warning pairs and
    their axes (`fail: imu-lidar (roll)`).
  - `calibrex doctor` says what a missing optional dependency means. `mcap` is not
    needed to read `.mcap` bags.
  - Wording and doc fixes:
    - the closure note now reads "does not" or "do not" instead of "do(es) not";
    - the getting-started page no longer says the demo needs a repository install;
    - the README's "What it covers" table had a broken row;
    - the README wrongly said `camera-lidar` is not cached;
    - the public-datasets tutorial now says its download tool needs a clone.
- `calibrex demo kitti-check` checks a real recording in about two minutes.
  - It downloads KITTI raw 2011_09_26_0005 from KITTI's server, about 650 MB, pinned by
    size and SHA-256.
  - It converts the drive to a ROS 2 bag and runs `calibrex check --plan`.
  - It then checks camera-lidar twice: KITTI's calibration passes, and the camera turned
    3 deg fails on pitch (3.05/0.5 deg).
  - Each step prints the command it runs, so the same commands work on the user's own
    bag. It runs from a plain pip install.
  - A first-run walkthrough found no public bag one command away from the README.
- Tidier `calibrex estimate` output, and an estimate step in `calibrex demo check`. These
  are the last items from the second walkthrough.
  - Progress lines of `estimate` and `drift` now start with `estimate:` and `drift:`, not
    `check:`.
  - Pairs that `estimate` skips because the bag has no topic for them are named on one
    line in the report and one line in the next steps. The ROS 1 bag of the walkthrough
    had printed 11 of each.
  - The deploy step says that on ROS 1, `joints.urdf.xml` is loaded with
    `robot_state_publisher`. `static_transforms.sh` holds ROS 2 commands only.
  - `calibrex demo check` ends with `calibrex estimate`, using the failing calibration as
    a rough prior. It then says to confirm the new value on a different recording.
- On a narrow terminal, `calibrex check` now wraps its `WARNING:` and `bag:` lines with a
  hanging indent, as it already did its notes. Table rows stay whole. At 80 columns, the
  only lines left wider are unbreakable file paths.
- LiDAR nearest-neighbour queries of fewer than 2048 points run on one thread.
  - scipy starts a Python thread per worker on every query. On a 30 s FAST-LIVO hku2
    check, imu-lidar started about 170,000 threads.
  - The imu-lidar check is about 4 % faster (170 to 164 s), with an identical pair
    record. Most of the time is the deskew passes' repeated scan-to-scan odometry,
    which this does not change.
- `calibrex check` names disputed axes. With `--camera-lidar-edge-agreement-deg`, an axis
  withheld because the two fits disagree gets the reason code `edge_disagreement`.
  - The table shows it as `pass (partial: pitch only; roll disputed)` and
    `roll (disputed)`, and a `WARNING` line says the candidate may be off there.
  - The verdict is unchanged. Forcing `warn` was weighed and rejected on the v4 runs:
    it would warn on about 23 of 136 correct calibrations to catch 64 of 900 turned
    runs that read pass.
  - `--fail-on partial` still exits 1 on such a pass.
- `calibrex check --camera-lidar-lidar-agreement-deg DEG` now also requires the sizes to
  agree: a camera-lidar axis that does not pass is kept only when the other LiDAR's fit
  deviates by more than DEG in the same direction and reads within DEG of this fit
  ([page](docs/benchmarks/camera_lidar_v6_candidates.md)). A screen of seven rules on the
  spent v5 records (`tools/av2_lidar_agreement_rule_screen.py`; it reproduces all 1050
  published judgements) chose it. It brings the worst judged turned-run axis from 3.85° to
  1.50°, while 3° detection drops from 0.833 to 0.813. This is development evidence
  only, with no claim. The v5 audit ran from its frozen commit and is unaffected.
- `--camera-lidar-edge-agreement-deg` costs 1.2-1.5 times the default camera-lidar time
  instead of about 2. The second fit reuses every frame's image edge response through a
  call-local preparation cache sized to the recording, and the results are unchanged.
  On three Argoverse 2 development runs the artifacts are byte-identical to the
  published parity replays.

### Other commands

- `calibrex lidar-lidar ros2 --target-motion reference_trajectory` places every target point
  at the reference trajectory, interpolated at the point's capture time. It also
  accumulates `--target-accumulate-scans` target scans per sample. `--target-time-offset`
  applies a clock offset, given in seconds or as `receive-time`. `--time-offset-search`
  estimates that offset by a profile over train blocks only, and the new optional
  `time_offset` field records the result. `--preset unitree-go2-l1` sets these for the
  Go2's built-in L1. See the [Go2 tutorial](docs/tutorials/unitree_go2_lidar_lidar.md).
  - On a synthetic Go2 scene, an inverted L1 at 300 points per scan came back within
    0.1 deg and 1 cm.
  - The 37 ms clock lag was recovered within 6 ms.
  - No real Go2 recording has been scored yet.
- `calibrex lidar-lidar ros2 --window-sensitivity HALF_WINDOW` refits on the same train
  blocks with another map half window and adds each DoF's shift to its reported std (new
  optional `std_systematic`). `--map-half-window-scans` sets the map window; 0 registers each
  target scan to the nearest reference scan alone, so the reference odometry cancels.
  `--preset unitree-go2-l1` turns `--window-sensitivity 0` on.
  - Post hoc on the spent GrandTour missions: the ±5-scan map biased translation by up to
    2 cm; window 0 passed on all five missions, with the z scatter down from 1.6 to 0.6 cm.
  - The systematic term covers the translation scatter (worst z from 9.3 to 2.3 standard
    errors) but not the ~0.1 deg rotation scatter.
- `calibrex intrinsics rotate` accepts raw ROS 1 bag images and can select a bag interval
  with `--start-seconds` and `--seconds`.

### Browser simulator

- Browser calibration simulator ([`app/simulate.html`](docs/app/simulate.html)). Choose a
  roll, pitch or yaw error for the deployed mounting of `calibrex demo check`'s simulated
  IMU + 4D radar rig, the recording length, the motion and the radar noise, and run the
  real `calibrex check` on it under Pyodide; each axis shows the injected error next to
  the measured difference and its tolerance, and short or still recordings show why they
  are inconclusive. `calibrex.check.simulate.simulate_request_json` is the entry point;
  its reply's `simulation` block (`slac.check_simulation/v0.1`,
  `tools/schemas/check_simulation.schema.json`) records the truth, the deployed value,
  every setting and provenance. `synthetic_rig` takes `excitation` (default 1, the demo's
  unchanged bag). Simulated data: it shows how the verdicts respond, not accuracy.
- Camera-LiDAR pair in the browser calibration simulator
  ([`app/simulate.html`](docs/app/simulate.html)). A pinhole camera (320 x 240) and a
  32-beam LiDAR on a hand-held rig walk the aisle of a 20 x 14 x 5 m hall with pillars and
  crates (`calibrex.check.camera_rig`). The image is rendered and the scan ray-cast
  analytically, one of each a second, every surface with its own shade so the outlines are
  image edges and depth edges. `calibrex check camera-lidar` (edge alignment) runs on a
  deployed `T_camera_lidar` turned about the camera's optical axes. Rotation only: the pair
  does not judge translation, so a translation error is refused and x, y and z are listed
  as unchecked. A 20 s run takes about 6 s in the browser. The 3D view shows the camera and
  the LiDAR at real size, with the camera's view frustum (true, and dashed red where the
  deployed extrinsic says it looks), and the keyframe image with the scan's depth-edge
  points projected into it with the true (teal) and deployed (red) extrinsic.
  - The simulation block is now `slac.check_simulation/v0.3`: it adds the `camera-lidar`
    pair, the `camera_lidar` scene (intrinsics, keyframe images, scans and their depth-edge
    points) and `camera_rate_hz` in the provenance. camera-lidar errors are bounded to
    ±10°, inside the edge search's reach; a larger turn (the "Pitch 10°" preset) can leave
    the check with no trusted estimate, and it says inconclusive, not pass.
  - Tests check that each injected axis fails alone and is measured within 0.2°, that an
    error inside the tolerance passes, and that the scan projected with the true extrinsic
    lands on the image pixels of its own surfaces, and with a wrong one does not.
- LiDAR-LiDAR pair in the browser calibration simulator
  ([`app/simulate.html`](docs/app/simulate.html)). Two 16-beam spinning LiDARs on a
  hand-held rig are ray-cast analytically at 10 Hz in a furnished 12 x 8 x 4 m room
  (`calibrex.check.lidar_rig`), and `calibrex check lidar-lidar` runs on a deployed
  extrinsic turned and shifted by the chosen error, which is applied about and along the
  first LiDAR's axes, the axes the check reports. Rotation and translation are both judged:
  a 20 s run takes about 10 s in the browser. The 3D view shows both LiDARs at real size in
  the room, with keyframe clouds: the first scan, and the second placed with the true (teal)
  and the deployed (red) extrinsic, so a wrong calibration shows as doubled walls.
  - The simulation block is now `slac.check_simulation/v0.2`. It adds `pair`, the
    `x/y/z_error_m` and `noise_m` settings, `injected_error_m` and the `lidar_clouds` scene,
    and gives each scene a `kind`. radar-imu refuses a translation error, because that pair
    fits the lever arm as a nuisance and does not judge it.
  - Tests check that each injected axis fails alone and is measured within 0.1° or 5 mm,
    that an error inside the tolerance passes, and that the scene's clouds lie on the room's
    surfaces with the true extrinsic and leave them with a wrong one.
- The simulator's "Two LiDARs" rig can now use a solid-state second LiDAR, besides a second
  16-beam spinning one. It is Livox-like: a forward 70° cone with a non-repetitive rosette
  scan that lands somewhere new each scan. Choose it with the "Second LiDAR" switch or a
  `scanner2=solid-state` link. The 3D view shows its own housing and its field-of-view cone,
  with the cone at the deployed extrinsic dashed in red.
  - The simulation block is now `slac.check_simulation/v0.4`. It adds `settings.scanner2`
    and the scene's `target_scanner`; other pairs refuse a solid-state second LiDAR.
  - New tests check that the true mounting passes on all six axes with it, and that each
    injected error fails its own axis and is measured within 0.1° / 5 mm.
- The simulator's "Two LiDARs" rig can be recorded in an empty 80 m corridor as well as the
  furnished room (`place=corridor`; the simulation block is now
  `slac.check_simulation/v0.5`, adding `settings.place`). There the check leaves x unjudged.
  With the solid-state second LiDAR facing the near wall, it sees too little to give a
  verdict at all.
  - When an injected error sits on an axis the check left unjudged, the page no longer
    calls the pass "right": it says the pass does not cover that axis. An axis unchecked
    because the recording cannot see it is labelled "Not judged on this recording", not
    "by design".
- The simulator injects a clock offset between the two sensors (up to 200 ms) in every pair.
  - radar-imu estimates the offset itself, within its +/-100 ms search, and still judges the
    mounting.
  - The axes of lidar-lidar and camera-lidar trust the stamps, and the page says so next to
    the result. Simulated lidar-lidar, correct
    mounting, 50-100 ms: on 5-10 s of data the offset can pass for a yaw error (100 ms on
    10 s: 0.7 deg, warn); around 20 s the estimate fails its own held-out check
    (inconclusive); from 30 s it raised no false alarm but mostly left axes unjudged, which can
    hide a real error on them. camera-lidar loses axes from 10 ms and its verdict at 50 ms.
- The simulator's Two LiDARs rig can record 0.1 s sweeps instead of snapshots ("One scan
  takes"): each beam fires from where the rig then is, and the points carry their times.
- The simulator can correct the sweeps in the lidar-lidar estimate ("Sweep correction", the
  same as `check --lidar-lidar-deskew both`) and shows each axis's distance from the truth with
  and without it, side by side. Browser requests take `lidar_lidar_deskew`.
- Error sweeps in the browser calibration simulator ([`app/simulate.html`](docs/app/simulate.html)).
  "Sweep an error" runs the check at 5 to 11 evenly spaced errors on one axis, from zero to a
  chosen limit, with the other settings held. It plots the measured difference against the
  injected error, with the truth line, the pass and warn bands and each step coloured by the
  axis's status; steps where the axis is not judged are drawn as hollow rings. A summary names
  the first warn, the first fail and the first step not judged, and a table lists every step.
  The Python side keeps the last simulated recording per pair (`cached_rig`), so a sweep builds
  it once and only the deployed value changes: a 7-step camera-lidar sweep takes about 13 s.
  Tests check that the recording is reused, that a reused recording judges as a fresh one does,
  and that the page's default limits lie inside its sliders and the Python bounds.
- Two-axis sweeps in the browser calibration simulator. "Sweep an error" takes a second axis
  ("and"), with its own limit.
  - **Runs**: one for every pair of values, 3 × 3 to 7 × 7, which the page counts.
  - **Heatmap**: each cell takes the pair's verdict colour (pass, warn, fail, not judged) as
    its run finishes. Hovering a cell shows both axes' injected and measured values; the table
    lists every run.
  - **Links**: they carry `sweep2` and `sweep2_max`.
  - **Example**: on the camera + LiDAR rig, pitch × yaw from 0° to 10° shows that a 10° pitch
    error leaves the edge search with nothing to judge, while a 10° yaw error is still measured.
- The browser simulator now says whether `calibrex check` got it right. A FAIL there usually
  means the check caught the error the page injected, but it read like the page failing.
  - **Result**: it opens with a grade against the injected truth:
    - **✓ Caught it** (an error beyond tolerance was flagged);
    - **✓ Right call** (one within tolerance passed);
    - **✗ Missed**;
    - **! Stricter than the truth** (noise near the boundary);
    - **– No verdict** (inconclusive, never a pass).
  - **Each axis**: it says whether its status matches what the injected error alone would give.
  - **Sweeps and the heatmap**: they count the right verdicts ("✓ 7 of 9 right"), mark each
    cell and step, and add a "vs truth" column.
  - **Unjudged axes**: axes a pair leaves unjudged by design (camera + LiDAR translation) show
    as a grey note, one line per reason, no longer as an orange "Why:" warning; that box is
    kept for inconclusive verdicts.
- The simulator's verdict says how many axes it covers when the recording left some
  unjudged: "PASS · 5/6 axes", outlined instead of solid green, with the missing axes named.
  The runs table and the sweeps show the same share.
  - Fixed: camera-lidar's translation, which that pair never judges, was labelled "Not
    judged on this recording". It is "by design" again.
- Shareable links in the browser calibration simulator ([`app/simulate.html`](docs/app/simulate.html)).
  The URL hash now holds the sweep (axis, limit, steps) while its box is open, next to the
  pair and its settings. "Copy link" under Run check, and one in the sweep box, copy a URL
  with `run=check` or `run=sweep`: opening it loads the settings and starts that run once
  Python is ready, then drops `run` from the hash so a reload does not repeat it. Values that
  are not numbers are ignored, range sliders clamp the rest, a sweep axis the pair lacks is
  dropped, and editing the hash in the address bar applies it.
- The browser calibration simulator is one click from everywhere:
  - The docs home page leads with a **Try the simulator** button.
  - The README links it at the top.
  - The README's simulator GIF opens it.
  - The short URL `https://rsasaki0109.github.io/Calibrex/sim/` forwards to it and keeps a
    shared link's `#settings`.
  - Opened with no settings, the page runs a worked example once Python is ready (a camera +
    LiDAR rig with a 4° pitch error, which fails), so the first view already has a result and
    a 3D scene.
  - Changing any setting before then runs that instead.
- The browser simulator's 3D view shows the rig from the first moment, before Python has
  loaded. It shows the sensor models at real size on their true mounting, with a dashed red
  ghost on the deployed mounting the sliders set, and the ghost follows the sliders live. Once
  a run of that pair finishes, its recording replaces the preview. The page carries each
  pair's true extrinsic and the rule its sliders apply (`RIGS`).
  `tests/unit/test_check_simulate.py` checks both against Python's `true_extrinsic` and
  `deployed_*` functions. In the browser, the preview's true and deployed rotations matched
  the run's `simulation.truth` and `simulation.deployed` to 1e-12 for all three pairs.
- 3D view in the browser calibration simulator ([`app/simulate.html`](docs/app/simulate.html)).
  The simulated rig moves along its path with its IMU axes and the radar's true (solid) and
  deployed (dashed) axes. Two arrows show the same radar velocity measurement turned into
  the world with each mounting, and a plot shows the angle between them over the recording:
  the error as the data sees it, which vanishes when the rig moves along the error's
  rotation axis. Drag to orbit, scroll to zoom, play or scrub through time. The reply's
  `simulation.scene` (strided to at most 600 radar scans) carries the IMU pose and the
  measured radar velocity per scan; a test checks that, turned with the true mounting, it
  matches the derivative of the radar's simulated world position.
- Sensor models in the simulator's 3D view. An IMU chip and a 4D radar unit
  (teal radome facing +x, where the simulated radar sees) sit on a mounting bar, with the
  radar's field of view. A dashed red ghost of the radar and its field of view shows where
  the deployed calibration puts it. The models are real-size boxes drawn enlarged about the
  IMU (the factor is shown), shaded and depth-sorted on the canvas. "Follow the rig" (on
  by default) keeps the camera on the sensors; turn it off for the whole path.
- Detailed sensor models in the simulator's 3D view. The IMU is a MEMS package with
  gull-wing leads on a breakout board, which carries its x/y axes in silkscreen and a pin-1
  mark. The radar has transmit and receive patch antennas on its radome, a bezel, a finned
  heat sink, a connector and cable, and mounting tabs. The LiDAR has a base flange, a ribbed
  body, a dark window band, a top cap with an arrow along +x, a status LED and a cable gland.
  The camera has a chamfered body with cooling fins, a C-mount, a lens with a knurled focus
  ring and coated glass, a mounting plate, and a back panel with port and LED. The renderer
  adds decals, seamless curved surfaces and a fill light. The follow view now starts closer to
  the LiDAR and camera rigs.
- Fixed the simulator's "Two LiDARs" room: a beam now stops at the first wall, floor or
  ceiling it reaches. Before, it stopped at the last of the three planes it crossed, so
  about a third of each scan was lost, and the rest landed on those planes' extensions
  outside the room. The geometry was still static, so the verdicts mostly held, but the
  clouds were not the room's. A new test checks that the clouds lie inside the room.
  The solid-state test's pitch error moves from 1.0° (the warn / fail boundary once the
  geometry is right) to 1.5°.
- Fix the site header of the browser simulator (`app/simulate.html`) and the IMU
  calibration page (`app/index.html`). `app.css` styles progress bars as `.bar` (10 px tall,
  pale, clipped). The header's own `.bar` did not undo those properties, so its navigation
  collapsed into a 10 px pill. Only the bag check page reset them. The header rule now resets
  them for every page. Every app page links `app.css?v=<sha256[:12]>`, so browsers fetch the
  fixed stylesheet. `tests/unit/test_app_pages_css.py` guards both.
- Fixed: on a phone the simulator page scrolled sideways; wide tables now scroll in their card.

### Audits and development evidence

- Argoverse 2 camera-LiDAR check audit v6: refuted, 7 of 9 gates
  ([result](docs/benchmarks/camera_lidar_v6_candidates.md#result-refuted-7-of-9-gates)).
  All 120 pre-registered train logs ran once from `main`; three needed a second attempt
  after the kernel killed a check for lack of memory, as the rerun policy allows. The
  check flagged the published calibration on 2 of 111 scored logs, judged 0.80 of the
  axes with the worst 1.05° off, and flagged 83 % of 3° turns. It failed two gates: one
  turned run flagged roll with a reading 4.15° from the truth (gate 2.5°), and one 3° yaw
  turn was judged right because the fit did not follow the turn. The 120 logs are now
  spent.
- Camera-lidar v6 pre-registration
  ([page](docs/benchmarks/camera_lidar_v6_candidates.md#pre-registration-2026-12-02)).
  It tests the size-agreement rule on the first 120 of the 700 unread Argoverse 2 train
  logs. The check command is v5's. The gates come by the v4 gate rule from the rule
  screen's values on the 150 spent logs: judged axes within 2.25°, turned runs within
  2.5°, vendor flags at most 10 %, 3° and 1° misses at most 25 %, and at least 70 logs
  scored.
  - The audit's tools: `tools/av2_camera_lidar_v6_split.py` (from bucket listings),
    `tools/av2_camera_lidar_v6_evaluate.py`, `tools/score_av2_camera_lidar_v6.py`,
    `tools/build_av2_camera_lidar_v6_audit.py`, and `tools/av2_camera_lidar_v6_parity.py`.
    The parity tool shows that the harness judges the 210 development runs as the screen
    replays them.
- Argoverse 2 camera-LiDAR check audit v5: refuted, 7 of 9 gates
  ([result](docs/benchmarks/camera_lidar_v5_candidates.md#result-refuted-7-of-9-gates)).
  All 120 pre-registered logs ran once from `main`, each on its first attempt. The
  second-LiDAR rule flagged the published calibration on 3 of 104 scored logs and judged
  no 3° turn right. It failed the accuracy gates: e1d68dde judges roll 1.5° off with both
  LiDARs agreeing (gate 0.75°), and a turned run of bbd19ca1 judges yaw 3.85° off
  (gate 2°). The runs, scores and audit are published, and the 120 logs are now spent.
  The handoff's leaderboard command now lists the GrandTour audits too.
- Camera-lidar v5 pre-registration
  ([page](docs/benchmarks/camera_lidar_v5_candidates.md#pre-registration-2026-12-01)).
  - `calibrex check --camera-lidar-lidar-agreement-deg DEG` (experimental, opt-in). For a
    bag with two LiDARs, it fits the camera to each. A camera-lidar axis that does not
    pass is withheld (`lidar_disagreement`) unless the other LiDAR's fit also deviates by
    more than DEG in the same direction. With one LiDAR it changes nothing and leaves a
    note. `check` lists the withheld axes as disputed.
  - `calibrex convert av2 --extra-lidar down_lidar` also writes the other LiDAR, on
    `/av2/<sensor>/points` in frame `<sensor>`.
  - The audit's tools: `tools/av2_camera_lidar_v5_split.py` (the 120 unread validation
    logs, from bucket listings), `tools/av2_camera_lidar_v5_evaluate.py`,
    `tools/score_av2_camera_lidar_v5.py` and `tools/build_av2_camera_lidar_v5_audit.py`.
    Their run on the 30 development logs matches the screen on all 210 runs and sets the
    gates.
- Camera-lidar v5 development screen: down-LiDAR agreement
  (`docs/benchmarks/camera_lidar_v5_candidates.md`). On the 30 Argoverse 2 development
  logs, the up-LiDAR v4 fit is checked against a full fit to the down LiDAR. Both rules
  met all six criteria. They removed both wrong vendor-baseline judgements and kept 3°
  detection at 0.87 to 0.88, against 0.89 for v4. `flag_confirmation` is preferred.
  This is development evidence only: there is no claim and no estimator change.
- **Argoverse 2 camera-LiDAR check audit v4: refuted, 7 of 9 gates.** 150 unseen test
  logs, `calibrex check --camera-lidar-edge-agreement-deg 0.5`, every log on its first
  attempt.
  - Held: no failed log; the published calibration flagged on 8 of 136 scored logs (gate
    25 %); coverage 0.81; 3 deg turns missed 0.145 (gate 0.2); 1 deg 0.048.
  - Failed: one log judged roll 2.0 deg off (gate 1.25 deg), and one 3 deg turn was
    judged right. See the
    [result](docs/benchmarks/camera_lidar_v4_candidates.md#result-refuted-7-of-9-gates).
- Camera-LiDAR v4 development, Argoverse 2:
  - The v3 replay snapshots now keep the measured points. Since `a6e64ef1` the check
    reads beams from them, and the 30-log development batch had stopped matching its
    replays.
  - The third batch (current check) flags the vendor calibration on 9 of 28 logs.
  - The opt-in `cross_beam_edges` adds range jumps between vertically adjacent beams.
    It cuts the flags to 4 and the worst judged baseline axis from 2.8 to 1.4 deg.
    But it judges one 3 deg turn right, so it is not carried forward.
  - A pre-registered agreement screen withholds cross-beam axes that the along-beam
    fit disagrees with. It removes that case and leaves 3 vendor flags, but 3 deg
    detection falls from 0.875 to 0.81 (0.825 needed). Not carried forward.
  - A second pre-registered screen withholds cross-beam axes that disagree with a fit
    from cross-beam edges alone (`along_beam_edges=False`). It is carried forward, 7/7:
    2 of 28 vendor flags, no fail, worst judged baseline axis 0.75 deg, 3 deg detection
    0.89, none judged right. Development only.
  - `calibrex check|estimate|drift --camera-lidar-edge-agreement-deg DEG` runs that rule
    in the check. It is opt-in and doubles the camera-LiDAR time. On all 30 development
    logs it reproduces the screen exactly.
  - Development only, no claim
    ([page](docs/benchmarks/camera_lidar_v4_candidates.md#third-development-batch-and-cross-beam-edges-2026-11-28)).
- **GrandTour LiDAR-LiDAR audit v2 — refuted, 4/5 gates.** Four previously unread missions. [Frozen audit and results](docs/benchmarks/grand_tour_lidar_lidar_v2.md).
- **GrandTour lidar-lidar audit v1: refuted, 2 of 6 gates.** Pre-registered, four unseen
  missions, Hesai XT-32 → MID360 on ANYmal. See the
  [audit page](docs/benchmarks/grand_tour_lidar_lidar.md).
  - Achieved: same-time scans align within 35 mm on every mission (the dataset tf: 9–22 cm),
    and the L1-like sparse target stays within 0.25 deg of dense.
  - Not achieved: cross-mission consistency (1.52; z spreads 2.2 cm while the jackknife
    says 1–3 mm); one dense run warned; the sparse target was inconclusive (pitch) on 2 of
    4 missions and up to 2.4 cm from dense where it passed.
  - New tools: `tools/grand_tour_lidar_lidar_evaluate.py`,
    `tools/build_grand_tour_lidar_lidar_audit.py`, and `--sparse` emulation in the Zarr
    converter.
  - The development grid on the dev mission found that accumulating L1-like scans lowers the
    held-out residual but does not move the estimate closer to the dense one.
- First real-data lidar-lidar development on GrandTour (ANYmal + Boxi, MIT license), mission
  2024-11-02-17-43-10: Hesai XT-32 → MID360 and Hesai → VLP-16 pass in both target modes.
  - The MID360 clock offset is −7 ± 12 ms.
  - The dataset's static tf misaligns same-time scans by 13–28 cm, where the fitted
    extrinsics leave 1.4–3.3 cm. The tf is therefore not usable as an audit reference yet.
  - See the [development note](docs/benchmarks/grand_tour_lidar_lidar_dev.md),
    `tools/grand_tour_zarr_to_rosbag2.py` and `tools/grand_tour_same_time_alignment.py`.
  - Estimating the clock offset now builds one candidate offset's samples at a time; on
    the full mission, building all of them at once exhausted memory.
- The preregistered TUM-VI rotation-intrinsics audit passed 0 of 10 evaluation cases.
  Both focal lengths were high in every case, by 11.70% to 46.14% against Kalibr.

### Documentation and tooling

- A one-minute promo video, **Calibrex in a minute**, on the docs home page and linked from the
  README, in English and with Japanese captions (`docs/assets/calibrex-promo[-ja].mp4`,
  1920x1080 H.264, silent, 56 s).
  - It is recorded from the browser simulator: a 4° pitch error caught, a 5 x 5 pitch x yaw
    sweep graded 25 of 25 right against the injected truth, a solid-state LiDAR, an empty
    corridor whose long axis is left unjudged, and a 100 ms clock offset named as the cause of
    a yaw error. The data are simulated and nearly noise-free, and the captions say so.
  - `tools/promo_video.py` rebuilds it from the working tree (`--lang ja` for Japanese) and
    writes its provenance next to it: commit, version, generator digests and results shown.
- README GIF of the browser calibration simulator (`docs/assets/calibrex-simulator.gif`,
  960 x 540, 16 s, 0.9 MB). It is captured from the page itself, with the wheel built from
  the working tree running under Pyodide in headless Chromium, so every verdict and number
  in it is a real `calibrex check` result on simulated data. Three acts:
  - a camera + LiDAR rig with a 4° pitch error (the depth edges slide off the outlines; FAIL,
    measured +4.00°);
  - the rig orbiting at real size, with its true and deployed camera views;
  - a pitch sweep from 0° to 10° (pass, fail from 1.67°, not judged at 10°).
  `tools/simulator_gif.py` (with `tools/simulator_gif_capture.mjs`) regenerates it, and
  `docs/assets/calibrex-simulator.json` records the provenance: commit, Calibrex version,
  the generators' SHA-256 and the results shown.
- README and docs install with `pip install calibrex` (published on PyPI since 0.6.5); the
  release wheel stays available on the GitHub Release.
- CI is green again. The GrandTour zarr replay test failed on every PR because CI did
  not install zarr.
  - A new `grandtour` extra installs zarr 2 (`pip install 'calibrex[grandtour]'`). zarr 2
    is the version the published GrandTour runs used.
  - A new `grandtour-adapter` CI job installs the extra and runs the GrandTour tests.
    `test_optional_adapter_ci_coverage` makes sure the job keeps selecting them.
  - Without zarr, the test now skips, as other optional-dependency tests do.
  - The test also passes arrays rather than lists, which zarr 3 requires.
  - `uv.lock` is refreshed. It now has the extras it was missing (`av2`,
    `grandtour`), and no locked package version changed.

## 0.6.5 - 2026-11-24

Highlights:

- **Published on PyPI.** `pip install calibrex` works from this release on; the wheel and
  sdist are also attached to the GitHub release. A `Publish to PyPI` workflow uploads them
  with trusted publishing.
- Intrinsics: guided checkerboard (mono/stereo) and targetless rotation calibration,
  fisheye lenses, `--intrinsics` for `check` and `estimate`, `--rolling-shutter`.
- camera-focal holds out 2 s blocks; too little turning is inconclusive.
- The README and install page use the release wheel again for `calibrex demo check`.

- camera-focal holds out and jackknifes 2 s blocks instead of 10 s tracking windows
  (a 40 s recording had four, too few groups) and floors the ratio std at 0.2 %: on
  RobotNativeEngine's simulated rig the jackknife said 0.03 % while parts of the recording
  differed by up to 0.3 %, so the held-out check failed on a correct estimate. With the
  true intrinsics it now passes (scales within 0.06 %); with self-calibrated ones whose fy
  is 0.6 % long it reads fy scale 0.9937-0.9941. Too little turning (a camera held still
  at board poses) is inconclusive (`no_judgeable_axes`), no longer an estimator crash.

- `calibrex intrinsics rotate --rolling-shutter` also fits the frame's readout time: each
  row's view is turned on by the keyframe's angular velocity times its delay. On a
  simulated 30 ms readout it gave 31.1 ± 0.2 ms and the focal length within 0.05 %
  (1.5 % long without it); the camchain carries `readout_s` for the camera pairs.
- `calibrex intrinsics rotate` warns on the median transfer error (above 1 px), not the
  RMS, and no longer says a high error means the camera translated: a translation does not
  raise it, while the RMS follows the tail of poorly tracked features (0.48 px median and
  1.13 px RMS on a simulated camera that only turned). The JSON reports `median_px`.

- An end-to-end test (`tests/unit/test_intrinsics_pipeline.py`) runs `intrinsics rotate
  --bag` and `check --intrinsics` on a synthetic camera + IMU bag without `CameraInfo`.
  The intrinsics tutorial reports the same path on RobotNativeEngine's simulated rig:
  focal lengths within 0.6 %, and camera-imu and camera-lidar judged with them.

- `calibrex check`, `calibrex estimate` and `calibrex drift` take `--intrinsics
  [TOPIC=]CAMCHAIN[:camN]`: camera intrinsics by image topic, before every other source
  (a `--tf` camchain is matched by frame name, which on most bags is not the camera's header
  frame, so it was passed over). Without `TOPIC` it applies to entries whose `rostopic` is
  the topic, or to the only camera. `calibrex intrinsics guide` / `rotate` record the bag
  topic in their camchain and print the check command; `calibrex estimate` writes
  `camchain-imucam.yaml` from the `--intrinsics` camchain too. The `missing_intrinsics`
  hint names the flow ([tutorial](docs/tutorials/intrinsics_to_extrinsics.md)).

- `calibrex intrinsics guide` and `calibrex intrinsics rotate` take `--distortion
  equidistant` for fisheye lenses (Kalibr's `pinhole` / `equidistant`, OpenCV's fisheye
  model, k1..k4). The board guide uses `cv2.fisheye.calibrate` with stds from its Jacobian
  (poses marginalized); the stereo baseline is fitted on undistorted points, so any pair of
  models works; the targetless fit and the turning guide use the equidistant projection.
  On a simulated 110 deg fisheye both gave the focal lengths within 1 %
  ([guide](docs/tutorials/intrinsics_guide.md#the-model-and-its-limits),
  [rotate](docs/tutorials/intrinsics_rotate.md)).

- `calibrex intrinsics rotate` estimates a camera's intrinsics without a target, from a
  ROS 2 bag (`--bag --topic`), a video (`--video`) or a live camera (`--camera`) of the
  camera turned in place. Features are tracked (forward-backward checked) into keyframes;
  the focal length and k1 are found together on a grid from the requirement that
  undistorted keyframe correspondences be related by a rotation, then a least-squares fit of
  the transfer error refines the eight pinhole / radtan intrinsics and the keyframe
  rotations. It writes a Kalibr camchain entry and reports the stds, how far the camera
  turned about each axis (warning below 20 deg about two axes) and the transfer RMS. On a
  simulated camera turned about its lens the focal length came out within 0.1 % and the
  principal point within 0.2 px; a lens offset L from the rotation centre at scene distance
  D lengthens the focal length by about 0.8 L/D (5 cm at 4 m: +0.9 %), which the residuals do
  not show ([tutorial](docs/tutorials/intrinsics_rotate.md)).
  Stereo rigs: `--right-topic`, `--right-video` or `--side-by-side` give both cameras'
  intrinsics and their relative rotation (the two rotation sequences aligned); the baseline
  direction comes from simultaneous left-right matches when their parallax outweighs the
  rotation's error, and `T_cn_cnm1` is written with `--baseline-m`.

- `calibrex intrinsics rotate --camera` shows a guide window while the camera is turned:
  point at more texture, turn more slowly, then pan, tilt and roll each 25 deg (a bar per
  axis, angles from a guessed focal length), and calibrates once done (`s` earlier, `q`
  quits). `--video --guide` shows it over a recording, `--record` writes the annotated
  frames, and `--no-window` keeps the timed recording
  ([tutorial](docs/tutorials/intrinsics_rotate.md#the-guide-window)).

- `calibrex intrinsics guide` calibrates stereo rigs too: `--right-camera`, `--right-video`,
  `--side-by-side` or `--bag --topic --right-topic`. After both cameras' intrinsics, it asks
  for the board in front of both and keeps each new still pose; `stereoCalibrate` with the
  intrinsics fixed gives `T_cn_cnm1`, with a std combining the views' jackknife spread and
  the intrinsics' stds. Done at 10 shared views and the baseline length to 1 %. Still
  frames only, so unsynchronized cameras work. A bag also works for one camera
  (`--bag --topic`) ([tutorial](docs/tutorials/intrinsics_guide.md#stereo)).

- `calibrex intrinsics guide --board COLUMNSxROWSxSQUARE_M` calibrates a camera's intrinsics
  with a checkerboard, live from a camera (`--camera`, `--resolution`) or from a video
  (`--video`, `--no-window`), and draws on each frame what to do next: show the board, hold
  it still, move it to the uncovered image cell nearest to it, tilt it the way it has not
  been tilted, then vary distance and tilt until the focal lengths' std is under 0.3 % and
  the principal point's under 2 px (at least 15 views, reprojection RMS under 1 px). Only
  still frames that add a cell, a tilt or a new pose are kept, and the intrinsics are
  re-estimated after each (OpenCV `calibrateCameraExtended`, pinhole / radtan with `k3`
  fixed). `s` saves a Kalibr camchain entry that the camera pairs read; `--record` writes
  the annotated frames. Large frames are searched at 640 px and the corners refined at full
  resolution (1280 x 960: 53 ms per frame). On a synthetic distorted camera, following the
  advice gave the focal lengths within 0.5 % in 15 views
  ([tutorial](docs/tutorials/intrinsics_guide.md)).

- `calibrex check` prints each clock offset with its data-only std, and the gyro-deskewed
  imu-lidar offset with a note: fitted jointly with the rotation and the gyro bias, it also
  takes up scan-to-scan odometry errors that follow the motion, the same way in every
  window, so one recording's offset is accurate to a few ms (−1.1 to −3.6 ms with a true
  offset of 0 on simulated recordings, against data-only stds of 0.2–0.6 ms). The
  estimator, its std and `calibrex drift` are unchanged.

- The `RNE simulated rig` workflow checks camera-lidar and the IMU's lever arm. RNE's
  example 149 at `1370849` has a room with thin, partly leaning posts, `--rotation-speed`
  and `shifted_imu.yaml`. A 20 s bag with `--sensors imu,lidar2,camera` must pass
  imu-lidar, lidar-lidar and both camera-lidar pairs with the true mountings and fail
  exactly the turned sensor's pairs (IMU, `lidar2` or camera); a 90 s IMU + LiDAR bag
  turning twice as fast (`tools/check_rne_simulated_rig.py --profile lever-arm`) must pass
  imu-lidar on all six axes and fail with the IMU shifted 5 cm (x 4.7 cm).

- The simulated-rig tutorial traces camera-imu's 1° yaw error on that rig to its
  pure-rotation fits taking up the rig's translation (the check passes within 0.02° when
  the rig only rotates), and shows that the imu-lidar lever arm needs brisker rotation
  rather than a longer recording.

- The simulated-rig tutorial traces the −1.5 ms imu-lidar time-offset bias: the rotation
  solver is exact on true poses, the gyro-deskewed odometry poses are not shifted in time
  (+0.2 ms), and the joint fit of rotation, gyro bias and offset moves the odometry's
  scan-to-scan error into the offset (−1.2 ms on Calibrex's own noise-free synthetic bag),
  beyond its reported 0.6 ms standard deviation. The offset stays reported, not judged.

- camera-lidar finds LiDAR depth edges on the points as measured when it has moved them
  to the image time: beams, azimuth order and range jumps come from the measured points
  and the edges are placed at the moved ones. Moving a fast sweep smeared a 16-beam
  LiDAR's beam elevations (about 1.9° of motion against 2° beam spacing), no beams were
  recovered and the unstructured fallback produced a false roll failure (2.65°) on
  Robot Native Engine's simulated rig with the true mounting; that rig is now
  inconclusive (too few depth edges). Clouds that are not moved are unchanged.

- The `RNE simulated rig` workflow checks two LiDARs and an IMU: RNE's example 149 at
  `0edf1e6` records 20 s with `--sensors imu,lidar2`, and
  `tools/check_rne_simulated_rig.py` requires the true mountings to pass imu-lidar for both
  LiDARs and lidar-lidar, and each sensor turned 3° to fail exactly its own pairs (rotation
  error 2–4°). Locally the three checks take 79 s.

- A tutorial and a CI workflow run `calibrex check` on a recording with a known truth,
  simulated by Robot Native Engine
  ([Check a simulated rig](docs/tutorials/simulated_rig_rne.md)).
  - The `RNE simulated rig` workflow builds RNE's example 149 at a pinned commit, records
    20 s of LiDAR + IMU, and `tools/check_rne_simulated_rig.py` requires the true mounting
    to pass imu-lidar with every rotation axis judged and the IMU turned 3° to fail on yaw
    (2.98° here).
  - On a 90 s bag of two LiDARs, an IMU and a camera, imu-lidar passes for both LiDARs
    and lidar-lidar on all six axes, and each sensor turned 3° fails only its pairs.
  - It shows two limits: the imu-lidar time offset is biased by about −1.5 ms (also on
    `calibrex.data.synthetic_lidar_imu_bag`: 0 reads −1.46 ms, +7 ms reads +5.52 ms),
    and camera-lidar reports 2.4–3.0° roll errors on fast hand-held motion, where its
    edge objective recovers no LiDAR beams (`median_rings: 0`).

- `calibrex check` wraps its notes and next steps to the terminal width, with a hanging
  indent; table rows and piped or redirected output keep whole lines.
- README: "Try it in one minute" now sits above the gallery.
- README and the install page install from the repository for `calibrex demo check`, which
  is newer than the v0.6.4 wheel. At the next release that block goes back to the wheel.
- A second pre-registered INS-LiDAR rotation audit, gated per judged axis, is refuted at
  7 of 8 gates ([v2](docs/benchmarks/ins_lidar_rotation_v2.md)).
  - On ten new recordings (7 KITTI, 3 Boreas) all 17 estimated axes are within 0.373 deg of
    the reference, all 17 controls are detected and no run failed.
  - KITTI coverage fails: 9 of 21 axes estimated, 57 % unobserved against a 50 % ceiling.
  - One recording was acquired under a transport amendment written before any result was
    read.
- `calibrex check`, `estimate` and `drift` run the LiDAR estimators' nearest-neighbour
  queries on every available CPU (`--threads N`; `--threads 1` is the old behaviour).
  - The estimates are bit-identical for any thread count, and the artifact and cache key
    do not record it.
  - Measured on 42 s of Hesai XT32 + IMU: 281 s on one thread, 224 s on four.
  - Library callers set it with `calibrex.core.query_threads.query_threads` or
    `CALIBREX_QUERY_THREADS`; unset, queries stay on one thread.
- `calibrex demo check` shows a check without a dataset: it writes a small simulated IMU +
  4D radar bag and runs `calibrex check` on the true mounting (pass) and on it turned 4 deg
  (fail), in a few seconds.
- `calibrex check` prints less and says more:
  - a pair that ran and produced no estimate now gets a next step, and `--plan` says when a
    run would skip the camera pairs because OpenCV is not installed;
  - one line under the overall verdict says what it means;
  - pairs the bag has no sensor for take one line instead of a row and a hint each (`--plan`
    still lists what each expects);
  - axes left unchecked for the same reason share a line, and two records of one pair are
    told apart by their sensors;
  - the partial-coverage warning appears only when a pair passed with unchecked axes;
  - a very long reason is cut in the table (the JSON artifact keeps it).
- README and the install page start with the demo, the three commands for your own bag,
  and how long a first run takes.
- radar-imu no longer stops when the IMU repeats a timestamp (the Bynav X36D repeats about
  1 in 500); a repeated stamp is kept once.
- A pre-registered imu-lidar check audit on Snail-Radar (Hesai XT32 with a Bynav X36D and
  an Xsens MTi-3; hand-held, e-bike, SUV; 32 unseen sequences, first 300 s) is refuted
  ([Snail-Radar imu-lidar](docs/benchmarks/snail_lidar_imu.md)).
  - check failed the dataset's MTi-3 roll by about 5 deg on the three 2023-11-05 morning
    sequences.
  - Two sequences could not be fetched, which leaves the run incomplete.
  - No judged 3 deg LiDAR turn was missed (80 of 80), and 48 of 60 cases judged a
    rotation axis.
  - Post hoc, a gyro-only fit between the two IMUs gives the same 5 deg on those three
    sequences: the published MTi-3 transform does not fit its first sessions. The verdict
    is unchanged.

## 0.6.4 - 2026-11-11

Highlights:

- **A new pair, `radar-imu`.** It checks the rotation of a 4D radar against the IMU from
  the radar's Doppler returns, with no target. Two pre-registered audits ran:
  - on 84–206 s recordings it was refuted on coverage;
  - on longer recordings (219–368 s, three radars) honesty, coverage and detection were
    supported, for yaw only.
- **Cameras outside the bag (`--camera-source`).** check reads an image folder or a video,
  and finds its clock from the motion.
- **Rolling-shutter cameras (`readout_s`).** camera-imu and camera-focal correct for a
  rolling shutter.
- **Atan (FOV) camera model** in Kalibr-style camchains.

- `calibrex check` judges a new pair, `radar-imu`. It checks the rotation of `T_radar_imu`
  with no target, from a 4D radar's Doppler returns against the gyro and accelerometer.
  - A `PointCloud2` topic with a float Doppler field (`v_doppler_mps`, `doppler`, ...) gets
    the new `radar` role.
  - The clock offset, lever arm, accelerometer bias and a gyro-bias correction are fitted
    alongside the rotation. The lever arm is reported, not judged.
  - Its held-out controls turn both ways and average, so an axis is judged only when the
    held-out data resolves 1 deg.
  - On nine spent radar-inertial recordings the authors' calibration never failed, every
    judged 3 deg turn failed, and the clock offset was found at 9–13 ms. Mostly the
    radar's z axis was judged.
  - The pre-registered audit on nine unseen bags (Doer & Trommer IROS 2021) is refuted, on
    coverage: no wrong verdict was given, but 8 of the 9 recordings (84–206 s) judged no
    axis ([radar-imu](docs/benchmarks/radar_imu.md)).
  - A second audit, pre-registered on longer unseen recordings (JGN 2022, 4 bags × 3
    radars, 219–368 s), supports honesty, coverage and detection.
    - Yaw was judged on 7 of 12 cases, the authors' calibration was never failed, and every
      judged 3 deg yaw turn failed.
    - The authors' calibration warned on 4 cases.
    - Roll and pitch were never judged.
  - Schemas: the `radar` role and the `radar-imu` pair are added to the check, estimate and
    drift schemas; the rotation artifact gains method `doppler_velocity_alignment/v0.1`
    and modality `radar`.
- `calibrex check --camera-source NAME=PATH[@SECONDS]` reads a camera recorded outside the
  bag: an image folder (times from a EuRoC `data.csv`, a `timestamps.csv` or the file
  names) or a video. `camera-imu` and `camera-focal` read it.
  - Its clock is placed on the IMU's by correlating the camera's rotation speed with the
    gyro's, which needs no mounting estimate. An offset it cannot tell apart from another
    leaves the pair `inconclusive` instead of guessing.
  - On TUM-VI room1 (spent), image folders reproduce the bag run exactly; a 12.345 s
    clock offset was found as 12.349 s (true offset plus the 4 ms the fit also finds
    without a shift). A video gives a pass within 0.15 deg.
  - On the public LiU GoPro-IMU dataset (a GoPro video and a separate IMU on its own
    clock), the clock was found on all five sequences, 6–30 ms from the authors' offset.
    The rotation was mostly not judged (30–45 s recordings). On fast bodycam motion the
    unjudged estimate is 3–6 deg off.
- A camchain camera's `readout_s` (or Kalibr's `line_delay` times the height) makes
  `camera-imu` and `camera-focal` treat the camera as rolling shutter. Frame times move
  to mid-frame, and each tracked feature is moved from its row's time to mid-frame before
  the pair's rotation is fitted again.
  - On the GoPro sequences, the clock difference to the authors' went from +6 to +31 ms
    to -9 to +7 ms.
  - The rotation error fell on all five sequences (for example 0.96 to 0.58 deg on
    barn3), but the fast bodycam sequences stay 3.0 and 5.3 deg off. Rolling shutter is
    not the main cause there.
- Kalibr-style camchains accept `distortion_model: atan` (FOV model with a distortion
  centre, `[gamma, wc_x, wc_y]`, as Kontiki's AtanCamera).
- An unchecked rotation axis of a recording shorter than 60 s now asks for more of the
  same motion, instead of saying that recording again would not help.

## 0.6.3 - 2026-11-10

Highlights:

- **`calibrex check --fail-on partial`** exits 1 on a `pass` that left axes unchecked, so
  CI no longer lets an unjudged axis through. The default is unchanged.
- **Unchecked rotation axes say what to do.** For `camera-imu` and `imu-lidar`, check
  reports the recording's rotation rate about each axis and either names the rotation to
  add or says that motion is not what is missing.
- **Audit:** with `--fail-on partial`, check flagged every 2 deg camera-IMU rotation error
  on five more unseen TUM-VI sequences and never failed the correct calibration.

- `calibrex check` says whether other motion would help an unchecked rotation axis of
  `camera-imu` or `imu-lidar`. It reports the recording's RMS rotation rate about each axis
  and either names the rotation to add or says that motion is not what is missing. On
  TUM-VI's corridor4 and room1 (spent) the rotation about the needed axes is the same, yet
  only corridor4 leaves pitch unchecked: there the estimator's noise limits it, not the
  motion.
- The pre-registered camera-imu check v2 audit (`--fail-on partial`) on TUM-VI slides1–slides3,
  magistrale3 and magistrale5 ran once. Both claims are supported.
  - **Honesty:** check never failed Kalibr's T_cam_imu, and fully passed 8 of 10 cases.
  - **Detection:** with T_cam_imu turned 2 deg, `--fail-on partial` flagged all 30 cases;
    28 failed on the turned axis.
  - The two misses were pitch turns on slides2, where pitch was unchecked (as in v1).
  - `tools/build_recorded_audits.py` builds its leaderboard record.
- `calibrex check --fail-on partial` exits 1 on a `pass` that left axes unchecked
  (`coverage: partial`), as well as on `inconclusive`, `warn` and `fail`. The default
  (`fail`) is unchanged. On TUM-VI's corridors a T_cam_imu 2 deg wrong in pitch passed as
  `pass (partial)` on 4 of 10 camera runs, because pitch was unchecked; the partial
  warning now names the option.

## 0.6.2 - 2026-11-07

Highlights:

- **Checkerboard camera-LiDAR:** `calibrex estimate --board COLSxROWSxSQUARE_M` measures
  `T_camera_lidar` from a board held in front of the rig, and `calibrex check --board`
  judges a deployed one with it. Its pre-registered KITTI audit was refuted (0 of 5 gates);
  see the board page before relying on it.
- **Wheeled robots:** `lidar-wheel_odometry` no longer assumes an upright LiDAR, and its
  check runs from 0.5 m/s. `tools/nclt_to_rosbag2.py` converts NCLT sessions.
- **FAST-LIO users:** `calibrex estimate` writes `fast_lio_extrinsics.yaml` (`extrinsic_R`,
  `extrinsic_T`, FAST-LIVO's `Rcl`, `Pcl`), and `check --tf` reads FAST-LIVO's camera file.
- **`calibrex drift`** says when a vehicle-frame pair's roll or pitch change can be the
  chassis attitude rather than the sensor mount.
- **Audits:**
  - the `camera` (focal length) pair has its first supported claim (TUM-VI);
  - a TUM-VI `camera-imu` check audit: honesty supported, detection refuted;
  - the NCLT `lidar-wheel_odometry` audit: accuracy refuted, check honesty supported.
  - All are on the leaderboard.

- The pre-registered `calibrex check --pairs camera-imu` audit on TUM-VI corridor1–corridor5
  ran once.
  - **Honesty supported:** check never failed Kalibr's T_cam_imu (10 of 10 judged).
  - **Detection refuted:** with T_cam_imu turned 2 deg about a camera axis, check passed
    4 of 30 cases. Each was a pitch turn where pitch was unchecked: a `pass (partial)`
    covers only the judged axes. Every judged turned axis failed (26 of 26).
- A cap on the incidence angle of fisheye features was tried for `camera-focal` on TUM-VI
  room1. It was not adopted: no consistent gain, and the focal scale drifted from 1 as the
  cap tightened.
- `calibrex drift`: when roll or pitch of a vehicle-frame pair (`lidar-vehicle`,
  `lidar-wheel_odometry`, `imu-vehicle`) drifts, the next steps say that the chassis
  attitude (tyres, load, suspension, balancing) can move the vehicle frame as well as the
  sensor mount, and suggest comparing a sensor-to-sensor pair first. NCLT's six spent
  sessions, put through drift's rule, show roll drifting by 2.3 deg between sessions while
  each session's halves agree.
- The pre-registered camera-focal check audit on TUM-VI room2–room6 ran once. Both claims
  are supported, so the `camera` pair now has a supported claim.
  - **Honesty:** check never failed Kalibr's focal lengths, and judged 6 of 10 cases.
  - **Detection:** with focal lengths 3 % off it passed none of 20 cases and failed 6
    (warn on 3).
  - Half the perturbed cases were inconclusive, and no accuracy is claimed.
  - `tools/build_recorded_audits.py` builds its leaderboard record.
- `camera-focal` on TUM-VI (fisheye, Kalibr reference), room1 development:
  - fx tracks a 3 % focal error; fy reads 1 % high and is noisier;
  - cam1 is often inconclusive;
  - an audit of check's honesty and its detection of 3 % focal errors on room2–room6 is
    pre-registered (`docs/benchmarks/tumvi_camera_focal_preregistration.yaml`).
- The README's `calibrex check` demo, its hero image, the yaw-sweep and story runs and the
  rig GIF were re-run on the pooled KITTI development drives with the current check
  (lidar-wheel_odometry's 0.5 m/s gate). The verdicts are unchanged; lidar-wheel_odometry's
  pitch moved from 0.505 to 0.503 of the tolerance (vendor 0.496 to 0.494).
  `tools/check_tf_injection_demo.py` no longer calls `python -m calibrex`, which the package
  does not provide.
- The leaderboard lists the board camera-LiDAR audit (refuted, 0 of 5 gates) and the NCLT
  `lidar-wheel_odometry` audit (refuted, 4 of 6). Before, they were recorded only on their
  pages. `tools/build_recorded_audits.py` builds their `slac.sota_audit_result` records
  from the committed run records and pre-registrations; nothing is re-run, and a test
  checks that a fresh build matches the committed records.
- NCLT `lidar-wheel_odometry` development on the six spent sessions.
  - Within a session, the reported stds are honest: the two halves differ by RMS
    0.84 / 1.03 / 0.59 of their stds in roll / pitch / yaw.
  - Between sessions, roll and pitch move by about 0.8 deg more than the stds. That is
    the robot's vehicle frame changing between recordings, not a std error, so the stds
    are unchanged.
  - `tools/nclt_to_rosbag2.py` resumes a cut-off archive transfer with a Range request
    pinned by If-Match.
  - [LiDAR-wheel odometry](docs/benchmarks/lidar_wheel_odometry.md#development-after-the-audit-the-stds-hold-within-a-recording-the-vehicle-frame-moves-between-recordings).
- The pre-registered `lidar-wheel_odometry` audit on five unseen NCLT sessions ran once.
  - **Accuracy refuted (0/5):** rotations 0.74-2.79 deg from NCLT's calibration, mostly
    roll and pitch; yaw within 0.43 deg.
  - **Check honesty supported:** `calibrex check` never failed NCLT's calibration. It
    judged one axis (yaw, passed) on one session and was inconclusive on the rest.
  - The reported stds were up to 5.6 times too small. The 0.5 deg floor kept the
    verdicts honest.
  - [LiDAR-wheel odometry](docs/benchmarks/lidar_wheel_odometry.md#result-accuracy-refuted-05-sessions-check-honesty-supported).
- `lidar-wheel_odometry` on wheeled robots. The solver no longer assumes an upright LiDAR:
  the wheel yaw rate decides which way along the LiDAR's turning axis is up (the sensor's z
  is used only when the wheels never turn). An upside-down LiDAR, such as NCLT's HDL-32E on
  its Segway, came out turned by 180 deg. `calibrex check` and `estimate` keep motions from
  0.5 m/s (`CHECK_MIN_SPEED_MPS`, ten times the velocity noise) instead of 2 m/s, which left
  a robot at 1-1.5 m/s with almost no motion; the solver's default and the frozen KITTI
  benchmarks keep 2 m/s. `tools/nclt_to_rosbag2.py` converts a window of an NCLT session
  (raw Velodyne hits, one scan per turn of the head, and the 100 Hz wheel/FOG odometry) to a
  rosbag2. On NCLT's development session 2012-01-08, 30 minutes put the rotation 0.60 deg
  from NCLT's calibration (pitch; yaw within 0.05 deg, the lever within 0.015 m), and check
  stayed inconclusive. An audit on five unseen sessions is pre-registered
  (`docs/benchmarks/nclt_lidar_wheel_preregistration.yaml`)
  ([LiDAR-wheel odometry](docs/benchmarks/lidar_wheel_odometry.md)).
- `calibrex estimate`'s progress report says what each pair's estimate is (estimated,
  partial or failed) instead of a check verdict against the placeholder candidate, which
  read `fail` for a good estimate.
- `find_boards(pattern=(COLUMNS, ROWS))` finds only boards of that pattern (no fragments of
  `CALIB_CB_LARGER`). The KITTI board harness has a development variant (`--still-stereo`):
  run once on the spent calibration recordings after the audit, it converged on all five
  days but was 0.9-1.8 deg and 0.03-0.28 m from KITTI's calibration, with stds that left
  almost every axis unobserved and no observed axis wrong; some boards' LiDAR planes were the
  wall around them ([board camera-LiDAR](docs/benchmarks/board_camera_lidar.md)).
- `calibrex.evaluation.board_camera_lidar.find_boards` returns every checkerboard of one image
  (a single shot of boards on walls), and a board pose may carry its own board size.
  `CameraModel.normalize` iterates radial-tangential undistortion to convergence: OpenCV's
  default five iterations left up to 4 px in the image corners of a strong barrel lens such
  as KITTI's. The board camera-LiDAR audit on KITTI's five calibration recordings was
  pre-registered (`docs/benchmarks/kitti_board_camera_lidar_preregistration.yaml`) and run
  once: both claims refuted, no estimate on any day. The harness required the right image
  within 5 ms of the left one (the cameras were 8-111 ms apart on four days), and board
  fragments from `CALIB_CB_LARGER` left too few full boards on the fifth
  ([board camera-LiDAR](docs/benchmarks/board_camera_lidar.md)).
- `calibrex check --board COLSxROWSxSQUARE_M` judges camera-lidar from a checkerboard
  recording: all six axes by the usual rule, the translation included, which edge alignment
  leaves unchecked. The check artifact's options record `board`, and the unchecked
  edge-alignment translation now points to it. On a synthetic nine-pose recording the true
  candidate passes, one 6 cm off in x warns and one 10 cm off fails.
- `calibrex estimate --board COLSxROWSxSQUARE_M` measures camera-lidar from a checkerboard
  held still at several poses, all six axes including the translation that targetless edge
  alignment cannot measure. `calibrex.evaluation.board_camera_lidar_bag` finds the still
  poses in the images (the board's centre within 1 cm and normal within 0.5 deg for a second
  or more) and accumulates the LiDAR scans of each; no `--tf` prior is needed for a LiDAR
  mounted x forward, z up. The evidence is a new `slac.board_camera_lidar/v0.1` artifact
  (board, poses with their plane residuals, axes with leave-one-pose-out stds); the
  `slac.bag_estimate` options record `board`. Without `--board`, `estimate` now suggests
  it for the camera-lidar translation. The ACSC sample packed into a bag gives the library's
  result exactly ([board camera-LiDAR](docs/benchmarks/board_camera_lidar.md)).
- Add `calibrex.evaluation.board_camera_lidar`: `T_camera_lidar` from a checkerboard held at
  several poses. The camera's board plane comes from its corners (PnP on undistorted
  corners), the LiDAR's from a RANSAC plane cropped around the board the camera saw and
  refined to a fixed point (so it does not depend on the point order), and the
  Zhang-Pless plane solver combines them, weighted by `(1 m / distance)^2`. Translation
  directions the board normals do not fix are kept at the prior and reported as not
  observed; every axis gets a jackknife std. On the ACSC sample (development data, boards
  turned left and right only) x, z and pitch are observed (1.6 cm, 0.8 cm, 0.30 deg) and
  the vertical translation is not ([board camera-LiDAR](docs/benchmarks/board_camera_lidar.md)).
- `calibrex estimate` writes `fast_lio_extrinsics.yaml` when an IMU-LiDAR edge is exported:
  `mapping.extrinsic_R`/`extrinsic_T` (the LiDAR in the IMU frame) for FAST-LIO, FAST-LIO2,
  Point-LIO and FAST-LIVO, FAST-LIVO's `camera.Rcl`/`Pcl` when a camera is exported too,
  and `common` topics, so the file pastes into a SLAM config and loads back with
  `calibrex check --tf`. Each edge between the frames says which axes were measured;
  axes kept from the `--tf` prior are marked NOT MEASURED. New export kind
  `fast_lio_config` (schema widening).
- `calibrex check --tf` reads FAST-LIVO's camera file (vikit `Pinhole`: `cam_fx` ... `cam_d3`)
  as the intrinsics of the camera of a FAST-LIVO config given with it, scaled to the
  recorded image size when the aspect ratio matches (`f' = k f`,
  `c' = k (c + 0.5) - 0.5`). FAST-LIVO `hku2` now runs from `avia.yaml` and
  `camera_pinhole.yaml` alone, with the same `camera-lidar` result as the hand-built
  camchain. New candidate source kind `vikit_camera` (schema widening).

## 0.6.1 - 2026-11-03

Highlights:

- **`calibrex check --tf` reads FAST-LIO-family configs** (FAST-LIO, FAST-LIO2, Point-LIO,
  FAST-LIVO, FAST-LIVO2): the LiDAR-IMU extrinsic, and FAST-LIVO's camera-LiDAR one, straight
  from the SLAM config, with no `--frame-map` for a Livox LiDAR and IMU sharing a header
  frame. A Kalibr camchain may carry intrinsics only.
- **Docs:** a real `calibrex check --html` overlay (FAST-LIVO `hku2`, Livox Avia and JPEG
  camera), and images and links that were broken on the docs site now load there.
- **Releases run from GitHub Actions:** the release workflow can create its tag by hand, a
  `Publish release` workflow publishes the draft, and the actions moved to Node 24.

- `calibrex check --tf` reads FAST-LIO-family configs (FAST-LIO, FAST-LIO2, Point-LIO,
  FAST-LIVO, FAST-LIVO2): `extrinsic_R`, `extrinsic_T` as `T_imu_lidar` and FAST-LIVO's
  `Rcl`, `Pcl` as `T_cam_lidar`, with `common.lid_topic`, `imu_topic` and `img_topic`
  mapping the topics to the config's frames (a Livox LiDAR and its IMU sharing one header
  frame need no `--frame-map`). A Kalibr camchain may now carry intrinsics only (no
  `T_cam_imu`), for cameras whose extrinsics come from another source. New candidate
  source kind `fast_lio_config` (schema widening).
- The release workflow can also be started by hand (`workflow_dispatch` with a `tag`
  input) on `main`: it creates the annotated tag on the commit it runs on after the
  same release smoke and version check, then the draft release as a tag push does.
- A `Publish release` workflow (`workflow_dispatch` with `tag` and `title`) publishes such
  a draft once it carries the version's wheel and sdist: the body is the CHANGELOG
  highlights at the tag, the install command and GitHub's generated list
  (`tools/release_notes.py`). It then installs the published wheel.
- `tools/check_schema_compat.py` checks the artifacts committed at the release only in
  schema versions that release's ledger accepts. Against v0.6.0 it reported 412
  benchmark and research records (`slac.*_benchmark/v0.1` and similar) that no release
  ever read; against v0.6.0 and v0.5.1 it now passes.
- Move the workflows, the composite action and the CI examples to the Node 24 majors of
  the GitHub actions they use (`checkout@v5`, `setup-python@v6`, `setup-node@v5`,
  `upload-artifact@v6`, `upload-pages-artifact@v5`, `deploy-pages@v5`); the Node 20
  versions were deprecated and warned on every run.
- Show a real `calibrex check --html` camera-LiDAR overlay in the FAST-LIVO section of the
  check tutorial: `hku2`, a Livox Avia scan with two registered neighbours on the JPEG
  camera image, under FAST-LIVO's own calibration (which passes). The image is the check's
  own output from the v0.6.0 wheel, byte-identical to an earlier development run; its
  digests, command and the CC BY-NC 4.0 data license are in
  `docs/assets/calibrex_check_fastlivo/overlay.json` and `readme-data-gifs.json`. The README
  links to it.
- Fix images and links that were broken on the docs site but worked on GitHub. Raw HTML
  paths such as `<img src="../assets/...">` are not rewritten by MkDocs, so on
  `tutorials/workflow/` they pointed one level too shallow: the workflow tutorial's three
  images, its known-bad-control link, the FAST-LIVO overlay and its `overlay.json`, a
  landing-page link, two evidence-archive directory links and ten links of the printable
  development brief. They are now Markdown (inside `markdown="1"` blocks) or GitHub URLs,
  which work in both places. `tools/check_site_links.py` checks every relative `src` and
  `href` of the built site in the docs workflow.

## 0.6.0 - 2026-11-02

Highlights:

- **`calibrex check` reads more of the bags people record:** `sensor_msgs/CompressedImage`
  cameras (JPEG or PNG), Livox `CustomMsg` LiDAR topics in every LiDAR pair, ROS 1
  `.bag` files and every MCAP chunk compression.
- **`calibrex check --html` draws camera-LiDAR overlays:** the scan on its image under
  the candidate and under the estimate, filled in with registered neighbouring scans.
- **`camera-imu` tracks images about 0.1 s apart at any frame rate**, so 10 Hz cameras
  are checked; cameras below 4 Hz are skipped with a reason.
- **New commands:** `calibrex imu-lidar joint`, `calibrex convert av2`,
  `calibrex convert kitti-360` (synthetic round trips only) and
  `calibrex external-run import-sensor-calib-tas`.
- **Pre-registered audits:** the Hilti camera-IMU v3 audit supports its claim (7 of 7
  gates); the KITTI camera-LiDAR audits are refuted (5 of 9, then 8 of 9 gates).
- First runs on public FAST-LIVO, Newer College 2021 and Argoverse 2 recordings; these
  are development data, not unseen evaluations.

- Fill in `camera-lidar` overlays with the scans recorded within 0.25 s of the drawn one
  (at most four), each registered onto it with the check's point-to-plane scan
  registration and kept only when that converged with an RMS residual of at most 0.1 m.
  A non-repetitive LiDAR's rosette no longer leaves the picture sparse, and no motion
  model is needed. The pair's notes say how many scans were added.

- Read Livox `CustomMsg` LiDAR topics in every `calibrex check` LiDAR pair
  (`imu-lidar`, `lidar-lidar`, `gnss-lidar`, `camera-lidar` and the vehicle pairs)
  instead of skipping them as `unsupported_sensor`; a `PointCloud2` is still preferred.
  Scans are decoded by one shared reader. `offset_time` is the per-point time (seconds
  after the header stamp, the Livox driver and FAST-LIO convention), and empty returns
  at the origin are dropped. Add `encode_livox_custommsg` to the CDR writers.

- Draw camera-LiDAR overlays for `calibrex check --html`: the first synchronized scan on
  its image, coloured by depth, under the deployed candidate and under the estimate. The
  two images are written to the evidence directory as digest-bound evidence (`image/jpeg`
  with Pillow, otherwise a standard-library PNG) and embedded in the HTML report while
  they match their digest. They let a reader tell a real error from a false optimum of the
  edge objective. Runs without `--html` are unchanged.

- Read `sensor_msgs/CompressedImage` cameras (JPEG or PNG, as image_transport's
  `compressed` plugin writes them) in the `camera-imu`, `camera-focal`,
  `camera-lidar` and `camera-camera` checks instead of skipping them as
  `unsupported_sensor`. A raw `Image` topic is still preferred; `<topic>/compressed`
  finds its `CameraInfo` and Kalibr camchain topic as the raw topic would;
  `compressedDepth` is never read as a camera. Decoding needs Pillow
  (`calibrex[images]`, OpenCV as a fallback), and the decoder is part of the
  estimator cache key. A lossless PNG gives exactly the raw topic's result.
  `calibrex convert av2 --image-format jpeg` stores the source JPEGs unchanged.

- Add an opt-in camera–LiDAR research profile mode that chooses each fold's
  initialization from training frames only, without a pooled conditional report.
  Preserve archived report serialization and default numerical behavior. Add a
  reproducible archived-audit/development-input inventory; no new SOTA claim.

- Bounds-check ROS 1 message integers, strings and PointCloud2 byte fields/data
  before reading. Reject zero point strides explicitly instead of dividing by
  zero; retain compatibility with an omitted trailing PointCloud2 `is_dense` byte.

- Reject truncated ROS 1 Livox CustomMsg point sequences instead of returning
  partial clouds. Use the serialized array length for decoded points and retain
  `point_num` as producer metadata, matching the ROS 2 reader's behavior.

- Validate ROS 1 PointCloud2, Livox CustomMsg and PoseStamped header nanoseconds
  before decoding sensor content. Reject values outside [0, 1e9), including empty
  Livox scans, while retaining zero-header fallback to the bag record time.

- Reject ROS 1 record timestamps whose nanosecond component is at least one
  billion instead of silently converting them to a different second. Preserve
  valid zero timestamps and the full uint32 seconds range.

- Reject duplicate ROS 1 header field names instead of silently taking the last
  value, including connection metadata and inner message records. Reject empty
  field names while preserving unknown fields, empty values and binary values.

- Report malformed ROS 1 header text as field-specific `DatasetError` with the
  original decoding cause. Reject invalid UTF-8 in message definitions instead
  of replacing bytes; preserve valid Unicode names and binary message payloads.

- Require exact ROS 1 header widths for opcodes, connection IDs, index positions,
  chunk counts and timestamps. Reject short or oversized present values instead
  of treating them as missing or silently ignoring trailing bytes; keep absent
  optional-field behavior unchanged.

- Validate MCAP channel metadata as complete UTF-8 key/value pairs within the
  map's declared extent. Reject missing values, partial length prefixes and
  oversized strings even when bytes remain elsewhere in the enclosing record.

- Validate the entire required MCAP schema record layout, including its UTF-8
  encoding label and binary definition length. Reject truncated schema records
  both at the top level and inside chunks before registering their names.

- Validate serialization in GNSS, vehicle-motion, static-TF and sensor-probing
  inputs used by checks, plus camera–LiDAR frame pairing. Incompatible streams
  fail before decoding or are marked unreadable by existing diagnostic handlers.

- Check CDR serialization before camera/IMU, Livox and RTK-SLAM sensor adapters
  decode selected images, IMU samples or point clouds. Reject incompatible
  declarations even when their payload bytes happen to look like valid CDR.

- Validate selected ROS 2 LiDAR connection formats before offline pair loading.
  Suppress the recording-motion recommendation when IMU serialization is not
  CDR, rather than deriving recording advice from an unsupported encoding.

- Reject non-CDR topics before creating or overwriting bags in timestamp-shift,
  IMU-rotation and Velodyne conversion tools. Validate copied topics as well as
  transformed ones to avoid relabelling bytes as CDR; excluded topics remain skippable.

- Validate selected ROS 2 LiDAR and odometry connection formats before online
  replay decoding, including capture-window sampling and cross-segment checks.
  Non-CDR inputs now fail with a topic-specific error before calibration.

- Check declared serialization before decoding capture-inventory samples, so
  non-CDR streams cannot gain supported decode status from CDR-shaped bytes.
  Add an optional serialization-format argument to the generic rosbag2 decoder,
  retaining CDR as its default for existing callers.

- Preserve MCAP channel message encodings instead of labelling every payload CDR.
  Typed rosbag2 sensor readers and inspection reject selected non-CDR sensor
  messages before decoding; raw message iteration still returns their bytes.

- Reject invalid UTF-8 in parsed MCAP string fields as `DatasetError` instead
  of silently replacing malformed bytes in schema names, topics, message
  encodings and compression labels. Preserve valid Unicode and binary payloads.

- Verify nonzero MCAP chunk CRCs against decompressed records before parsing,
  including uncompressed, LZ4 and Zstandard chunks. Preserve CRC-zero inputs
  and reject mismatches in message reads and scanned connection listings.

- Validate all bz2 streams in ROS 1 chunks instead of accepting trailing junk
  after a valid stream. Preserve concatenated streams and compressed empty data;
  reject missing compressed data and incomplete or corrupt later streams.

- Validate every LZ4 frame in ROS 1 chunks, MCAP chunks and ROS 2 compressed
  messages. Decode concatenated and skippable frames, reject damaged trailing
  data, and retain MCAP raw-block compatibility and total-size validation.

- Consume every Zstandard frame in compressed messages and MCAP chunks instead
  of silently discarding bytes after the first frame. Preserve concatenated and
  skippable frames; reject trailing garbage and incomplete or corrupt later frames.

- Read MCAP outer record payloads in bounded blocks so invalid uint64 lengths
  produce `DatasetError` instead of oversized read requests or overflow errors,
  including file-compressed MCAP streams. Validate short chunk timestamps before
  unpacking them in the public message reader.

- Bounds-check ROS 1 inner record headers and payloads against their expanded
  chunk. Report truncated length prefixes and oversized lengths as `DatasetError`;
  cover public reads through uncompressed, bz2 and LZ4 chunks.

- Bounds-check MCAP integer, string, byte-array and metadata-map fields before
  reading them. Reject incomplete headers and oversized declared payload lengths
  as `DatasetError` instead of leaking unpacking errors or accepting short slices.

- Verify declared MCAP and ROS 1 chunk sizes before parsing their records,
  including uncompressed/bz2 chunks and explicit zero sizes. Reject malformed
  ROS 1 size fields while preserving the existing absent-size compatibility path.

- Reject incomplete Zstandard message/chunk frames instead of accepting partial
  decompression, including frames missing checksum bytes. Normalize codec errors
  from Zstandard, LZ4 and ROS 1 bz2 chunks to `DatasetError`, retaining their causes.
  Exercise corruption and public-reader rejection in compressed-bag CI.

- Check that unit-test files using literal optional CPU `pytest.importorskip`
  dependencies are registered in the matching extra-enabled CI job. Detect
  missing test paths and coverage omissions without importing optional packages;
  exclude files explicitly gated on CuPy at module scope.

- Expand Numba adapter CI coverage to LiDAR deskew, residual summaries, rig
  linearization caching, parallel summaries and online bag deskew. Require the
  Numba import before tests so missing optional dependencies fail explicitly.

- Expand the OpenCV CI job beyond hand-eye, visual rotation and focal tests to
  initialization, probabilistic PnP, fisheye and correspondence-provider coverage.
  Require a successful OpenCV import before tests to prevent silent adapter skips.

- Add CI coverage for optional MCAP, LZ4 and Zstandard bag interoperability.
  Require the adapters before testing and simulate missing codecs independently
  of installed extras, covering successful reads and missing-dependency errors
  in the same environment.

- Validate sliding-window fault-injection translations as exactly three finite
  real components before fitting. Prevent scalar/single-component broadcasting
  from silently changing controls; preserve intended anchor and overlap shifts
  in both normal and residual-space marginalization modes.

- Validate sliding-window layout integer types before the batch reference fit.
  Reject boolean/fractional sizes and overlaps, and convert NumPy integer counts
  to Python integers before coverage arithmetic to avoid fixed-width overflow.

- Require integer elimination dimensions and knot counts across marginalization
  APIs, rejecting booleans and oversized requests before arithmetic. Validate
  Schur input symmetry even for zero elimination; preserve valid no-op copies.

- Validate native and B-spline solver settings before optimization: finite
  damping/tolerances, integer iteration budgets and non-reversing native damping
  scales. Preserve zero-iteration B-spline evaluation, zero B-spline stall
  tolerances and unit native damping multipliers.

- Reject nonfinite interior knot timestamps, mismatched knot states in dense
  factor assembly, and out-of-range single-knot priors before fit evaluation.
  Audit mixed weighted observations and all supported knot prior representations
  against the native fitter's objective, normal gradient and manifold derivatives.

- Exclude rows unrelated to eliminated variables and exactly absent columns from
  residual-space rank decisions. Prevent zero-row padding from manufacturing
  retained information while preserving unrelated observations and constant
  costs. Generator 0.11 records total and involved residual row counts.

- Replace the full residual-space SVD basis with thin SVD and implicit
  Householder projection during square-root marginalization. Avoid quadratic
  storage in residual rows at fixed column counts, preserving the rank rule
  and complete profiled cost within floating-point accuracy (generator 0.10).

- Compress outgoing residual-space window priors with QR of the augmented
  Jacobian and residual, preserving constant cost and bounding stored rows by
  retained variables plus one. Record before/after row counts in generator 0.9
  evidence. Elimination itself still uses the dense residual-space SVD.

- Add experimental `--square-root-marginalization` sliding-window mode. Transfer
  rectangular residual factors directly between anchored knot windows without
  converting them back to information priors. Record separate SVD elimination
  evidence and the selected mode in generator 0.8 artifacts. Keep normal Schur
  elimination as the default and the existing failed control gate unchanged.

- Add a dense residual-space marginalization reference API that retains weighted
  Jacobian and residual factors, avoiding cancellation from Schur subtraction.
  Record normalized-column SVD rank and threshold; test weak retained information,
  coupled nullspaces and complete profiled cost. Sliding-window fitting continues
  to use its existing normal-equation path.

- Compute Schur corrections in diagonally scaled coordinates, avoiding an
  overflowing eliminated solution when the retained information and gradient
  remain representable. Cover full-rank and coupled-nullspace systems with
  subnormal weights; reject nonfinite retained results explicitly.

- Add opt-in `project_observable_subspace` updates to the native sparse fitter.
  Solve the damped model only within the diagonally scaled observed eigenspace;
  reject a material gradient in numerical null directions. Record each attempted
  projected step's rank, threshold and range check in window evidence. The
  default solver is unchanged; synthetic generator 0.7 records the selected mode.

- Support coupled numerical nullspaces in Schur elimination with diagonally
  scaled rank and range checks. Reject retained coupling or gradients outside
  the eliminated information range instead of silently projecting them away.
  Keep full-rank solves and exact-zero handling, and record elimination rank,
  thresholds and range errors in optional per-window evidence (generator 0.6).

- Allow Schur elimination of exactly unobserved coordinates when their complete
  rows, columns, and gradient entries are zero. Eliminate only the informative
  subblock, preserving weak positive information without a pseudoinverse cutoff
  or artificial prior. Reject inconsistent missing-information normal equations;
  coupled singular active blocks remain unsupported.

- Solve sparse trajectory updates only on columns with nonzero information,
  keeping exactly unobserved coordinates unchanged without adding priors or
  diagonal floors. Reassess the active columns every iteration and record the
  frozen coordinates in per-window evidence. Generator 0.5 solves the previously
  singular development window but retains the failed no-marginalization control.
  Make scalar and batched screw-interpolation endpoint Jacobians exactly zero
  or identity to prevent roundoff from manufacturing information on absent knots.

- Add per-window local information diagnostics, separately for observations and
  observations plus inherited marginal priors. Record scaled spectra, numerical
  rank/nullity, exact zero-information coordinates, and coupled-nullspace
  participation with global knot indices. Generator 0.4 exposes the synthetic
  first window's unobserved terminal knot without adding artificial constraints.

- Recompute sliding-trajectory costs, plane/pose errors, gradients, and final
  stationarity from its returned knots instead of copying batch diagnostics.
  Retain every window result, aggregate step maxima, and preserve earlier
  failures in the overall status. Add optional per-window statuses and stitched
  diagnostics to recovery artifacts. Generator 0.3 rejects nonconverged sliding
  fits; the retained development seed exposes an earlier singular window.

- Remove implicit initial-pose penalties from sliding-window fits against
  world-frame planes. Preserve caller-supplied pose observations, admitting
  each once when an incoming marginal prior is used. Retain the gauge audit's
  paired seed: the unchanged no-marginalization control gate now fails, so the
  synthetic recovery CLI reports failure rather than claiming demonstrated
  marginalization benefit. Bump its generator version to 0.2.

- Prevent repeated point-to-plane observations in sliding-window marginalization:
  an incoming prior replaces all rows through the preceding window endpoint,
  including that endpoint. Admit only later rows when the prior is used, while
  preserving raw overlap observations in no-prior controls. Validate advancing
  windows before fitting and allow prior-only trajectory problems.

- Preserve cross-knot curvature and retained gradients with joint anchored
  marginalization priors. Use the complete Schur prior in sliding-window fits
  and include its coupled columns in both normal-equation builders and candidate
  scoring. Keep the single-knot API and explicit block-diagonal helper available.

- Preserve the retained normal-equation gradient in single-knot marginalization
  priors. Evaluate the same shifted residual in linearization and candidate
  scoring; reject gradients outside the information range. Use a linear solve
  for Schur elimination. Multi-knot splitting remains a block-diagonal
  approximation that drops cross-knot curvature.

- Audit B-spline final stationarity with both feasible one-sided clock gradients
  at exact internal IMU knot ties. Central-difference cancellation no longer
  certifies convergence; report `stationarity_not_confirmed` when necessary.
  Retain the existing optimization steps and covariance calculation.

- Guard B-spline clock estimation with the common gyro/accelerometer time
  domain. Reject infeasible coupled updates before constructing candidates,
  retry with higher damping, and use inward finite differences at boundaries.
  Record clock-domain diagnostics and reject zero-width estimation domains;
  fixed-clock fitting remains supported.

- Guard screw-linear clock updates with a shared feasible time domain, retry
  rejected coupled candidates with more damping, and record domain diagnostics.
  Unify derivative sides across IMU factors and check both feasible sides before
  certifying stationarity at exact gyro knot ties. Retain three paired synthetic
  development runs and boundary/knot regression tests.

- Add frozen empirical per-axis error intervals using a finite-sample order
  statistic on independent complete-pipeline recordings. Reject calibration/test
  overlap and incompatible scopes; abstain with insufficient data and retain
  failed attempts. Register model/evaluation schemas and retain the 20+10 bag
  cohort, including three undercovered axes. Correct the P0 gravity comparison:
  unaligned synthetic and odometry world frames cannot be compared component-wise.

- Distinguish stalled continuous-time fits from stationary solutions in both
  screw-linear and B-spline solvers. Use unit-invariant gradient and step
  diagnostics, retain explicit termination reasons, extend result schemas with
  `stalled`, and warn for a nonstationary final bag fit. Historical results remain
  readable. Add independent uncertainty-coverage evaluation with every failed
  trial retained; 20 known-plane and five full-pipeline synthetic bag draws
  expose fixed-map covariance undercoverage without retuning intervals.

- Add a method demo gallery for LiDAR–LiDAR, IMU deskew, Camera–IMU,
  Camera–LiDAR and fisheye stereo, with provenance and real/synthetic labels.
- Support unified/MEI and Double Sphere cameras in native stereo rectification
  and adjacent Kalibr pair loading alongside KB4 and pinhole/radtan. Add model
  domain checks, wide-ray inverse tests and synthetic rectification/depth demos;
  generic bag-check adapters retain their existing camera-model support.

- Replace the misleading planning-only sample entry with an immediate real-data
  point-cloud comparison: NTU VIRAL before/after reveal, orbit, zoom and saved
  residual metrics. Keep the tiny synthetic bag as a clearly labelled planning
  test. The display payload is reproducible and bound to source digests;
  comparison playback is explicitly distinguished from a live solve.

- Add an interactive, dependency-free 3D rig viewer to browser planning and
  results. Compose frame transforms in their parent frames, inspect position
  and quaternion, and rotate or zoom with pointer/keyboard controls. Keep
  disconnected roots separate and label exported prior-filled axes and their
  descendants as NOT MEASURED; omitted estimate frames are not drawn.

- Show real IMU rotation training residuals in the browser's live dashboard,
  separated by worker and independent fit. Report initialization and each robust
  IRLS round as opt-in progress diagnostics; calibration results, evidence schemas
  and held-out verdicts remain unchanged.

- Return an inconclusive camera focal check when held-out rotations cannot
  support every rate ratio. Missing held-out ratios previously bypassed the
  disagreement gate through NaN comparisons. Reject nonfinite evidence before
  constructing numeric artifacts; keep schemas and thresholds unchanged.

- Record the first pre-registered INS-LiDAR rotation audit across KITTI and
  Boreas: **refuted, 6/8 gates**. All four fits completed and all eight estimated
  axes agree within 0.286 deg, with eight detected 1 deg controls. One KITTI
  recording estimates no rotation axis, failing completeness and empty-control
  integrity. Preserve all cases, source/input pins, receipts and audit evidence;
  add the independent Boreas adapter and failure-aware frozen tooling. Seven
  pairs now have an audit; supported pairs remain three. No gate was relaxed.

- Differentiate native screw gyro clock offsets with exact interval angular
  velocity and explicit one-sided knot limits, replacing the 1 ms sampled
  rate. Preserve residuals, all nonclock blocks, stopping and schemas. Retain
  all three spent development cases: policies and all 32 controls pass, while
  iterations change from 21/23/29 to 20/32/19 and the middle case stops early
  with `max_iterations` before its configured budget of 60. A status erratum
  corrects the initial limit description without changing stored outcomes. No speed or general convergence improvement is claimed.

- Batch fixed-state screw interpolation and point-to-plane evaluation; share
  accelerometer stencils and avoid unused translation logarithms. Preserve
  complete results, covariance, stopping and schemas. Against the previous
  maintained implementation, twelve fresh CPU workers measure paired median
  complete-API ratios of 2.023x for spent synthetic LiDAR–IMU recovery and
  4.709x for public GLIM geometry, with exact complete pair equality.
  Fresh-worker ratios are 1.462x and 2.189x; one joint API pair is 1.641x.
  Retain every observation and CPU-only evidence replay.

- Share one gyro integral across residual and mounting-rotation derivatives;
  avoid discarded IMU derivatives and perturbed clock samples when scoring.
  Preserve complete inputs, fitted results, covariance, stopping and schemas.
  Retain all six synthetic joint-recovery workers: 1.452x paired median for
  the complete CPU API, 1.292x including worker startup/output. The declared
  2x whole-API target was missed; this is an incremental execution cleanup.

- Reuse fixed-state screw interval preparation, poses, Jacobians and IMU body
  samples; share exponentials and avoid discarded geometric RMSE derivatives.
  Preserve exact complete results, covariance, stopping and schemas. Paired
  complete APIs measured 2.395x for synthetic LiDAR–IMU recovery and
  2.765x for spent public GLIM geometry. Retain both complete cohorts,
  including the first geometry attempt that missed the unchanged 2x gate,
  all 32 detected controls per joint case, and CPU-only archive replay.

- Report the native sparse trajectory gradient at the returned state. Reuse the
  last linearization while its state is current, refreshing it after an accepted
  update or state restoration and sharing it with covariance. Keep stopping
  criteria, accepted states, covariance and schemas unchanged. Retain all three
  paired spent LiDAR-IMU development cases: every other fit field and native
  metric matches exactly, with all 32 controls detected in each case. Native
  assembly counts are unchanged; no timing or independent accuracy claim.

- Correct native trajectory information-prior whitening so the weighted
  residuals and normal equations match the declared information quadratic.
  Preserve zero and weak information without adding a positive floor. Validate
  finite real 6x6 information, symmetry and positive semidefiniteness after
  diagonal scaling. Keep prior centering, Log derivatives, solver settings and
  serialized schemas unchanged.
  Retain all historical/current development results: the correlated-prior
  window changes from 26 to 7 iterations with a smaller overlap error; the
  overall maximum translation error is unchanged and the native holdout/control
  fixture still passes. No timing or independent accuracy claim is made.

- Correct native `screw_linear` gyro factor Jacobians for left/right SO(3)
  logarithm perturbations and the exponential differential of integrated
  increments. Include diagonal gyro scale in bias derivatives. Check nonzero
  residuals, mounting rotation, nonuniform sample times, zero and small motion,
  actual sparse assembly, weighted gradients and known constant-bias recovery.
  Keep residual values, sampling, convergence settings and schemas unchanged.
  Retain all three spent development outcomes and exact residual/rotation
  parity on ten fixtures; all quality gates pass, with mixed iteration counts.

- Include analytic trajectory-knot derivatives in native `screw_linear`
  accelerometer factors, including all supports of their discrete kinematic
  stencil across segment boundaries. Apply accelerometer scale to lever-arm
  derivatives after mounting rotation. Check all-knot finite differences,
  nonunit scales, endpoint clamping, dense nonuniform knots, actual sparse
  assembly and weighted objective gradients. Preserve residual values,
  convergence settings and serialized schemas. Retain every outcome on the
  three spent development seeds: policy changes from two passes and one
  failure to three passes, while some rotation maxima increase slightly.

- Make the native `screw_linear` trajectory acceptance objective use squared
  measurement weights, matching its existing inverse-sigma normal equations
  and covariance. Cover all five measurement families, diagonal information
  priors, a finite-difference gradient, and closed-form heterogeneous-weight
  fits. Keep convergence thresholds and artifact schemas unchanged. Record the
  research direction for reliability under a fixed compute budget.

- Avoid discarded geometric Jacobians in sparse screw trajectory objective
  scoring and use exact fixed-size FP64 cross products in the SE(3) Jacobian.
  Preserve full derivatives in linearization and covariance. Three paired
  synthetic LiDAR–IMU recovery calls measured a 2.367x complete-API speedup;
  three paired fits with spent public GLIM geometry measured 3.143x.
  Fresh-worker ratios are 2.204x and 2.879x. Retain all complete inputs,
  trajectories, calibration covariance, controls and unchanged policy failures,
  with exact pair equality and a CPU-only archive auditor.

- Prepare offline camera–LiDAR edge images and LiDAR discontinuities in bounded,
  ordered CPU workers with `EdgeAlignmentOptions(preparation_workers=8)`.
  Preserve default single-worker behavior, frame selection, all fits and controls.
  Over 48 spent public KITTI pairs, three fresh workers per variant measured
  preparation 5.203 s to 1.341 s (3.881x), complete estimation API 6.543 s to
  2.522 s (2.595x), and the larger fresh-worker scope 13.822 s to 9.156 s (1.510x).
  Retain both complete six-worker cohorts, the initial Git line-ending audit
  failure and its correction, and CPU-only record replay.

- Share native point rotations within the optional Numba online camera–LiDAR
  grid and evaluate bounded chunks in up to four CPU workers. Preserve all
  candidate scores, tracking and diagnostics. Against the previous maintained
  CPU backend, 48 public KITTI pairs measured complete solve time 22.019 s to
  5.965 s (3.692x), median updates 0.682 s to 0.127 s (5.387x), and fresh-worker
  time 32.604 s to 16.220 s (2.010x). Retain all six exact-result observations,
  both source snapshots, and CPU-only archive auditing.

- Add a typed PNG luminance array reader that avoids Python pixel tuples for
  array consumers, preserving the existing rows API and validation. Connect it
  to online A2D2 preparation and KITTI workers. On 48 public KITTI images, the
  complete PNG-to-array read stage measured 2.855 s to 0.769 s (3.713x), with
  all 21,773,760 float64 samples unchanged. Retain separate pilot/formal
  evidence, a CPU-only auditor and full public-calibration parity tests.

- Add an opt-in Numba CPU path for online camera–LiDAR projection and image
  spilloff. Preserve ordered transforms, reductions, tracking, holdout and
  curvature without global patches. Use separable image neighborhoods and
  support ordered preparation workers. Add a cold-worker comparison that
  reuses existing KITTI inputs and bounds evidence storage. The maintained CPU
  path measured 51.174 s to 23.724 s (2.157x) against production NumPy, with
  complete parity, matching the existing compiled benchmark control's level.

- Add opt-in CUDA image spilloff and guarded rolling-grid evaluation for the
  Levinson–Thrun camera–LiDAR tracker. Retain native ambiguous comparisons,
  finalists, holdout controls and curvature, and preserve default CPU result
  serialization. Replace dense beam assignment with exact sorted-neighbor
  lookup. Overlap CUDA initialization with ordered CPU preparation, with
  optional parallel loading. Add complete-worker CPU/CUDA comparison and
  CPU-only audit tools.

- Redact Windows drive and UNC paths in check and estimate HTML reports on
  either platform, and write rosbag2 metadata with LF line endings on every
  platform. Keep cache-home and SQLite filename tests portable, and compare
  only the synthetic sample's three trigonometric float64 fields within two
  ULPs across platforms; other sample bytes and metadata remain exact.

- Load CLI commands, solver exports and artifact models on demand. An 18-worker
  comparison against the batched refiner measured complete refinement CLI time
  of 7.758 s to 3.003 s (2.584x), with identical full results and 130 unchanged
  schema/ledger exports. Artifact validation measured 3.830x in fresh processes.

- Batch probabilistic Camera–LiDAR pose evaluation on CPU and retain invariant
  distributions per solve. Preserve complete candidate traces, acceptance and
  holdout exactly; a four-worker projected KITTI geometry control measured
  29.920 s to 10.352 s for complete workers. Tiny inputs retain scalar evaluation.
  Add source-bound measurements, reproduction tools and a CPU-only archive audit.

- Add `calibrex convert kitti-360` for rectified perspective images, timed
  Velodyne scans, sparse published poses and calibration in the official split
  layout. Frame windows retain their original IDs, source files are digest-pinned,
  and failed conversions preserve existing output bags. Synthetic round trips
  are tested; real KITTI-360 conversion remains unverified while official-host
  access is blocked. This adds no new SOTA claim.

- Add an opt-in `start_scan_min_control_t` margin for adopting camera-LiDAR
  profile-start fits. A rejected fit retains the current transform and evidence;
  defaults preserve v2 behavior pending spent-data replays. Publish a post hoc
  inventory of the 55 spent KITTI raw drives with new-rule metrics explicitly
  unknown. Add a spent-data-only seven-check input capture and paired replay
  tool with lossless snapshots, digest verification, real-check parity and
  retained failures. Expose the margin as `--camera-lidar-far-control-t` in
  `check`, `estimate` and `drift`, recording it in their schema-valid results
  and separating estimator cache entries. This work introduces no new SOTA
  claim or audit thresholds.

- **The KITTI camera-LiDAR check audit v2 is refuted: 8 of 9 gates.**
  - **The runs.** All 18 pre-registered drives of 2011_09_28, 2011_09_29, 2011_09_30 and
    2011_10_03 ran once from the frozen code.
    - Every archive matched its pinned size and ETag, and every calibration its SHA-256.
    - One fetch (2011_10_03_0027) dropped its connection and was retried under the
      rerun policy; both attempts are recorded.
    - All 18 conversions and 126 checks exited 0. Three drives were not usable: the rig
      stood too long, leaving too few distinct views.
  - **What held.**
    - On all 15 scored drives the check passed that day's calibration (v1 flagged
      KITTI's on 3 of 23).
    - Every judged axis was within 0.45 deg of it, and 36 of 45 axes were judged.
    - All 36 3 deg and 36 1 deg turns about judged axes were flagged, and none was
      judged right.
  - **What failed.** On 2011_09_28_0002, four turned runs took a far optimum that judged
    roll 1.45 to 1.50 deg off the day's calibration. Its held-out control was at `t` 2.58
    to 2.65 (post hoc). The 3 deg yaw run's 1.503 deg contradicts the 1.5 deg
    turned-accuracy gate.
  - **Leaderboard.** `camera-lidar` stays `refuted` (2 refuted audits). The page is
    `docs/benchmarks/kitti_camera_lidar_v2_check.md`; the runs, scores and audit are in
    `docs/assets/kitti_camera_lidar_v2/evaluation/`.

- **camera-lidar v2 is pre-registered: KITTI's other four days, each with its own
  calibration.**
  - **What changed in the check, after the refuted v1 audit.**
    - A held-out control now needs `t` 2.5 (was 2). In v1's runs, every axis judged more
      than 0.75 deg off KITTI's calibration had its control at `t` 2.09 to 2.33.
    - An optimum found from the profile maxima replaces the candidate's only when it
      observes more rotation axes, at least two, and none at the search bound. In v1, a tie
      went to the higher objective (0029: yaw 9.6 deg off), and a yaw at the search bound
      was accepted (0056).
  - **Development.** All 36 2011_09_26 drives and 2011_09_30_0018 ran through the v2
    harness.
    - KITTI's calibration passes on all 37; v1's rules flagged 3 of the 36.
    - Every judged axis is within 0.45 deg of it (0.89 deg in turned runs).
    - 86 of 89 3 deg turns and 89 of 89 1 deg turns are flagged; none is judged right.
    - The cost is coverage: 86 of 108 axes are judged on the 2011_09_26 drives, against 97.
    - 2011_09_30_0018 comes from another day, with its own calibration. There the check
      passes that day's calibration and flags all six turns.
  - **The claim.** It covers 18 drives of 2011_09_28, 2011_09_29, 2011_09_30 and 2011_10_03
    that no camera-LiDAR method has read, each checked against its own day's calibration.
    - The gates and thresholds are v1's: no flags on KITTI's calibration; judged axes
      within 0.75 deg (1.5 deg in turned runs); at least half of the axes judged.
    - At least 90 percent of 3 deg turns and 75 percent of 1 deg turns must be flagged, and
      no 3 deg turn may be judged right.
    - At least 12 drives must be scored. The code is frozen at `f0afa94`.
  - **New tools.**
    - `tools/kitti_drive_fetch.py` fetches only a drive's first 600 frames (all the check
      reads) by HTTP range. Every range carries `If-Match` on the archive's pinned ETag,
      and every member's CRC-32 is checked.
    - `tools/kitti_camera_lidar_v2_evaluate.py` is the driver.
      `tools/score_kitti_camera_lidar_v2.py` and `tools/build_kitti_camera_lidar_v2_audit.py`
      score the runs and build the audit.
  - **Docs.** The page is `docs/benchmarks/kitti_camera_lidar_v2_check.md`. The check's
    earlier tables (Hilti, AIST, KITTI's thirteen drives) were run with `t >= 2` and are
    not re-run.

- **The KITTI camera-LiDAR check audit is refuted: 5 of 9 gates.**
  - **The runs.** All 23 pre-registered drives ran once from the frozen code. Every
    archive matched its pinned size and ETag, and all 23 conversions and 161 checks
    exited 0.
  - **What held.**
    - On 20 drives, KITTI's calibration passes, every judged axis within 0.45 deg of it.
    - 61 of 69 axes are judged.
    - 57 of 61 3 deg and 60 of 61 1 deg turns about judged axes are flagged (gates 90
      and 75 percent).
  - **What failed.** On three drives the check flagged KITTI's calibration (0029 and
    0056 `fail`, 0032 `warn`). It judged axes 0.8 to 9.6 deg off, and on 0056 judged a
    3 deg-turned roll right. Four gates are contradicted:
    - KITTI's calibration not flagged;
    - judged-axis accuracy (9.60 deg against 0.75);
    - turned-run accuracy (9.66 against 1.5);
    - no 3 deg turn judged right.
  - **Post-hoc, not part of the verdict.**
    - Every judged axis more than 0.75 deg off had a held-out control just over its
      threshold (`t` 2.09 to 2.33).
    - On 0029 and 0056 the estimate came from an alternative search start.
  - **Leaderboard.** `camera-lidar` stands `refuted` (0 supported, 1 refuted). The page
    is `docs/benchmarks/kitti_camera_lidar_check.md`; the runs, scores and audit are in
    `docs/assets/kitti_camera_lidar/evaluation/`. README and the docs home now list every
    audited pair's standing.

- **The KITTI camera-LiDAR check audit is pre-registered: honest per-axis verdicts.**
  - **The claim.** On 23 KITTI 2011_09_26 drives no camera-LiDAR method has read,
    `calibrex check --pairs camera-lidar`:
    - never flags KITTI's calibration, and every axis it judges there is within
      0.75 deg of it; it judges at least half of the axes;
    - started 1 or 3 deg off, about one camera axis, judges every axis within 1.5 deg
      of KITTI's calibration;
    - flags at least 90 percent of the 3 deg turns about axes it judged and never
      judges such a turned axis right, and flags at least 75 percent of the 1 deg turns.
  - **It is a check claim**, not a calibration-accuracy claim: the check starts at the
    candidate, and no external camera-LiDAR baseline is integrated.
  - **Drives.** Every unread 2011_09_26 drive with at least 125 frames, chosen from the
    archives' file lists; their sizes, ETags and the calibration archive's SHA-256 are
    pinned.
  - **Thresholds.** v3's rules on the 13 development drives (`5d72a6c`), which pass every
    requirement except the drive count, set for the evaluation.
  - **Tools**, frozen at `71a115b`: `tools/score_kitti_camera_lidar.py`,
    `tools/build_kitti_camera_lidar_audit.py`, and the KITTI driver
    `tools/kitti_camera_lidar_sota_evaluate.py`. The page is
    `docs/benchmarks/kitti_camera_lidar_check.md`.

- **camera-lidar no longer fails KITTI's own calibration.**
  - **The problem.** On 13 KITTI 2011_09_26 drives, the check failed KITTI's
    calibration on 5. The estimate settled 2 to 11 deg away and passed its own
    controls there.
  - **Four changes**, each tested on those drives:
    - The edge response has its local mean removed (`edge_background_sigma_px`, 20 px).
      The objective no longer pulls towards textured regions; on 0028 it had climbed
      11 deg in yaw.
    - A spinning LiDAR's frame that repeats the last kept view is dropped
      (`repeated_view_change`, 0.05). 0057 stands 29 s at a crossing.
    - `calibrex convert kitti-raw --velodyne-time azimuth` adds a per-point time,
      modelled from the azimuth and the sweep's stamps, so the rolling sweep is moved to
      the image time.
    - The search also starts from each axis's profile maximum on its own. From 3 deg
      off, the search had run along a ridge on 4 drives; on 0015 a 3 deg roll turn was
      judged right.
  - **Now.** KITTI's calibration passes on all 13 drives, 36 of 39 axes judged, every
    judged axis within 0.35 deg. Every 1 and 3 deg turn about a judged axis is flagged,
    on that axis only. Details in `docs/benchmarks/camera_lidar_check.md`.
  - **Test fix.** The drift test compared a rotation-vector component with the 2.5 deg
    turn; the component moves 1.84 deg. It now expects that.

- **camera-imu has a supported SOTA claim: the Hilti camera-IMU v3 audit, 7 of 7 gates.**
  - **The runs.**
    - Five recordings on which no camera-IMU estimate had been made: exp05, exp06,
      exp11, exp14 and exp18.
    - Every bag's SHA-256 matched the pinned one. All ten runs exited 0 on their only
      attempt, from the frozen code.
  - **The results.**
    - Every judged axis was within 0.528 deg of Kalibr (gate 1.0), and every clock
      offset within 0.470 ms (gate 0.75).
    - 26 of 30 axes were judged.
    - Across recordings, a judged axis spanned at most 0.408 deg (gate 1.0).
    - The cam0-cam1 rotation was within 0.444 deg per jointly judged axis (gate 0.75).
  - **What the method declined to judge.** The four axes it left unjudged include the
    two largest errors, exp18's pitch (-0.87 and -0.68 deg).
  - **It claims less than v1 (post-hoc, v1's unchanged scorer).** Under v1's rules the
    same runs are refuted: `constrained` fails on three units, and the whole relative
    rotation on exp14 is 0.57 deg.
  - **Leaderboard.** `camera-imu` stands `supported` (1 supported, 2 refuted). The
    results are in `docs/benchmarks/hilti_camera_imu.md` and
    `docs/assets/hilti2022_camera_imu_v3/`.

- **The Hilti camera-IMU v3 audit is pre-registered: honest per-axis verdicts.**
  - **Why.** v1 and v2 held their accuracy gates. Both failed on gates about axes the
    method itself reports it cannot pin down.
  - **The claim.**
    - Every axis the method judges is within 1.0 deg of Kalibr. An axis is judged when
      its std is at most 0.3 deg and its 1 deg control is detected.
    - Judged clock offsets are within 0.75 ms.
    - At least half of the axes are judged.
    - A judged axis spans at most 1.0 deg across recordings.
    - The cam0-cam1 rotation is within 0.75 deg per axis judged for both.
  - **Recordings.** exp05, exp06, exp11, exp14 and exp18, on which no camera-IMU
    estimate has been made.
  - **Thresholds.** 1.5 times the worst of the 22 development units, rounded up.
    Development scores `supported` (`docs/assets/hilti2022_camera_imu_v3/`).
  - **Tools**, frozen at `ea5ff40`:
    - `tools/score_hilti_camera_imu_v3.py`;
    - `tools/build_hilti_camera_imu_v3_audit.py`;
    - a `camera-imu-v3` mode in `tools/hilti_camera_sota_evaluate.py`.

- **Two pre-registered Hilti 2022 camera audits, both refuted.**
  - **How they ran.** `docs/benchmarks/hilti_camera_sota_preregistration.yaml` fixed
    both claims, their recordings and the recordings' SHA-256 before any estimator read
    them. The recordings were chosen from bag headers and indexes only. The code was
    frozen at `0482db6`. `tools/hilti_camera_sota_evaluate.py` downloaded, ran and
    deleted one recording at a time.
  - **`camera-camera`, a new target pair: refuted, 4 of 6 gates.** Twelve recordings,
    the first 5 GB of each. Every scored unit is within 0.33 deg of Kalibr, and 47 of
    60 units are scored. A 1 deg turn of cam3 or cam1 is detected in 16 of 23 trials
    (gate 90 %) and named in 11 (gate 50 %).
  - **Why it failed (post-hoc).**
    - When the turned axis (pitch) was judged, it read `warn` or `fail`: 24 of 24.
    - The misses are `unchecked` axes (28). In 27 of them the estimate still moved with
      the turn.
    - In 6, the turn itself raised the axis's jackknife std above the 0.1 deg bound.
  - **`camera-imu` v2: refuted, 5 of 7 gates.** v1's claim, scorer and thresholds, on
    five recordings of at least 200 s.
    - Accuracy holds: 0.94 deg and 0.48 ms at worst.
    - Yaw is not constrained on two units, of 260 and 321 s, so recording length does
      not decide observability.
    - cam0's estimates spread 0.81 deg across recordings (gate 0.75).
  - **Leaderboard.** `camera-camera` is a new target pair, standing `refuted`.
    `camera-imu` now has two refuted audits.
  - **Tools.**
    - Selection and download: `tools/hilti_bag_metadata.py`, `tools/hilti_download.py`.
    - Runs: `tools/hilti_camera_sota_run.py`.
    - Scoring and audits: `tools/score_hilti_camera_camera.py`,
      `tools/build_hilti_camera_camera_audit.py`, `tools/build_hilti_camera_imu_v2_audit.py`.
    - Post-hoc analysis: `tools/hilti_camera_camera_posthoc.py`.
  - **Where.** Every run, manifest, score and audit is under
    `docs/assets/hilti2022_camera_sota/`. The write-up is
    `docs/benchmarks/hilti_camera_sota.md`.

- **Hilti's common camera-IMU offset, split into a rig part and a motion part.**
  - **The question.** On `exp21`, attribution names the IMU: one 0.5 deg turn of its
    candidate explains every `camera-imu` error. Is that the rig, or the motion?
  - **New tool.** `tools/hilti_camera_imu_offset.py` fits every camera on all windows,
    on the two halves in time, and on interleaved windows, and pools the cameras into
    one rig offset.
  - **The rig part.** About IMU z (vertical in use), all five cameras read the same
    turn on both recordings: −0.39 ± 0.07 deg on `exp01` and −0.42 ± 0.04 deg on
    `exp21`. A full linear gyro fit keeps it, so it is not the gyro's scale or
    non-orthogonality. It is a rotation between the gyro frame and Kalibr's IMU frame;
    the data cannot tell which of the two is off.
  - **The motion part.** The horizontal components differ between the recordings and
    between `exp01`'s halves, by up to 0.3 deg, while interleaved windows agree.
  - **Docs.** `docs/benchmarks/hilti_camera_imu.md` has the numbers. No verdict rule
    changes.

- **Attribution reads translation too.**
  - **The change.** Pairs that estimate translation (`imu-lidar`, `lidar-lidar`,
    `ins-lidar`, `gnss-lidar`) now add their `t_candidate - t_estimate` to the
    attribution. Each frame's hypothesis is a turn and, where translation is observed, a
    shift along its own axes.
  - **The lever arm.** A parent's turn swings the child's origin: a pair reads
    `t_parent_child × w` from its parent's turn `w`. A 1 deg turn of an IMU with a LiDAR
    1.2 m away is named as the IMU turned, not as the LiDAR moved 2 cm.
  - **Floors.** Translation axes count at least at the translation floor over `sigma_k`
    (6.7 mm by default). Directions pinned down worse than the floors are not fitted.
  - **Unchanged without translation.** Groups with rotation only give the same
    hypotheses, statuses and summaries as before (59 random rigs: largest difference
    6e-16).
  - **On Hilti `exp21`** (first 40 s, `imu-lidar` with the lever arm, two
    `camera-imu`). The baseline is `consistent`. With the LiDAR's candidate moved 5 cm,
    `imu-lidar` reads `warn` and attribution is `ambiguous` between the IMU and the
    LiDAR, each moved 3.4 cm. The cameras are ruled out. One translation pair cannot
    tell its two frames apart.
  - **Schema.** New optional fields: `translation_m` and `translation_std_m` per
    hypothesis, `translation_observations` per group, `sigma_floor_m` on the report.

- **The all-camera check runs about twice as fast, with the same results.**
  - **The stereo matcher.** `camera-camera` searched each patch's ZNCC match with a
    Python loop. It now matches blocks of patches as array operations: box sums give
    each window's mean and energy, and an einsum over sliding windows gives the
    correlations. One pair's estimate on Hilti `exp01` went from 89 s to 27 s.
  - **The camera's pure-rotation RANSAC.** It now fits and scores all 200 hypotheses
    at once, from the same random draws. One `camera-imu` pair went from 76 s to 45 s
    (both under the profiler).
  - **The IMU read.** `load_ros2_imu` keeps its last two reads, keyed by the bag files'
    names, sizes and modification times. A check that pairs one IMU with five cameras
    reads it once instead of five times (14 s each on `exp01`). The returned arrays are
    read-only.
  - **Same results.** On Hilti `exp01` and `exp21` every pair's errors and stds match
    the earlier runs to 1e-11 deg (camera-imu exactly), with the same verdicts, closures
    and attribution.
  - **Run time.** The pairs' run times sum to 530 and 481 s, against 1132 and 1026 s
    before (568 and 543 s wall). Both were measured on a shared 4-core machine: the
    earlier runs beside two other checks, these beside a test run.
  - **Tests.** Both the matcher and the RANSAC are checked against the loops they
    replaced.

- **`camera-camera` fits a vertical scale mismatch instead of reading it as a turn.**
  - **The problem.** A focal length or distortion slightly off in either camera makes
    one rectified image a little taller than the other. The rotation model read that
    as a turn: a 0.5% fy error gives roll −0.17 / pitch +0.34 deg on a synthetic
    forward pair and pitch −0.66 deg on one 60 deg apart.
  - **On Hilti.** This was the cam0–cam4 / cam1–cam4 pitch disagreement (`warn`, and
    a closure `warn`). Refitted with the term, cam1–cam4's pitch is degenerate with it
    and the triangle closes (−0.49 → +0.02 deg).
  - **The fix.** The term is fitted with a 0.3% prior. The rotation is fitted with the
    result removed, and the remaining uncertainty goes into each axis's std
    (`scale_std_deg`) but not into the observability gate.
  - **The result.** The false `warn` is gone, a 1 deg turn of cam3 still fails, and
    attribution still names cam3. 29 camera-pair axes are judged, against 31.
  - **New evidence fields.** `row_scale_ratio` and its std are recorded (optional).
  - **New tool.** `tools/hilti_camera_edge_bias.py` refits a pair by image region and
    with the left-out terms.

- **Closure loops are built from the best-observed estimates first.**
  - **The problem.** The spanning forest took estimates in pair-type order. On a
    camera rig, every camera pair therefore closed through the IMU. Where
    `camera-imu` misses an axis (Hilti pitch), no loop could check that axis.
  - **The change.** The forest now takes the estimates that observe the most axes,
    with the smallest std, first.
  - **On Hilti `exp01`.** Judged loop axes rise from 12 to 14, and pitch checks from 1
    to 3. A camera-only loop flags the cam0–cam4 / cam1–cam4 pitch disagreement:
    −0.51 deg, `warn`.
  - **On `exp21`.** 9 axes as before; one pitch check moves out.

- **`camera-camera` re-centres its rectification and finds errors of several degrees.**
  - **The problem.** The matcher searched ±4 rows and only positive disparities. A
    candidate more than about 0.7 deg off (at 350 px) left the pair
    `estimator_failed`. A 1 deg turn of Hilti cam3 went unseen.
  - **The fix.** A coarse measurement comes first (±12 rows, disparities from −30 px).
    When it reads more than 0.2 deg, the rectification is re-centred on the estimate,
    and the final measurement composes with that turn.
  - **New evidence fields.** The artifact records the turn as `recentred_by_deg`
    (optional), and `vertical_offset_samples` takes `min_disparity_px`.
  - **Synthetic.** 3 deg about each axis, and 5 deg, are recovered to 0.06 deg.
  - **Hilti.**
    - A 1 deg turn of cam3 now fails its camera pairs, and attribution names cam3.
    - 31 camera-pair axes are judged on the two recordings, against 27 before.
    - Linearisation about a wrong candidate left residuals of 0.3 to 1.6 px; they now
      drop to 0.1 to 0.3 px.
    - The side pairs' pitch is now measured. It shows cam3's candidate about 0.38 deg
      off on both recordings, and a 0.5 deg disagreement between cam0–cam4 and
      cam1–cam4 (`exp01` cam0–cam4 is now `warn`).

- **`calibrex check` says which frame's rotation the pair errors point to.**
  - **The fit.** For each connected group of run pairs, every frame is assumed to be
    the only one off. Its turn is fitted to the pairs' rotation errors (a child turned
    by `w` reads `R_parent_child w`, a parent reads `-w`), and each fit's χ² is compared
    with nothing off.
  - **The status.** `consistent`, `attributed` (one frame), `ambiguous` or
    `unexplained`.
  - **Weights.** Weights use the verdicts' resolution: std at least rotation floor /
    `sigma_k`. A direction constrained worse than the rotation floor is not fitted.
  - **Where it appears.** The optional `rotation_attribution` field, the text report
    and the HTML report. Informational: no verdict changes.
  - **On Hilti.** `exp01` is consistent. On `exp21`, a common turn of the IMU of
    about 0.5 deg explains all the camera-IMU errors.
  - **Limit (fixed by the re-centring above).** A 1 deg turn of cam3 went unseen: its
    camera pairs failed to estimate, because the turn moved rows beyond the ±4 px
    search.

- **Hilti camera pairs: the difference between recordings is the rig, not a bias at the
  image edges.**
  - **The tool.** `tools/hilti_camera_pair_reproducibility.py` estimates each camera
    pair on halves of a recording:
    - halves in time, which see different parts of the scene;
    - interleaved halves, which see the same parts.
  - **Within a recording.** Interleaved halves agree within their std (RMS *z* 0.46).
    Halves in time differ by 1.5 to 1.7 times it, by up to 0.19 deg on a judged axis.
    The std is the spread within the frames analysed, not across scenes.
  - **Between recordings.** cam1–cam3's six-sigma change in roll is cam1 turning
    0.18 deg relative to the other cameras, as cam0–cam1 measures. The check's
    behaviour is unchanged.

- Fuse native LiDAR residuals and ordered squared-error accumulation on the
  optional CPU adapter for factors with at least 8,192 rows. Match CPython
  3.10/3.11 and 3.12 summation policies and retain public hooks and diagnostics.
  Avoid discarded optimizer residual lists. Publish full paired controls,
  actual work and the observed small-workload timing regression.

- Fuse optional CPU LiDAR plane scoring and observation gathers for batches of
  at least 8,192 rows. Preserve ordered FP64 scores, native distance ties,
  signed zeros, independent read-only output columns and small-batch fallback.
  Publish all fresh whole-process controls and actual GPU/CPU work; the
  incremental gain over the preceding GPU implementation is modest.

- Reuse the last exact CUDA LiDAR finite differences with bitwise transform/step
  keys, owned writable return arrays and a 64 MiB host-cache limit. Compute only
  initial solver rank for native compiled factors with at least 8,192 residuals;
  retain full final diagnostics and public evaluation hooks. Publish complete
  public dense GPU/CPU controls, actual launch/cache counts, small-workload timing
  regressions and stopped comparisons with source/input lineage.

- Query captured continuous-time LiDAR uniform/adaptive plane maps together on
  an owned CUDA stream, preserving neighborhood order and native boundary/tie
  repair. Batch large-frame deskew on the optional CPU adapter with exact
  timestamps, poses, world points and failure counters; keep small frames on
  the original replay path. Stream diagnostic XYZ without materializing unused
  observations. Record actual GPU/CPU work and publish complete paired controls,
  cold/slower runs and the preceding small-frame regression.

- Add optional CUDA numerical finite differences for dense
  continuous-time LiDAR refinement. Retain all thirteen evaluations, exact
  arithmetic and native ordered CPU normal equations. Share compiled kernels
  across owned streams, retain cheap standalone residuals on CPU, and keep
  small capture budgets on CPU without importing CUDA. Reuse native selected
  timestamp arrays and count backing allocations in the bounded pose cache.
  Record actual execution and publish full public-data comparisons,
  including slower preceding attempts and initially empty compiler caches.

- Keep optional compiled continuous-time LiDAR poses and observations in read-only
  numeric batches through association and MAD filtering. Fuse finite differences,
  avoid unused Jacobian conversions, and evaluate large independent clock
  candidates with three owned threads without nested worker pools. Preserve
  numerical values, diagnostic counters, custom-method fallbacks and schemas;
  publish complete public-data comparisons and all preceding attempts.

- Add optional fused CUDA point-to-plane LiDAR odometry, including on-device
  normal covariance preparation and captured spatial queries. Retain native
  time-gap scaling and deskew policies, record actual device work and native
  repairs, and expose explicit coordinate canonicalization for reproducible
  dense geometry. Preserve CPU defaults and publish full public temporal replays.

- Add an optional CUDA backend for LiDAR-LiDAR map registration and blocked
  evidence evaluation. Keep point queries, normal preparation, residuals,
  analytic Jacobians and Huber systems on device, with native uncertainty
  repairs and unchanged calibration/evidence policies. Record execution
  provenance and publish complete fresh-process public-data comparisons.

- Retain continuous-time numerical finite differences and robust normal equations
  in numeric arrays with the optional CPU backend. Reuse captured observation
  fields, batched ordered hybrid selection and prepared MAD arrays/medians,
  plus bounded pose batches and unambiguous adaptive gates,
  preserving exact output values, support-floor ties, custom-method fallbacks
  and schema stability. Publish independent initially empty compiler-cache
  comparisons against the preceding compiled-query version.

- Add optional compiled CPU kernels for continuous-time interpolation, world
  coordinates and repeated point-to-plane residuals, preserving arithmetic
  order and numerical finite differences. Batch exact adaptive centroid queries
  with scalar gate/tie handling and unsupported-map fallbacks. Record actual
  optional kernel execution in provenance; retain the Python default and result
  schemas. Publish complete public-data comparisons with empty initial compiler
  caches and all saved numerical results checked.

- Reuse captured uniform plane geometry, bounded adaptive neighborhoods and
  odometry poses/slerp constants during continuous-time refinement. Batch moving
  world coordinates in the scalar Hamilton order and overlap complete input
  hashing with computation, rejecting changed inputs. Publish separate complete
  public-data comparisons at the existing and default sampling budgets, with
  exact saved-artifact parity and unchanged temporal holdout.

- Search only occupied adaptive voxel cells in the original level/x/y/z order,
  preserving nearest ties, scalar distances and inclusive gates. Publish fresh
  complete continuous-time comparisons on the public GLIM Livox identity control,
  with exact saved-artifact parity, actual sampled train/holdout identities and
  verified raw/converted input lineage.

- Reuse captured Livox records for solid-state quality bins and native input
  loading; decode checked binary PCD views and preserve ordered statistics.
  Evaluate independent controls with bounded CPU workers and isolated query caches,
  defer unused spatial-tree imports, batch static plane association and accumulate
  native normal equations in the original product/addition order. Preserve solver
  history, diagnostics and quality; publish separate full-point and existing-budget
  complete-process comparisons against the preceding accelerated version.

- Batch native fixed-rig point-to-plane residuals in bounded observation chunks,
  preserving Hamilton products, normalization counts, finite differences and
  complete solver history. Retain scalar handling for small/nonfinite inputs and
  refresh observation arrays on replacement. Publish incremental full-process
  and optimizer timings on the existing public Livox configuration, with exact
  result parity and unchanged observability/quality judgments.

- Pack exact Livox voxel neighborhoods within the existing 8 MiB lookup budget
  and share read-only transformed coordinates between voxel and plane evidence.
  Preserve ordered voxel sums, first-seen keys, nearest ties and all control cases.
  Measure candidate/control evaluation within the same complete calibration run
  and publish phase and whole-process gains separately, with exact result parity.

- Share Livox captured inputs and statistics across inspection, candidate/control
  evaluation and registration within one calibration run. Reuse source voxel sums
  and immutable plane arrays, cap compact direct-index tables at 8 MiB each and
  avoid distances for empty neighbors. Preserve all numerical outputs and fresh
  inputs on the next run. Publish separate cumulative, incremental, intermediate
  and interrupted-worker timing evidence without mixing their measurement scopes.

- Accelerate Livox candidate and perturbation evaluation with invocation-scoped
  decoded records, invariant statistics and source planes. Batch exact 27-voxel
  associations using checked sparse integer keys, and preserve the scalar
  Hamilton-product ordering in batched coordinate transforms. Keep all input
  points, controls, support denominators and quality decisions; retain complete
  public calibration subprocess timings and numerical parity evidence.

- Vectorize native registration voxel centroids, point ICP information matrices
  and batched target-normal PCA, retaining input-order sums and existing numeric
  behavior. Reuse training coordinates and run independent multi-start trials
  with bounded CPU threads on larger clouds. `multi_start_workers=1` selects
  sequential execution; the automatic default preserves ordered diagnostics.
  Public raw-scan evidence includes fresh verification/preprocessing, both full
  ICP calls, sequential controls and all repeated numerical payloads.

- Add caller-owned immutable, verified Camera–LiDAR input snapshots for repeated
  six-DoF estimates. Public demos and sweeps opt in with
  `--reuse-verified-inputs`; pipeline summaries include initial capture once.
  Check the problem SHA-256 on every estimate, bind loaded arrays to verified
  bytes, and record snapshot scope/cost. Default runs still verify fresh files.

- Batch ordered CUDA D2D histograms in groups of at most 32 frames. Share pose
  and histogram-edge uploads, reuse invocation-local projection scratch, and
  download each group's counts together. Preserve native frame reduction,
  exact visibility/tie rules, and record histogram download counters.

- Fuse CPU D2D projection, visibility, and histogram accumulation in the
  optional `numba_cpu` backend. Freeze feature bins, reuse thread-local scratch,
  visit only touched pixels, and release the GIL for frame parallelism. Keep
  float64 projection, histogram edge rules, visibility counts, and tie order.

- Parallelize independent D2D frame evaluations inside one six-DoF estimate
  with persistent CPU threads. `estimate-six-dof --frame-workers` and public
  demos' `--candidate-frame-workers` preserve frame reduction order, full search
  traces, and holdout evaluation; results record requested/effective workers.
  Defaults remain serial and CUDA requires one frame worker.

- Add `calibrex demo kitti-six-dof-sweep` for six prespecified signed-axis
  initializations on the same public KITTI fit/holdout frames. Save a plan before
  optimization, retain all case evidence, and compare numerical traces within
  each case. CPU-only sweeps support isolated worker processes via `--workers`;
  CUDA comparisons stay serial. The overview links every case report.

- Add `--repetitions` to the public KITTI six-DoF demo. Reuse one frozen
  problem and initial pose, alternate CPU/candidate order, retain every attempt,
  and report successful-run timing medians/ranges. Exact parity is checked across
  repetitions as well as backends; image overlays keep the first pair.

- Add `calibrex demo kitti-six-dof` to compare NumPy and an explicitly selected
  CUDA/CPU backend on public KITTI raw data with a frozen depth provider. The
  command fixes a 20-fit/5-holdout split and controlled initial perturbation,
  saves standard results and a benchmark, and produces offline image-overlay
  HTML. Partial runs and backend/parity failures remain in the evidence. No
  rosbag or schema change is required.

- **`calibrex external-run import-sensor-calib-tas` imports a sensor_calib_tas result
  as a `--tf` file.**
  - **What sensor_calib_tas outputs.** Each sensor's pose in its reference sensor's
    frame, as `<frame>_calibrated` static transforms or the latched
    `~/sensor_poses` message. It writes no file.
  - **The import.** It reads either one (from a bag, or from `ros2 topic echo` YAML)
    and writes a `slac.check_frames` file under the sensors' own frame names. Given
    with `--tf`, that file overrides the deployed calibration on a driving bag.
  - **The test.** On a synthetic driving bag whose deployed LiDAR rotation is 3 deg
    off, the check fails; with the imported result it passes.
  - **Schema.** `slac.check_frames` gains an optional `provenance`: generator, tool and
    license, and the source's SHA-256.

- **A rectified image stream's intrinsics come from CameraInfo's `P`, without
  distortion.**
  - **The bug.** An `image_rect*` topic (ROS image_pipeline) carries undistorted images,
    but the check applied the raw image's `K` and `D` to it.
  - **Where it showed.** sensor_calib_tas's demo bag. Its front camera publishes
    `image_rect_color` next to a plumb_bob CameraInfo (k1 = −0.27).
  - **On that bag.** The demo bag itself is a parked, 4.9 s target session: the check
    plans its camera-LiDAR and stereo pairs but cannot judge them (see
    `docs/benchmarks/camera_lidar_check.md`).

- **`camera-camera` skips cameras that share no view, and the check covers all five of
  Hilti's alphasense cameras.**
  - **The skip.** The pair measures the share of the first camera's view the second
    sees under the candidate. Below 5% it is skipped with the new reason code
    `no_shared_view`, and rectification refuses cameras that face opposite ways.
  - **All five cameras.** With Hilti's per-camera camchains, `calibrex check` plans 10
    camera pairs and 5 `camera-imu` pairs.
  - **Camera pairs.** cam0–cam1 passes on every axis on both recordings. The side and
    down pairs share 12 to 34% of their view, so they are judged only in part, and
    their readings differ between recordings by up to 0.3 deg. The opposite side
    cameras are skipped.
  - **`camera-imu`.** It passes on 9 of 10 runs; `exp21` cam1 is `warn` at 0.51 deg.
    Its clock offsets (1.5 to 2.0 ms) agree with Kalibr's `timeshift_cam_imu`
    (1.7 to 1.9 ms).

- **`camera-camera` checks unsynchronised stereo pairs with a gyro, and reports the
  cameras' clock offset.**
  - **When it applies.** An IMU must be connected to the first camera in the candidate
    tree. Images are then paired with the other camera's nearest image within 30 ms.
  - **The method.** Each pair is rectified for the rig's turn over its stamped gap. The
    rotation error and the clock offset are fitted together, and the offset is reported
    (not judged) as the pair's `time_offset`.
  - **Evidence.** The artifact gains optional `time_offset_s`, its std and status,
    `timing_source` and `max_stamp_gap_s`.
  - **Pairing.** It now takes the nearest image within the tolerance.
  - **Tests.** Rendered pairs taken 25 ms apart (at 25 and 80 deg/s) read their
    rotation within 0.05 deg and a zero offset. A 5 ms stamp offset reads −5 ms.
  - **Hilti (`tools/stereo_timing_injection.py`).**
    * The synchronised bags read 0 ± 0.15 ms.
    * A 5 ms stamp offset reads −4.9 ms.
    * Pairing each image with the next frame (25 ms) still passes. The rotation std
      grows to 0.08 deg, and without the gyro one axis goes unobserved on `exp01`.

- **`calibrex check` judges a stereo pair's rotation: the `camera-camera` pair.**
  - **Planning.** It is planned for every two cameras the candidate tree connects
    (`T_first_second`). Intrinsics come from a Kalibr camchain or `CameraInfo`, and
    the images must be taken within 2 ms of each other.
  - **The method.** It rectifies the pair with the candidate and fits the right image's
    row offsets (`estimate_stereo_rotation`). It judges roll, pitch and yaw about the
    first camera, each with a block jackknife and a 0.2 deg control. The translation
    is not judged, and `calibrex estimate` does not export the pair.
  - **Evidence.** A `slac.stereo_rotation/v0.1` artifact (new schema). The pair-name
    enums of the check, estimate and drift schemas widen.
  - **Supporting changes.** `--camera` keeps a pair when either of its cameras is
    selected. Rectification also takes radial-tangential pinhole cameras
    (`RadtanCamera`, checked against OpenCV). Patch matching is vectorised: the same
    samples, ten times faster.
  - **Hilti 2022 (`exp01`, `exp21`).**
    * The dataset camchain passes, with every axis observed (std 0.002 to 0.06 deg).
    * A camchain with cam1 turned 1 deg fails on `exp01` (1.01 deg). On `exp21` it
      reads 0.895 deg, so `warn`: the turn about the vertical axis is the weakest.

- **The Hilti pair's vertical offset is a relative pitch of the cameras that differs
  between recordings (development run).**
  - **The new function.** `vertical_offset_samples` returns every matched patch's
    vertical offset with its pair, place, disparity and whether it constrains rows.
    `estimate_vertical_offset` is their median, unchanged.
  - **The tool.** `tools/hilti_vertical_offset.py` fits the offset's constant,
    disparity, column and row terms, and correlates each frame's offset with the
    gyro's rate about the baseline.
  - **Result.** The offset is a constant, stable within each recording: −0.81 px on
    `exp21` (2022-04-21) and +0.38 px on `exp01` (2022-03-03). That is a relative pitch
    0.19 deg apart, against one calibration file.
  - **Ruled out.**
    * The scene: the disparity term is at most 0.004 px per px.
    * Timing: the correlation with an angular rate of up to 26 deg/s is weak, and the
      implied time offsets disagree in sign.

- **The Hilti data-only decision passes on a second recording, `exp01`, with depth
  judged (development run).**
  - **The choice.** The indoor construction site `exp01_construction_ground_level` was
    chosen before it was scored, because `exp21` is outdoors. The tool and the
    calibration are unchanged.
  - **Result.** The reference passes on roll, pitch, yaw and z (+0.005 ± 0.014 m). The
    known-bad fails on pitch (4.85 deg) and z (+0.245 m).
  - **What it says about `exp21`.** Its −0.1 m depth offset does not repeat here, so it
    belongs to that recording.
  - **Caveats.** The joint stereo fit diverges on `exp01`. The pair's vertical offset
    is +0.33 px here against −0.83 px on `exp21`.

- **The Hilti data-only decision reads its frames as `calibrex check` does, and
  passes on rotation (development run).**
  - **The fix.** `tools/hilti_stereo_falsification.py` said it used the check's frames
    but paired images and scans by their stamps and left the points where they were
    measured. It now does what the check does for each candidate: it pairs each image
    with the scan at the time the candidate's visible points were measured (per-point
    `timestamp`), and turns the points to the image time with the IMU's gyro.
    `--stamp-pairing --no-motion` reproduces the earlier run.
  - **Result on `exp21` (48 frames): `pass`.**
    * The reference passes on roll, pitch and yaw; the known-bad fails on pitch
      (4.95 deg).
    * Stereo depth puts the known-bad 0.250 m beyond the reference. Its std, 0.053 m,
      is just above the 0.05 m gate, so z is not judged.
    * Depth still reads the reference about 0.1 m short, which is unexplained.
  - **Tried and rejected: a disparity scale in the depth estimate**
    (`tools/stereo_depth_scale_pilot.py`).
    * A free scale is not separable from depth on camera-facing surfaces: the std
      grows 3 to 10 times.
    * Removing the joint fit's scale fixes Hilti's reference, but moves KITTI 0005's
      first-50 reference beyond its tolerance. That scale also differs between frame
      selections of one KITTI rig (−0.2% against −1.3%).
    * The estimator is unchanged; see
      [the page](docs/benchmarks/hilti_fisheye_stereo_falsification.md).

- **Fisheye stereo pairs feed the stereo depth checks, and the data-only decision runs
  on Hilti 2022 (development run).**
  - **Rectification.** `calibrex.evaluation.fisheye_stereo` rectifies an equidistant
    (Kannala-Brandt) pair read from a Kalibr camchain onto one pinhole camera.
    `estimate_vertical_offset` measures the rectified pair's leftover row offset from
    the images alone, and `with_right_row_shift` removes it.
  - **Reuse.** `judge_candidate` runs the KITTI decision's per-candidate steps on any
    frames. KITTI's results are unchanged. `tools/hilti_stereo_falsification.py` runs
    the decision on a Hilti bag.
  - **First result on `exp21` (47 frames): `inconclusive`,** superseded by the entry
    above: the reference's z read −0.137 m against a 0.111 m tolerance.

- **The joint stereo fit models the stereo rig's scale and roll.**
  - **The change.** The rig's disparity scale and the roll between its cameras are
    fitted beside its offset (`rig_terms`, recorded as `disparity_scale` and
    `rig_roll_px`). Each iteration's correction is bounded (0.2 m, 2 deg per axis).
  - **Effect on KITTI.** The reference's x readings across drives and frame selections
    now span 8 cm instead of 11.4 cm, three of four within 1.3 cm. x and y stay unjudged.
  - **Ruled out.** Compensating the LiDAR sweep with OXTS motion did not reduce the
    spread (development run).

- **A known-bad that passes with its error unseen makes the KITTI data-only decision
  `inconclusive`, not `fail`.**
  - **The declared axes.** They come from the protocol's declaration of the known-bad (in
    the camera's frame, beyond 0.5 deg or 0.02 m from the declared reference): pitch and
    z. Each decision records them as `known_bad_axes`.
  - **The rule.** A known-bad that passes with none of them judged is `inconclusive`. One
    that passes with any of them judged still `fail`s. The trial's own verdict (what
    `calibrex check` reports) is unchanged.
  - **Effect.** The only row that changes is 0009's first 50 frames: `fail` becomes
    `inconclusive`.

- **KITTI data-only rotation is judged after removing the depth error stereo measures.**
  - **The change.** When stereo depth trusts its reading of the candidate's error along
    the optical axis, the edges run again from the candidate with it removed, and the
    depth is measured again at their new rotation. Rotation is still judged as the
    candidate's error, and the shift is recorded (`edge_start_depth_shift_m`).
  - **Result on 0009.** On the spread frames the known-bad's pitch is now judged and fails
    (control t 1.99 to 2.2).
  - **Result on 0005.** The reference passes on both frame selections; its readings
    barely move (z 0.050 m, yaw 0.50 to 0.40 deg) but fall inside the tolerance, so
    the data-only status is `pass` (was `inconclusive`). The page says the order was
    added for 0009's pitch.
  - **Still failing.** On 0009's first 50 frames the known-bad still passes.

- **Joint six-DoF stereo fit, recorded as a cross-check.**
  - **Method.** `estimate_stereo_alignment` fits translation and a small rotation together
    from stereo depth on planar LiDAR surfaces of any facing (normals from neighbourhood
    PCA). It re-linearises at the corrected transform, with a jackknife per axis and a
    moved-candidate control per translation axis. It is tested on a rendered street with
    house fronts. The facing-surface depth estimate shares its matcher, unchanged.
  - **KITTI.** The data-only trials record it as `stereo_alignment`, and the rendered
    summary lists its readings. `x` and `y` stay unjudged: the reference's x reads from
    -4.6 to +7.3 cm across drives and frame selections, against per-run jackknife stds of
    1 to 3 cm, and y is untrusted on three of four runs.

- **Fixed: KITTI camera-LiDAR pairs after a missing scan loaded the wrong scan.**
  - **The bug.** KITTI raw streams can skip frames while `timestamps.txt` keeps a blank
    line for each; drive 0009 has no scans 177-180. `find_camera_lidar_pairs` took a scan's
    timestamp from its line but its file from its position in the directory, so every pair
    after the gap loaded the scan four frames (0.4 s) later. The LiDAR-OXTS sampling had
    the same lookup.
  - **The fix.** Files are now taken by the frame number in their name, as the drive
    loader and the rosbag converter already did. Drives without gaps (0005) are
    unchanged.
  - **The data-only decision.** It also drops pairs more than 60 ms apart, as the
    bag-level check does.
  - **Published results.** The 0009 replication was republished. Every rotation axis of
    the reference is now judged, and the spread decision passes. The known-bad's pitch is
    not judged there (control t = 2.0), and on 0009's first 50 frames it still passes.

- **The KITTI data-only decisions are repeated on drive 0009.**
  - **Why 0009.** It was recorded with the same calibration files (checked by SHA-256),
    so its reference and known-bad candidates are the same transforms.
  - **Artifact and tool.** The artifact gains `data_only_replications` (optional,
    schema-compatible); `tools/publish_kitti_falsification_benchmark.py` gains
    `--replicate`.
  - **Result: the 5 cm belongs to drive 0005.** On 0009 the reference reads under 1 cm
    along the optical axis, against 5 cm on 0005, and the known-bad's 0.25 m fails again.
  - **Result: rotation on 0009.** The edges judge no rotation on its spread frames. On
    its first 50 frames the known-bad passes with its pitch unjudged, a `fail` of the
    data-only decision.
  - The benchmark page and the published test record all of it.

- **The KITTI data-only decision also judges translation along the optical axis.**
  - **Why edges cannot.** Moving the candidate along the optical axis keeps a road point on
    the road and a wall point on its wall, so the shifted cloud still lines up. In a
    development run the edge estimate ran to its search bound, with its 5 cm controls
    undetected.
  - **Stereo depth.** `calibrex.evaluation.stereo_lidar_depth` block-matches LiDAR points
    on camera-facing surfaces between the rectified stereo images. It fits the disparity
    residual as a rig offset plus the candidate's depth error (which fades as `1 / Z^2`),
    with a block jackknife, a moved-candidate control and an occlusion filter. It uses
    only the stereo pair's own calibration.
  - **Artifact.** Each data-only trial records the stereo estimate (`depth`), its `z`
    judgement (`depth_axis`) with the `calibrex check` rule, and
    `unchecked_translation_axes`. All fields are optional and schema-compatible.
  - **Result.** The known-bad fails on its 0.25 m (0.26 to 0.28 m against 0.035 to
    0.082 m) as well as its 5 deg, on both frame selections. The reference is not
    passed: on the spread frames stereo depth puts it 0.050 m along the optical axis
    against a 0.050 m tolerance (`warn`). The data-only status is therefore
    `inconclusive` (it was `pass` with rotation alone). The benchmark page says which
    choices were made after seeing results.

- **The KITTI falsification is also decided from the images and scans alone.**
  - **Method.** `calibrex.evaluation.kitti_edge_falsification` starts the camera-LiDAR
    edge alignment (block jackknife, held-out known-bad controls) at each candidate and
    judges it with the per-axis rule of `calibrex check`. It passes when the reference
    passes and the known-bad fails.
  - **Artifact.** `data_only_status` and `data_only` (optional, schema-compatible) carry
    one decision on 50 frames spread over the drive and one on the protocol's first 50.
    The protocol's own status is unchanged.
  - **Result.** Spread frames: the reference passes (within 0.1 deg) and the known-bad
    fails on its 5 deg turn (pitch 5.0 against 0.5 deg). The protocol's first 50
    frames: the reference sits at its yaw tolerance (`warn`), so that row is
    inconclusive. Translation is not judged. The page says the selection was chosen
    after both were run.

- **KITTI camera-LiDAR falsification published as a maintained artifact.**
  - **Published files.** `docs/assets/kitti-camera-lidar-falsification.json` (schema-valid) and
    its rendered summary, generated by `tools/publish_kitti_falsification_benchmark.py` on
    the official drive 0005 (50 frame pairs).
  - **CI test.** `tests/integration/test_kitti_falsification_published.py` checks the
    committed files on every CI run.
  - **New per-trial fields.** Each trial now records its policy gates, its headline metrics
    and its LiDAR-camera evidence checks; trial file paths are relative to the run.
  - **Provenance.** The git commit is read at the start of the run.
  - **Result.** The reference passes and the declared known-bad (+5 deg yaw, +0.25 m)
    fails. The known-bad is rejected only by its comparison with KITTI's own calibration;
    every check of the images and scans passes it. The benchmark page says so.

- **VLS-128 packets are decoded.** `velodyne_msgs/VelodyneScan` from a VLS-128 / Alpha Prime
  (product id 0xA1) is decoded in single-return mode (strongest or last). Like an HDL-64E it
  needs the unit's calibration (`db.xml` or ROS YAML).
  - **Decoding.** The four laser banks of a firing sequence are read, along with the firing
    timing (2.89 us cycle, firmware 5.2.3.0 and later). The azimuth advances inside a sequence
    with LidarView's 0.01 deg rounding.
  - **Checked against LidarView's 2019 `HDL_128` reference.** The channel order is read back
    from frame 0, and frames 1 and 2 match exactly (median 0.000 mm). At the earlier
    firmware's 2.666 us cycle, every point time matches up to one constant.
  - **What is not tested.** That reference used an unpublished calibration, so the laser table
    is not tested by it. `Alpha_Prime.xml` as published gives this recording flatter
    surfaces than the 2019 order does.
  - **Calibration files.** `load_velodyne_calibration` reads 128-laser files, including
    LidarView's `Alpha_Prime.xml`, which repeats its XML declaration and spells
    `horizOffsetCorection`.
  - **Data.** `lidarview_velodyne` downloads the `HDL_128` recording and `Alpha_Prime.xml`.
    VLS-128 dual return stays refused by name.

- **Documented: the camera-LiDAR known-bad control near its threshold.** Doubling the frames,
  8 or 12 blocks, and a rank test were each tried on the KITTI pairings where an axis went
  unjudged. In each case a held-out block prefers the turned fit, so the data, not the rule,
  are the limit. Twelve blocks of 96 frames would judge one more axis at about four times the
  jackknife cost. The rule and the defaults are unchanged.

- **Camera-LiDAR rolling sweep evaluated on a handheld recording.** Hilti 2022 exp21 (first
  6 GiB, the PandarXT-32 cloud with per-point time, the Alphasense gyro picked automatically):
  - **Reference.** Moving each point to the image time raises the edge-alignment objective at the
    reference from 0.360 to 0.387. About 6 % comes from the motion itself and 2 % from per-point
    timing.
  - **Perturbations.** All six rotation errors are flagged (five as recorded: roll +3 deg was
    inconclusive). Yaw +1 deg moved from fail to warn because the yaw std grew.
  - **New tool.** `tools/trim_partial_rosbag1.py` cuts a range-downloaded ROS 1 bag after its
    last complete record.

- **Camera-LiDAR check moves LiDAR points to the image time.**

  On a moving rig the LiDAR has turned and moved between a point's measurement and the image.
  `calibrex check --pairs camera-lidar` now moves every point to the image time with the rig's
  velocity.
  - **Source.** An odometry or twist topic, else an IMU (rotation only), whose frame is
    connected to the LiDAR in the frame tree. Each point is moved by its own time when the
    cloud has a per-point time field.
  - **Off switch and record.** `--camera-lidar-motion none` keeps scans as recorded (recorded in
    the run options). The edge evidence gains an optional `motion_compensation` block.
  - **New tool.** `tools/camera_lidar_motion_stress.py` pairs every scan with the image one
    frame away to emulate an unsynchronized camera.

  **Results.**
  - Synchronized KITTI: 0005 now flags all nine rotation errors (yaw +1 deg moved from pass to
    warn, yaw tolerance 1.35 to 0.5 deg) and 0009 pitch +1 deg moved from warn to fail. The
    references still pass; AIST Livox is unchanged (no velocity topic).
  - Emulated 0.1 s pairings: 13 of 16 rotation errors flagged (12 as recorded, which never
    judged pitch). On 0005 with the earlier image, yaw went unjudged and yaw +1 and +3 deg
    passed; the benchmark doc gives every case.

- **Camera-LiDAR check names an image in the camera body frame.**

  When most frames of `calibrex check --pairs camera-lidar` put no LiDAR edge in the image, the
  frames are read once more as if the image frame were the camera's REP 103 body frame
  (x forward) instead of its optical frame. If that makes them usable, the `inconclusive`
  reason says so and names the fix: an optical child frame in a `slac.check_frames` file and
  `--frame-map TOPIC=FRAME`. On KITTI 0005 with the camera frame replaced by its body frame the
  reason names it (16 of 16 frames), and the named fix brings the check back to `pass`. Nothing
  is corrected automatically.

- **Camera-LiDAR check: short recordings use their frame budget.** A recording shorter than 48
  scans 1 s apart (2.5 s with `--max-duration-s 120`) now spreads up to 48 scans, at least 0.25 s
  apart, over its length.
  - **When it applies.** Only when the view changes: the median mean absolute difference of
    consecutive images must reach 0.05 of full scale. Static recordings repeat one view and keep
    the regular selection.
  - **What stays the same.** Long recordings get exactly the frames they got before. The evidence
    notes say which selection was used.
  - **Options.** `EdgeAlignmentOptions.short_recording_spacing_s` (0.25) and
    `short_recording_min_view_change` (0.05). `load_camera_lidar_frames` gains the matching
    arguments and a `report`.

  **Results.**
  - KITTI 0005 goes from 16 to 48 frames. Yaw +5 deg is now flagged (`fail`, 4.9 / 1.14 deg),
    and the reference passes with roll, pitch and yaw judged.
  - All three +5 deg cases the first benchmark left unchecked are now flagged. The verdict rule
    (2 deg control, 0.5 deg std bound, t >= 2) is unchanged.
  - The AIST Livox verdicts are unchanged. The Hilti bags were not re-run.

- **Kalibr lever-arm evidence and a public Kalibr run.**

  `calibrex external-run evaluate-camera-imu` now checks the imported `T_cam_imu` translation
  against the accelerometer when the recording carries camera positions and accelerometer
  samples. These are the new optional `position_m` and `imu_accel` fields of
  `slac.camera_imu_motion_recording/v0.1`.
  - **Comparison.** The camera trajectory's second divided difference over +-0.25 s is
    compared with the accelerometer integrated against the same kernel. A bias and the
    gravity vector are fitted on training windows only.
  - **Controls.** Six signed +-5 cm controls must raise the holdout residual. One that lowers
    it fails the candidate; insensitive controls leave the translation inconclusive.
  - **Output.** The result is the new optional `lever_arm` block of
    `slac.external_camera_imu_evidence/v0.1`. Its gates are new optional threshold fields.
  - **Synthetic fixture.** It gains camera positions, a biased accelerometer in a tilted
    world frame, `--translation-error-m` and `--no-accelerometer`. The truth passes and
    +-5 cm errors on every axis fail.

  New `tools/aprilgrid_camera_imu_recording.py` (OpenCV, outside the core) turns a Kalibr
  AprilGrid recording into such a recording.

  **Public run.** UZH-FPV's Kalibr camchain for the Snapdragon forward camera, fitted on the
  indoor calibration recording, is evaluated on the separately captured outdoor one
  (`tools/download_public_dataset.py uzh_fpv_kalibr_camera_imu`; dataset license not stated,
  data outside the repository).
  - The published translation passes: holdout specific-force RMSE 0.102 m/s^2, 6/6
    controls. Every +-5 cm perturbation fails.
  - Rotation and time are not admissible there, because frame-to-frame AprilGrid pose noise
    gives 0.171 rad/s against the 0.05 budget.
  - The opt-in test is `tests/integration/test_uzh_fpv_kalibr_camera_imu.py`.

  Schemas regenerated; the additions are optional and compatible.
- **Velodyne packets: dual return, HDL-64E, and checks against reference clouds.**
  `calibrex.data.velodyne_packets` now decodes:
  - VLP-16 dual return, dropping a second return identical to the first;
  - the HDL-64E, single and dual return. It needs the sensor's own calibration
    (`load_velodyne_calibration`: Velodyne `db.xml` or ROS `velodyne_pointcloud` YAML), passed
    with `--calibration` to `tools/velodyne_scan_to_pointcloud2.py`, and the conversion summary
    records its digest.

  The VLP-32C decoder applies the head's turn between laser pairs within a block. New public helpers
  are `velodyne_packet_format` and `decode_velodyne_packet` (per-laser ring, return and time).

  `tools/validate_velodyne_decode.py --pcap X.pcap --reference X_n.vtp` compares the decoding with
  Kitware's Apache-2.0 LidarView test recordings, fetched by
  `tools/download_public_dataset.py lidarview_velodyne` (pinned commit, SHA-256 checked). Median
  point distances are 0.17 mm (VLP-16 dual), 0.05 mm (VLP-16 and VLP-32C single; 1.2 mm before
  the intra-block azimuth step) and 0.000 mm (HDL-64E single and dual). Per-point times agree to
  0.2 to 0.35 us. The opt-in test is `tests/integration/test_velodyne_lidarview_reference.py`.

  **Behaviour change:** product ids 0x21 (HDL-32E) and 0x24 (VLP-16 Hi-Res) were decoded as a
  VLP-16 and are now refused, as are VLP-32A/B (0x23; an 11 mm median miss with VLP-32C
  constants), VLS-128, Velarray and VLP-32C dual return. `calibrex check` names the packet format
  of a skipped `VelodyneScan` topic. No schema change.
- **Planar-board line+plane in the CLI.** The `native_planar_board` backend runs a line+plane row
  (Zhou et al.) next to the plane, point+plane and Horn rows, on the same seeded capture split. A
  new adapter, `calibrex.solvers.acfr_board_edges`, turns ACFR's camera and LiDAR board corners
  (rows 2-5, 8-11) into four boundary lines per capture. It orders each corner loop about its
  oriented board normal, picks the LiDAR labeling (the board is symmetric under a 180° turn) by
  edge-direction agreement under the train-split plane-only rotation, and rejects pairings whose
  edge lengths differ by over 15 %. Every step is recorded per capture. The line+plane solver
  gained twelve held-out ±5 cm / ±5° controls (`LinePlaneProbe`). On ACFR's 40 VLP-16 captures, all
  match (6 symmetric) and the row passes its default gates: held-out boundary distance 1.39 cm,
  direction 1.51°, 12/12 controls. Keeping the source row order instead gives 37 cm. There are
  nine new `line_plane_*` metrics and the opt-in test `tests/integration/test_acfr_line_plane.py`.
  No schema change.
- **Camera-LiDAR check: wider start and solid-state LiDAR.** The edge-alignment rotation search
  also starts from the per-axis maxima of the objective profile (+-8 deg) and keeps that start only
  when more rotation DoFs pass their held-out control and std bound there (on the Hilti exp07
  corridor a plain "higher objective" rule picked a ridge and lost the judged roll). KITTI 0005
  pitch +5 deg (was `pass`, pitch unchecked) and KITTI 0009 pitch +5 deg (was `inconclusive`) now
  `fail` at 4.95 / 0.5 deg; the other KITTI perturbations and the unmodified references on KITTI
  0005, 0009 and Hilti exp21, exp07 read as before, and KITTI 0005 yaw +5 deg stays unchecked
  (jackknife std 0.52 deg over the 0.5 deg bound). Clouds without beam structure (Livox-style
  non-repetitive scans) now get near-side depth edges among angular neighbours, with a jump that
  must reach 10 % of the range. On the public AIST Livox Avia dataset (Zenodo 7779880, static) the
  check judges all three rotation axes on two of five recordings where it previously dropped every
  frame. New `tools/restamp_rosbag2_headers.py` writes the bag receive time into header stamps for
  static recordings whose sensors stamp on separate clocks; `examples/public_datasets/
  aist_lidar_camera_livox/` holds the reference candidate. The verdict rule (2 deg control,
  0.5 deg std bound, t >= 2) is unchanged. No schema change.
- **Calibration CI decisions recorded in the lifecycle registry.** New `calibrex lifecycle
  record-ci <calibration-ci.json>` (`calibrex.calibration_ci_lifecycle`, artifact
  `slac.calibration_ci_lifecycle/v0.1`) copies the CI decision, candidate result, CI assessment
  and CI policy into a content-addressed `ci/<sha256>/` snapshot in the registry (written once;
  differing bytes are refused) and evaluates the candidate with the decision as evidence: PASS with
  PASS promotion and smoke evidence is promoted with `--promote`, INCONCLUSIVE/WARN is held and
  FAIL is rejected without touching the incumbent, and `--rollback-on-fail` rolls back a promoted
  incumbent that a later decision fails, with the decision bound to the rollback event
  (`rollback_lifecycle` gained an optional `evidence` reference). A candidate changed after the
  decision is refused, a decision cannot be recorded twice, and the registry is verified after
  every path. Integration test on real candidates (KITTI evidence demo PASS, precomputed example
  INCONCLUSIVE, the KITTI candidate under a 90 % known-bad policy FAIL); example workflow
  `examples/ci/calibration-ci-lifecycle.yml`.
- **Declared LiDAR capture-time reference in online replay (ADR 0008 Pillar 3).** New
  `sensors.<lidar>.capture_time_reference` (`scan_start` | `scan_midpoint` | `scan_end`) with
  `scan_period_s` declares where a message stamp sits in its sweep. Motion-compensated
  rosbag1/rosbag2 replay places a sensor that is not deskewed per point at its mid-sweep capture
  time (stamp + period / 2 for `scan_start`, - period / 2 for `scan_end`); per-point offsets, when
  used, already carry the convention and no shift applies. Provenance records each declared
  reference with `applied_shift_s` and `basis`; other dataset types refuse the field. Synthetic
  shared-clock acceptance: a rig whose source stamps at the sweep start and whose target stamps at
  the sweep end (60 ms gap) reads an anchored offset of -59 ms undeclared and +0.1 ms declared, and
  an injected +50 ms moves the declared estimate by -50.0 ms. TIERS Indoor02 re-report (new example
  configs `online_selftest_motion_temporal_anchored_declared*` and
  `online_kissicp_temporal_anchored_declared`): the anchored selftest baseline reads -19.2 ms
  undeclared and +18.9 ms declared, injection differentials -46.4 / -35.6 ms, so the real-data
  condition is not met. A self-pair cannot observe a stamp convention, so the earlier reading of
  its -25 ms baseline as VLP-16 sweep-end semantics is withdrawn; the Velodyne-to-Ouster pair stays
  degenerate. Additive config schema change (`schemas/config.schema.json`).
- **`calibrex imu-lidar joint` on TIERS Indoor02: INCONCLUSIVE; gravity-magnitude prior and
  opt-in IMU low-pass.** The real-data run (Ouster OS1 points and its 100 Hz IMU, 30 s odometry
  segment) reads INCONCLUSIVE without retuned gates. An 18 Hz roll/pitch chassis vibration
  dominates the IMU (gyro 0.19 rad/s RMS on x/y) while the motion below 2 Hz is almost pure yaw, so
  no rotation, gyro-bias or lever-arm control is detected, and without tilt gravity and the vertical
  accelerometer bias collapsed (gravity -2.0, bias 7.8 m/s^2, std 15.9). The B-spline fit now takes
  an optional prior on the gravity magnitude (`BSplineLidarImuProblem.gravity_magnitude_m_s2`),
  which the bag front end sets to 9.80665 m/s^2 with sigma 0.03; on Indoor02 gravity reads
  -9.805 m/s^2. New opt-in `--imu-lowpass-hz` (`LidarImuBagOptions.imu_lowpass_hz`) low-passes the
  IMU with a zero-phase Butterworth filter and resamples it at twice the cutoff before the fit,
  widening the knots to at least 3 / cutoff (closer knots fit the filtered noise: held-out RMS
  near 3). `SyntheticLidarImuBagSpec` can inject a roll/pitch vibration of the rig: a 12 s bag
  with 18 Hz, 0.25 rad/s vibration reads INCONCLUSIVE unfiltered (lever-arm error 15 cm) and, at
  10 Hz, detects all 32 controls with rotation error 0.055 deg (WARN, rounds not converged). On
  Indoor02 the filter cuts the IMU noise from 0.154 to 0.038 rad/s, but the roll/pitch of the
  mounting stays at 0.52 deg formal std, the yaw is unobservable (5.5 deg) and the run stays
  INCONCLUSIVE. Artifacts: `docs/assets/tiers_lidar_imu_joint/`. Options are recorded in the
  artifact's `options`; no schema change.
- **Fix: per-point time offsets under a since-boot header clock.** `classify_point_time` called
  point times "absolute" when their median lay within 1000 s (or 1e12 ns) of the header stamp,
  so an Ouster OS1 whose headers run on its since-boot clock (about 750 s after boot in TIERS
  Indoor02) had its 0-0.1 s offsets read as times 750 s before the header, breaking deskew and
  per-point timing. Absolute times must now lie within 5 s of the header. `calibrex imu-lidar
  joint` also decodes the bag once (one `ScanStore` for the angular-rate passes, the odometry
  segment and the map rounds). No schema change.
- **`calibrex imu-lidar joint`: joint LiDAR-IMU calibration of a recorded bag.** Runs the cubic
  B-spline fit of `calibrex.core.continuous_time_bspline_fit` on a bag
  (`calibrex.evaluation.lidar_imu_bag_calibration`): the angular-rate estimate seeds the rotation,
  clock offset and gyro bias; gyro-deskewed odometry over the longest reliable segment seeds the
  spline; map rounds build a plane map from the placed scans (voxel centroids, planar kNN
  normals), associate per-point-timed returns and refit the IMU rotation, gyro bias, lever arm,
  clock offset, accelerometer bias and gravity, re-estimating the gyro, accelerometer and plane
  noise from the residuals; the first round holds the rotation and clock offset at the angular-rate
  estimate. Every third IMU sample is held out and scores 32 signed controls (Delta chi2 >= 9).
  New artifact `slac.lidar_imu_bag_calibration/v0.1`: `T_lidar_imu`, clock offset, per-block
  estimate, formal std, last round change and verdict, the angular-rate estimate and the
  difference from it, round trace, noise, holdout, controls, separability, PASS / WARN / FAIL /
  INCONCLUSIVE and provenance with the bag digest. New `calibrex.data.synthetic_lidar_imu_bag`
  writes a rosbag2 of a 16-beam spinning LiDAR (per-point `offset_time`) and a 200 Hz IMU in a
  room with a known calibration. Synthetic results: a 12 s bag passes with rotation error
  0.025 deg, lever arm within about 3 mm, clock offset within 0.05 ms and the injected noise recovered;
  an 8 s bag stops after four rounds at 0.13 deg and reads WARN (not converged). The formal std
  holds the plane map fixed and understates the error (about 3 sigma on the 12 s bag). The B-spline
  fitter now takes the position-control-point Jacobian analytically (positions enter linearly)
  and skips calibration blocks a residual family does not depend on, about 2x faster with the
  same results. The TIERS Indoor02 run is recorded in the entry above.
- **Fix: `calibrex init --template` works from the installed wheel.** The sensor templates lived
  only in `examples/sensor_templates`, so outside a repository checkout the quickstart's second
  step failed with "sensor templates are unavailable". The wheel now ships a copy under
  `calibrex/resources/sensor_templates` (a unit test keeps it byte-identical to the examples), and
  `tools/local_release_smoke.py` runs `init --template` from the clean wheel. The quickstart in
  `docs/tutorials/your_own_data.md` and the Hilti camera-IMU page installed `calibrex` from PyPI,
  where it is not published; they now use the GitHub Release wheel. No schema change.
- **Optional CUDA backend for the Borer depth-to-depth six-DoF search.**
  `calibrex camera-lidar benchmark-six-dof --projection-backend cuda` (and
  `tools/run_borer_six_dof_chunk.py`) moves LiDAR projection, nearest-range visibility and
  histogram counting to the GPU through CuPy (new extra `calibrex[cuda]`, `cupy-cuda12x`); entropy,
  MI and the optimizer stay on the original NumPy definitions. Pinhole, double-sphere and MEI
  cameras; FP64 kernels with fused multiply-add disabled; `--resume` checks the full backend
  identity; one worker per GPU. `calibrex camera-lidar estimate-six-dof` (#130) runs one
  estimation from the problem's declared prior on any backend, with optional `--holdout-frame-id`
  frames, and saves a standard `slac.result/v0.1` result. The default stays `numpy`, and `check` /
  `estimate` / `drift` do not expose the backend. Real data: on KITTI raw 0018 the converged frozen-protocol trial is
  exactly equal between NumPy and CUDA (325 evaluations, every candidate record), and the six-DoF
  search is 15.2x faster on KITTI raw 0018 and 11.3x on KITTI-360 0002 (CUDA; schema-valid
  timing reports under `docs/assets/gpu_acceleration/`,
  [tutorial](docs/tutorials/gpu_acceleration.md)). No schema change.
- **`calibrex check` / `estimate` / `drift` read ROS 1 `.bag` files and every MCAP chunk
  compression directly.** New `calibrex.data.bag_formats` (format detection, ROS 1 index reader:
  topics/types/counts without a scan, chunks without the requested topics skipped, unindexed bags
  scanned) and `calibrex.data.ros1_cdr` (a generic ROS 1 wire format to CDR transcoder driven by
  the connection's `message_definition`; numpy-vectorised for record arrays such as Livox points).
  The existing reader functions in `calibrex.data.rosbag2` dispatch on the detected format, so no
  estimator changed. Real data: byte-identical payloads against rosbag2/MCAP conversions of the
  same bags (NTU VIRAL, an Autoware-style recording in ROS 1 none/lz4/bz2 versus db3, MCAP,
  message-zstd and file-zstd, Aqua beach pond bag versus MCAP). Fixes: MCAP `lz4` chunks are LZ4
  *frames* in real files (the reader only accepted raw blocks), `zstd` chunks without a content
  size, and a rosbag2 file-compressed `.mcap.zstd` is now streamed (`.db3.zstd` gets a clear
  error instead of "file is not a database"). No schema change.
- **`calibrex check` on the Autoware sample bag: raw Velodyne packets, VelocityReport, motion
  explanation.** New ROS-independent decoder `calibrex.data.velodyne_packets` for
  `velodyne_msgs/msg/VelodyneScan` (VLP-16 and VLP-32C single return, per-point firing
  time) and `tools/velodyne_scan_to_pointcloud2.py` (`calibrex.data.rosbag2_velodyne`), which
  writes a derived bag with per-sensor clouds in the sensor frames; `VelodyneScan` topics are
  planned as an ignored `lidar` with that hint. Autoware `VelocityReport`
  (`autoware_auto_vehicle_msgs`, `autoware_vehicle_msgs`) is decoded and classified as a wheel
  twist topic. A `no_judgeable_axes` `imu-lidar`/`camera-imu` reason now ends with "recording too
  short or too static: N s with integrated IMU rotation ...; need ..." computed from the
  recording's gyro. Real data: all-sensors-bag1 (36.5 s, straight 97 m drive, 1.5 deg total yaw)
  gives real `lidar-lidar` verdicts on the converted bag (front/left and front/right `pass`;
  +1/+3 deg and +5 cm perturbations `fail`), while the IMU and GNSS pairs stay `inconclusive`
  with the exact reason. The decoder is verified against the bag's concatenated cloud
  (`tools/validate_velodyne_decode.py`: VLP-16 median 0.03 cm, VLP-32C 1.8 to 3.1 cm, Autoware
  x-forward axes by default; dual return and other models unverified); `VelocityReport` is
  verified on the 873 messages of the Autoware `sample-rosbag`. No schema change (reason text
  only).
- **Browser check page verified on real bags; `--topic-kind` and `--camera` in the page.** The
  Pyodide run was compared with `calibrex check` on real data with the same cap: Koide
  IMU-LiDAR (4.4 GB bag), NTU VIRAL `tnp_01` LiDAR-LiDAR (22 GB bag, identical), RTK-SLAM
  IMU-LiDAR / GNSS-LiDAR / GNSS-IMU, Hilti exp21 camera-IMU / camera-focal and KITTI
  LiDAR-wheel odometry: same verdicts, numbers equal to 1e-6 or better except the camera pairs
  (OpenCV 4.10 against 4.14, estimates within one to two sigma). New Topic kinds box and Camera
  field on the page (`topic_kind`, `camera` in the request). Fix: non-finite floats (an
  unobservable `rate_ratio_std`) made the camera-focal reply invalid for `JSON.parse`; they are
  `null` now. `tools/check_browser_check_page.mjs` gains `--topic-kind`, `--camera` and prints
  the run progress. The feasibility table in the tutorial has the numbers. No schema change.
- **Faster first (uncached) runs, identical results.** LiDAR odometry computes target normals
  only for the points a registration hits, the gyro tables are built once per IMU series, the
  IMU CDR decode is one unpack per message, and several small numpy reductions in the voxel
  filter and the registration loop are replaced by exactly equivalent forms. CPU time on real
  bags drops by about 20 % (KITTI lidar-vehicle, RTK-SLAM gnss-lidar), 25 % (RTK-SLAM imu-lidar)
  and 50 % (Koide rigid-scan imu-lidar); every artifact is bit-identical
  (`tools/compare_check_artifacts.py`). No schema change.
- **`camera-lidar` in `calibrex check`, `estimate` and `drift`.** The pair that was missing from
  the check: targetless edge alignment (the Levinson-Thrun objective, image edges against LiDAR
  near-side depth discontinuities, re-implemented natively) pooled over up to 48 frames and
  maximised from the candidate, with a leave-one-block-out jackknife std and a held-out known-bad
  control per axis (2 deg, both directions, t >= 2); the usual verdict rule applies. **Only the
  rotation is judged**: translation is always `unchecked` (parallax resolves it too weakly; a 5 cm
  error is not detected). Intrinsics come from a `CameraInfo` or a Kalibr camchain (like
  `camera-imu`), no OpenCV; `--camera` selects the camera; the estimate is cached under a key that
  includes the candidate; `calibrex estimate` needs a rough `--tf` prior (like `lidar-lidar`);
  `calibrex drift` includes it, and now re-expresses near-half-turn rotation vectors so an
  optical-to-LiDAR rotation does not read as a 254 deg change. New evidence artifact
  `slac.camera_lidar_edge/v0.1` (`edge_alignment`), registered as `camera-lidar-edge`;
  `slac.calibration_check`, `slac.bag_estimate` and `slac.calibration_drift` gain the
  `camera-lidar` pair name (additive). `calibrex convert kitti-raw --camera image_02` also writes
  the rectified images, `CameraInfo` and the `imu_link` to camera tf, so the vendor calibration can
  be checked. Real data (Hilti 2022 `cam0` + PandarXT-32, KITTI development drives 0005 and 0009;
  [benchmark](docs/benchmarks/camera_lidar_check.md)): the reference calibration passes on all 8
  recordings (judged axes only), 23 of 27 rotation errors of 1, 3 and 5 deg are flagged, the rest
  `inconclusive` or `pass` with the axis unchecked; first-run time 20-100 s. Development evidence,
  no leaderboard claim.
- **C2 cubic B-spline trajectory and a joint LiDAR-IMU fit on it.** New
  `calibrex.core.continuous_time_bspline`: a uniform cumulative cubic B-spline on SO(3) x R^3 with
  vectorized evaluation of pose, body angular velocity and acceleration (Sommer et al. recursion)
  and world linear velocity and acceleration; derivatives are checked against finite differences
  and continuity across knots. New `calibrex.core.continuous_time_bspline_fit` fits the control
  points together with the IMU rotation, gyro bias, lever arm, clock offset, accelerometer bias and
  gravity from per-return LiDAR point-to-plane residuals and direct gyro and accelerometer factors
  (whitened, Levenberg--Marquardt, control-point Jacobians by vectorized central differences,
  marginal covariance by Schur complement). `calibrex trajectory recover-lidar-imu-joint
  --trajectory cubic_bspline` runs the joint recovery against a smooth continuous truth that the
  spline can only approximate, with 1000 LiDAR returns/s and 100 Hz IMU, every third IMU sample held
  out: on seeds 20261010, 1 and 2 it passes with trajectory error under 1 cm and 0.3 deg, rotation
  error 0.01-0.03 deg, clock offset within 0.25 ms, lever arm within 6 mm, holdout RMSE at the noise
  level, every block within 2.6 sigma and every control detected (Delta chi2 >= 448). The
  screw-linear runner is unchanged. No real-data front end yet.
- **Joint continuous-time LiDAR-IMU recovery (synthetic), with the IMU mounting rotation.** The
  sparse knot-path solver gains `R_body_imu` (`estimate_imu_rotation`, right-perturbation analytic
  Jacobians for gyro pre-integration and specific force, checked against finite differences) and
  reports the marginal covariance of the calibration blocks with the knots marginalized
  (`calibration_covariance`, `calibration_correlation`). New
  `calibrex trajectory recover-lidar-imu-joint` estimates the knot path from LiDAR point-to-plane
  returns (no truth pose gauges) together with the IMU rotation, gyro bias, lever arm, clock offset,
  accelerometer bias and gravity in one fit, holds out every third gyro window and accelerometer
  sample, runs 32 signed per-axis known-bad controls (whitened holdout chi-square, Delta chi2 >= 9)
  and reports the correlation of every block pair (`slac.continuous_time_lidar_imu_joint/v0.1`).
  On seeds 20261010, 1 and 2 the fit starts 4.05 deg from the true mounting rotation and recovers
  it to 0.05-0.10 deg; every block is within 4 sigma of truth and within the budget of its
  single-parameter `recover-imu-*` runner, and every control is detected. The
  strongest couplings are accelerometer bias with gravity (correlation 0.89, just under the 0.9
  entanglement flag) and lever arm with accelerometer bias (0.77). Synthetic only:
  the screw-linear knot path has piecewise-constant velocity, so its acceleration sits at the knots
  and the clock offset is observed only by gyro windows that straddle a knot; a real capture needs
  a smoother trajectory model first. The existing `recover-*` artifacts are numerically unchanged.
- **Docs: one workflow, estimate -> check -> drift.** New tutorial
  `docs/tutorials/workflow.md` (first in Get started) with real, abridged outputs from
  `calibrex estimate`, `calibrex check --tf frames.yaml` and `calibrex drift` on Koide
  `indoor_easy_01`/`02` (plus a KITTI development-drive set for a ground vehicle), the browser
  page, the translation-observability hints and the `calibrex --help` grouping. The README and
  the landing page now open with the workflow. New `docs/assets/calibrex-workflow.gif`
  (`tools/workflow_gif.py`, from the digest-bound transcript
  `docs/assets/calibrex_workflow/transcript.json`; registered in `readme-data-gifs.json`) and a
  screenshot of the estimate HTML report. Stale statements removed (check "no HTML report",
  browser page "only plans"). Docs and tools only; no schema change.
- **`calibrex drift` compares clock offsets.** Each pair's estimated time offset (row `dt`, ms) is
  tested across bags like an axis (pairwise z with a floor + chi-square) and enters the verdict,
  the attribution, the text and the HTML report; floors 1 ms for `camera-imu`, 2 ms otherwise
  (`--time-offset-floor-ms`), only offsets marked `estimated`, `lidar-wheel_odometry` never.
  New `tools/shift_stamps_in_bag.py` shifts the header stamps of a topic by a known offset as a
  known-bad control. Real data: no false alarm on Hilti camera-IMU (4 bags) or Koide IMU-LiDAR
  (2 bags); a +1 ms IMU shift is detected and attributed on camera-IMU, +5 ms on IMU-LiDAR.
  `slac.calibration_drift/v0.1` (unreleased) gains optional fields only.
- **`calibrex estimate --html FILE`** (and `calibrex render DIR/bag_estimate.json --format html`):
  a self-contained HTML report of a `slac.bag_estimate/v0.1` artifact in the style of the check
  report (light/dark, phone width): per-pair axes with value, 1 sigma on a log-scale bar and
  observability status (non-observed axes greyed, "NOT MEASURED"), exported/omitted frame tree,
  export digests, copyable `calibrex check --tf` and `static_transform_publisher` commands. No
  schema change.
- **Run `calibrex check` and `calibrex estimate` in the browser.** The bag check page
  (`app/check.html`) now runs the pair estimators in the Pyodide worker after the plan: pick
  the pairs, a duration cap (default 60 s) and a mode, watch per-pair and per-scan progress
  (`calibrex.check.browser.EventProgress`, a `CheckProgress` that posts JSON events), and get
  the verdict table, the `--html` report, the `slac.calibration_check` JSON (or the
  `slac.bag_estimate` JSON and `frames.yaml`) to download. New Python entry point
  `calibrex.check.browser.run_request_json`. The page reads files through WORKERFS with a
  1 MiB read-ahead (3x faster than slice-per-page). Verified on KITTI `k0015` in headless
  Chrome against the CLI: same verdicts, numbers within 1e-5. Feasibility per pair is in the
  tutorial. No schema change.
- **Translation observability: why a lever-arm axis is unobservable, and what would fix it.**
  The accelerometer (imu-lidar) and GNSS antenna (gnss-lidar) lever arms are seen only through
  the rotation between paired poses, `(R_j - R_i) l`, so an axis is observable only when the
  platform rotates about the other two. Each estimator now derives, per translation axis, the
  data-only std from the information matrix, the rotation the recording supplies about each
  sensor axis, the share of that information that survives the nuisance parameters, the
  recording needed to reach the bound (`T (std / bound)^2`, same motion) and, when no amount of
  this motion would, which rotation is missing and how long a 30 deg/s reference motion would
  take. `calibrex check` and `calibrex estimate` print it in `next steps`, for example
  `gnss-lidar lever arm z: needs rotation about the sensor x or y axis ... Model estimate: about
  4 min of it at >= 30 deg/s would reach the 1 cm bound`. Additive schema change only: an
  optional `excitation` object on `slac.imu_lidar_translation` axes, `slac.gnss_lidar_lever_arm`
  DoFs, `slac.calibration_check` `unchecked_axes` and `slac.bag_estimate` axes. Predictions are
  validated against empirical stds on RTK-SLAM and Koide recordings: the analytic std is
  optimistic by 2 to 6.5 times, the extrapolated duration is good to about 3 times with listed
  failures (`docs/concepts/translation_observability.md`,
  `tools/validate_translation_observability.py`).
- **`calibrex drift`: did the rig's calibration change between recordings?** `calibrex drift
  <bag1> <bag2> [<bag3> ...] --output DIR [--html FILE]` estimates every bag with the
  `calibrex estimate` machinery (same flags, estimator cache; per-bag `bag_estimate.json` under
  `DIR/<bag-name>/`) and tests every axis that the data observed in at least two bags: pairwise
  differences against `max(sigma_k * combined std, floor)` (rotation 0.5 deg, rigid-scan
  rotation 1.5 deg, translation 2 cm, as in `check`), a chi-square homogeneity test, and, for
  three or more bags, the bag(s) whose removal restores consistency. Verdict per pair `stable` /
  `drift` / `inconclusive`, overall the worst; `--fail-on drift|inconclusive|never`. New schema
  `slac.calibration_drift/v0.1` (`calibration-drift`, `schemas/calibration_drift.schema.json`).
  Also `tools/rotate_imu_in_bag.py` / `calibrex.data.rosbag2_imu_rotate`, which writes a copy of
  a bag with its IMU "remounted" by a known rotation (the known-bad control of the drift
  evaluation). Results: `docs/benchmarks/drift_real_data.md`. Existing schemas unchanged.
- **`calibrex estimate` real-data validation** (KITTI vehicle pairs, RTK-SLAM GNSS pairs; see
  `docs/benchmarks/estimate_real_data.md`). Two fixes: the exported `topic_frames` now include
  the export root's topics (an IMU-rooted export lost `/imu -> imu`, so `check --tf frames.yaml`
  skipped `imu-lidar` and `gnss-imu` as `frame_not_in_tree`), and the first progress line of
  `estimate` no longer shows the machine's uptime as elapsed time. No schema change.
- **`calibrex estimate`: a calibration for a bag that has none.** `calibrex estimate <bag>
  --output DIR` runs the check machinery (topic roles, planner, native estimators; same
  `--frame-map`, `--topic-kind`, `--vehicle-frame`, `--pairs`, `--max-duration-s`, cache flags)
  without a candidate and keeps the estimates. New schema `slac.bag_estimate/v0.1`
  (`bag-estimate`, `schemas/bag_estimate.schema.json`): per pair the transform, each axis with
  its std and observability (`observed`, `unobservable`, `control_not_detected`, `no_estimate`,
  `not_estimated`), the time offset, estimator settings, evidence, bag digest and provenance,
  plus the exported and omitted frames. Exports in DIR: `frames.yaml` (`slac.check_frames`,
  loads with `calibrex check --tf`), `static_transforms.sh` and `static_transforms.launch.yaml`
  (ROS 2 `static_transform_publisher`), `joints.urdf.xml`, and `camchain-imucam.yaml` when `--tf`
  gave a Kalibr camchain. A frame whose transform has an axis the data did not observe is
  written only when a `--tf` prior supplies it (the YAML says `NOT MEASURED` per frame),
  otherwise it is omitted and listed in `next steps`. lidar-lidar needs a `--tf` prior to start
  from and is skipped with a hint without one; camera-focal (an intrinsics check) is not
  estimated. `slac.calibration_check/v0.1` and `slac.check_frames/v0.1` are unchanged;
  `build_calibration_check` now shares `classify_bag_topics` with the new command.
- **`calibrex check` says what to do next.** The text output ends with a deduplicated
  `next steps:` block (a hint per skip reason code and unmapped topic: `--tf`, `--frame-map`,
  `--vehicle-frame`, `--topic-kind`, expected message types), and
  `--write-frames-template FILE` writes a starter `slac.check_frames` YAML pre-filled with the
  bag's sensor frames. The template carries `schema_version: slac.check_frames_template/v0.1`
  and TODO placeholders; `--tf` refuses it until it is filled in and the version is changed to
  `slac.check_frames/v0.1`. Hints are text-only; the artifact schema is unchanged.
- **`calibrex check` progress**: a live report on stderr with the pair (`pair i/N`), the stage
  (reading, odometry + deskew pass k of up to n, estimation), scans processed / total, elapsed
  time and an ETA when the total is known, and `[cache hit]` for reused estimates. One updating
  line on a terminal; one line per event when stderr is redirected or with `--json`. `--quiet`
  silences it. Results are bit-identical with progress on or off (hooks in
  `calibrex.core.progress` only observe). The verdict column of the final table is coloured
  (pass green, warn yellow, fail red, inconclusive/skipped dim) only on a TTY with `NO_COLOR`
  unset.
- Docs site revamp: custom theme and logo, a landing page that leads with `calibrex check`,
  tabbed navigation (Get started, Benchmarks & SOTA, Concepts, Reference, Internals),
  and a restyled browser calibration page.
- **Bag check in the browser** (`docs/app/check.html`): plans `calibrex check --plan` on your
  own rosbag2 under Pyodide in a Web Worker. The bag (`.db3` or `.mcap`, multi-GB is fine) is
  mounted with Emscripten WORKERFS and read lazily, never copied into memory. Takes optional
  `--tf` calibration files, `--vehicle-frame` and `--frame-map`; shows the frame tree, topic
  roles and pair table, a plan-JSON download and the equivalent local command. A committed
  synthetic sample bag (`docs/app/samples/check_sample`, `tools/build_check_sample_bag.py`)
  loads with one click. Python side: `calibrex.check.browser.plan_bag_for_browser` and
  `plan_request_json`; `tools/check_browser_check_page.mjs` drives the page in headless Chrome.
  - `calibrex.data.rosbag2.open_sqlite_readonly`: percent-encodes the path in the sqlite URI
    and falls back to `immutable=1` only when a plain read-only open fails (a WAL-mode bag on a
    read-only file system); a bag that opens today is opened exactly as before.
  - The bag input digest is hashed in 8 MiB chunks (same digest, bounded memory).
  - `encode_image` and `encode_camera_info` in `calibrex.data.ros_cdr_writer`.
- **Docs refresh.** README, landing page, workflow page and Install page now cover ROS 1 `.bag` and
  MCAP input ("Your bag format"), camera-LiDAR (rotation only), the Autoware Velodyne note, the
  browser verification status and the faster first runs, and say that these are on `main` and not
  in the v0.5.1 wheel. New README GIF `docs/assets/calibrex-check-camera-lidar.gif` (two real
  `calibrex check --pairs camera-lidar` runs on KITTI development drive 0005: the vendor
  calibration passes, the same calibration turned +3 deg about the camera y axis fails), rendered
  by `tools/camera_lidar_check_gif.py` and registered in `docs/assets/readme-data-gifs.json`.

- Use analytic SO(3) spline-control and IMU calibration Jacobians in the
  joint B-spline LiDAR-IMU fitter, sharing base states and computing only the
  derivatives needed by each residual family. On a public GLIM 12-second clip,
  three alternating CPU pairs measured 2.55x complete-worker acceleration
  (325 to 127 s medians) and 6.32x across the four fits including covariance
  (252 to 40 s), with matching calibration/evidence decisions. Public APIs
  and all 130 exported schemas are unchanged. Complete source-bound trials,
  per-round covariance/trajectory arrays and a CPU-only audit are archived;
  the real-data calibration verdict remains INCONCLUSIVE. See
  `docs/benchmarks/bspline_lidar_imu_acceleration.md`.

- Add a CPU shared-rotation candidate for native gyro deskew and joint
  B-spline LiDAR-IMU fitting. The public GLIM 12-second comparison measures
  a modest incremental 1.42x complete-run and 1.52x fit speedup over the
  analytic-Jacobian baseline, with all three quality comparisons passing.
  The complete source-bound evidence and limits are recorded in
  `docs/benchmarks/lidar_imu_shared_rotations.md`.

- Connect optional CUDA odometry to joint LiDAR-IMU initialization, gyro
  feedback passes and final trajectory construction. Record actual per-pass
  execution and repairs, and expose explicit coordinate and returned-motion
  grids with disabled defaults. On an identical dense public GLIM six-second
  workload, three complete CPU/CUDA pairs measure 211.124 -> 108.970 s
  (1.94x), with identical estimates and evidence. Preserve the earlier rejected
  uncanonicalized comparison and all source-bound records in
  `docs/benchmarks/cuda_joint_lidar_imu.md`.

- Prune shared CUDA spatial queries with tight subtree boxes and capture
  validated SciPy tree metadata in bulk. Unknown layouts retain public-node
  traversal; exact candidate arithmetic, ties and native repairs are preserved.
  The same query implementation serves LiDAR maps, point-to-point ICP and
  temporal scan odometry. Complete public dense joint-calibration comparisons,
  source-bound results and a CPU-only audit are documented in
  `docs/benchmarks/cuda_spatial_pruning.md`.

- Fuse optional CUDA scan-odometry covariance, symmetric eigenspace and
  planarity preparation; reuse completed targets across deskew rounds.
  Preserve lazy sparse preparation and native repairs, with more conservative
  guards near repeated roots. Complete previous/current public CUDA trials
  record preparation time and actual work in
  `docs/benchmarks/cuda_normal_preparation.md`.

## 0.5.1 - 2026-10-02

Highlights:

- **`calibrex check` covers all ten sensor pairs**, now including `camera-focal`.
- Clouds without per-point time are handled as rigid scans for `imu-lidar`,
  `lidar-lidar`, and `gnss-lidar`, with floors set from measured bias.
- First runs on real third-party ROS 2 bags that ship their own `/tf_static`,
  with three integration fixes: CameraInfo padding, Draco-compressed clouds,
  and `degenerate_frames`.
- README hero for the zero-config check.
- A pre-registered Hilti camera-IMU audit is refuted (6/7 gates) and added to
  the SOTA leaderboard.

- **A pre-registered `camera-imu` audit is refuted** on four unseen Hilti 2022
  recordings (`hilti-camera-imu-v1`, 6/7 gates).
  - Against Kalibr, the forward cameras (cam0, cam1) are within 0.70 deg and
    0.33 ms on every unit, reproduce across recordings to 0.43 deg, and
    reproduce the Kalibr cam0-to-cam1 rotation to 0.41 deg (all gates pass).
  - The `constrained` gate fails: on the shortest recording (exp04, 126 s)
    one or two axes of both cameras are unobservable at the 0.3 deg bound.
  - Development was exp21 and exp07 only; exp01-exp04 are now spent.
  - Tools: `tools/score_hilti_camera_imu.py`,
    `tools/build_hilti_camera_imu_audit.py`.
- **`calibrex check` runs `lidar-lidar` and `gnss-lidar` on clouds without
  per-point time** as rigid scans, like `imu-lidar` (#99). Both pairs used the
  field only to deskew LiDAR odometry (`lidar-lidar`: the reference LiDAR's map;
  the target scans were never deskewed, so the target no longer needs the field;
  `gnss-lidar`: the odometry compared with GNSS), so rigid scans are defensible.
  `--lidar-lidar-deskew` and `--gnss-lidar-deskew` `auto|constant_velocity|none`
  (default `auto`: the field when present, bit-identical default path; rigid
  otherwise or when forced). `LidarLidarMapOptions.deskew` and
  `GnssLidarRunOptions.deskew`; artifacts record `options.deskew: none` and a
  limitation only in rigid mode. Measured rigid minus deskewed: lidar-lidar on
  NTU VIRAL tnp_01 at most 0.07 deg and 5 mm (stds unchanged); gnss-lidar on
  RTK-SLAM stadtgarten_seq2/seq1 y +41.5/+26.4 mm, x -2.7/-4.2 mm, z -5.3/-9.8 mm,
  time offset +64 ms, stds 1.7 to 2.5 times larger. Policy: lidar-lidar floors
  0.5 deg / 0.03 m with default thresholds; gnss-lidar (and gnss-imu) estimated at
  std <= 2 cm, control and translation floor 0.11 m. Optional schema fields:
  `CheckOptions.lidar_lidar_deskew`, `gnss_lidar_deskew`; `CheckPairRecord.deskew`
  also takes `constant_velocity` (`slac.calibration_check/v0.1` unchanged). No
  real bag we hold newly becomes judgeable (Autoware: one concatenated cloud in
  `base_link`, `gnss-lidar` with `--frame-map` is `inconclusive` on 36 s; Koide:
  one cloud, no GNSS). See the tutorial section "lidar-lidar and gnss-lidar on
  rigid scans".
- **`calibrex check` wires `camera-focal`**: the deployed focal lengths (Kalibr
  camchain or `CameraInfo`) are judged against the gyro as a scale
  `s = f_estimate / f_candidate`, `|s - 1|` against `max(k * std, floor)` with the
  new `--focal-scale-floor` (default 0.005). It consumes this run's `camera-imu`
  estimate (skipped `missing_dependency` when that is absent, failed or looser
  than 0.5 deg), is cached under the camera model and the `camera-imu` estimate,
  and equals `calibrex camera-imu focal` bit for bit on Hilti exp21 cam0-cam4.
  On exp21 only cam1 (fx, fy) and cam0 (fy) are judgeable; +3 % known-bad
  flips cam1 to `fail`, +1 % to `warn`; the other cameras stay `inconclusive`.
  Optional schema fields: `CheckPairRecord.focal_scale` (new `CheckFocalScale`),
  `CheckOptions.focal_scale_floor`; `slac.calibration_check/v0.1` unchanged
  otherwise. `run_camera_focal_check` splits out from the standalone runner
  (`max_seconds` option).
- **`calibrex check` runs `imu-lidar` on clouds without per-point time** as rigid
  scans (no deskew) instead of skipping them `unsupported_sensor`.
  `--imu-lidar-deskew auto|gyro|none` (default `auto`: the per-point time field
  when the cloud has one, so the gyro path is unchanged and bit-identical; rigid
  scans only when it is absent or when `none` is forced). Measured against the
  gyro deskew on RTK-SLAM construction_seq1 and Hilti exp21, the rigid rotation
  differs by at most 0.52 deg (yaw), the reported std grows 3.5 to 10 times, the
  lever arm becomes unobservable and the time offset absorbs about half a sweep
  (+48 to +51 ms). Policy: rotation floor 1.5 deg for rigid scans
  (`--rigid-scan-rotation-floor-deg`), axes estimated only at std <= 0.3 deg, a
  1.5 deg known-bad control. Optional schema fields:
  `CheckPairRecord.deskew`, `CheckOptions.imu_lidar_deskew` and
  `rigid_scan_rotation_floor_deg` (`slac.calibration_check/v0.1` unchanged);
  `ImuLidarRunOptions.deskew` and `ImuLidarTranslationOptions.deskew`; the
  rotation/translation artifacts record `options.deskew: none` only in rigid mode.
  Koide indoor_easy_01/02 (a depth-camera cloud) now give `pass (partial: roll,
  pitch, yaw only)`. See the tutorial section "Clouds without per-point time".
- README: a new top with a `calibrex check` hero image (`docs/assets/readme-check-hero.svg`,
  generated from the committed demo summary by `tools/generate_readme_check_hero.py`,
  light and dark aware, digest-bound to its sources), a feature strip, and a shorter nav.
- **`calibrex check` on real third-party bags with `/tf_static`** (Autoware
  all-sensors-bag1, Koide indoor_easy, Aqua beach_pond MCAP; see the tutorial's
  "Real bags with /tf_static"). Fixes: ROS 2 `CameraInfo`/`Image` payloads with
  CDR end padding no longer fail; PointCloud2 topics that are not raw point
  arrays (Draco) are ignored (`ignored_reason`, optional field on topic
  records); pairs whose two frames coincide are skipped with the new reason code
  `degenerate_frames` (enum widening, `slac.calibration_check/v0.1` unchanged).

## 0.5.0 - 2026-10-02

Highlights:

- **`calibrex check <bag>`**: a zero-config audit of the calibration deployed on a
  bag. It reads `/tf_static` (or `--tf`), infers topic roles, runs native
  estimators for 10 sensor pairs including GNSS and vehicle pairs, and reports
  per-axis verdicts with partial coverage and detection power. It caches
  estimators, checks rig closure, writes a self-contained HTML report (`--html`),
  and `calibrex convert kitti-raw` turns KITTI raw drives into bags.
- Pre-registered SOTA audits and a leaderboard: imu-lidar and lidar-vehicle are
  supported, lidar-lidar is refuted.
- Native methods for all 10 target sensor pairs.
- A browser calibration page.
- Camera-IMU static-window exclusion and a camera bound.

- **`calibrex check`, Phase D: rig closure, HTML report, the 1 degree demo.** The
  estimates of a run are now also checked against each other: parallel estimates of
  one frame pair and cycles (a fundamental cycle basis) are judged with the pairs'
  rule (`max(sigma_k * std, floor)`, first-order std assuming independent members,
  axes unobserved by any member left unchecked); composed pairs (`gnss-imu`) are
  excluded as derived. New optional `closures` field in `slac.calibration_check/v0.1`;
  a failing loop raises `overall_verdict` to at least `warn`, never `fail`. New
  `calibrex check --html PATH` and `calibrex render check.json --html PATH` write a
  self-contained HTML report. `tools/check_tf_injection_demo.py` and
  `docs/assets/calibrex_check_demo/` reproduce "a +1 degree yaw in the deployed tf
  fails" on the pooled KITTI development drives; the README gains a `calibrex check`
  section.

- **`calibrex check`, Phase C2: `gnss-lidar` and `gnss-imu` from the bag's
  NavSatFix topic.** New `calibrex.data.navsatfix_track` turns a `NavSatFix` topic
  into the GNSS track the lever-arm estimator uses (header-stamp time, ellipsoidal
  altitude, usable = `status >= 0` and `sqrt(trace(covariance)) <= 0.15 m`, which
  reproduces RTK-SLAM's `blt_std` exactly; unknown covariance keeps only GBAS
  fixes with a recorded fallback std). `gnss-lidar` judges the antenna lever arm in
  the LiDAR frame (x, y, z; the antenna's rotation axes are listed as unchecked)
  and is cached like `imu-lidar` (the fit does not use the candidate). `gnss-imu`
  composes this run's `gnss-lidar` and `imu-lidar` evidence as `calibrex gnss-imu
  compose` does, and is skipped (`missing_dependency`) when either is missing or
  failed. New `--gnss-max-duration-s` gives the GNSS pairs their own span (they
  need minutes of RTK-fixed windows); `calibrex gnss-lidar rtk-slam` gains
  `--max-seconds`. `slac.calibration_check/v0.1` gains the optional
  `options.gnss_max_duration_s`. On RTK-SLAM the bag path reproduces the `rtk.txt`
  path to 0.2 mm (same windows); against the CAD antenna offset the pairs judge only
  the axes with std under 1 cm (y on stadtgarten seq2, x on seq1), a +15 cm
  error on an observable axis fails and z is never checked. See
  `docs/tutorials/calibrex_check.md`.

- **`calibrex check`, Phase C1: vehicle pairs, validated on KITTI raw.** With
  `--vehicle-frame`, `lidar-vehicle`, `imu-vehicle`, `ins-lidar` and
  `lidar-wheel_odometry` now run their native estimators on bag data and are
  judged by the existing verdict rule (unobservable axes, such as roll without
  turns, are listed as unchecked). LiDAR odometry comes from `PointCloud2` scans
  (one pass shared by the three LiDAR pairs; a stream gap over 1 s starts a new
  segment, so several recordings can share a bag), the INS from a
  `nav_msgs/Odometry` topic, the wheel from an Odometry or `TwistStamped` topic;
  `imu-vehicle` uses the INS's body-frame velocity, not the raw IMU. New
  `--topic-kind TOPIC=wheel|ins` classifies odometry and twist topics; twist
  topics now fill the `ins`/`wheel` slots. `slac.calibration_check/v0.1` gains
  the optional `options.topic_kinds`.
  New `calibrex convert kitti-raw DRIVE... --output BAG [--calib-dir DIR]` writes
  a KITTI raw drive as a rosbag2 (`/velodyne_points`, `/oxts/{imu,fix,odometry,twist}`,
  transient-local `/tf_static` from `calib_imu_to_velo.txt`, `base_link` = the OXTS
  frame, no invented per-point time) with a provenance sidecar, using a new
  ROS-free rosbag2 sqlite3 writer (`calibrex.data.rosbag2_writer`) and CDR
  encoders (`ros_cdr_writer`, shared with the tests) and a `TwistStamped` decoder.
  On the development drives the bag run reproduces the KITTI-text CLIs exactly for
  lidar-vehicle, imu-vehicle and ins-lidar (wheel: differs only by the declared
  body-frame wheel proxy); +1 and +3 deg yaw on the Velodyne mount flips the
  pooled lidar-vehicle and lidar-wheel verdicts to `fail`, and is not seen on
  single drives whose yaw is unobservable. See
  `docs/tutorials/calibrex_check.md`.

- **`calibrex check` is 3x faster on a first run and instant on a re-check.**
  The `imu-lidar` and `camera-imu` estimates do not depend on the candidate, so
  their artifacts are cached (`--cache-dir`, default
  `$XDG_CACHE_HOME/calibrex/check`; `--no-cache` disables it) under a key of the
  bag digest, the estimator, every estimator option, the camera intrinsics and
  the calibrex version and source revision. A hit rewrites only the
  candidate-dependent reference fields; `lidar-lidar`, which starts at the
  candidate, is not cached. `slac.calibration_check/v0.1` gains optional
  `pairs[].evidence_from_cache` and `evidence[].from_cache`. Re-judging RTK-SLAM
  construction_seq1 with a +1 and +3 deg yaw error took 87 and 86 minutes and now
  takes 3 seconds, with identical verdicts and per-axis numbers. The IMU-LiDAR
  odometry passes are faster with bit-identical output (Hilti 40 s: 25 to 8.5 min;
  RTK-SLAM 180 s with lever arm: 94 to 28 min): voxel downsampling packs the
  voxel key into one int64 instead of a row-wise `np.unique`; the gyro rotation
  model is evaluated once per scan from a shared start orientation; the rosbag2
  SQLite reader filters by topic in SQL (the IMU topic of a long bag no longer
  drags every point cloud through Python), and the check reads the IMU once and
  keeps decoded scans in memory across passes (`--scan-memory-mb`). Defaults of
  every estimator are unchanged, so benchmark artifacts reproduce.

- **`calibrex check`, Phase B (verdicts).** Without `--plan`, `calibrex check`
  now runs the native estimator of `imu-lidar` (rotation, plus the lever arm
  unless `--no-imu-lidar-translation`), `lidar-lidar` (map registration started
  at the candidate) and `camera-imu` (needs OpenCV and intrinsics from a Kalibr
  camchain or a `CameraInfo` topic) and judges the deployed transform against it.
  Per estimated axis: `tolerance = max(k * std, floor)` (`--sigma-k` 3,
  `--rotation-floor-deg` 0.5, `--translation-floor-m` 0.02), `pass` within one
  tolerance, `fail` beyond two, `warn` between; unobservable axes are listed as
  unchecked, and a pair with no judgeable axis, or whose estimator failed its own
  held-out check, is `inconclusive`. Each axis records a detection-power
  self-test (`detectable_error = tolerance + |delta|`, and whether a 1 deg error
  would be flagged) without re-solving. The overall verdict is the worst pair
  (`fail > warn > inconclusive > pass`; `inconclusive` when nothing ran). Each
  estimator's schema'd artifact is written to `<output stem>_evidence/` and
  referenced by relative path and SHA-256. New options: `--pairs`,
  `--max-duration-s`, `--camera`, `--evidence-dir`, `--fail-on`,
  `--acceleration-unit`, `--detection-probe-deg`. `slac.calibration_check/v0.1`
  gains optional fields only (`options`, `evidence_dir`, per-pair `axes`,
  `unchecked_axes`, `time_offset`, `evidence`, ...) and new reason codes; plan-only
  artifacts stay valid. LiDAR support is generalised from Livox to any
  `PointCloud2` with a per-point time field (offset seconds, absolute seconds as
  Hesai writes it, or absolute nanoseconds), and the IMU-LiDAR and LiDAR-LiDAR
  estimators accept a time window. Real-data validation (Hilti, NTU VIRAL,
  RTK-SLAM, including known-bad yaw perturbations) is in
  `docs/tutorials/calibrex_check.md`. A pair with any unchecked attempted axis is
  marked `coverage: partial` (table: `pass (partial: roll only)`, summary
  `partial_pairs`, CLI warning), and an axis whose estimator known-bad control was
  not detected is left unchecked (`control_not_detected`).
- **`calibrex check`, Phase A (plan only).** `calibrex check BAG [--tf FILE]
  [--vehicle-frame FRAME] [--frame-map TOPIC=FRAME] [--plan]` audits the
  calibration deployed on a robot. It reads candidate extrinsics from the bag's
  `/tf_static` and from `--tf` files (URDF fixed joints, a small
  `slac.check_frames/v0.1` YAML, Kalibr camchain-imucam, RTK-SLAM `calib.yaml`,
  Hilti `lidar_calibration.yaml`), classifies sensor topics (LiDAR, IMU, camera,
  GNSS, odometry, twist), maps them to tree frames, and lists the pairs that can
  be checked, with a machine-readable reason for each skipped pair. No solver
  runs yet: every runnable pair is `planned`. New schemas
  `slac.calibration_check/v0.1` and `slac.check_frames/v0.1`. The rosbag2
  reader now decodes `tf2_msgs/msg/TFMessage` and `sensor_msgs/msg/NavSatFix`
  and can list a bag's topics and read one topic's first messages without a
  full scan. Vehicle pairs (`lidar-vehicle`, `imu-vehicle`) are opt-in: without
  `--vehicle-frame` they are skipped with `no_vehicle_frame`, because they assume
  ground-vehicle motion. See `docs/tutorials/calibrex_check.md`.
- **README refresh.** The README now covers all ten target sensor pairs, the
  pre-registered SOTA audits and leaderboard standings, and current honest
  verdicts; the duplicated quickstart and gallery GIF are removed and the
  solid-state section is condensed.
- **Camera-IMU evidence settings.** Near-static windows (accumulated rotation
  under 1.0 deg) are left out of the fit and the jackknife, and the rotation
  observability bound is 0.3 deg for cameras instead of the 0.1 deg inherited
  from IMU-LiDAR (`ImuLidarRunOptions.min_window_rotation_deg`, default 0 and
  so unchanged for IMU-LiDAR; `CameraImuRunOptions` defaults; CLI
  `--min-window-rotation-deg` and `--observable-rotation-std-deg`). The
  exclusion count, its reason, and the threshold are recorded in the artifact
  options; no schema changed.
  - Hilti 2022 development (exp21, exp07): verdicts go from 10
    `inconclusive` to 5 `pass`, 1 `warn`, 4 `inconclusive`. exp07 changes come
    from the threshold alone. The jackknife is not removed by the exclusion,
    accuracy against Kalibr is not systematically better, and cam2-cam4 on
    exp07 and cam3 yaw on exp21 stay unconstrained.
- **Camera-IMU std diagnosis.** `tools/diagnose_camera_imu_std.py` shows the
  reported std that keeps every Hilti verdict `inconclusive` is the window
  jackknife, not the analytic std: the tracked camera rotation carries a
  per-window scale of about 1-8 % on the forward cameras, and leaving a
  window out moves the fit by a similar amount. The 0.1 deg bound is
  inherited from IMU-LiDAR and is tighter than image-tracked rotations
  support (`docs/benchmarks/hilti_camera_imu.md`).
- **A pre-registered `lidar-lidar` audit is refuted** on three held-back
  NTU VIRAL recordings (`ntu-lidar-lidar-v1`, 2/4 gates).
  - Calibrex's fitted extrinsic is 0.49 deg and 7.7 cm from the rounded
    design value (gates pass), but it does not beat concurrent scan-to-scan
    (paired CI low −0.005) and the cross-recording consistency of
    0.3 deg / 3 cm is violated (1.14 on average).
  - Development was tnp_01 only; the claim was about accuracy against the
    design value and reproducibility, not a margin over a baseline.
  - Tools: `tools/score_ntu_lidar_lidar.py`,
    `tools/build_ntu_lidar_lidar_audit.py`.
- **A pre-registered `lidar-vehicle` audit is supported** on eight unseen
  KITTI drives (`kitti-lidar-vehicle-v1`, 3/3 gates).
  - Calibrex's motion-only rotation fits held-out LiDAR motion better than
    KITTI's calib_imu_to_velo (paired CI low 0.051, 9 of 9 blocks).
  - Its pitch and yaw agree with the OXTS-motion vehicle frame within
    0.21 deg on average (threshold 0.5).
  - Tools: `tools/score_kitti_lidar_vehicle.py`,
    `tools/build_kitti_lidar_vehicle_audit.py`.
- `calibrex camera-imu focal` checks a camera's focal lengths against the
  gyro, without a target (`slac.camera_focal_scale/v0.1`).
  - Per-axis camera/gyro rate ratios give `fx`/`fy` estimates. The
    optical-axis ratio is the control.
  - On Hilti 2022 exp21 the forward cameras agree with Kalibr within 0.5 %
    (cam1 `pass`); the side cameras scatter by 1-2 %.
- **Test fix:** the synthetic rotating-camera test rendered almost black
  frames (the texture offset was inverted). It now renders the full view.
- `calibrex lidar-wheel` calibrates a LiDAR against wheel odometry
  (`slac.lidar_wheel_odometry/v0.1`).
  - It estimates the LiDAR-to-vehicle rotation, the wheel-speed scale, the
    clock offset (started by a yaw-rate scan), and the lever.
  - `trajectory` takes any TUM trajectory and a wheel CSV. `kitti` uses the
    OXTS speed and yaw rate as a stand-in for wheels, since KITTI has none.
  - On KITTI dev drives the rotation matches lidar-vehicle within 0.004 deg.
    The verdict is `warn`: the held-out blocks prefer a different speed
    scale, and the 74 ms offset describes the OXTS velocity output.
- `calibrex imu-vehicle kitti` estimates `R_vehicle_imu` for the KITTI OXTS
  unit from its body-frame velocity and rates with the non-holonomic solver.
  It includes a closure reference against LiDAR-vehicle composed with
  `calib_imu_to_velo`; the closure agrees within 0.1 deg.
- **Fix:** the OXTS-motion vehicle frame used KITTI's level-frame
  `vf, vl, vu` / `wf, wl, wu` as if they were body-frame. They are now
  rotated into the body frame with each packet's roll and pitch.
  - LiDAR-vehicle pitch and yaw now agree with that frame within 0.06 and
    0.15 deg.
  - The earlier "HDL-64 odometry drift" explanation of a 0.5 deg pitch
    disagreement was wrong.
- `calibrex gnss-imu compose` composes GNSS-LiDAR and IMU-LiDAR artifacts
  into the GNSS antenna position in the IMU frame
  (`slac.gnss_imu_lever_arm/v0.1`).
  - Inputs are digest-pinned, std is propagated, and axes inherit
    unobservable inputs.
  - On RTK-SLAM the estimated axes agree with CAD within 1 cm (both
    recordings `inconclusive`).
- `calibrex lidar-vehicle kitti` estimates `R_vehicle_velodyne` from the
  vehicle's non-holonomic motion, as `slac.vehicle_frame_rotation/v0.1`
  (`calibrex.solvers.vehicle_frame_solver`).
  - It is compared both with KITTI's OXTS frame and with a vehicle frame
    derived from the OXTS velocities by the same solver.
  - On five development drives, pitch and yaw are estimated (0.04 and 0.05
    deg std) and roll is not (too few turns).
  - Yaw is 0.15 deg from the OXTS-motion vehicle frame. Pitch is 0.5 deg from
    both references, which points at the LiDAR odometry's vertical drift.
  - No claim (`docs/benchmarks/kitti_lidar_vehicle.md`).
- `calibrex lidar-lidar ros2` calibrates `T_reference_target` for two LiDARs
  in one ROS 2 bag, as `slac.lidar_lidar_extrinsic/v0.1`.
  - Target scans are registered to local maps from the reference LiDAR's
    odometry and solved jointly by robust point-to-plane Gauss-Newton, with
    held-out blocks, a block jackknife, and 1 deg / 5 cm controls.
  - On NTU VIRAL tnp_01 (development), five of six DoFs are estimated
    (roll's std 0.108 deg is just over 0.1). The held-out data reject the
    rounded design extrinsic (delta chi-square 48,901), about 0.5 deg of
    pitch and 5 cm in y and z away from the estimate.
  - Motion-based hand-eye could not recover the translation there, which is
    documented (`docs/benchmarks/ntu_viral_lidar_lidar.md`).
- The trajectory hand-eye solver also starts from the rotation that aligns
  the motion rotation axes, so arbitrary mountings converge. Its jackknife
  and reference differences use small rotations about the parent axes.
- Camera-IMU tracking now equalizes contrast (CLAHE) and tracks up to 600
  features at quality 0.001.
  - On the Hilti exp07 corridor, failed frame pairs dropped from 577 to 16
    of 1321 (cam0), and the forward cameras' std from 0.4-0.9 to 0.1-0.24 deg.
  - The side-looking cameras did not improve, and two got worse on exp21.
  - `tools/analyze_camera_imu_consistency.py` separates a rig-level
    IMU-frame offset from per-camera errors. On exp21 it finds about -0.4 deg
    about the IMU vertical axis, shared by all cameras; the cause is not
    identified.
- `calibrex camera-imu rotation`: targetless camera-IMU rotation, clock
  offset, and gyro bias from ROS 2 image and IMU topics (needs
  `calibrex[opencv]`).
  - Camera rotations come from tracked features, and are aligned with the
    gyro by the IMU-LiDAR rotation evidence.
  - The rotation artifact gains `sensor_modality` (`lidar`, `camera`, or
    `trajectory`; default `lidar`).
- On Hilti 2022 development recordings (exp21, exp07), the clock offset
  agrees with Kalibr within 0.35 ms, and the rotation is 0.0-0.7 deg from
  Kalibr on exp21.
  - Every camera is `inconclusive`: the std exceeds 0.1 deg.
  - A negative bias about the camera y axis appears on all five cameras,
    unexplained.
  - Tracking fails often in the exp07 corridor.
  - No camera-IMU SOTA claim is made (`docs/benchmarks/hilti_camera_imu.md`).
- Rotation jackknife spreads and reference differences are now small
  rotations about the sensor axes rather than Euler-angle differences, which
  broke near a +-90 deg pitch.
- Browser calibration at <https://rsasaki0109.github.io/Calibrex/app/>.
  - Upload an IMU CSV and a sensor trajectory (TUM), or generate a synthetic
    hand-held example. The page calibrates the IMU rotation, clock offset,
    gyro bias, and lever arm, with held-out evidence.
  - Calibrex, NumPy, and SciPy run under Pyodide, so no data leaves the page.
  - The page offers the schema-valid artifacts for download.
  - The docs workflow builds the wheel it installs
    (`tools/build_browser_wheel.py`).
- `calibrex imu-lidar trajectory` runs the same computation from files
  (`calibrex.evaluation.imu_trajectory`, `calibrex.data.imu_trajectory`,
  `calibrex.data.imu_trajectory_synthetic`).
  - The rotation and lever-arm artifact builders are now shared helpers
    (`rotation_artifact_from_evaluation`,
    `translation_artifact_from_evaluation`).
- `accelerometer_lever_arm/v0.2`, now the default, fits gravity per 2 s
  segment instead of per 10 s window, because the odometry's tilt drifts
  within a window.
  - Segments need at least 10 scans, and the segment sensitivity uses 3 s and
    4 s refits.
  - It was revised on spent recordings only, after six hypotheses were
    tested; the negative results are documented.
- A second pre-registered `imu-lidar` extrinsic audit
  (`mid360-imu-lidar-extrinsic-vs-li-init-v2`) is **supported** on the last
  unseen RTK-SLAM recording, `construction_seq2`.
  - Calibrex beats LI-Init by 4.13 mm mean span RMS (CI low 2.79 mm), and
    LI-Init's lever arm by 4.11 mm (CI low 2.87 mm).
  - The lever arm is (27.0, 17.9, -33.0) ± (5.6, 4.6, 7.9) mm; x is 16 mm
    from the design value.
  - `tools/build_mid360_imu_lidar_extrinsic_audit.py --round v2` rebuilds it.
    The scoring tool pins the first round's nuisances.
- A pre-registered `imu-lidar` extrinsic claim (rotation, lever arm, and
  clock offset against LI-Init) is **refuted** on two unseen RTK-SLAM
  recordings (`stadtgarten_seq1`, `construction_seq1`).
  - Calibrex's lever-arm run was `inconclusive` on both: x's segment-duration
    sensitivity is 11.0 and 13.3 mm, above the 10 mm bound. The
    pre-registration counts that as no estimate.
  - The rotation passes on both and replicates seq2 to within 0.05 deg.
  - Candidates are scored on one common odometry per recording
    (`score_imu_lidar_translation_candidate`, `tools/score_mid360_imu_lidar_extrinsics.py`,
    `tools/build_mid360_imu_lidar_extrinsic_audit.py`).
  - The leaderboard lists the refuted claim next to the supported rotation
    claim.
- `calibrex imu-lidar livox-translation` estimates the IMU lever arm
  (translation of `T_lidar_imu`) from the accelerometer, on top of a
  digest-pinned rotation artifact, as `slac.imu_lidar_translation/v0.1`.
  - Segment double integration against LiDAR odometry is linear in the lever
    arm. Gravity and the accelerometer bias are fitted per window and the
    velocity per segment.
  - The reported std includes a segment-duration sensitivity alongside the
    analytic and jackknife std, and held-out windows must detect a 20 mm
    shift of each axis.
  - MID360 hand-held (RTK-SLAM seq2): `pass`, at (21.3, 24.3, -38.5)
    ± (6.1, 5.2, 5.3) mm against the design value (11.0, 23.3, -44.1) mm.
    The vehicle recording is `inconclusive`: its planar motion leaves every
    axis unobservable.
- The first supported SOTA claim: `imu-lidar` rotation and clock offset of
  the Livox MID360 built-in IMU, against LI-Init, on two recordings from two
  dataset families (`docs/benchmarks/mid360_imu_lidar.md`).
  - LI-Init (GPL-2.0) runs only in a pinned container
    (`tools/external/li_init/`). `calibrex.importers.li_init` imports its
    result as an external-run artifact.
  - The claim, metric, and thresholds were pre-registered
    (`docs/benchmarks/mid360_imu_lidar_preregistration.yaml`) before any
    LI-Init score was computed. The audit protocol pins that file's SHA-256.
  - On RTK-SLAM seq2, the mean held-out span residual is 0.0123 rad/s for
    Calibrex and 0.148 rad/s for LI-Init (paired improvement 95 % CI
    0.090-0.185). On the driving recording, LI-Init returned no result.
  - `score_imu_lidar_candidate` scores a fixed rotation and clock offset,
    refitting only the gyro bias. Its `holdout_spans_s` scores every
    candidate on the same held-out time spans. The first audit build paired
    windows by each method's own segmentation, which shifted LI-Init's
    held-out windows and made the audit `refuted`. The thresholds were not
    changed by the fix.
- The MID360 hand-held IMU-LiDAR rotation now passes. On RTK-SLAM seq2,
  roll, pitch, and yaw are within 0.16 deg of the design value (std 0.02-0.03
  deg), the clock offset is 9.8 ms, and held-out windows detect every 1 deg
  control.
  - The cause of the earlier 1.4 deg yaw discrepancy was LiDAR-only
    constant-velocity deskewing, which cannot follow fast hand-held rotation,
    not coning as first reported. Odometry now accepts a `rotation_model`,
    and the evaluation deskews with gyro rotations mapped by the current
    estimate.
  - It iterates until every axis moves less than 0.25 std. It refuses a pass
    while the last pass still moves an axis by more than its std.
  - It records a `deskew_feedback_ratio`: the share of a deliberate 2 deg
    deskew error that survives in the estimate.
  - Rotation increments are compared with on-manifold gyro preintegration
    (cumulative orientations and first-order bias Jacobians); mean rates
    remain as the `mean_rate` model.
- Added IMU-LiDAR rotation, clock-offset, and gyro-bias evidence
  (`slac.imu_lidar_rotation/v0.1`, `calibrex imu-lidar livox`).
  - Mean LiDAR odometry rates between consecutive scans are aligned with
    interval means of the gyro (a cumulative integral, so evaluation is
    vectorized).
  - A Procrustes initialization handles arbitrary mountings.
  - Yaw-only vehicle motion leaves yaw unobservable, and the artifact reports
    it as such.
  - Livox ROS 2 bags are read without ROS through explicit stream profiles:
    point-time field and encoding (offset seconds or absolute nanoseconds)
    and acceleration units (m/s^2 or g). The MID360 design `T_lidar_imu` is
    the reference.
- LiDAR odometry can motion-compensate each sweep from per-point capture
  times under a constant-velocity model, re-registering once with the refined
  motion. On RTK-SLAM MID360 data the one-second distance error against RTK
  drops from 1.94 cm to 1.53 cm (p90 5.89 cm to 3.95 cm).
  The RTK-SLAM GNSS-LiDAR results were re-run with deskewing:
  - x now agrees across both sequences (5.1 and 5.2 cm).
  - The ~42 ms clock offset reported before was an artefact of undeskewed
    sweeps: they are stamped at sweep start, but their geometry sits
    mid-sweep.
- Odometry windowing for multi-sensor evaluations moved to
  `calibrex.evaluation.odometry_windows`.
- Added GNSS antenna lever-arm and clock-offset evidence against LiDAR
  odometry (`slac.gnss_lidar_lever_arm/v0.1`, `calibrex gnss-lidar rtk-slam`)
  with an RTK-SLAM dataset reader (RTK `rtk.txt`, Livox rosbag2 scans, CAD
  reference from `calib.yaml`).
  - The solver profiles out one ENU alignment per odometry window by weighted
    Procrustes, so the outer robust fit has four unknowns.
  - GNSS epochs are used as observed and the odometry is interpolated to them,
    with a blend-dependent pose variance. Interpolating the noisy GNSS track
    instead biased the clock offset toward mid-epoch values.
  - LiDAR odometry gains an incremental scan-to-local-map mode
    (`local_map_scans`) for sparse Livox scanners; on MID360 it cut the
    one-second distance error against RTK from 7.3 cm to 2.2 cm.
- Added INS/GNSS-LiDAR trajectory hand-eye calibration evidence
  (`slac.ins_lidar_hand_eye/v0.1`, `calibrex ins-lidar kitti`).
  - LiDAR motions come from a new vectorized point-to-plane scan-to-scan
    odometry that never uses the reference as a prior.
  - A joint solver estimates `T_ins_lidar`, the clock offset, and a reference
    trajectory scale. On planar vehicle motion it recovers yaw from the
    translation equations, which a rotation-first method cannot do.
  - Every DoF is classified as estimated, prior, or unobservable using the
    larger of its analytic and block-jackknife std. The model rejects a pass
    verdict while any extrinsic DoF is unobservable.
  - Held-out time blocks must detect each estimated DoF's known-bad shift
    (delta chi-square).
  - Same-rig KITTI drives can be pooled, and reference gaps are never
    interpolated.
  - Real-data findings are in `docs/benchmarks/kitti_ins_lidar.md`, including
    that pairing KITTI `sync` frames by directory position misaligns Velodyne
    and OXTS by hundreds of milliseconds after a dropped frame; frames are now
    paired by file index and timestamp.
- Generalized the SOTA claim audit to any sensor pair.
  `slac.sota_audit_protocol/v0.1` scopes a claim by modalities (camera, LiDAR,
  IMU, GNSS, INS, radar, RGB-D, wheel odometry, vehicle, robot arm), estimated
  quantities, and a method category, and `calibrex sota audit` evaluates it.
  Camera-LiDAR audits now run through the same engine, and their published
  schemas are unchanged. `calibrex sota leaderboard` builds
  `slac.sota_leaderboard/v0.1` standings per sensor pair from digest-pinned
  audit results, keeps refuted claims counted beside supported ones, and lists
  target pairs without a claim. The first leaderboard
  (`docs/benchmarks/sota_leaderboard.md`) records that no pair has a supported
  claim yet.
- Declared every artifact kind once in `calibrex.core.schema_registry`.
  Validation, `calibrex schema`, and auto-detection previously drew on seven
  hand-maintained tables that had drifted: `slac.remote_archive_selection/v0.1`
  and `slac.camera_lidar_confidence_calibration/v0.1` were accepted by their
  models but failed auto-detection, and `continuous-time-imu-intrinsics` was
  missing from `ValidationKind`. Accepted versions are now derived from each
  model's `schema_version` annotation. `calibrex schema all` also writes
  `schemas/schema_ledger.json` (kinds, current and accepted versions, schema
  digests, retired versions, and migrations), and `calibrex schema ledger`
  prints it. Retired versions fail with the retiring release and a remedy;
  `slac.doctor/v0.1` (replaced by `slac.environment_readiness/v0.1`) is the
  first, since its workflows lack the now-required `template_path`.
- Added `tools/check_schema_compat.py` and a CI job that fail when a released
  schema version is no longer readable, is narrowed without a version bump, or
  a released artifact no longer validates. Decided narrowings are recorded in
  `tools/schema_compat_acknowledged.yaml`.
- `slac.external_calibration_run/v0.1` keeps requiring a sha256
  `container_digest`, accepted as a v0.1 fix: a mutable image tag cannot
  reproduce a container run. External runs recorded with a tag must be
  re-imported with the resolved digest.
- The published `slac.result/v0.1` schema accepts an empty legacy provenance
  map again, matching the model and the omitted-map case. Such results remain
  blocked from production admission by `calibrex validate`.
- Fixed the A2D2 Pandey dataset manifest, which had violated
  `slac.dataset_manifest/v0.1` since v0.4.1. A new test validates every
  committed `slac.*` artifact; the digest-bound raw-replay stub config remains
  a tracked known violation.
- `calibrex doctor` now reports Python path isolation: ROS site-packages on
  `sys.path`, dependencies resolved from outside the active environment, and
  imported ROS modules. `core_ros_independent` is measured instead of always
  `true`, and a shadowed environment downgrades readiness to `warn`.
- pytest no longer autoloads third-party plugins, so the suite runs in a shell
  where ROS is sourced (ROS pytest plugins previously aborted collection). CI
  adds a ROS Jazzy job that runs the tests and `calibrex doctor` with
  `setup.bash` sourced, plus static and runtime checks that the package never
  imports ROS modules.
- Pinned ruff and mypy exactly and moved the strict mypy gate to
  `tools/typecheck-requirements.txt`, shared by CI and developers.

- Added independent evidence for imported Camera--IMU calibrations.
  `calibrex external-run evaluate-camera-imu` evaluates a Kalibr (or other
  external-run) `T_cam_imu` and `timeshift_cam_imu` on a separate
  `slac.camera_imu_motion_recording/v0.1`. It uses a middle-block temporal
  holdout, a train-only gyro bias, excitation gates, and eight signed
  rotation/time known-bad controls. The result is
  `slac.external_camera_imu_evidence/v0.1` with
  pass/warn/fail/inconclusive/blocked status and digest-bound provenance. A
  recording whose bytes match a declared fitting input is blocked.
  `calibrex external-run synthesize-camera-imu-fixture` writes the
  nonphysical Kalibr fixture used to prove the external-run contract with a
  Kalibr producer.

- Switched the public installation path to the verified GitHub Release wheel
  and removed the automatic PyPI publishing workflow following the maintainer
  decision to skip PyPI distribution.

- Added the continuous-time trajectory foundation. `slac.continuous_time_trajectory/v0.1`
  is a typed, schema-valid trajectory contract that declares the interpolation
  model, knot-domain validity (queries outside the domain are rejected, never
  clamped), and clock/capture-time semantics, and converts losslessly to the
  existing piecewise linear-slerp adapter. Analytic SE(3) manifold operations
  (`se3_manifold`) provide right-trivialized exp/log, the SO(3)/SE(3) left
  Jacobians and adjoint, the point-transform Jacobian, and two-knot screw
  interpolation Jacobians, all verified against finite differences. A sparse
  Gauss--Newton/Levenberg--Marquardt fitter (`continuous_time_sparse`)
  assembles the normal equations as a block-banded system in which every
  factor touches at most its two bracketing knots, estimating all knots on the
  manifold from body-frame point measurements and pose measurements (poses
  become four anchored point factors using only the analytic point Jacobian).
  `calibrex trajectory build-contract` and `calibrex trajectory fit` expose the
  workflow, and the fit result validates against
  `slac.continuous_time_trajectory_fit/v0.1` with provenance pinned to both
  input digests.

- Added schema-valid empirical SE(3) uncertainty evidence
  (`slac.empirical_se3_uncertainty/v0.1`). `calibrex camera-lidar
  empirical-uncertainty` refits the native probabilistic multi-frame refiner on
  deterministic contiguous temporal-block subsamples that never split a block
  across the train/holdout boundary, reports tangent-space intervals with
  Sidak-corrected joint family coverage against injected truth, retains weak or
  unobservable directions instead of dropping them, and applies an
  overconfident interval control that must be refuted before the
  PASS/WARN/FAIL policy can certify the intervals. Without a declared reference
  (`--stability-only`) the artifact reports the empirical spread with an
  INCONCLUSIVE policy. Every resample refit is retained as a digest-bound
  schema-valid result, and the artifact validates against its generated schema.

## 0.4.1 - 2026-08-11

- Promoted the no-download KITTI-shaped Camera-LiDAR evidence path into a
  strict five-minute demo. Its deterministic, generator-bound 300x300 fixture
  now detects 16/24 mandatory ±1 deg / ±0.10 m perturbation cases, passes all
  six falsification-policy gates without relaxing thresholds, and remains
  explicitly synthetic rather than a real-sensor accuracy claim. Added direct
  generator parity and strict end-to-end tests plus README commands that
  validate the result and verify its digest-bound provenance bundle.
- Added an external-only I2PNet KITTI-large adapter with pinned MIT source,
  checkpoint/archive/input digests, an explicit non-reference initial-transform
  contract, a Windows-safe pure-Torch neighbor backend, deterministic
  frame-derived NumPy/Torch sampling, enforced deterministic CUDA execution,
  and schema-valid diagnostic correspondence and aggregate pose outputs. The
  first two-frame KITTI raw development audit rejects the diffuse cost-volume
  correspondences
  (mean reliability `0.000032333` below the fixed `0.01` gate), while the
  intended direct pose output improves the fixed `10 deg / 1.37049 m`
  perturbation to `0.04847 deg / 0.08211 m`. Added a frozen, schema-valid pose
  initializer protocol and subprocess runner that binds the problem, adapter,
  checkpoint, frames, perturbations, failure policy, and every generated
  initial/manifest/pose digest. Its disjoint three-frame, four-perturbation
  development matrix completes all trials but records 0/4 strict hits at the
  prespecified `<0.5 deg` and `<0.2 m` gate; mean error changes from
  `8.1046 deg / 0.40395 m` to `6.7043 deg / 0.37994 m`. This remains
  initializer-development evidence and does not alter a release or SOTA gate.
- Added a digest-bound pose-initializer failure-analysis artifact and external
  I2PNet analyzer. It replays all 12 frame corrections, reproduces benchmark
  metrics, and decomposes each required/predicted correction into signed
  parallel gain and orthogonal leakage. The frozen single-axis rotation gains
  are `x=0.002904`, `y=0.957952`, and `z=-0.000960`; translation gains are
  `x=1.374653`, `y=-0.023960`, and `z=0.949139`. This identifies a strong
  development-set axis anisotropy without claiming a causal network defect.
- Added a schema-valid, development-only Camera-LiDAR provider-support
  comparison and CLI. It requires every confidence calibration to share the
  exact problem, threshold grid, split seeds, support gates, and excluded
  evaluation datasets; ranks a support-first diagnostic point while keeping
  rejected calibrations runtime-ineligible; and records complete source
  digests and provider identity. The first KITTI-360 drive 0002 comparison
  rejects adapter v0.3, v0.4, and v0.5 because every candidate has zero
  worst-split geometric holdout inliers. Adapter v0.5 is retained only as the
  diagnostic leader, not as a runtime lock or SOTA result. A second disjoint
  development capture on drive 0003 also rejects the outdoor and indoor
  SuperGlue checkpoints: outdoor retains 10/1,049 geometric inliers at its
  diagnostic point and indoor retains 0/276, while both have zero worst-split
  holdout support. Diagnostic tie-breaking now prefers frame and accepted
  support when every geometric metric is tied, instead of reporting an empty
  highest-threshold operating point.
- Completed the Camera-LiDAR v0.7 `integrated-r5-numba-v03-v02` release audit
  without retuning the two evaluation sequences. At the frozen
  `(0.5 deg, 0.5 m)` six-DoF cell, KITTI raw 0018 reached 85/200 strict hits
  and failed its 88% gate, while KITTI-360 drive 0000 reached 161/200 and
  passed its 76.5% gate; both had zero D2D execution failures. The paired
  five-seed falsification packs retain all 1,000 cases per dataset. Raw records
  529 failure-aware refinement failures, while KITTI-360 rolls back all 1,000
  unsupported candidates. Both raw-recomputed 1,007-artifact bundles verify,
  and the digest-frozen learned-targetless SOTA audit returns `refuted` with
  external comparable baselines and independent-rig evidence still missing.
- Added schema-valid post-hoc Camera-LiDAR correspondence-quality diagnostics
  for initializer, candidate, and selected poses. The final reports expose the
  provider bottleneck directly: 112/2,834 accepted correspondences and 7/25
  supported frames on raw, versus 33/2,269 and 2/25 on KITTI-360. These reports
  record that holdout was not used for selection and are provenance-bound to
  the exact refinement result and correspondence artifact.
- Added the Phase 3 provider-neutral probabilistic 2D--3D correspondence
  artifact and an optional Apache-2.0 OpenCV PnP-RANSAC adapter with
  confidence filtering, covariance-aware diagnostics, tests, and complete
  provider/input provenance. The correspondence contract now distinguishes
  dataset-license provenance from the provider's code/model license; ablation
  evidence is marked unverified when the dataset license or source digests
  are undeclared.
- Added a D2D-initialized native multi-frame probabilistic pose refiner with
  covariance/outlier/reliability weighting, robust loss, bounded SE(3)
  correction, disjoint frame holdout, complete candidate traces, and explicit
  uncertainty ablation switches.
- Added the v0.2 integrated falsification contract around that refiner. A
  candidate is selected from fit evidence only and rolls back to the D2D
  initializer on non-convergence, negligible improvement, correspondence
  support loss, non-finite evidence, or correction-bound proximity. Rejected
  candidates and holdout outcomes remain in the evidence, complete trace
  directories must share one solver/backend identity, and reusable run IDs no
  longer embed the obsolete `v06` release label.
- Added explicit D2D candidate-trace initialization for probabilistic
  multi-frame refinement and its paired ablations. The trace must pin the same
  problem digest and frame pair; results record its ID, digest, solver status,
  and hit decision. Runs without a trace declare `problem_initial_transform`
  and are not mislabeled as solved-D2D initialization evidence. The generic
  method ID is now
  `probabilistic_multiframe_refinement/v0.3`; the v0.2 and old v0.1 IDs remain
  accepted for artifact compatibility. Generated result and benchmark method
  provenance now record the same v0.3 implementation version.
- Added a paired probabilistic-refinement ablation benchmark that executes the
  full estimator and three one-factor removals over fixed frame-split seeds,
  retains every schema-valid result, and reports failure-aware paired
  bootstrap comparisons with both input digests. Results and ablations now
  include translation distance and quaternion-geodesic rotation error to the
  problem's digest-pinned reference, making the planned cm/deg gates directly
  auditable alongside held-out reprojection.
- Added a ROS-independent joint camera--LiDAR continuous-time solver boundary
  using per-point firing times, supplied body twists, probabilistic image
  residuals, bounded extrinsic/clock refinement, disjoint holdout evidence,
  and an explicit weak-motion rejection gate.
- Added rolling-shutter row-time deskew plus fixed-clock, no-per-point-time,
  no-rolling-shutter, and no-covariance temporal ablations. The paired
  multi-split benchmark retains every result, failure, source digest, and
  bootstrap comparison. Optional frozen extrinsic/time references now produce
  initial/final rotation, translation, and clock errors in each result and
  paired ablation, making injected-recovery gates directly auditable.
  Continuous-time problems separately declare their dataset license; absent
  license provenance marks the ablation benchmark unverified.
- Added a ROS-independent, provenance-pinned piecewise SE(3) body-trajectory
  adapter with linear translation, shortest-arc quaternion interpolation, and
  strict no-extrapolation behavior. Continuous-time camera--LiDAR refinement
  now uses this non-constant motion model when supplied while retaining the
  constant-twist input as a backward-compatible fallback. A CLI adapter
  attaches existing schema-valid `T_world_body` trajectory artifacts while
  preserving both input digests and frame semantics.
- Added a digest-frozen Camera-LiDAR SOTA audit protocol/result and CLI. It
  evaluates every numerical/integrity gate, dataset-family and independent-rig
  coverage, and can emit only supported, refuted, or incomplete verdicts;
  schema validation prevents an unsupported success label.
- Extended benchmark distributions with p90 and p95 and made mean, median,
  p90, p95, maximum, and failure rate individually addressable by frozen SOTA
  audit requirements, so tail failures cannot be hidden behind a mean. Paired
  bootstrap improvement confidence bounds can also be frozen against an
  explicit reference/candidate method pair, while runtime and peak-memory
  mean/p95 statistics are directly auditable. Evidence whose benchmark
  provenance declares `data_verified: false` is rejected, and result
  validation now enforces the semantics of all three verdicts rather than
  guarding only `supported`. Optional smoke requirements cannot inflate the
  achieved dataset-family or independent-rig coverage counts.
- Added a schema-valid Camera-LiDAR D2D research pipeline with frozen
  Fibonacci-sphere protocols, complete candidate traces, Bull's Eye artifacts,
  an external FeatDepth provider adapter, rectified KITTI problem construction,
  deterministic parallel execution, and a 200/200-hit KITTI raw 0018
  rotation-only reproduction gate.
- Replaced the D2D z-buffer's global stable sort with an exactly equivalent
  linear reduction and added an optional fused Numba CPU projection adapter.
  Six-DoF v0.3 traces pin the backend and dependency version, refuse mixed
  backend resume or mixed full-trace falsification input, and preserve the
  NumPy default; full 325-evaluation and official-frame regressions retain
  identical numerical results.
- Completed the frozen KITTI raw 0018 rotation matrix at `1, 2, 10, 20 deg`
  with 200 deterministic directions per level. The `1, 2, 10 deg` levels
  recovered 200/200; `20 deg` recovered 178/200 with zero computational
  failures, while its `17.0067 deg` p90 and `28.4920 deg` p95 retain the
  direction-dependent capture failures that its `0.2425 deg` median would
  otherwise hide. All new traces and aggregate artifacts are schema- and
  digest-validated.
- Added the KITTI-360 half of the D2D reproduction path: a pinned external
  MiDaS v3.1 provider, official MEI fisheye projection, official
  pose/azimuth-based Velodyne motion compensation with a schema-valid
  provenance manifest, KITTI-360 problem construction, and CLI support. The
  frozen `10 deg` gate completed at 200/200 hits with zero failures (mean
  `0.3812 deg`, maximum `0.4676 deg`), matching the paper's 100% target.
- Completed the frozen KITTI-360 rotation matrix at `1, 2, 10, 20 deg` with
  200 deterministic directions per level. The `1, 2, 10 deg` levels recovered
  200/200; `20 deg` recovered 184/200 with zero computational failures. Its
  `0.3882 deg` median contrasts with a `28.4409 deg` p95 and `45.4505 deg`
  maximum, retaining the direction-dependent capture failures. All new trace,
  benchmark, and Bull's Eye artifacts are schema- and digest-validated.
- Added a digest-pinned A2D2 MiDaS/provider and pre-registered camera-view D2D
  smoke path. The frozen five-direction `10 deg` run completed 5/5 trials but
  failed recovery at 0/5 hits; the two-frame/pre-registration limitation and
  negative result are retained rather than weakening the gate.
- Added digest-checked resumable Camera-LiDAR trial execution plus a bounded
  six-DoF D2D solver, paired Fibonacci rotation/translation protocols,
  schema-valid candidate traces, benchmark aggregation, and CLI commands. The
  first real KITTI-360 `(0.5 deg, 0.5 m)` smoke converged to
  `0.2505 deg / 2.08e-17 m` and passed the frozen hit gate.
- Completed the first full six-DoF matrix cell on KITTI raw 0018 at the frozen
  `(0.5 deg, 0.25 m)` perturbation. All 200 trials converged with zero
  computational failures, but only 84/200 passed the strict
  `<0.5 deg / <0.20 m` accuracy gate. Rotation error was `0.5230 deg` mean,
  `0.5239 deg` median, and `0.7228 deg` p95; translation error was `0.1447 m`
  mean, `0.1421 m` median, and `0.1803 m` p95. The negative 42% hit-rate result,
  all trace identities/digests, and schema-valid aggregate provenance are
  retained without weakening the gate.
- Corrected the UniCalib adapter's default provenance URL to the official WACV
  2026 `han-15/UniCalib` repository and locked it with a unit assertion. Updated
  the SOTA evidence review for TLC-Calib's May 2026 code/data release while
  retaining its non-commercial, external-process-only license boundary.

- Added a digest-locked fixed-frame KITTI raw Camera-LiDAR input artifact and
  recovery benchmark comparing a scalar-reference Pandey I2I optimizer with a
  vectorized, safety-gated deterministic coarse-to-fine path. On the fixed
  official KITTI raw 0005 input, all paired accuracy metrics were identical
  while mean trial runtime improved by 1.719x.
## 0.4.0 - 2026-07-29

- Extended `calibrex doctor` from an environment check into an optional
  dataset-readiness workflow with type inference, quality and degeneracy
  diagnostics, compatible-workflow suggestions, a versioned
  `slac.doctor/v0.1` artifact, generation provenance, and validation support.
- Added local and GitHub-hosted Calibration CI with `calibrex ci`, a composite
  action, Step Summary rendering, enforced falsification and protocol gates,
  digest-bound inputs and custom policies, provenance-bound SVGs, and the
  versioned `slac.calibration_ci/v0.1` decision artifact.
- Added the schema-versioned `slac.external_calibration_run/v0.1` contract for
  digest-bound subprocess, container, precomputed, and imported calibration
  results; migrated the Koide adapter to it and added a ROS-free Kalibr
  camchain importer with explicit frame/time conventions and failure states.
- Added a reproducible full-scale KITTI raw Camera-LiDAR falsification runner
  with a frozen reference/known-bad protocol, selected-frame and raw-input
  SHA-256 provenance, independently verified evidence bundles, an honest
  PASS/FAIL/INCONCLUSIVE decision artifact, and an opt-in official-data test.
- Prepared the public launch surface with a concrete five-minute quickstart,
  an approachable documentation home, a repository social preview, citation
  metadata, and corrected issue links.
- Added guarded PyPI trusted publishing after a GitHub release is published,
  including tag-to-package-version checks and clean wheel smoke tests.
- Replaced the abbreviated license notice with the complete Apache-2.0 text and
  added a distributable `NOTICE`.
- Restored the Calibrex product, Python distribution/package, CLI, and source
  path. Existing `slac.*` schema IDs, `slac_version`, `slac_native`, and
  versioned protocol/policy IDs remain the stable legacy wire namespace.
- Added provenance-bound SVG evidence cards via
  `calibrex render --format evidence-card` and schema-source comparison tables
  via `calibrex compare --format evidence-table`, with deterministic README
  artifacts and drift tests.
- Reworked the README around a concise evidence-first story, generated visual
  summaries, an honest accepted-vs-known-bad comparison, public-data demos, and
  a compact calibration coverage matrix.

## 0.3.0

- Trajectory artifact (`slac.trajectory/v0.1`, schema #18) with ground-truth-free
  quality gates (kinematic health, interpolation clamp fraction, cross-segment
  drift proxy) on motion-compensated online runs.
- Two-pass and native-deskew KISS-ICP odometry modes at rosbag conversion;
  native deskew cut Indoor02 identity selftest translation error ~9.5 cm → ~4.3 cm
  (~55%) with modest rotation regression (~1.2° → ~2.0°); two-pass odometry
  FAILed its own trajectory gate (cross-segment RMSE 0.366 m).
- Anchored temporal time-offset estimation (`time_offset_anchor: initial`),
  dual-mode adapted/anchored provenance, joint extrinsic/temporal separability
  evidence row, and validation-only `inject_time_offset_s` (anchored mode
  tracked +50 ms injection exactly on selftest; adapted mode absorbed it).
- LiDAR-IMU rotation evidence (`lidar_imu` family): `sensor_msgs/Imu` CDR
  decoding, `--imu-topic` bag conversion with OS1 IMU restamp, symmetric
  rotation-rate smoothing (holdout RMSE ~8 deg/s → ~3.6 deg/s, passing 5 deg/s
  gate), per-axis observability, known-bad rotation probes, and supporting-only
  gravity consistency (4.42° on Indoor02).

## 0.2.0

- Pure-Python rosbag2/MCAP reader (sqlite3 + MCAP, CDR PointCloud2 and Odometry).
- Odometry-aware online motion compensation for rosbag2 replays with world-frame
  source maps, odometry-extrapolation gate, and clock-domain restamping.
- KISS-ICP rig-frame odometry path and TIERS Indoor02 real-data validation
  (identity self-consistency control: ~10× extrinsic error reduction with motion
  compensation vs static control).
- Per-point deskew via `sensors.<name>.point_time_field` on rosbag2 online runs.
- Camera-LiDAR projection promoted to ADR-0004-protocol evidence rows with
  family-aware assessment policy gates and KITTI committed-sample demonstration.
- Temporal time-offset perturbation probes and 1D holdout-RMSE estimator on
  motion-compensated online runs (synthetic ±5 ms recovery; honest real-data
  degeneracy reporting).
- Project rename Calibrex → slac (ADR 0006).

## 0.1.0-alpha.1

- Project bootstrap.
- Typed config and result models.
- CLI skeleton with `doctor`, `schema`, `validate`, `verify`, `assess`, `evidence`, `init`, `inspect`, `calibrate`, `evaluate`, `render`, `visualize`, `compare`, `report`, and `export`.
- Frame graph and SE3 utilities.
- Dataset manifest schema, filesystem dataset adapter, timestamp normalization, and MCAP adapter boundary.
- HTML report, report sidecars, and PASS/WARN/FAIL quality aggregation.
- Metric registry, deterministic holdout splitting, and threshold-based metric grading profiles.
- RGB-D Open3D SLAC adapter boundary and example config.
- Backend-neutral graph problem compiler and `slac compile`.
- Public dataset catalog, TUM RGB-D config, KITTI raw config, and direct TUM downloader helper.
- KITTI raw loader and fixed-mounted LiDAR prior factor.
- KITTI `calib_velo_to_cam.txt` importer for fixed-LiDAR initial transforms.
- Autonomous-driving starter profile with Radar and Autoware export surface.
- Public Livox Horizon-Horizon PCD evidence demo for rigidly mounted solid-state LiDAR pairs.
- LiDAR pair evidence metrics, known-bad perturbation cases, holdout point-to-plane summaries, and evidence protocol metadata.
- Machine-readable `summary.json`, `metrics.json`, `observability.json`, `degeneracy.json`, and `evidence.json` report sidecars.
- Machine-readable `comparison.json` artifacts with metric, transform, evidence summary, and evidence protocol compatibility comparisons.
- Static JSON schemas for config, result, comparison, dataset manifest, and report sidecars.
- Bulk schema generation via `slac schema all --output-dir schemas`, with schema drift tests and CI smoke coverage.
- 3D rig viewer artifact for reference, candidate, and estimated extrinsic comparison.
- Falsification assessment framework: `slac assess` applying a policy to evidence, policy artifacts, `--enforce` exit codes, per-DoF known-bad challenge summaries, a fixed support denominator, mandatory challenge verification, and assessment recomputation verification inside evidence bundles.
- Evidence bundle verification: `slac verify`, an `evidence-bundle-verification` schema, a `--require-raw-recomputed` raw recomputation gate, a verified-raw-inputs requirement, and structured verification claims.
- `slac render` and `slac evidence` commands for producing report and evidence artifacts from an existing result without recomputing metrics.
- Protocol and policy JSON schemas, and `compare --enforce-compatible` protocol compatibility enforcement.
- README GIF gallery generation (`generate_calibration_evidence_gif.py --readme-gallery`) with a provenance manifest and schema-validated visual modes.
- Local release smoke helper, wheel smoke coverage in CI, and a draft GitHub release workflow.
- Configurable public-dataset frame sampling: `DatasetConfig.sample_limit` and `slac inspect --sample-limit`.
- N-way `slac report-compare` command with labeled results, protocol-compatibility gating, metric-family rankings, and a `report_comparison` schema (16 schemas total).
- Pure-Python rosbag1 (v2.0) reader with PointCloud2 decoding (`none`/`bz2`, optional `lz4` extra), `slac inspect --type rosbag1`, and the TIERS LidarsCali example config.
- Native LiDAR point-to-plane solver backend (`solver.backend: native_lidar_point_to_plane`) wired into `slac calibrate`, with real rank/condition-number/weak-DoF observability replacing the `uncomputed_alpha_backend` stub and point-to-plane metrics in results.
