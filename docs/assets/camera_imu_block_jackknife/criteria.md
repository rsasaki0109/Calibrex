Written on 2026-12-28 (UTC) before the validation runs below. Post hoc, development on spent recordings.
Problem: camera-imu's reported std is too small (error over std 1.4 to 1.8 on TUM-VI pieces of 30 to 120 s, docs/assets/camera_imu_recording_length).
Seen before (selection, on the 24 stored tracks of that record; its table is in selection.json): on average the std is only 10 to 30 % small, but it jumps from recording to recording, because the leave-one-out fits have few 10 s windows (none at all with fewer than three). Compared: leaving out blocks of 10, 5 or 2.5 s, taking the analytic std, the largest per axis, one factor pooled over the three axes, or a Student factor. The Student factor leaves many axes unjudged.
Change: the leave-one-out groups of camera-imu are made of 5 s blocks (half a window) instead of whole windows, still at most 8 groups. One factor for the three rotation axes, the RMS of leave-one-out over analytic std, scales the analytic std. The reported std is the largest of the analytic, the scaled and the axis's own leave-one-out std. No fitted constant. The estimate itself does not change; imu-lidar does not change.
Validation, old against new std on the same tracks, through the check's own judgement:
 Fresh for this step (spent, but not used for the selection): TUM-VI slides1, corridor3 (pieces of 30, 60 and 120 s), calib-imu1 to calib-imu4 (whole, board method as reference).
 a. slides1 and corridor3 pooled per length: RMS error over std falls at each length, and is at most 1.4;
 b. slides1 and corridor3: the share of judged axes falls by at most 3 percentage points at each length;
 c. calib-imu: RMS error over std falls, and no judged axis beyond its tolerance that was not before.
On the selection recordings, as a check of the implementation:
 d. no axis beyond its tolerance that was not before; the false alarms of the 20 to 50 s pieces do not increase;
 e. whole recordings TUM-VI room1 to room6, corridor2, 4, 5, Hilti exp07, exp14, exp21: every axis judged before stays judged, no camera-imu verdict gets worse;
 f. a 1 deg error of the deployed rotation about each axis is still caught (warn or fail) on every whole recording and axis where it was caught before.
Adopt if all hold. Otherwise report and ask.

Outcome. a, b, c, d and e hold. f fails once: exp14 cam1, pitch -1 deg, was caught and is not any more (the estimate is 0.50 deg from Kalibr there, the std goes from 0.13 to 0.17 deg). Over all 36 whole recordings and cameras 14 of the 216 errors are newly caught and this one is lost.
