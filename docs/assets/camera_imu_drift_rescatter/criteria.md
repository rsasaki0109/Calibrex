Written on 2026-12-28 before the runs below. Post hoc, development on spent recordings only.
Question: `calibrex drift` says of a small camera-imu rotation change that hand-held rigs assumed not to have changed differed by up to about 0.6 deg. That number is Hilti cam0 yaw from estimates of versions 0.4 to 0.6. The estimate (#507, #508) and its std (#511) have changed since. Is the advice still right?
Data: Hilti 2022, the 16 recordings of docs/assets/camera_imu_std_spread (exp23 in three parts), first 5 GB each; TUM-VI room1 to room6, corridor2 to corridor5, slides1. Whole recordings, cam0 and cam1, today's camera-imu and the check's own judged axes. TUM-VI is compared within a day only, because its cameras moved between the two days (0.34 deg of roll).
Measured per dataset, camera and axis: scatter about the weighted mean over the std (pooled over the cameras: up to 1.3 fits, 1.5 or more is too small, as before); the largest difference between two recordings; how often drift's own rule calls a pair, and a whole group, a change.
Decision for the camera-imu advice in `drift`:
 a. no pair and no whole group called a change: the advice is removed;
 b. at most 1 % of the pairs and no whole group: it stays, with the new largest difference;
 c. more: it stays with the new number, and the false rate is reported as a problem of its own.
Reported without a limit: whether TUM-VI's real move of 0.34 deg between the days is found (it is below the 0.5 deg floor, so mostly not expected), and how many pairs catch 1 deg added to one of the two recordings about each axis.
The rule of `drift` and its floor do not change in this step. If a Hilti recording gives no estimate, it is listed, not replaced.

Outcome: b. 1 of 685 pairs (0.15 %) and no whole group is called a change; the largest difference is 0.69 deg (Hilti cam1 yaw, exp11 and exp23p1). The advice stays with about 0.7 deg. All 16 Hilti recordings gave an estimate.
