Written on 2026-12-28 before the runs below. Post hoc, development on spent recordings only.
Question: does the std that `camera-focal` reports for the focal scales fit their scatter between recordings of one camera? If it is too small, a right focal length can warn.
Data: the stored tracks of docs/assets/camera_imu_drift_rescatter (Hilti 2022, 16 recordings; TUM-VI, 11), cam0 and cam1, whole recordings; TUM-VI also cut into pieces of 30 and 60 s. A focal length does not change when the camera is turned in its mount, so TUM-VI's two days are pooled.
Method: camera-imu of the same recording or piece, then the check's own focal estimate and judgement. The scale is compared with the camera's own weighted mean, so neither Kalibr nor the gyro's true scale is needed. A check of the shortcut: Hilti exp21 cam0 must give the stored ratios 0.9911, 0.9967, 1.0007 of the real run within 0.0002.
Counted are the scales that the check judges. The ratio is scatter over std, pooled over cam0 and cam1, per dataset and focal length:
 a. up to 1.3 everywhere: the std fits, nothing changes;
 b. 1.5 or more on either focal length of either dataset, whole recordings: too small; look for the cause, and propose a change with criteria of its own;
 c. between: undecided, reported.
Also reported: the ratio of the optical-axis control, which shares of the stds sit on the 0.002 floor, and TUM-VI's warnings and failures against Kalibr's focal lengths.

Outcome: a. The ratio is at most 1.19 on whole recordings and 1.26 on pieces. Nothing changes. The shortcut gives the stored ratios of exp21 cam0.
