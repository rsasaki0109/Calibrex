Written before any spread is computed. Post hoc, spent results already in the repository; no recording is read, no verdict changes.
Question: does the reported std of `camera-imu` rotation fit the scatter between recordings of one mounting?
Data: TUM-VI cam0 and cam1 (16 recordings, Kalibr candidate) and Hilti 2022 cam0 and cam1 (11 recordings). Both rigs are carried by hand; each mounting is assumed not to move. The error of each recording is taken against one fixed rotation per camera, in the camera frame; Kalibr's value itself does not matter, as the weighted mean is removed.
ratio = sqrt(sum(((e - weighted mean)/std)^2)/(n-1)), per dataset, camera and axis, n >= 5.
Main: judged axes. Also reported: every solved estimate, judged or not.
Fits: ratio <= 1.3. Too small: >= 1.5. Between: undecided. The two cameras share the IMU and the motion, so they are not independent: a dataset's axis counts as too small only if both cameras are >= 1.5, or their pooled ratio is.
Drift: the shipped rule on all pairs of recordings per camera and axis (judged axes); at most 1 % called `drift`, and none of the whole groups.
Then: if all fit and drift holds, record it and change nothing. If an axis is too small, the note of `estimate` and `drift` is extended to camera-imu only where the numbers support it. The std itself is not changed here.

Added after the first result: the five v2 audit units (exp15, exp16 and three parts of exp23), missed at first. They make 16 Hilti units. The rules above are unchanged. Also added then: the comparison of the two cameras' errors.
