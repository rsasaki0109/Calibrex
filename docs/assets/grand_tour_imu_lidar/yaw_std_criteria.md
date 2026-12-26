Written before the odometry of this step runs. Post hoc, spent GrandTour missions; the tf is a reference, not truth.
Seen already: reported std is honest for roll/pitch between missions, yaw scatters ~1.8 times its std (5 missions, 120 s).
Question: why is yaw of imu-lidar not judged, and is its limit safe to loosen?
Odometry: Hesai, first 240 s, sweeps corrected with the gyro at the tf rotation (fixed: no feedback from the estimate).
 A. too little motion: the analytic std of the whole 240 s stays > 0.1 deg for yaw. Then more motion/time is the only cure.
 B. correlated noise: scatter of yaw between 20-s pieces is > 1.5 times the analytic std of a piece. Then the analytic std understates.
 C. fixed bias per run: with the deskew fixed, the mean over a mission differs from the tf by > 2 standard errors of its pieces in most missions.
 D. sweep distortion from linear motion: adding the acceleration of the LiDAR (from odometry) as a term removes >= half of the squared yaw error over the missions.
 E. feedback: with the deskew fixed at the tf the yaw error falls by >= half against the shipped loop's. (Fixing at the tf favours the tf by about the feedback ratio 0.2-0.3; count only what exceeds that.)
Added after seeing missions 11-02 and 11-03 of the first analysis (residuals of successive scans anti-correlated, -0.3..-0.4: pose jitter, which the solver treats as independent):
 F. weighting successive increments by a jitter + random-walk covariance (fitted from the residuals, never from the tf) helps if, over the five missions, the yaw spread between missions falls by >= 1.3 times, roll and pitch spreads do not grow by more than 10 %, and spread / reported std of yaw is <= 1.5.
