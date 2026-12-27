Written before the run. Post hoc, the stored cases of drift_false_alarms.
Rule: `drift` adds one next step when `imu-lidar` drifts only on rotation axes, each with a largest pairwise ratio (difference / tolerance) <= 1.5, i.e. up to 0.75 deg at the 0.5 deg floor.
1.5 is not fitted to the marginal case: the e-bike yaw spread is 0.18 deg, so 3 sigma of a difference of two is 0.18 * sqrt(2) * 3 = 0.76 deg.
Accept if: the note is given on every counted false alarm (pairs, triples and the group of the e-bike yaw); on none of the 36 pairs of the 5 deg control; not on the 1 deg remount of the drift tutorial (1.12 deg); never without a drift verdict. Verdicts and exit codes unchanged.
Reported, not judged: how often it is given on MTi-3 roll between SUV days, where the mount probably did move.
