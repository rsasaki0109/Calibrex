Written on 2026-12-27 before the runs below. Post hoc, development on spent recordings only.
Question: `check` asks for about 60 s when a camera-imu axis could not be judged. The rotation's std has about halved since that advice was written. How long must a recording be?
Data: TUM-VI room1 to room6, corridor2, corridor4, corridor5; Hilti exp07, exp14, exp21 (first 5 GB); cam0 and cam1 each.
Method: the check's own tracking once per recording, then consecutive non-overlapping pieces of 20, 30, 40, 50, 60, 80 and 120 s. Each piece goes through the check's own fit, clock scan, std and judgement as if it were the whole recording. Pieces shorter than the length are dropped. Two real runs of `calibrex check --max-duration-s 30` must give the same numbers as the first piece (0.02 deg), or the shortcut is not valid.
Reference: Kalibr, plus 0.34 deg of roll for TUM-VI's second day (corridor2 to corridor5, room6). It is a reference, not ground truth.
Measured for each length: the share of judged axes, the share of judged axes beyond the tolerance (a false alarm if the reference is right), RMS of error over std.
The advice becomes the shortest length L below 60 s for which L and every tested length from L to 60 s satisfy all of:
 a. on TUM-VI and on Hilti separately, the share of judged axes is at least 0.9 times the share at 60 s;
 b. pooled, the share of judged axes beyond the tolerance is at most 1 percentage point above the one at 60 s, and none is beyond twice the tolerance;
 c. pooled, RMS error over std is at most 1.3 times the one at 60 s.
If no length satisfies them, the advice stays at 60 s. If short pieces fail b or c, say so: the std is then too small there, which is a finding of its own and not repaired in the same step.
Only the advice for camera pairs may change; verdicts and the imu-lidar advice do not.

Outcome. 50 s satisfies a, b and c. 40 s misses a on Hilti (15 of 18 axes, 0.83; limit 0.90), so the advice for camera pairs becomes 50 s. The two real runs match the first pieces within 0.005 deg. Error over std is 1.8 to 2.0 from 20 s to 60 s alike, so c does not tell short from long, but the std is too small at every length.
