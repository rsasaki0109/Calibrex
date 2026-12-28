Written on 2026-12-28 before any candidate is computed. Post hoc, spent recordings. Question: does the change that made the std of `camera-imu` fit (5 s jackknife blocks, inflation pooled over the axes) also make the std of `imu-lidar` fit on a walking robot?
Known: four ways to widen the std were tried on the same pieces (wider_std_criteria.md); none was adopted. Expected: a scatter caused by the gait repeats in every block, and then no choice of blocks sees it.
Data: as before, five GrandTour missions, Hesai with STIM320, 22 pieces of 60 s and 9 of 120 s, compared with their own weighted mean. No tf is used.
Shortcut: the stored estimate and clock offset of each piece correct the sweeps, and one odometry pass and fit follow (up to 5 passes in the real run). It is accepted if, over the 60 s and over the 120 s pieces, the rms z of each axis as reported now is within 0.25 of the stored one (60 s: 1.21, 1.47, 2.26; 120 s: 1.13, 1.42, 1.85). Otherwise the real passes are run.
Candidates (nothing fitted), as the shipped options compute them:
 P: 10 s windows, pooled over the axes.  B: 5 s blocks, each axis alone.  BP: both, as `camera-imu`.
The simplest candidate (order P, B, BP) that meets all is adopted, chosen on the 60 s pieces and confirmed on the 120 s pieces:
 1. rms z of yaw in 0.7-1.3 in both sets; roll and pitch in 0.6-1.3.
 2. of the axes judged now (std <= 0.1 deg), at most 10 % are lost where the piece is within 0.25 deg of the mean (needless loss).
 3. RTK-SLAM's four sequences keep all judged axes (computed only if 1 and 2 hold).
Otherwise nothing changes, and it is recorded.

Outcome: the shortcut is accepted (rms z as reported now 1.18, 1.55, 2.48 at 60 s and 1.09, 1.51, 1.72 at 120 s; largest difference 0.22). No candidate meets rule 1: yaw stays at 2.41-2.57 and 1.72. P, B and BP also lose 7, 2 and 5 of 13 good axes at 60 s. Rule 3 was not computed. Nothing changes.
Not foreseen: at 120 s the 5 s blocks change nothing, because the 8 training windows of 10 s make 16 blocks and the 8 groups are then the windows again.
