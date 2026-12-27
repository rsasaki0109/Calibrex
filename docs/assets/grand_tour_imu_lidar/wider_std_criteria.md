Written before any piece is computed. Post hoc, spent recordings. Question: should `imu-lidar` report a larger rotation std?
Known: over 5 GrandTour missions (120 s) yaw spreads 1.84 times its std, roll 1.22, pitch 1.06. On 4 RTK-SLAM sequences (handheld MID360, 10-27 min) all three axes spread about as much as reported.
Data: all of the five GrandTour missions cut into pieces of 60 s and of 120 s, Hesai with STIM320, the shipped passes, stop rule and feedback check on each piece. One rig, so every piece estimates one mounting.
z = (piece - weighted mean of all pieces) / reported std; an honest std gives rms z near 1. No tf is used.
Candidates (nothing fitted):
 F: std / (1 - feedback ratio). The estimate feeds back into the sweep correction with ratio f, so an error e of one pass grows to e/(1-f). The ratio is already measured in every run.
 T: the jackknife part times the 68 % point of Student's t with groups-1 degrees of freedom (few groups).
 FT: both.  FL: F, with the change of the last pass added in quadrature.
The simplest candidate (order F, T, FT, FL) that meets all is adopted, chosen on the 60 s pieces and confirmed on the 120 s pieces:
 0. there is a problem: rms z of yaw now > 1.3 on the 60 s pieces. Otherwise nothing changes.
 1. rms z of yaw in 0.7-1.3 in both sets; roll and pitch in 0.6-1.3.
 2. of the axes judged now (std <= 0.1 deg), at most 10 % are lost where the piece is within 0.25 deg of the mean (needless loss).
 3. RTK-SLAM's four sequences keep all judged axes.
