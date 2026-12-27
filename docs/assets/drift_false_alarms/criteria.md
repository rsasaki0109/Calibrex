Written before the run. Post hoc, spent data already in the repository (GrandTour wider_std.json, Snail-Radar std_spread.json).
Question: does `calibrex drift` call drift on a rotation axis of a mounting that did not move, because the imu-lidar std is too small?
Test: the shipped `assess_axis` with default options on the judged axes (std <= 0.1 deg), unmoved groups only:
 A GrandTour Hesai-STIM320, 60 s pieces and 120 s pieces apart; B Snail-Radar X36D on the e-bike; C X36D on the SUV; D MTi-3 on the SUV within one session.
Counted: every pair of recordings (n = 2), every triple, and each whole group.
Accept (nothing changes): drift on at most 1 % of the pairs and of the triples of A-D pooled, and on none of the whole groups.
Otherwise: propose a change, itself with criteria first.
Positive control: MTi-3 roll, 2023-11-05 morning against SUV days (about 5 deg, moved) must be drift on every pair.
Reported apart, not counted: X36D hand-held against e-bike (another platform; whether the mount moved is unknown), and MTi-3 between SUV days.
