Written on 2026-12-28 before the rule below was tried on any data. Post hoc, development on spent recordings; the estimates (docs/assets/camera_imu_drift_rescatter) and their scatter were seen before, so this is no independent test.
Problem: `drift` calls every rotation change below 0.5 deg stable. TUM-VI's cameras really moved by 0.34 deg between two days, and nothing says so.
Rule for a next step (no verdict or exit code changes), camera-imu rotation axes that are `stable`, at least four recordings:
 - the chi-square test over the recordings gives p below 0.001;
 - the recordings, sorted by value, split into two groups of at least two (the split with the smallest chi-square within the groups), and within the groups the scatter fits the std (p at least 0.01, both groups together);
 - the groups' weighted means differ by at least 0.2 deg.
The step names both groups and the difference, and asks whether something happened to the rig between them.
Adopt if all hold:
 a. recordings of an unmoved mounting (Hilti; TUM-VI within a day; TUM-VI over both days for pitch and yaw), each camera and axis: no step on a whole group;
 b. the same groups, 500 random subsets of 4, 6 and 8 recordings each where there are enough: a step on at most 1 % of the subsets, for each size pooled over the groups, and on at most 3 % for any single camera and axis;
 c. TUM-VI roll with all 11 recordings: a step on both cameras, and the two groups are exactly the two days;
 d. all choices of 3 recordings from each day, roll: a step on at least 80 %, and of the steps at least 95 % name exactly the days.
Otherwise report and ask.

Outcome. a, c and d hold. b holds pooled (0.4, 0.3 and 0.05 % for 4, 6 and 8 recordings) and misses the limit for a single camera and axis: Hilti cam1 roll gives a step on 16 of 500 random subsets of 4 (3.2 %, limit 3 %). Counting every subset afterwards gives 2.2 % (4), 2.6 % (6) and 0.9 % (8).
