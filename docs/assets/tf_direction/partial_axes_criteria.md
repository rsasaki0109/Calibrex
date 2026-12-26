Written before any run. Question: can the direction hint also cover pairs without all three rotation axes judged, by pooling axes and pairs?
Rule 3 (added to the shipped rule, which stays): an unjudged rotation component is taken as zero, only while the rotations stay under 10 deg.
Pooled over the touched pairs, every judged axis is within tolerance when inverted, squared errors fall >= 9x, and at least N judged axes move by more than their tolerance. N in {2,3,4} is tried; N is chosen on simulated rigs only (seed 0), then measured on seed 1 and on the stored results.
Shipped only if, with that N:
 1. simulated rigs with one sensor 1-5 deg / 5-20 cm off: wrong hints <= 1 % for every number of pairs (1, 2, 3) and mounting kind;
 2. stored docs results that warn or fail: shipped rule + rule 3 together <= 1 % wrong hints;
 3. it is useful: in simulated rigs whose pairs have no full rotation, tf inverted, and the relative rotation moved by < 10 deg (beyond that the estimators do not converge), the hint appears in >= 50 % of the cases that warn or fail, for 2 and 3 pairs;
 4. at least one real recording with partly judged pairs shows it for the wrong direction and not for the right one.
--- after seed 0: N = 3 chosen (the largest N that meets criterion 3 for 2 and 3 pairs). Seed 1 adds, as a harder case, an error about one axis only.
--- result with N = 3: criteria 1-3 met, criterion 4 NOT met. 2024-11-02: one imu-lidar pair judged on two axes, both explained by the inversion, two moved axes < 3, no hint. 2024-11-11: no axis judged.
--- second round, written before its real runs. N = 2, chosen after seeing the above. Already measured: seed 1 at most 0.25 % wrong; stored results stay at 21 of 3367.
Real test on three missions not run for this question: 2024-11-03-07-52-45, 2024-11-04-13-07-13, 2024-11-14-13-45-37 (first 120 s, STIM320 with Hesai and Livox, imu-lidar only).
(Known beforehand: over 180 s of these missions the odometry behind imu-lidar agreed with the inverted tf on every judged axis.)
N = 2 ships only if: the hint never appears for the right direction; it appears for the wrong direction in at least one mission; and in every mission where a wrong-direction pair warns or fails with two or more judged rotation axes, it appears.
If no such pair occurs, the test says nothing and N = 2 does not ship.
--- result with N = 2: NOT met. Right direction: no hint in 3 of 3. Wrong direction: a pair warned with two judged rotation axes in all 3 missions, the hint appeared in 1. In the other two every axis is within tolerance when inverted, but the squared errors fall only 4 and 6 times. The rule is not adopted, and not loosened further.
