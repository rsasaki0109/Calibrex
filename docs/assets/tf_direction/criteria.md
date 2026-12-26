Written before any measurement. Feature: `check` says in next steps that a tf source may be read in the wrong direction. The verdict never changes.
Rule: with the edges of one source (or all) inverted, every judged axis of every affected pair is within its tolerance, a pair that now warns or fails is among them, and the sum of squared error/tolerance over the affected pairs falls at least 9 times.
Worth shipping only if ALL hold:
 1. GrandTour (spent missions), real `calibrex check` runs of lidar-lidar with the tf as we first read it: the hint appears on every mission whose pair is judged; with the right direction it never appears.
 2. Simulated rigs (random mountings, one tf file inverted): when the pairs fail or warn from it and it is judged, the hint appears in >= 90 % of cases with a mounting that inverting moves by > 3 tolerances.
 3. False hints: at most 1 % over the stored check results of docs/ that warn or fail for another cause (injected or real errors), and at most 1 % in simulated rigs with a 1-5 deg / 5-20 cm error on one sensor.
--- after the first run (seen: criterion 3 failed, 43 of 3367 = 1.28 %; partial-rotation pairs detect badly too)
Rule 2: a pair counts only when roll, pitch and yaw are all judged; if a touched warn/fail pair is not so judged, no hint from it. Same criteria.
