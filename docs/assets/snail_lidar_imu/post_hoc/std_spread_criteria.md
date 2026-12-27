Written before any spread is computed. Post hoc, spent Snail-Radar results (stored *_score.json, reference candidate). No new data, no audit verdict changes.
Question: does the reported std of a *judged* imu-lidar rotation axis (std <= 0.1 deg, 300 s) fit the spread between sequences, per platform (handheld, e-bike, SUV)? Only judged axes are stored, so unjudged ones cannot be tested.
Main data: X36D (one rigid mount assumed for all days). MTi-3 only from 2023-12-08, because its mount moved before.
ratio = sqrt(sum(((e - weighted mean)/std)^2)/(n-1)) per axis within one platform and IMU; needs n >= 5.
Fits: ratio <= 1.3. Too small: ratio >= 1.5 (between: undecided). A platform counts as too small if any of its axes with n >= 5 is.
Text: if the SUV or the e-bike is too small, `estimate`'s note and the docs name driven rigs too; if every tested axis fits, the docs say so and the note stays; if n < 5 everywhere, only record that.
