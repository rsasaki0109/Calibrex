Written before any 240 s run of `check`. Post hoc, spent GrandTour missions; the tf is a reference, not truth. No limit or verdict changes.
Question: `check` says of an unchecked rotation axis with enough motion that "recording the same way again is not expected to help". Is that right for a longer recording?
Runs: `calibrex check --pairs imu-lidar`, STIM320 with the Hesai, tf in the right direction, first 240 s (2024-11-03 has 184 s) against the first 120 s already measured with the same version.
Axes counted: those that got this text at 120 s (yaw on 4 missions, roll and pitch on 2024-11-11).
The text is wrong, and is changed, if on those axes at the longer duration: at least a third are judged, or the rms of the reported std falls to 0.8 times or less (independent windows would give 0.71).
Otherwise the text stays. Either way it is reported if a newly judged axis is over its tolerance.
