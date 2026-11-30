# Camera-LiDAR v5: why v4 failed, and the next candidate rule

**Status, 2026-11-30: development only. No v5 pre-registration exists.** The v4 claim is
refuted, 7 of 9 gates ([result](camera_lidar_v4_candidates.md#result-refuted-7-of-9-gates)).
Its 150 Argoverse 2 test logs are spent. This page records what the two failures have in
common, what data is left for a v5 claim, and the protocol of the next development screen.
The protocol was committed before the screen ran.

## What v4 got wrong

v4 failed two gates, each on a single log:

- **798354fc (baseline).** The check judged roll at −2.0° from the published calibration
  and failed the vendor calibration. Pitch and yaw were withheld or unobserved.
- **87e61f5a (camera turned +3° about camera-x).** The fit stayed at the turned candidate
  and judged roll as passing, 3.1° from the published calibration.

Both failures have the same shape. On one scene, the edge objective has an optimum that
the published calibration does not have. In v4, two kinds of edges (along-beam and
cross-beam) both pointed at that optimum, so the edge-kind agreement rule kept the axis.
In the development data, at most one kind ever held a wrong optimum. The rule assumed
that held in general, and it did not.

Everything else held on the test logs, at about its development values:

- the vendor calibration was flagged on 6 % of logs;
- coverage was 0.81;
- 3° detection was 0.855, and 1° detection was 0.952.

The failures are not spread over many logs. A rule that removes these two kinds of single
wrong judgements without losing coverage or detection would pass every v4 gate.

## Rules already tried against false optima

| Rule | Asks the same answer of | Outcome (development) |
| --- | --- | --- |
| Cross-start warning (opt-in) | disjoint starting points | every start reaches the false optimum on 0fb7276f |
| Half-image agreement | edges above and below the principal point | not carried forward: coverage 0.44, 3° detection 0.54 |
| Edge-kind agreement (v4) | along-beam and cross-beam edges | carried forward, then refuted on test (above) |

Each rule splits the evidence a different way. Splitting the image (half-image) loses the
vertical spread that tilt needs, so clean logs lose axes. Splitting by edge kind keeps
the whole image, but both kinds can see the same misleading structure.

## Candidate: temporal-half agreement

A calibration error lasts the whole recording. A false optimum comes from the scene: a
band of foliage near the horizon, or kerbs and car bottoms below it. While the vehicle
drives, the scene changes.

This candidate splits the frames in time order into a first half and a second half. Each
half keeps the whole image. It re-fits each half with the unchanged v4 rule and compares
the two fits. Two variants are screened:

- **`any_axis`**: a judged axis is withheld (unchecked, with no forced warning) when the
  two halves' raw estimates of it differ by more than 0.5°. This mirrors the half-image
  rule.
- **`flag_confirmation`**: only axes that do not pass are tested. Such an axis is withheld
  unless both halves deviate from the run's candidate by more than 0.5°, in the same
  direction as the full estimate. Passing axes stay as judged. This targets false alarms
  on the vendor calibration (798354fc), not missed turns (87e61f5a).

**What was seen before the rule was fixed.** A smoke run of the tool used one log,
0fb7276f, which has motivated earlier rules.

- Its baseline's v4 full fit read (+0.05, +0.10, +0.15)°. Its halves read
  (0.0, +0.05, +0.95)° and (−2.95, −0.65, −1.3)°. So the halves can disagree by about 3°
  on a run whose full fit is right. `any_axis` may cost coverage, as the half-image rule
  did, which is why `flag_confirmation` is screened beside it.
- On its seven runs, `any_axis` withheld roll on the +3° y turn and pitch on the +1° z
  turn. `flag_confirmation` withheld nothing.

No other log was replayed before this commit, and no score was computed.

## Screen protocol (one shot, development data)

**Data.** All 30 Argoverse 2 development logs whose seven saved runs are on disk, from the
2026-11-28 development capture: one baseline and six turned runs, at 1° and 3° about each
camera axis. These logs shaped the v4 rule, so the result is development evidence only.

**Tool.** `tools/av2_temporal_half_agreement_screen.py`. It replays every run with the v4
rule (`cross_beam_edges`, `edge_agreement_deg` 0.5), on all frames and on each temporal
half. Scoring uses the frozen v2 scorer. The tool refuses to overwrite its output.

**Carried forward**, as an opt-in check option, only if a variant meets all of these
against the v4 rule replayed on the same runs:

- fewer judged baseline axes beyond 0.5° of the vendor calibration;
- no more baseline fail verdicts;
- the flagged fraction of counted 3° trials drops by at most 0.05, and the same for 1°
  trials;
- no more judged turned-run axes beyond 1.0°;
- at least 0.5 of scored baseline axes judged.

Two variants are screened. If both pass, `flag_confirmation` is preferred, because it
cannot cost coverage. Testing two variants is a multiple comparison, and a v5
pre-registration must disclose it.

## Data left for a v5 claim

The 120 reserve validation logs and the 700 train logs of Argoverse 2 are unread
([split](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v4/av2_split.json)).
A v5 claim would be pre-registered on a fixed subset of them, with the exposure policy of
the [v4 candidates](camera_lidar_v4_candidates.md#exposure-policy-owners-decision-2026-11-01).
The 150 spent test logs can serve as development data. Their saved evidence holds no
replay snapshots, though, so using them would mean downloading them again.
