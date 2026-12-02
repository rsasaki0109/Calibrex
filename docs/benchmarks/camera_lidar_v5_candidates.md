# Camera-LiDAR v5: why v4 failed, and the next candidate rule

**Status, 2026-12-01: refuted, 7 of 9 gates**
([result](#result-refuted-7-of-9-gates), [pre-registration](#pre-registration-2026-12-01)).
The v4 claim is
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

## Result (ran once, 2026-11-30): neither variant carried forward

The screen ran once on all 30 development logs
([screen](../assets/camera_lidar_v5/av2_temporal_half_screen.json)). The tool file it
ran is byte-identical to the one committed with this protocol (SHA-256 `0cf45f5d…`).
Its recorded `git_commit` is the branch head at run time, `f3fef4e6`. The protocol
commit, `043a8d37`, was held on a local branch so that it stayed out of an unrelated
pull request.

The v4 rule, replayed on the same snapshots, reproduces its development numbers: 3°
detection 0.894 and coverage 0.79. So the comparison runs on the inputs v4 was tuned on.

| 30 development logs | v4 rule | `any_axis` | `flag_confirmation` |
| --- | ---: | ---: | ---: |
| Judged baseline axes beyond 0.5° | 2 | 1 | 0 |
| Baseline fail verdicts | 0 | 0 | 0 |
| Judged turned-run axes beyond 1.0° | 3 | 1 | 2 |
| Judged baseline axes | 0.79 | 0.74 | 0.76 |
| Counted 3° turns flagged | 0.89 | **0.77** (needs ≥ 0.84) | **0.63** (needs ≥ 0.84) |
| Counted 1° turns flagged | 0.95 | 0.95 | **0.70** (needs ≥ 0.90) |

**What it shows.** Both variants remove wrong judgements, as the half-image screen did.
Both also lose detection: a half has only about 24 frames, and its raw estimate is too
noisy to vouch for a real turn.

- `any_axis` withholds 44 judged axes across the 180 turned runs, and 4 baseline axes. Most of
  these are real 3° turns, whose halves differ by more than 0.5°.
- `flag_confirmation` keeps every passing axis. It loses 1° and 3° turns that the full
  fit flags but whose halves do not both cross 0.5°.

**Lesson for the next candidate.** Every split tried so far (starts, image halves, edge
kinds, time halves) asks for the same answer from less evidence. Halving the evidence
costs more detection than the false optima are worth. A rule that only *adds* evidence
or a constraint keeps the full-data fit:

- more frames spread over the log, beyond the 48-frame cap;
- a second, independent cue, such as intensity edges or the down-facing LiDAR;
- a scene prior that rejects a fit placing LiDAR edges consistently on the road.

Such a rule is the next development candidate. No further screen has been run.

## Candidate: down-LiDAR agreement (protocol, committed before it ran)

An Argoverse 2 sweep merges two VLP-32C LiDARs, `up_lidar` (laser numbers 0–31) and
`down_lidar` (32–63). The v4 check fits the camera against the up LiDAR only.

The rule rests on this:

- A real camera error, or a turned candidate, moves the camera against both LiDARs alike.
- The false optima of 0fb7276f, 798354fc and 87e61f5a come from the up LiDAR's edges in
  one scene.
- The down LiDAR is a second, independent sensor. It has its own beams, its own vertical
  coverage and its own edges.

Unlike the split rules above, nothing is halved. The up fit keeps all of its data, and
the down fit is an additional, full-data opinion.

**Tool.** `tools/av2_down_lidar_agreement_screen.py`.

- `capture` downloads each development log's pinned members again and converts them with
  `down_lidar`. It captures the same seven runs (the baseline and 1° and 3° turns about
  each camera axis) and fits each with the frozen v4 rule. It keeps only the fits.
- The replay harness accepts only `up_lidar` conversions, so the tool substitutes the
  same reference check for `down_lidar`.
- `screen` replays the up fits from the 2026-11-28 snapshots and screens two rules against
  the v4 rule on the up LiDAR. Scoring uses the frozen v2 scorer.

The two rules:

- **`any_axis`**: a judged up axis is withheld (unchecked, with no forced warning) when
  the down fit's raw estimate of it differs from the up fit's by more than 0.5°.
- **`flag_confirmation`**: a judged up axis that does not pass is withheld unless the
  down fit also deviates from its candidate by more than 0.5°, with the same sign.

**Carried forward** under the same six criteria as the temporal-half screen.

**What was seen before this commit.** A trial run of `capture` on one log, 0fb7276f,
checked the pipeline. It ran in about 6 minutes, and all seven runs had 48 frames and
converged. Its fit values were not inspected, and its output was deleted so that the
screen captures it afresh. No other log was converted with `down_lidar`.

## Result (ran once, 2026-12-01): both rules meet every criterion

All 30 development logs were converted with `down_lidar`, and every one of their 210 runs
was fitted ([screen](../assets/camera_lidar_v5/av2_down_lidar_screen.json)). The tool file
that ran is byte-identical to the one committed with this protocol (SHA-256 `ab1d62f9…`).
Its recorded `git_commit`, `a5839544`, is that protocol commit.

The v4 rule, replayed on the up LiDAR, again reproduces its development numbers.

| 30 development logs | v4 rule | `any_axis` | `flag_confirmation` |
| --- | ---: | ---: | ---: |
| Judged baseline axes beyond 0.5° | 2 | **0** | **0** |
| Baseline fail verdicts | 0 | 0 | 0 |
| Judged turned-run axes beyond 1.0° | 3 | 1 | 2 |
| Judged baseline axes | 0.79 | 0.75 | 0.76 |
| Counted 3° turns flagged | 0.89 | 0.87 (needs ≥ 0.84) | 0.88 (needs ≥ 0.84) |
| Counted 1° turns flagged | 0.95 | 0.97 | 0.97 |
| Flagged vendor baselines | 2 | 0 | 0 |

**What it shows.** Where both fits judge an axis, the median difference between the up and
the down estimate is 0.05°. So the down fit agrees with the up fit when the up fit is
right, and does not cost the detection that the split rules cost.

- Both wrong baseline judgements were a yaw warning of +0.7° to +0.75° (04994d08 and
  19350c96). The down LiDAR read +0.15° and +0.2°. Both rules withhold them, so neither
  vendor calibration is flagged.
- The same false yaw optimum follows those two logs into their turned runs. Both rules
  withhold it there too.
- 0fb7276f's +3° y turn judged roll at −3.0°, a false optimum; the down LiDAR read +0.05°.
  Both rules withhold it.
- `any_axis` withholds 20 axes in all, 3 of them on baselines. `flag_confirmation` withholds
  12, 2 on baselines. It never withholds a passing axis.

**Decision.** Both rules are carried forward. Following the temporal-half protocol,
`flag_confirmation` is preferred because it cannot cost coverage on axes that pass.

**What this does and does not show.**

- This is development evidence on the 30 logs that shaped v4. It is not a claim.
- Five rules have now been screened on these logs (half-image, two temporal-half, two
  down-LiDAR). A v5 pre-registration must disclose all of them.
- The rule needs a second LiDAR that sees the camera's field of view. Argoverse 2 has
  one; many rigs do not. A check option would report the rule as unavailable there,
  not fall back silently.
- The next step is a v5 pre-registration on unread Argoverse 2 logs (the reserve
  validation or train logs), with `flag_confirmation` frozen before any of them is read.
  No such log has been read.

## Pre-registration (2026-12-01)

**Status: ran once; [refuted, 7 of 9 gates](#result-refuted-7-of-9-gates).** The claim, the 120 evaluation logs, the check
command, the scoring and the gates are in
[`av2_camera_lidar_v5_preregistration.yaml`](av2_camera_lidar_v5_preregistration.yaml),
frozen at the code commit it names.

**The rule as a check option.** `calibrex check --camera-lidar-lidar-agreement-deg 0.5`
runs `flag_confirmation` inside the check. When a bag holds two LiDARs that see the
camera's view, the check fits the camera to each of them. An axis that does not pass is
withheld, as `lidar_disagreement`, unless the other LiDAR's fit also deviates by more than
0.5° in the same direction. With one LiDAR the option changes nothing and says so in a
note. `calibrex convert av2 --extra-lidar down_lidar` writes the second LiDAR.

**Development values.** The evaluation harness, `tools/av2_camera_lidar_v5_evaluate.py`,
ran on all 30 development logs ([records](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v5/development)).
The check judged every up-LiDAR axis of all 210 runs as the screen's rule did
(`parity.json`, 0 mismatches). The gates follow from those values by the
[v4 gate rule](camera_lidar_v4_candidates.md#gate-rule-fixed-before-the-argoverse-2-development-results),
unchanged:

| Requirement | Development (30 logs) | Gate (120 logs) | v4 gate |
| --- | --- | --- | --- |
| Vendor calibration flagged | 0 of 28 | ≤ 0.15 | ≤ 0.25 |
| Worst judged baseline axis | 0.40° | ≤ 0.75° | ≤ 1.25° |
| Judged baseline axes | 0.76 | ≥ 0.5 | ≥ 0.5 |
| Worst judged turned-run axis | 1.30° | ≤ 2° | ≤ 4.5° |
| 3° turns missed | 8 of 64 | ≤ 0.25 | ≤ 0.2 |
| 3° turns judged right | 0 | none | none |
| 1° turns missed | 2 of 64 | ≤ 0.25 | ≤ 0.25 |
| Scored logs | 28 of 30 | ≥ 74 of 120 | ≥ 93 of 150 |

Three gates are tighter than v4's, because the rule removed every wrong baseline judgement
on development. One is looser: the rule withholds some flags, so more 3° turns are missed.

**Evaluation data.** The 120 validation logs that the v4 split left as reserve
([split](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v5/av2_split_v5.json),
`tools/av2_camera_lidar_v5_split.py`, from bucket listings alone). In the whole git
history, their IDs appear only in the two split files. The exposure policy of v4 applies:
the owner could not confirm that work outside git never opened Argoverse 2. The 700 train
logs stay unread.

**Disclosed.** The 30 development logs shaped five rules: half-image, two temporal-half
and two down-LiDAR. Only the last two were carried forward. The evaluation runs once,
from `main`, after the pre-registration is merged.

## Result: refuted, 7 of 9 gates

All 120 evaluation logs ran once from `main` at `be136df7`, whose `src/` and `tools/`
equal the frozen `8014e5aa`. Every log completed on its first attempt, so no rerun was
needed ([runs, scores and audit](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v5/evaluation);
`scores.json`; the audit `audit/av2_camera_lidar_v5_sota_audit.yaml`, which
`calibrex sota audit` records as refuted).

| Requirement | Result | Gate | Status |
| --- | --- | --- | --- |
| Failed logs | 0 of 120 | none | pass |
| Vendor calibration flagged | 3 of 104 scored (0.029) | ≤ 0.15 | pass |
| Worst judged baseline axis | **1.50°** (e1d68dde roll) | ≤ 0.75° | **fail** |
| Judged baseline axes | 235 of 312 (0.75) | ≥ 0.5 | pass |
| Worst judged turned-run axis | **3.85°** (bbd19ca1 yaw, 3° yaw turn) | ≤ 2° | **fail** |
| 3° turns missed | 42 of 235 (0.179) | ≤ 0.25 | pass |
| 3° turns judged right | 0 | none | pass |
| 1° turns missed | 17 of 235 (0.072) | ≤ 0.25 | pass |
| Scored logs | 104 of 120 | ≥ 74 | pass |

Sixteen logs were not usable: their baseline estimator refused, with too few usable
frames.

**What failed (post hoc; the verdict stands).**

- **e1d68dde.** The up LiDAR judges roll +1.50° from the published calibration and the
  down LiDAR reads +1.25°, so the rule confirms the flag. Both LiDARs agree, so either the
  published camera calibration of this log is off in roll, or a bias the two fits share
  (the same camera edges) moves both. The gate counts the published calibration as truth,
  and the audit cannot tell the two apart.
- **bbd19ca1, 3° yaw turn.** The up fit reads −0.85° where the turned candidate is +3°
  away, and judges yaw a warning, 3.85° from the truth. The down fit withholds yaw for
  edge disagreement, but its raw estimate still deviates the same way, and the rule
  counts a raw estimate as confirmation.
- Two more turned runs are past the gate: de9cf513 (1° yaw turn, the up fit reads 2.15°
  too far and the down fit confirms the sign at 1.15°) and 65387aee (3° yaw turn, roll
  judged 2.0° off; the down fit withholds roll for edge disagreement, and its raw
  estimate confirms the flag the same way).

**What held.** The rule did what it was built for on the baseline: 4 of 235 judged
baseline axes are more than 0.5° off (v4: 10 of 330), the vendor calibration is flagged
on 3 % of the logs (v4: 6 %), and no 3° turn is judged right (v4: 1). Coverage is 0.75
and 3° detection 0.821. The claim fails on the accuracy gates, which the development
values made twice as tight as v4's. Sign agreement is too weak as confirmation: it keeps
a reading whose size the other LiDAR does not support, and it accepts estimates the other
fit itself withheld. The 120 evaluation logs are now spent for camera-LiDAR.

**Next.** A screen of the rule's variants on these spent records, and the rule change it
led to, are on the [v6 page](camera_lidar_v6_candidates.md).
