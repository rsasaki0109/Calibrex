# Camera-LiDAR v6: the second-LiDAR rule, made to agree in size

**Status, 2026-12-02: pre-registered, not yet run**
([pre-registration](#pre-registration-2026-12-02)). The v5 claim is refuted, 7 of 9 gates
([result](camera_lidar_v5_candidates.md#result-refuted-7-of-9-gates)). This page records a
screen of variants of its rule on spent data, the rule change that came out of it, and the
v6 claim that tests it on 120 unread train logs. The screen was written after the v5
failures were read, so it is development evidence, not a test.

## What v5 got wrong

The v5 rule (`flag_confirmation`) keeps a judged up-LiDAR axis that does not pass only
if the fit of the same camera to the down LiDAR also deviates by more than 0.5° in the
same direction. Two kinds of failure got through it:

- **Agreement in sign, not in size.** On a 1° yaw turn of de9cf513, the up fit read
  3.15° and the down fit 1.15°. Both are positive, so the rule kept the up reading, which
  is 2.15° from the truth. A real camera error moves the camera against both LiDARs by
  the same amount.
- **A reading the other fit had itself withheld.** On a 3° yaw turn of bbd19ca1, the down
  fit withheld yaw for edge disagreement, but its raw estimate still confirmed the up
  fit's wrong reading. The up fit judged yaw 3.85° from the truth.

The third failure, e1d68dde, is different. Both LiDARs read roll about 1.3 to 1.5° off
the published calibration, in every run of the log. That looks like an offset in the
published calibration itself, which no LiDAR-agreement rule can (or should) remove. The
gate counts it as an error, because the published calibration is the reference.

## Screen (spent data, 2026-12-02)

Every v5 run published both fits' evidence, so a rule can be replayed without a new fit.
[`tools/av2_lidar_agreement_rule_screen.py`](https://github.com/rsasaki0109/Calibrex/blob/main/tools/av2_lidar_agreement_rule_screen.py)
rebuilds each fit's per-axis estimates from its evidence with the check's own code, applies
a rule, judges the axes again and scores the logs with the frozen v5 scorer's functions.
Replayed, the v5 rule equals every published up-LiDAR judgement: 1050 runs, 0
mismatches. The data are the 30 development logs and the 120 v5 evaluation logs, all
spent ([result](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v6/rule_screen.json)).

The rules differ only in what confirms a judged axis that does not pass. `other` is the
down fit's raw reading of the axis; "judged" means the down fit kept that axis itself.

| Rule | Confirmed when | Worst turned-run axis | 3° missed | 1° missed |
| --- | --- | --- | --- | --- |
| none (v4) | always | 5.00° | 0.134 | 0.059 |
| `flag_confirmation` (v5) | `other` beyond 0.5°, same sign | 3.85° | 0.167 | 0.064 |
| `judged_confirmation` | and judged | 2.15° | 0.224 | 0.130 |
| **`magnitude_confirmation`** | **and within 0.5° of the up reading** | **1.50°** | **0.187** | **0.080** |
| `judged_magnitude_confirmation` | and judged, and within 0.5° | 1.50° | 0.234 | 0.137 |
| `magnitude_1deg_confirmation` | and within 1° | 2.00° | 0.181 | 0.064 |
| `judged_magnitude_1deg_confirmation` | and judged, and within 1° | 1.50° | 0.227 | 0.130 |

On all 132 scored logs, every rule gives the same worst judged baseline axis, 1.50°
(e1d68dde roll), and judges no 3° turn right. Every agreement rule flags the published
calibration on 3 logs (9 with no rule) and judges 0.755 of the baseline axes (0.770 with
no rule).

**Result.** `magnitude_confirmation` removes both v5 failure kinds for a small cost:
3° detection drops from 0.833 to 0.813 and 1° detection from 0.936 to 0.920. Requiring the
other fit's own judgement costs about twice as much detection and adds nothing once the
sizes must agree. Under `magnitude_confirmation`, every judged error above 1.25° is
e1d68dde's roll.

## The rule change

`calibrex check --camera-lidar-lidar-agreement-deg DEG` now confirms an axis only when
the other LiDAR's fit deviates by more than DEG in the same direction **and** reads within
DEG of this fit. The option stays experimental and opt-in; with one LiDAR it still
changes nothing. The v5 audit is unaffected: it ran from its frozen commit.

## Pre-registration (2026-12-02)

**Status: pre-registered, not yet run.** The claim, the 120 evaluation logs, the check
command, the scoring and the gates are in
[`av2_camera_lidar_v6_preregistration.yaml`](av2_camera_lidar_v6_preregistration.yaml),
frozen at the code commit it names. The check command is v5's; only the rule behind
`--camera-lidar-lidar-agreement-deg 0.5` changed.

**Evaluation data.** All 150 Argoverse 2 validation logs and all test logs are spent, so
the evaluation logs are the first 120 of the 700 train logs by log ID
([split](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v6/av2_split_v6.json),
`tools/av2_camera_lidar_v6_split.py`, from bucket listings alone; 30.1 GB, every log
complete). Before the split was committed, none of the 120 IDs appeared anywhere in the
git history or the working tree. The exposure policy of v4 applies: the owner could not
confirm that work outside git never opened Argoverse 2. The other 580 train logs stay
unread.

**Development values.** The 150 spent logs of the screen above, under
`magnitude_confirmation`. The gates follow from them by the
[v4 gate rule](camera_lidar_v4_candidates.md#gate-rule-fixed-before-the-argoverse-2-development-results),
unchanged:

| Requirement | Development (150 logs) | Gate (120 logs) | v5 gate |
| --- | --- | --- | --- |
| Vendor calibration flagged | 3 of 132 | ≤ 0.1 | ≤ 0.15 |
| Worst judged baseline axis | 1.50° | ≤ 2.25° | ≤ 0.75° |
| Judged baseline axes | 0.755 | ≥ 0.5 | ≥ 0.5 |
| Worst judged turned-run axis | 1.50° | ≤ 2.5° | ≤ 2° |
| 3° turns missed | 56 of 299 | ≤ 0.25 | ≤ 0.25 |
| 3° turns judged right | 0 | none | none |
| 1° turns missed | 24 of 299 | ≤ 0.25 | ≤ 0.25 |
| Scored logs | 132 of 150 | ≥ 70 of 120 | ≥ 74 of 120 |

The accuracy gates are looser than v5's because e1d68dde's roll, which both LiDARs agree
on, is now among the development logs. The pre-registration names that as a risk: a
train log whose published calibration is off by more than 2.25° in a way both LiDARs see
would refute the claim, although the check may be right.

**The harness matches the screen.** The evaluation harness,
`tools/av2_camera_lidar_v6_evaluate.py`, ran on the 30 v4 development logs
([records](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v6/development)).
`tools/av2_camera_lidar_v6_parity.py` compares each of its 210 runs with the screen's
replay of the same run: all 210 match, in the verdict and in every judged rotation
axis's status
([parity.json](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v6/development/parity.json)).
On these 30 logs the harness's scores pass every gate except the 70-log count, which
30 logs cannot reach
([scores.json](https://github.com/rsasaki0109/Calibrex/blob/main/docs/assets/camera_lidar_v6/development/scores.json)).

**Disclosed.** The rule was chosen after the v5 failures were read, from seven rules
replayed on the 150 logs that also set the gates. The evaluation runs once, from `main`,
after the pre-registration is merged.

## Result: refuted, 7 of 9 gates

All 120 evaluation logs ran once from `main` at `3477580d`, whose `src/` and `tools/`
equal the frozen `a8ff890a`. Three logs (00a6ffc1, 0b97f5dd, 2b443c95) failed their first
attempt because the kernel killed one check each for lack of memory (exit −9, two runners
in parallel; the kernel log records the three kills). Under the rerun policy each ran a
second attempt, with one runner, and completed. Both attempts are published
([runs, scores and audit](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v6/evaluation);
`scores.json`; the audit `audit/av2_camera_lidar_v6_sota_audit.yaml`, which
`calibrex sota audit` records as refuted).

| Requirement | Result | Gate | Status |
| --- | --- | --- | --- |
| Failed logs | 0 of 120 | none | pass |
| Vendor calibration flagged | 2 of 111 scored (0.018) | ≤ 0.1 | pass |
| Worst judged baseline axis | 1.05° (22dcf96c yaw) | ≤ 2.25° | pass |
| Judged baseline axes | 268 of 333 (0.80) | ≥ 0.5 | pass |
| Worst judged turned-run axis | **4.15°** (2501c6d0 roll, 3° roll turn) | ≤ 2.5° | **fail** |
| 3° turns missed | 45 of 268 (0.168) | ≤ 0.25 | pass |
| 3° turns judged right | **1** (11420316, 3° yaw turn) | none | **fail** |
| 1° turns missed | 24 of 268 (0.090) | ≤ 0.25 | pass |
| Scored logs | 111 of 120 | ≥ 70 | pass |

Nine logs were not usable: their baseline estimator refused, with too few usable frames.

**What failed (post hoc; the verdict stands).** Neither failure is one the second-LiDAR
rule can see: in both runs the down LiDAR's fit does not judge the turned axis.

- **2501c6d0, 3° roll turn.** The up fit reads roll −1.15° where the turned candidate is
  about +3.5° away (baseline +0.5°), and flags it: the flag is right, the reading is not.
  The down fit's raw roll estimate deviates the same way and within 0.5°, so the rule
  keeps the flag, and the gate scores the reading 4.15° from the truth.
- **11420316, 3° yaw turn.** The up fit reads yaw −0.15° (baseline −0.35°): it does not
  move with the 3° turn, and the axis passes. The rule only reviews axes that do not
  pass, so it cannot withhold this one.

**What held.** Only one judged baseline axis is more than 0.5° off (v5: 4 of 235, v4: 10
of 330), the vendor calibration is flagged on 2 % of the logs (v5: 3 %), coverage rose
to 0.80 (v5: 0.75), and 83 % of 3° turns were flagged. The rule that v6 changed did what
the screen said. The claim fails on the two failure kinds that are left: a fit that
flags a turn with a wrong reading, and a fit that does not follow a turn at all. Both
are about the fit's sensitivity on the turned axis, not about false optima on the
baseline. The 120 evaluation logs are now spent for camera-LiDAR; 580 train logs remain
unread.
