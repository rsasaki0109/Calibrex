# Camera-LiDAR v4: unread-data candidates (metadata survey)

**Status, 2026-11-01: metadata only. No pre-registration exists and no candidate
sensor payload has been read.** KITTI raw and KITTI-360 are spent for
camera-LiDAR ([v3 KITTI-360 page](kitti360_camera_lidar_v3_prep.md)). A v4 check
claim needs recordings from other dataset families. The research plan's final
gate asks for two families and an independent rig anyway. This page records
which candidates exist, what of them this repository has read, and the exposure
policy the owner chose.

## Exposure policy (owner's decision, 2026-11-01)

The owner cannot say whether work outside git ever opened these candidates'
camera images or point clouds. They chose to **use them with that disclosed**,
not to treat them as spent. A pre-registration on them must state two things:
that the repository's history shows them unread (or what it read), and that the
owner could not confirm exposure outside git. The resulting claim is weaker than
one with confirmed exposure, and must say so. KITTI-360's candidates stay
spent, because the owner's answer there included "opened".

## Candidates

| Family | Access from the cloud | Read by this repository | Role |
| --- | --- | --- | --- |
| **Argoverse 2 sensor** | anonymous S3 listing, `s3://argoverse/datasets/av2/sensor/` | nothing; the name appears in no commit | primary candidate |
| **Boreas** | anonymous S3 listing, `boreas.s3.us-west-2` | INS-LiDAR read LiDAR, Applanix and calibration of `2020-11-26-13-58` and `2020-12-01-13-26`, and listed `2020-12-04-14-00`'s calibration. No camera image of any sequence was read | second family |
| A2D2 | anonymous S3 | one public camera-LiDAR pair (2 frames) in the research plan's smoke | **excluded**: its LiDAR is distributed already mapped into each camera's view, so the extrinsic has no independent reference |
| nuScenes, Waymo, PandaSet | registration or authenticated download | nuScenes mini for radar | not reachable from this environment without credentials |

### Argoverse 2 sensor dataset

There are 700 train, 150 validation and 150 test logs. One validation log
(`02678d04-…`, its listing only) has 157 LiDAR sweeps over about 15.6 s, which
are 10 Hz feather files, 151 MB in all. It also has 319 `ring_front_center`
JPEGs at 20 Hz (96 MB), seven ring and two stereo cameras, per-log
`calibration/` and `city_SE3_egovehicle.feather` poses. The LiDAR points are in
the ego-vehicle frame. The camera's ego extrinsic is therefore the
camera-LiDAR calibration a check would judge, and the per-log calibration is
its reference. Logs are about 15 s long, so the check's short-recording frame
spread applies. Reading feather files needs `pyarrow`, an optional adapter
dependency in the same way OpenCV is.

### Boreas

The bucket has 126 top-level prefixes, including calibration-only and object
releases. Sequences run from 2020 to 2025. One sequence (`2020-12-04-14-00`)
lists 24,510 camera images (73.9 GB) and 11,923 LiDAR scans (59.6 GB) over
about 20 minutes. Its `calib/` folder holds `P_camera.txt`,
`T_camera_lidar.txt` and `T_applanix_lidar.txt`. An INS-LiDAR adapter for
Boreas LiDAR and Applanix already exists. A camera path does not.

## Argoverse 2 converter (development, 2026-11-01)

`calibrex convert av2`
([tutorial](../tutorials/calibrex_check.md#converting-an-argoverse-2-sensor-log))
writes one log's camera, one LiDAR in its own sensor frame and the poses. One
validation log is now development data: `02678d04-cc9f-3148-9f95-1ba66347dff9`,
about 247 MB fetched (front centre camera, both LiDARs, calibration and poses).
On it the check passes the vendor calibration with all three rotation axes
judged. With the LiDAR left in the ego frame it judged none, which is why the
converter moves points back into the sensor frame.

## Argoverse 2 split (metadata only, 2026-11-01)

`tools/av2_camera_lidar_v4_split.py` fixed the split from anonymous bucket
listings alone ([split](../assets/camera_lidar_v4/av2_split.json)):

| Role | Logs | Rule | Members pinned |
| --- | ---: | --- | ---: |
| Development | 30 | the first 30 validation logs by log ID | 7.7 GB |
| Evaluation | 150 | every test log | 37.7 GB |
| Reserve, never read | 120 validation, 700 train | everything else | – |

The members a `calibrex convert av2` run reads are the two calibration tables,
the poses, every LiDAR sweep and every `ring_front_center` image. They are
pinned per log by the SHA-256 of their sorted key, size and ETag lines. All 180
chosen logs have every member, with 155–197 sweeps and 319–399 images each.
The one log already read for the converter (`02678d04-…`) is the first
development log. No other payload has been read.

## Gate rule, fixed before the Argoverse 2 development results

This rule was committed before any development check ran on Argoverse 2. The
one log read so far was read only to build the converter. The gates follow from
the rule once the 30 development logs have run. Development values come from
those logs, scored by the frozen v2 scorer under the default rule. KITTI raw and
KITTI-360 are reported beside them and set no gate. The rules are v2's,
unchanged, except one:

- **Judged-axis error, baseline and turned runs.** 1.5 times the worst
  development value, rounded up to the next 0.25°.
- **Judged-axis coverage.** The development rate divided by 1.5, rounded down
  to the next 0.25.
- **Scored logs.** The development rate divided by 1.5, rounded down to a whole
  number of the 150 logs.
- **3° turns missed.** The one-sided 95 % exact binomial upper bound of the
  development miss rate (the rule of three when none is missed), rounded up to
  the next 0.05.
- **1° turns missed.** 0.25.
- **3° turns judged right, failed logs.** None allowed.
- **Vendor calibration flagged (the change).** The binomial allowance above,
  from the development rate, where v2 allowed none. On KITTI-360's spent
  development data the default rule flagged the vendor calibration on 1 of 22
  segments. The cause was a scene-dependent bias lasting the whole minute,
  which no single recording can reveal
  ([cause](kitti360_camera_lidar_v3_prep.md#cause-of-the-0002-s04-flag-post-hoc-spent-data-only)).
  "None allowed" would test the reference's luck on 150 logs, not the check.
  The claim must therefore state its vendor-flag rate.

The secondary claim measures the opt-in warning
(`--camera-lidar-start-agreement-deg 0.5`, replayed on the same inputs). Its
baseline warning rate and its run-level 3° and 1° miss rates get the binomial
allowance, and its judged-axis errors the 1.5× rule. If the development batch
already fails a gate derived from itself, the pre-registration records that.
It is not tuned away.

## First development batch (converter superseded, 2026-11-01)

The first batch ran all 30 development logs from commit `b1f3a20b`, with no
failed attempt ([receipts](../assets/camera_lidar_v4/av2_dev_20261101/gates.json)).
Its converter applied the distributed `k1..k3` and each point's `offset_ns`.
The default rule flagged the vendor calibration on **12 of 28** scored logs.
Judged baseline axes reached 4.5° from it, and turned-run axes 8.75°. The
gates the rule derives from those numbers (6.75°, a 0.6 vendor-flag
allowance) would make any claim empty.

Probes on four development logs changed one choice at a time. Zeroing the
distortion turned 19f53e16 from −4.5° to a pass, and 15ec0778's judged axis
from fail to pass. A sweep snapshot instead of per-point offsets also
turned 19f53e16 to a pass. 0fb7276f (about 2 m/s) kept a 2.75–2.9° roll
error either way. `av2-api` itself projects with `K` alone, and moves a whole
sweep with one ego pose. So the converter was changed to follow it (commit
`0364679d`), not to fit those four logs. The batch is re-run on all 30 logs
with the corrected converter, and the gates come from that run. These first
receipts stay as history.

## Second development batch (av2-api conventions, 2026-11-01)

All 30 development logs ran again from commit `76901adc`, with no failed attempt
([receipts and gates](../assets/camera_lidar_v4/av2_dev_r2_20261101/gates.json)).
The rule committed above gives:

| Requirement | Development (default rule) | Gate by the rule |
| --- | --- | --- |
| Vendor calibration flagged | 7 of 28 scored (first batch: 12) | ≤ 0.45 |
| Worst judged baseline axis | 3.00° (first batch: 4.5°) | ≤ 4.5° |
| Worst judged turned-run axis | 7.12° | ≤ 10.75° |
| Judged baseline axes | 0.75 (first batch: 0.51) | ≥ 0.5 |
| Scored logs | 28 of 30 | ≥ 93 of 150 |
| 3° turns missed / judged right | 5 of 63 / 0 | ≤ 0.2 / none |
| 1° turns missed | 6 of 63 | ≤ 0.25 |

The opt-in warning misses 1 of 61 3° turns and 2 of 61 1° turns by the run
verdict. It warns on 8 of 28 baselines.

Most logs now judge every axis within ±0.5° of the vendor calibration. The
exceptions are of two kinds:

- **Camera-x rotation (vertical tilt).** It reads −3.00° (0fb7276f), −1.75°
  (05fa5048), −1.50° (214e388e), and about −0.6° on two more, with reported
  stds of 0.04–0.09°.
- **Yaw.** It reads +0.6° to +0.8° on three logs, with a std of 0.03°.

The calibrations differ between logs, but two logs with the same calibration
read −1.45° and +0.10°. So the exceptions belong to the log, as on KITTI-360,
not to the calibration. Every one of the large tilt readings has the same sign,
which a scene effect alone would not explain. The cause is open.

### Tilt investigation on 0fb7276f (post hoc, development data)

The default check on this log reads camera-x −3.0°. The diagnostics below
changed nothing in the check:

- **The objective genuinely prefers the tilt.** Along camera-x, the pooled edge
  objective of the saved inputs peaks at −2.5° (score 0.019) and drops to 0.003
  at the vendor calibration. Two clean logs (02678d04, 070bbf42) peak sharply
  at 0°, and 05fa5048 peaks near −1.5°. So the axis is not merely weakly
  constrained.
- **The ego hood is not the cause.** The `up_lidar`'s edge points fall in a band
  around the horizon (image rows about 800–1100 of 2048), far above the hood at
  the bottom of the image.
- **The forward cameras share it.** The same log was converted for five ring
  cameras, each checked against its own vendor calibration:

| Camera | Verdict | Camera-x reading |
| --- | --- | ---: |
| front centre | fail | −3.0° |
| front left | inconclusive (no axis judged) | −3.0° |
| front right | inconclusive (no axis judged) | −3.0° |
| side left | pass | +0.35° |
| side right | pass | +0.15° |

A pitch error of the LiDAR extrinsic would show in the side cameras too, about
its camera-z axis, and it does not. A front-centre calibration error would not
appear in the front-left and front-right cameras, and it does. What remains is
something the forward views share. That is either their common scene (palm
fronds against the sky, whose LiDAR and image silhouettes may disagree
vertically) or a timing or motion effect along the direction of travel, which
displaces points radially from the focus of expansion. These two are not yet
separated.

Splitting the saved inputs (0fb7276f and 05fa5048, against two clean logs)
separates them:

| Subset of edge points | 0fb7276f | 05fa5048 | 02678d04 | 070bbf42 |
| --- | ---: | ---: | ---: | ---: |
| all | −2.50° | −1.50° | 0.00° | 0.00° |
| frames at under 0.5 m/s | −2.75° (2 frames) | – | −0.5° (1 frame) | – |
| above image row 950 (above the optical axis) | +0.25° | +1.50° | 0.00° | +0.25° |
| at or below row 950 | −2.50° | −1.50° | 0.00° | 0.00° |
| depth 40–200 m | −2.75° | −2.75° | −0.25° | 0.00° |

- **Not motion.** Stationary frames carry the same tilt, and a clean log at
  11 m/s carries none.
- **Not a vertical translation error.** Points beyond 40 m carry it as well,
  and a translation error would fade with range.
- **It comes from edges below the optical axis.** Edges above it agree with the
  vendor calibration.

One mechanism fits, though it is not yet tested: near-side edge
quantization by sparse beams. At an object's top silhouette, the near-side
edge point is the last beam that hits the object, which lies below the true
silhouette by up to one beam spacing. At its bottom the bias reverses. A scene
whose below-axis edges are mostly tops (planters, car bodies, kerbs) would
bias tilt one way. Below the horizon the `up_lidar` is a 32-beam VLP-32C with
coarser spacing than KITTI's 64 beams. Beam spacing alone does not yet account
for 3°. A test would localise vertical depth edges between beams, or weight
them by beam spacing, on development logs.

**Follow-up: the vendor calibration is right, and the check finds a false
optimum.** Two further diagnostics settle the question:

- **The mechanism above does not apply.** Its edges come from range jumps
  along each beam, which are object sides, not tops. Keeping only edges with a
  neighbouring beam's edge at a similar azimuth and range kept 90 % of them and
  left every optimum unchanged (0fb7276f −2.50°).
- **The annotated cuboids align at the vendor tilt.** The log's 3D annotations
  were projected with the vendor calibration and with −2.5° tilt. At the
  vendor tilt, the vehicle, pedestrian and bollard boxes sit on their objects
  (the sedan's box spans roof to wheels). At −2.5° every box drops onto the
  road. The annotations come from the same LiDAR, so this is not an
  independent reference. It does show that the LiDAR-to-camera alignment
  under the vendor calibration is visibly right.

So on this scene the edge objective has a **false optimum**. The `up_lidar`'s
edges crowd a band around the horizon, mostly foliage and distant structure.
Moved down about 78 px, they land on the strong ground-level edges below
(kerb lines, car bottoms, building bases). Every start reaches it, so the
opt-in cross-start warning does not catch it on 0fb7276f or 214e388e. It
withholds the tilt only on 05fa5048. The split above does catch it: edges
above the optical axis agree with the vendor calibration, and edges below it
do not. An internal agreement test between those two halves is a candidate
for development. It would ask for the same answer from disjoint parts of the
image, much as the cross-start rule asks it from disjoint starts.

### Half-image agreement screen (protocol, committed before it ran)

This is a one-shot development screen. It is not a claim, and per-log forensics
stop here.

**Rule.** `tools/av2_half_image_agreement_screen.py` re-estimates every saved
run twice, from the LiDAR points projecting above the principal point and from
those at or below it, with the unchanged estimator. An axis the full run judges
is withheld (unchecked, with no forced warning) when the two halves' raw
estimates differ by more than 0.5°. A real calibration error moves both halves
alike. The raw estimates are compared because neither half of 0fb7276f alone
passes the evidence rules for tilt. Its halves read +2.95° and −0.75°, while
02678d04's read 0.0° and −0.1°. Those are the only two baselines inspected
before fixing the rule.

**Data.** Every development log whose seven saved runs are all still on disk
(23 of 30), scored with the frozen v2 scorer. These logs motivated the rule, so
the result is development evidence only.

**Carried forward**, as an opt-in check option, only if all of these hold
against the default rule on the same runs:

- fewer judged baseline axes beyond 0.5° of the vendor calibration;
- no more baseline fail verdicts;
- the flagged fraction of counted 3° trials drops by at most 0.05, and the same
  for 1° trials;
- no more judged turned-run axes beyond 1.0°;
- at least 0.5 of scored baseline axes judged.

**Result (ran once, 2026-11-02): `not carried forward`.**
([screen](../assets/camera_lidar_v4/av2_half_agreement_screen.json)). Two of
the six criteria fail:

| 23 development logs | Default rule | Half-image agreement |
| --- | ---: | ---: |
| Judged baseline axes beyond 0.5° | 7 | 1 |
| Baseline fail verdicts | 2 | 0 |
| Vendor calibration flagged (warn or fail) | 6 logs | 1 log |
| Judged turned-run axes beyond 1.0° | 24 | 5 |
| Judged baseline axes | 0.75 | **0.44** (needs ≥ 0.5) |
| Counted 3° turns flagged | 0.89 | **0.54** (needs ≥ 0.84) |
| Counted 1° turns flagged | 0.87 | 0.86 |

The rule removes almost every confidently wrong judgement, but half an image
gives noisy raw estimates. Clean logs therefore lose axes too (17 of 23 lose
at least one), and turned runs lose the axis that was turned. As committed,
it is recorded and not adopted. Per-log forensics on Argoverse 2 stop here.

## Third development batch and cross-beam edges (2026-11-28)

**Status: development only. No v4 claim is frozen, and the 150 evaluation logs stay
unread.**

### The batch had stopped matching its own replays

`a6e64ef1` (2026-11-21) made the check read depth-edge beams from the points as
measured, before they are moved to the image time. The v3 replay snapshots kept only
the moved points. A replay then found different beams from the real check (02678d04
baseline: 79 median rings replayed, 71 captured), and the batch failed its parity
check on the first log. `48d19adf` stores the measured points in the snapshots
(`has_measured_points`; older snapshots still load). All 30 development logs then ran
from commit `aae0ce76` with no failed attempt
([receipts and gates](../assets/camera_lidar_v4/av2_dev_r3_20261128/gates.json)).
The second batch predates `a6e64ef1`, so its numbers are not those of the current check.
The current default rule gives:

| Requirement | Second batch | Third batch (current check) | Gate by the rule |
| --- | --- | --- | --- |
| Vendor calibration flagged | 7 of 28 | 9 of 28 | ≤ 0.5 |
| Worst judged baseline axis | 3.00° | 2.80° | ≤ 4.25° |
| Worst judged turned-run axis | 7.12° | 7.47° | ≤ 11.25° |
| Judged baseline axes | 0.75 | 0.76 | ≥ 0.5 |
| 3° turns missed / judged right | 5 of 63 / 0 | 8 of 64 / 0 | ≤ 0.25 / none |
| 1° turns missed | 6 of 63 | 7 of 64 | ≤ 0.25 |

### Cross-beam depth edges (opt-in, replayed on the same inputs)

The default edges are range jumps along a beam. These are the sides of objects, so they
fix the camera's tilt only through their ends. `cross_beam_edges` (opt-in, `aae0ce76`)
adds near-side range jumps between vertically adjacent beams at one azimuth. These
are object tops and undersides, and each is placed halfway between the two beams. A
jump counts only when it is three times the range change to the other side, so a flat
road gives none. The option was written after the tilt diagnosis above and tried on
0fb7276f before the full replay. The replay ran every log once
([per-log comparisons and gates](../assets/camera_lidar_v4/av2_dev_r3_20261128/cross_beam/gates.json)):

| 28 scored development logs | Default | Cross-beam |
| --- | ---: | ---: |
| Vendor calibration flagged (warn or fail) | 9 | 4 |
| Judged baseline axes beyond 0.5° | 10 | 4 |
| Worst judged baseline / turned-run axis | 2.80° / 7.47° | 1.40° / 3.00° |
| Judged baseline axes | 0.76 | 0.81 |
| 3° turns missed | 8 of 64 | 6 of 68 |
| 1° turns missed | 7 of 64 | 4 of 68 |
| 3° turns judged right | 0 | **1** (22052525, camera-x +3°) |
| 1° turns judged right | 5 | 3 |

Cross-beam edges halve the wrong judgements and the vendor flags, and they keep the
coverage. 0fb7276f goes from fail (camera-x −2.8°) to inconclusive. 05fa5048 and
214e388e still fail, at −1.4° and −1.25°. The rule's gates from these values would be
2.25°, 4.5° and a 30 % vendor-flag allowance. However, the development batch already
breaks its own "no 3° turn judged right" gate. On 22052525 the camera turned +3° about
camera-x stays where it starts, and the cross-beam evidence judges it right. The
default rule flags that turn. **So the option is not carried forward as it stands.** A
v4 freeze with it would expect several such cases on 150 logs.

### Diagnostics on 0fb7276f (post hoc, development data)

These diagnostics changed nothing in the check:

- **Not the lens model.** Scaling the published `k1..k3` from −1 to +1 leaves the
  objective's camera-x maximum at −2.75° to −3.0°. On 02678d04 the pinhole projection
  (0) scores best, so the images are already undistorted, as `av2-api` assumes.
- **Not the edge's orientation.** Scoring along-beam edges only against the horizontal
  image gradient (vertical image edges) still peaks at −2.5°.
- **Not a range effect.** Edge points at 20–40 m and beyond 40 m both peak at −2.75°
  to −3.5°. Only those within 20 m with cross-beam edges peak near the vendor
  calibration (+0.25°).
- **The beams are smeared in the measured points.** Argoverse 2 sweeps are already
  motion-compensated into one ego pose. Moving frames therefore show 37–88 elevation
  clusters for the 32-beam `up_lidar`, with elevations down to −43°, while the stationary
  frames show 32. Whether this causes the tilt is not tested.

### Cross-beam agreement screen (protocol, committed before it ran)

This is a one-shot development screen. It is not a claim.

**Rule.** `tools/av2_cross_beam_agreement_screen.py` compares, run by run, the
cross-beam fit with the default fit of the same saved inputs. The default fit uses
along-beam edges only. An axis the cross-beam fit judges is withheld (unchecked, with
no forced warning) in two cases:

- the two fits' raw estimates of it, relative to the run's candidate, differ by more
  than 0.5°;
- either fit returned no transform.

A real calibration error moves both fits alike. The two failures above were each held
by one fit only. On 0fb7276f the default fit stayed at camera-x −2.8°. On 22052525
the cross-beam fit stayed at a +3° turn.

**Data.** The published estimator outputs of the third batch, all 30 development
logs, with no sensor data. The screen first checks that rescoring both fits reproduces
their published scores, then scores them with the frozen v2 scorer. These logs
motivated the rule, so the result is development evidence only.

**Carried forward**, as the cross-beam check option for a v4 freeze, only if all of
these hold against the default rule on the same runs:

- fewer judged baseline axes beyond 0.5° of the vendor calibration;
- no more baseline fail verdicts;
- the flagged fraction of counted 3° trials drops by at most 0.05, and the same
  for 1° trials;
- no more judged turned-run axes beyond 1.0°;
- at least 0.5 of scored baseline axes judged;
- no 3° trial judged right.

**Harness correction before any result.** The first run stopped on 02678d04, at the
check that rescoring reproduces the published scores. It stopped before any
withholding or metric was computed. The screen rebuilds each candidate from the
artifact's quaternion, so its errors agree with the published ones to about 1e-14°,
not bit for bit. The check now uses the replay tool's tolerance, 1e-9. The second run
stopped at the same check, on 19f53e16. The cross-beam x+1 turn sits on a verdict
bound there, so round-off made it warn instead of fail. The screen now reads each run's
exact candidate from the snapshot arrays
([`candidates.json`](../assets/camera_lidar_v4/av2_dev_r3_20261128/candidates.json),
digest-checked against each `snapshot.json`). The rule and the criteria are unchanged.

**Result (ran once, 2026-11-29): `not carried forward`**
([screen](../assets/camera_lidar_v4/av2_dev_r3_20261128/cross_beam_agreement_screen.json)).
One of the seven criteria fails:

| 28 scored development logs | Default | Cross-beam | Agreement |
| --- | ---: | ---: | ---: |
| Judged baseline axes beyond 0.5° | 10 | 4 | 3 |
| Baseline fail verdicts | 3 | 2 | 2 |
| Vendor calibration flagged (warn or fail) | 9 | 4 | 3 |
| Judged turned-run axes beyond 1.0° | 33 | 14 | 13 |
| 3° turns judged right | 0 | 1 | 0 |
| 1° turns judged right | 5 | 2 | 1 |
| Judged baseline axes | 0.76 | 0.81 | 0.75 |
| Counted 3° turns flagged | 0.875 | 0.91 | **0.81** (needs ≥ 0.825) |
| Counted 1° turns flagged | 0.89 | 0.94 | 0.90 |

**Post hoc: the weaker fit holds the agreement back.** The rule loses eleven 3° turns
that the cross-beam fit flagged. In ten of them the cross-beam fit reads the turn at
about −3°. The default fit either misses the turn (eight cases, seven of them
camera-z) or reads it wrongly (camera-x turns on 15ec0778, 19f53e16 and 20bcd747,
with other axes off by 2.4–7.1°). Agreement then withholds the cross-beam fit's right
answer because the default fit is wrong. So the rule removes the one 3° turn judged
right, at the cost of turns the cross-beam fit had judged correctly. A rule that does
not lean on the along-beam fit would need its own protocol. One candidate is a fit
from cross-beam edges alone, or a cross-start check within the cross-beam fit. These
logs have now shaped two rules.

### Cross-beam alone agreement screen (protocol, committed before it ran)

This is a one-shot development screen and the second rule shaped by these 30 logs. It is
not a claim.

**Rule.** The along-beam fit was the weaker partner above. This screen compares the
cross-beam fit with a fit from the cross-beam edges alone instead (`cross_beam_edges`
with `along_beam_edges=False`, an opt-in development option). Both fits use the same
saved inputs and the unchanged estimator. An axis the cross-beam fit judges is withheld
(unchecked, with no forced warning) in two cases:

- the two raw estimates differ by more than 0.5°;
- either fit returned no transform.

`tools/av2_cross_beam_agreement_screen.py --compare-with` applies the rule. The
alone fits come from one replay of all 30 development logs with
`tools/kitti_camera_lidar_v3_replay.py compare`, from this commit. Every failed replay is
kept and reported.

**Carried forward**, as the cross-beam check option for a v4 freeze, only if all seven
criteria of the previous screen hold against the default rule on the same runs. One
of them is that 3° detection may drop by at most 0.05.

**Result (ran once, 2026-11-29): `carried forward`, 7 of 7**
([screen](../assets/camera_lidar_v4/av2_dev_r3_20261128/cross_beam_alone_agreement_screen.json),
[cross-beam-alone fits](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v4/av2_dev_r3_20261128/cross_beam_alone)).
All 30 replays completed with no failed attempt. Their default fits reproduce the
third batch's exactly.

| 28 scored development logs | Default | Cross-beam | Cross-beam, alone-agreement |
| --- | ---: | ---: | ---: |
| Judged baseline axes beyond 0.5° | 10 | 4 | 2 |
| Baseline fail verdicts | 3 | 2 | **0** |
| Vendor calibration flagged (warn or fail) | 9 | 4 | 2 (04994d08, 19350c96) |
| Worst judged baseline / turned-run axis | 2.80° / 7.47° | 1.40° / 3.00° | 0.75° / 2.96° |
| Judged turned-run axes beyond 1.0° | 33 | 14 | 3 |
| 3° turns judged right | 0 | 1 | 0 |
| 1° turns judged right | 5 | 2 | 2 |
| Judged baseline axes | 0.76 | 0.81 | 0.79 |
| Counted 3° turns flagged | 0.875 | 0.91 | 0.89 |
| Counted 1° turns flagged | 0.89 | 0.94 | 0.95 |

The v4 rule above gives these gates for a freeze with this option:

| Requirement | Development | Gate by the rule |
| --- | --- | --- |
| Worst judged baseline axis | 0.75° | ≤ 1.25° |
| Worst judged turned-run axis | 2.96° | ≤ 4.5° |
| Vendor calibration flagged | 2 of 28 | ≤ 0.25 |
| Judged baseline axes | 0.79 | ≥ 0.5 |
| Scored logs | 28 of 30 | ≥ 93 of 150 |
| 3° turns missed / judged right | 7 of 66 / 0 | ≤ 0.2 / none |
| 1° turns missed | 3 of 66 | ≤ 0.25 |

This is development evidence only, and on the logs that shaped two rules. The rule
exists as a screen over saved fits; `calibrex check` does not run it yet. A v4 freeze
first needs the rule inside the check (two fits per run), its parity with this screen
on the 30 logs, and then a pre-registration of the 150 test logs.

**The rule inside the check (2026-11-29).** `calibrex check|estimate|drift
--camera-lidar-edge-agreement-deg 0.5` (opt-in, `d0e87c23`) adds the cross-beam edges
and fits a second time from them alone, so the camera-LiDAR pair takes about twice as
long. It then withholds the rotation axes on which the two fits differ. A withheld axis
becomes unobservable, and its reason names the difference. The artifact records it in
`edge_disagreement_deg`. Replayed through the estimator on the saved inputs of all 30
development logs, the check's scores equal the screen's on every log and every run, to
1e-9 ([replays](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v4/av2_dev_r3_20261128/edge_agreement_parity/replay)).
A real `calibrex check` on a reconverted bag of 22052525 gives the same baseline as the
replay (pass, roll and pitch judged). On the camera turned +3° about camera-x, the check
withholds roll, because the cross-beam-alone fit differs by 3.15°, so the turn is not
judged right ([outputs](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v4/av2_dev_r3_20261128/edge_agreement_parity)).
Its verdict there is still `pass`, on pitch alone. The v2 scorer counts such a turn as
missed, and the claim's 20 % allowance must hold it.

**No v4 claim is frozen.** Gates of 4.5° and a 45 % vendor-flag allowance would
be honest, but they would not support a meaningful check claim. The 150
evaluation logs stay unread.

## Pre-registration (2026-11-29)

**Status: run once, refuted 7 of 9 gates** ([results](#result-refuted-7-of-9-gates)). The claim, the 150 test logs, the check command,
the scoring and the gates are in
[`av2_camera_lidar_v4_preregistration.yaml`](av2_camera_lidar_v4_preregistration.yaml),
frozen at code commit `bf23d939` (moved from `393c3ffc` before any evaluation read, to include three regenerated tool schemas). The harness is `tools/av2_camera_lidar_v4_evaluate.py`,
the scorer `tools/score_av2_camera_lidar_v4.py`, and the audit builder
`tools/build_av2_camera_lidar_v4_audit.py`. A dry run on development log 22052525 took
123 s, and its scores equal the parity replay
([record](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v4/v4_dry_run_20261129)). No test log's sensor data has
been read. The evaluation runs once, from `main`, after this file is merged.

## Result: refuted, 7 of 9 gates

All 150 test logs ran once from `main` at `c1956667`, whose `src/` and `tools/` equal the
frozen `bf23d939`. Every log completed on its first attempt, so no rerun was needed
([runs, scores and audit](https://github.com/rsasaki0109/Calibrex/tree/main/docs/assets/camera_lidar_v4/evaluation); `scores.json`; the audit
`audit/av2_camera_lidar_v4_sota_audit.yaml`, which `calibrex sota audit` records as
refuted).

| Requirement | Result | Gate | Status |
| --- | --- | --- | --- |
| Failed logs | 0 of 150 | none | pass |
| Vendor calibration flagged | 8 of 136 scored (0.059) | ≤ 0.25 | pass |
| Worst judged baseline axis | **2.00°** (798354fc roll) | ≤ 1.25° | **fail** |
| Judged baseline axes | 0.81 | ≥ 0.5 | pass |
| Worst judged turned-run axis | 4.45° | ≤ 4.5° | pass |
| 3° turns missed | 48 of 330 (0.145) | ≤ 0.2 | pass |
| 3° turns judged right | **1** (87e61f5a, camera-x) | none | **fail** |
| 1° turns missed | 16 of 330 (0.048) | ≤ 0.25 | pass |
| Scored logs | 136 of 150 | ≥ 93 | pass |

Fourteen logs were not usable: their baseline estimator refused, with too few usable
frames.

**What failed (post hoc; the verdict stands).**

- **798354fc.** The check judges only roll, at −2.0° from the published calibration,
  and fails the baseline. Pitch and yaw are withheld or unobserved. This is the
  development failure again: one of the edge kinds holds an optimum that the published
  calibration does not have. Here both kinds hold it, so the agreement rule keeps the
  axis.
- **87e61f5a.** With the camera turned +3° about camera-x, both fits stay at the turned
  candidate. The check reads −0.1° and judges roll pass, 3.1° from the published
  calibration. A second judged-right turn (7b7f86ca, camera-y) is not counted, because
  that log's baseline does not judge pitch.

**What held.** Only 10 of 330 judged baseline axes are more than 0.5° off, and one is
more than 1°. The vendor calibration is flagged on 6 % of the logs (development: 7 %),
and coverage is 0.81 (development: 0.79). 3° detection is 0.855 (development: 0.894),
and 1° detection is 0.952. So the rule generalised for coverage, flags and detection.
The claim fails on two single cases, a scene where both edge kinds agree on a wrong
optimum. The 150 test logs are now spent for camera-LiDAR.

## Next steps (not yet decided)

1. **Edge objective.** The negative camera-x readings are a false optimum of
   the edge objective, not a calibration error, and the half-image screen did
   not remove them at an acceptable cost. A v4 freeze needs an objective that
   avoids that optimum (for example more vertical evidence from `down_lidar`,
   or a different edge weighting), developed only on development data.
   Cross-beam edges (2026-11-28, above) halve the wrong judgements but judge one
   3° turn right. Next, make a cross-beam optimum agree with the along-beam one, or
   withhold the axis. This must not cost the 3° detection that the half-image screen
   lost.
2. **Boreas.** A camera, LiDAR and Applanix converter, and a split with the
   two INS-LiDAR sequences as development data. Boreas is the second dataset
   family the research plan's final gate needs.
3. **Pre-registration.** Freeze a v4 pre-registration only when its derived
   gates support a meaningful claim, with the exposure policy above disclosed.
