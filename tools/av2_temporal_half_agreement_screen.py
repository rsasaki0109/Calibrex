#!/usr/bin/env python3
"""One-shot development screen: temporal-half agreement on top of the frozen v4 rule.

Protocol: ``docs/benchmarks/camera_lidar_v5_candidates.md`` (committed before this ran).
Every saved run of the Argoverse 2 development logs is replayed with the frozen v4 rule
(``cross_beam_edges`` with ``edge_agreement_deg`` 0.5), once on all its frames and once
on each temporal half (the first and the second half of the frames, in time order). Two
rules are screened against the v4 rule replayed on the same inputs:

- ``any_axis``: a judged axis is withheld (unchecked, no forced warning) when the two
  halves' raw estimates of it differ by more than 0.5 deg.
- ``flag_confirmation``: a judged axis that is not ``pass`` is withheld unless both
  halves' raw estimates deviate from the run's candidate by more than 0.5 deg, with the
  same sign as the full estimate. Passing axes are kept as judged.

A real calibration error lasts the whole recording, so both halves see it. A false
optimum tied to one stretch of road does not. Scored with the frozen v2 scorer.

    python tools/av2_temporal_half_agreement_screen.py WORK_ROOT OUT.json [--jobs N]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tools import kitti_camera_lidar_v3_replay as replay  # noqa: E402

from calibrex.check.estimators import camera_lidar_axis_estimates  # noqa: E402
from calibrex.check.verdict import VerdictOptions, judge_pair  # noqa: E402
from calibrex.evaluation import camera_lidar_edge as edge  # noqa: E402

SCHEMA = "calibrex.av2_temporal_half_agreement_screen/v0.1"
LIMIT_DEG = 0.5
V4_EDGE_AGREEMENT_DEG = 0.5
AXES = ("roll", "pitch", "yaw")
RULES = ("v4", "any_axis", "flag_confirmation")
CRITERIA = {
    "fewer_wrong_judgements": "fewer judged baseline axes beyond 0.5 deg of the vendor "
    "calibration than the v4 rule",
    "no_more_vendor_fails": "no more baseline fail verdicts than the v4 rule",
    "detection_3deg_kept": "counted 3 deg trials flagged fraction drops by at most 0.05",
    "detection_1deg_kept": "counted 1 deg trials flagged fraction drops by at most 0.05",
    "no_more_large_turned_errors": "no more judged turned-run axes beyond 1.0 deg",
    "coverage": "at least 0.5 of scored baseline axes judged",
}


def _fit(frames: list[Any], snapshot: tuple[Any, ...]) -> Any:
    meta, _frames, camera, candidate, options = snapshot
    v4 = dataclasses.replace(
        options, cross_beam_edges=True, edge_agreement_deg=V4_EDGE_AGREEMENT_DEG
    )
    return edge.estimate_from_frames(
        frames,
        camera,
        candidate,
        options=v4,
        provenance=meta.input_provenance,
        parent_frame=meta.parent_frame,
        child_frame=meta.child_frame,
        reference_label=meta.reference_label,
        start_note=meta.start_note,
        motion_compensation=meta.motion_compensation,
    )


def _delta(artifact: Any, candidate: np.ndarray) -> dict[str, float]:
    if artifact.transform is None:
        return {}
    estimate = Rotation.from_quat(artifact.transform.rotation_quat_xyzw).as_matrix()
    delta = Rotation.from_matrix(estimate @ candidate[:3, :3].T).as_rotvec(degrees=True)
    return {axis: float(delta[i]) for i, axis in enumerate(AXES)}


def replay_run(path: Path) -> dict[str, Any]:
    """The v4 rule on all frames and on each temporal half of one saved run."""

    snapshot = replay.load_snapshot(path)
    frames, candidate = snapshot[1], snapshot[3]
    middle = len(frames) // 2
    full = _fit(frames, snapshot)
    halves: dict[str, Any] = {}
    for name, part in (("first", frames[:middle]), ("second", frames[middle:])):
        try:
            halves[name] = _delta(_fit(part, snapshot), candidate)
        except Exception as exc:  # a half with too few edges cannot speak
            halves[name] = {"error": f"{type(exc).__name__}: {exc}"}
    estimates = camera_lidar_axis_estimates(full, candidate)
    judgement = judge_pair(estimates, VerdictOptions())
    return {
        "frames": len(frames),
        "full": _delta(full, candidate),
        "halves": halves,
        "solver_status": full.solver_status,
        "estimate": None
        if full.transform is None
        else Rotation.from_quat(full.transform.rotation_quat_xyzw).as_matrix().tolist(),
        "candidate": candidate[:3, :3].tolist(),
        "estimates": [dataclasses.asdict(item) for item in estimates],
        "axis_status": {axis.name: axis.status for axis in judgement.axes},
    }


def withheld(rule: str, run: dict[str, Any]) -> set[str]:
    first, second = run["halves"].get("first", {}), run["halves"].get("second", {})
    out: set[str] = set()
    for axis in AXES:
        if run["axis_status"].get(axis) in (None, "unchecked"):
            continue
        a, b = first.get(axis), second.get(axis)
        if rule == "any_axis":
            if a is not None and b is not None and abs(a - b) > LIMIT_DEG:
                out.add(axis)
        elif rule == "flag_confirmation" and run["axis_status"][axis] != "pass":
            sign = np.sign(run["full"].get(axis, 0.0))
            confirmed = (
                a is not None
                and b is not None
                and abs(a) > LIMIT_DEG
                and abs(b) > LIMIT_DEG
                and np.sign(a) == sign
                and np.sign(b) == sign
            )
            if not confirmed:
                out.add(axis)
    return out


def run_input(run: dict[str, Any], hidden: set[str]) -> Any:
    """The run as the v2 scorer reads it, with hidden axes unchecked."""

    from calibrex.check.verdict import AxisEstimate

    scorer = replay._tool("score_kitti_camera_lidar_v2")
    estimates = []
    for item in run["estimates"]:
        axis = AxisEstimate(**item)
        if axis.name in hidden and axis.estimated:
            axis = dataclasses.replace(axis, estimated=False, unchecked_code="unobservable")
        estimates.append(axis)
    judgement = judge_pair(estimates, VerdictOptions())
    return scorer.RunInput(
        verdict=judgement.verdict,
        solver_status=run["solver_status"],
        candidate=np.asarray(run["candidate"]),
        estimate=None if run["estimate"] is None else np.asarray(run["estimate"]),
        judged={axis.name: axis.status for axis in judgement.axes},
    )


def _metrics(values: dict[str, Any]) -> dict[str, Any]:
    summarize = replay._tool("kitti_camera_lidar_v3_development").summarize_scores
    scored = [s for s in values.values() if s["state"] == "scored"]
    return summarize(values) | {
        "wrong_judged_baseline_axes": sum(
            1
            for s in scored
            for a in s["axes"].values()
            if a["judged"] and abs(a["error_deg"]) > 0.5
        ),
        "baseline_fails": sum(1 for s in scored if s["verdict"] == "fail"),
        "large_turned_errors": sum(
            1
            for s in scored
            for t in s["trials"].values()
            for e in t["judged_errors_deg"].values()
            if abs(e) > 1.0
        ),
    }


def screen(work: Path, jobs: int) -> dict[str, Any]:
    scorer = replay._tool("score_kitti_camera_lidar_v2")
    roots = [
        root
        for root in sorted(work.glob("*/attempt_1/snapshots/*"))
        if all((root / run / "arrays.npz").is_file() for run in replay.RUNS)
    ]
    paths = [root / run for root in roots for run in replay.RUNS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        replays = dict(zip(paths, pool.map(replay_run, paths), strict=True))
    scores: dict[str, dict[str, Any]] = {rule: {} for rule in RULES}
    runs_out: dict[str, Any] = {}
    for root in roots:
        log = root.name
        runs_out[log] = {}
        inputs: dict[str, dict[str, Any]] = {rule: {} for rule in RULES}
        for run in replay.RUNS:
            record = replays[root / run]
            hidden = {rule: withheld(rule, record) for rule in RULES[1:]}
            runs_out[log][run] = {
                key: record[key] for key in ("frames", "full", "halves", "axis_status")
            } | {"withheld": {rule: sorted(axes) for rule, axes in hidden.items()}}
            inputs["v4"][run] = run_input(record, set())
            for rule in RULES[1:]:
                inputs[rule][run] = run_input(record, hidden[rule])
        for rule in RULES:
            drive = scorer.DriveInput(
                baseline=inputs[rule]["baseline"],
                turned={spec: inputs[rule][run] for run, spec in replay.RUNS.items() if spec},
            )
            scores[rule][log] = dataclasses.asdict(scorer.score_drive(drive))
    metrics = {rule: _metrics(scores[rule]) for rule in RULES}

    def flagged(m: dict[str, Any], key: str) -> float:
        return m["trials"][key]["flagged_fraction"] or 0.0

    base = metrics["v4"]
    criteria = {}
    for rule in RULES[1:]:
        m = metrics[rule]
        criteria[rule] = {
            "fewer_wrong_judgements": m["wrong_judged_baseline_axes"]
            < base["wrong_judged_baseline_axes"],
            "no_more_vendor_fails": m["baseline_fails"] <= base["baseline_fails"],
            "detection_3deg_kept": flagged(m, "3deg") >= flagged(base, "3deg") - 0.05,
            "detection_1deg_kept": flagged(m, "1deg") >= flagged(base, "1deg") - 0.05,
            "no_more_large_turned_errors": m["large_turned_errors"] <= base["large_turned_errors"],
            "coverage": (m["judged_fraction_scored"] or 0.0) >= 0.5,
        }
    return {
        "logs": [root.name for root in roots],
        "metrics": metrics,
        "criteria": criteria,
        "carried_forward": {rule: all(checks.values()) for rule, checks in criteria.items()},
        "runs": runs_out,
        "scores": scores,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite: the screen runs once")
    result = {"schema_version": SCHEMA, **screen(args.work, args.jobs), "criteria_text": CRITERIA}
    result["provenance"] = {
        "generator": "tools/av2_temporal_half_agreement_screen.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "development screen on the 30 AV2 development logs; not a claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"metrics": result["metrics"], "criteria": result["criteria"]}, indent=1, default=float
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
