#!/usr/bin/env python3
"""One-shot development screen: does the down LiDAR confirm the up LiDAR's judgements?

Protocol: ``docs/benchmarks/camera_lidar_v5_candidates.md`` (committed before this ran).
An Argoverse 2 sweep merges two VLP-32C, ``up_lidar`` and ``down_lidar``. The v4 check
fits the camera against the up LiDAR only. A real camera error moves the camera against
both LiDARs alike, while a false optimum comes from the up LiDAR's view of one scene. This
screen fits the same seven runs (one baseline and six turns of the camera) against the
down LiDAR, with the frozen v4 rule, and screens two rules against the v4 rule on the up
LiDAR:

- ``any_axis``: a judged up axis is withheld (unchecked, no forced warning) when the down
  fit's raw estimate of it differs from the up fit's by more than 0.5 deg.
- ``flag_confirmation``: a judged up axis that is not ``pass`` is withheld unless the
  down fit also deviates from its candidate by more than 0.5 deg, with the same sign.

Unlike the split rules screened before, each fit keeps all of its own sensor's data.

    python tools/av2_down_lidar_agreement_screen.py capture WORK [--log ID]
    python tools/av2_down_lidar_agreement_screen.py screen WORK UP_WORK OUT.json [--jobs N]

``capture`` downloads each development log's pinned members again, converts it with
``down_lidar``, captures the seven runs, fits them with the v4 rule, and keeps only the
fits (``WORK/<log>/down.json``). ``screen`` replays the up fits from the 2026-11-28
development snapshots (``UP_WORK``) and scores both rules with the frozen v2 scorer.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tools import av2_temporal_half_agreement_screen as temporal  # noqa: E402
from tools import kitti_camera_lidar_v3_replay as replay  # noqa: E402

from calibrex.check.estimators import camera_lidar_axis_estimates  # noqa: E402
from calibrex.check.verdict import VerdictOptions, judge_pair  # noqa: E402

SCHEMA = "calibrex.av2_down_lidar_agreement_screen/v0.1"
LIMIT_DEG = 0.5
AXES = temporal.AXES
RULES = ("v4", "any_axis", "flag_confirmation")


def _batch() -> ModuleType:
    key = "_av2_down_lidar_batch"
    if key not in sys.modules:
        path = ROOT / "tools" / "av2_camera_lidar_v4_batch.py"
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _down_reference(conversion: dict[str, Any], log: str) -> np.ndarray:
    """``replay._av2_reference`` for a ``down_lidar`` conversion (it requires ``up_lidar``)."""

    source = conversion.get("source", {})
    camera = conversion.get("camera", {})
    if (
        source.get("dataset_family") != "argoverse2_sensor"
        or source.get("log_id") != log
        or source.get("split") != "val"
        or camera.get("directory") != "ring_front_center"
        or conversion.get("lidar", {}).get("sensor") != "down_lidar"
    ):
        raise ValueError("conversion must match this development log, ring_front_center, down")
    return replay._serialized_chain(  # type: ignore[no-any-return]
        np.asarray(camera["t_camera_velodyne"], dtype=np.float64),
        np.asarray(camera["t_pose_velodyne"], dtype=np.float64),
    )


def fit_run(path: Path) -> dict[str, Any]:
    """The v4 rule on all frames of one saved run (no halves)."""

    snapshot = replay.load_snapshot(path)
    frames, candidate = snapshot[1], snapshot[3]
    full = temporal._fit(frames, snapshot)
    estimates = camera_lidar_axis_estimates(full, candidate)
    judgement = judge_pair(estimates, VerdictOptions())
    return {
        "frames": len(frames),
        "full": temporal._delta(full, candidate),
        "solver_status": full.solver_status,
        "estimate": None
        if full.transform is None
        else temporal.Rotation.from_quat(full.transform.rotation_quat_xyzw).as_matrix().tolist(),
        "candidate": candidate[:3, :3].tolist(),
        "estimates": [dataclasses.asdict(item) for item in estimates],
        "axis_status": {axis.name: axis.status for axis in judgement.axes},
    }


def capture(work: Path, only: str | None = None) -> int:
    batch = _batch()
    replay._av2_reference = _down_reference  # the capture's reference check, for down_lidar
    from calibrex.data.av2_to_rosbag2 import convert_av2_to_rosbag2

    failures = 0
    for log, pin in batch.development_logs().items():
        if only is not None and log != only:
            continue
        out = work / log
        if (out / "down.json").is_file():
            continue
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        try:
            listed = batch.members(pin)
            batch.acquire(pin, out / "raw", listed)
            convert_av2_to_rosbag2(
                out / "raw" / pin["split"] / log,
                out / "bag",
                camera="ring_front_center",
                lidar="down_lidar",
                command=[sys.executable, str(Path(__file__)), "capture", "DEVELOPMENT_ONLY"],
            )
            shutil.rmtree(out / "raw")
            code = replay.capture_drive(out / "bag", log, out / "snapshots" / log)
            shutil.rmtree(out / "bag")
            if code != 0:
                raise RuntimeError("native capture failed")
            runs = {run: fit_run(out / "snapshots" / log / run) for run in replay.RUNS}
            (out / "down.json").write_text(json.dumps(runs, default=float) + "\n", "utf-8")
            print(log[:8], "ok", flush=True)
        except Exception:
            failures += 1
            (out / "failure.txt").write_text(traceback.format_exc(), "utf-8")
            print(log[:8], "FAIL", flush=True)
        finally:
            for leftover in ("raw", "bag"):
                if (out / leftover).exists():
                    shutil.rmtree(out / leftover)
            for arrays in (out / "snapshots").rglob("arrays.npz"):
                arrays.unlink()
    return 1 if failures else 0


def withheld(rule: str, up: dict[str, Any], down: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for axis in AXES:
        status = up["axis_status"].get(axis)
        if status in (None, "unchecked"):
            continue
        a, b = up["full"].get(axis), down["full"].get(axis)
        if rule == "any_axis":
            if a is not None and b is not None and abs(a - b) > LIMIT_DEG:
                out.add(axis)
        elif rule == "flag_confirmation" and status != "pass":
            confirmed = (
                a is not None and b is not None and abs(b) > LIMIT_DEG and np.sign(a) == np.sign(b)
            )
            if not confirmed:
                out.add(axis)
    return out


def screen(work: Path, up_work: Path, jobs: int) -> dict[str, Any]:
    scorer = replay._tool("score_kitti_camera_lidar_v2")
    logs = sorted(p.parent.name for p in work.glob("*/down.json"))
    roots = {log: next(up_work.glob(f"{log}/attempt_*/snapshots/{log}")) for log in logs}
    paths = [roots[log] / run for log in logs for run in replay.RUNS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        ups = dict(zip(paths, pool.map(fit_run, paths), strict=True))
    scores: dict[str, dict[str, Any]] = {rule: {} for rule in RULES}
    runs_out: dict[str, Any] = {}
    for log in logs:
        downs = json.loads((work / log / "down.json").read_text())
        inputs: dict[str, dict[str, Any]] = {rule: {} for rule in RULES}
        runs_out[log] = {}
        for run in replay.RUNS:
            up, down = ups[roots[log] / run], downs[run]
            hidden = {rule: withheld(rule, up, down) for rule in RULES[1:]}
            runs_out[log][run] = {
                "up": up["full"],
                "down": down["full"],
                "up_axis_status": up["axis_status"],
                "down_axis_status": down["axis_status"],
                "withheld": {rule: sorted(axes) for rule, axes in hidden.items()},
            }
            inputs["v4"][run] = temporal.run_input(up, set())
            for rule in RULES[1:]:
                inputs[rule][run] = temporal.run_input(up, hidden[rule])
        for rule in RULES:
            drive = scorer.DriveInput(
                baseline=inputs[rule]["baseline"],
                turned={spec: inputs[rule][run] for run, spec in replay.RUNS.items() if spec},
            )
            scores[rule][log] = dataclasses.asdict(scorer.score_drive(drive))
    metrics = {rule: temporal._metrics(scores[rule]) for rule in RULES}

    def flagged(m: dict[str, Any], key: str) -> float:
        return m["trials"][key]["flagged_fraction"] or 0.0

    base = metrics["v4"]
    criteria = {
        rule: {
            "fewer_wrong_judgements": metrics[rule]["wrong_judged_baseline_axes"]
            < base["wrong_judged_baseline_axes"],
            "no_more_vendor_fails": metrics[rule]["baseline_fails"] <= base["baseline_fails"],
            "detection_3deg_kept": flagged(metrics[rule], "3deg") >= flagged(base, "3deg") - 0.05,
            "detection_1deg_kept": flagged(metrics[rule], "1deg") >= flagged(base, "1deg") - 0.05,
            "no_more_large_turned_errors": metrics[rule]["large_turned_errors"]
            <= base["large_turned_errors"],
            "coverage": (metrics[rule]["judged_fraction_scored"] or 0.0) >= 0.5,
        }
        for rule in RULES[1:]
    }
    return {
        "logs": logs,
        "missing_logs": sorted(set(_batch().development_logs()) - set(logs)),
        "metrics": metrics,
        "criteria": criteria,
        "carried_forward": {rule: all(checks.values()) for rule, checks in criteria.items()},
        "runs": runs_out,
        "scores": scores,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("work", type=Path)
    cap.add_argument("--log", default=None, help="capture this development log only")
    scr = sub.add_parser("screen")
    scr.add_argument("work", type=Path)
    scr.add_argument("up_work", type=Path)
    scr.add_argument("output", type=Path)
    scr.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "capture":
        return capture(args.work, args.log)
    if args.output.exists():
        raise ValueError("refuse overwrite: the screen runs once")
    result = {
        "schema_version": SCHEMA,
        **screen(args.work, args.up_work, args.jobs),
        "criteria_text": temporal.CRITERIA,
    }
    result["provenance"] = {
        "generator": "tools/av2_down_lidar_agreement_screen.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "development screen on the 30 AV2 development logs; not a claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": result["metrics"], "criteria": result["criteria"]}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
