#!/usr/bin/env python3
"""Score the camera-LiDAR v6 check audit on 120 Argoverse 2 train logs.

An evaluation harness, not part of the Calibrex package. It implements exactly the
metrics, gates and verdict rules of ``docs/benchmarks/av2_camera_lidar_v6_preregistration.yaml``;
its thresholds are module constants and cannot be changed from the command line::

    python tools/score_av2_camera_lidar_v6.py RUNS_DIR OUT.json [--development]

``RUNS_DIR/<log>/attempt_<n>/`` holds what ``tools/av2_camera_lidar_v6_evaluate.py`` writes;
the latest attempt of each log is scored (earlier ones are kept as the rerun record). Per
log and per run the rules are the v2 audit's, applied by its frozen per-drive scorer
(``tools/score_kitti_camera_lidar_v2.score_drive``):

* A *log* is failed when it was never attempted, its fetch did not reproduce the pinned
  member digest, its conversion or one of its seven checks did not finish, or a check
  artifact or its evidence is missing. It is not usable when the baseline estimator
  refused (``insufficient_samples``). Every other log is scored.
* The reference is the log's published calibration: the baseline run's candidate
  ``T_camera_up_lidar``, checked against ``T_camera_velodyne`` that the conversion
  recorded from ``egovehicle_SE3_sensor.feather``. Each check fits the camera to both
  LiDARs; the up LiDAR's record (frame ``velo_link``) is scored, and the down LiDAR's
  record (frame ``down_lidar``) must exist, since the second-LiDAR rule reads it. An
  axis (roll, pitch, yaw) is a component of ``rotvec(R_est R_ref^T)`` about the camera's
  optical axes; it is *judged* when ``calibrex check`` judges it.
* A *turned trial* (3 or 1 deg about one camera axis) counts when that axis is judged on
  the log's baseline; it is *flagged* when the turned run judges the axis warn or fail,
  *judged right* when it judges it pass, and otherwise unjudged (a miss).

Requirements: ``no-failed-logs``; ``vendor-calibration-flagged`` (at most
``VENDOR_FLAGGED_MAX`` of scored logs with a warn or fail baseline verdict);
``judged-axis-accuracy``; ``judged-axis-coverage`` (coverage);
``turned-judged-axis-accuracy``; ``turn-3deg-flagged``; ``turn-3deg-never-judged-right``;
``turn-1deg-flagged``; ``scored-logs-coverage`` (coverage). A failed non-coverage
requirement refutes the claim; all passing supports it; anything else is inconclusive.

``--development`` scores the harness's runs on the 30 v4 development logs (spent) under
the same rules, to compare them with the rule screen; its verdict is not a claim.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "calibrex.av2_camera_lidar_v6_scores/v0.1"
SPLIT = ROOT / "docs/assets/camera_lidar_v6/av2_split_v6.json"
V4_SPLIT = ROOT / "docs/assets/camera_lidar_v4/av2_split.json"
UP_FRAME = "velo_link"
DOWN_FRAME = "down_lidar"
NO_SECOND_LIDAR = "no other LiDAR fit of this camera was available"
AXES = ("roll", "pitch", "yaw")
INJECTIONS = ("x:3", "y:3", "z:3", "x:1", "y:1", "z:1")
# The gates follow the v4 gate rule (docs/benchmarks/camera_lidar_v4_candidates.md,
# "Gate rule") from the rule screen's magnitude_confirmation scores of the 150
# development logs (docs/assets/camera_lidar_v6/rule_screen.json).
AXIS_ERROR_MAX_DEG = 2.25
TURNED_AXIS_ERROR_MAX_DEG = 2.5
JUDGED_FRACTION_MIN = 0.5
VENDOR_FLAGGED_MAX = 0.1
MISSED_3DEG_MAX = 0.25
MISSED_1DEG_MAX = 0.25
SCORED_LOGS_MIN = 70
TOLERANCE = 1e-9
REFERENCE_CHECK_DEG = 1e-6
# The estimator options every evidence artifact must carry.
RECIPE = {
    "edge_background_sigma_px": 20.0,
    "repeated_view_change": 0.05,
    "rotation_control_deg": 2.0,
    "observable_rotation_std_deg": 0.5,
    "min_control_t": 2.5,
    "start_scan_deg": 8.0,
    "start_scan_min_observed": 2,
    "estimate_translation": False,
    "cross_beam_edges": True,
    "edge_agreement_deg": 0.5,
}
COVERAGE = ("judged-axis-coverage", "scored-logs-coverage")
REQUIREMENTS = (
    "no-failed-logs",
    "vendor-calibration-flagged",
    "judged-axis-accuracy",
    "judged-axis-coverage",
    "turned-judged-axis-accuracy",
    "turn-3deg-flagged",
    "turn-3deg-never-judged-right",
    "turn-1deg-flagged",
    "scored-logs-coverage",
)


def _tool(name: str) -> ModuleType:
    key = f"_av2_v6_score_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_logs() -> list[str]:
    return [item["log"] for item in json.loads(SPLIT.read_text())["evaluation"]]


def reference(conversion: dict[str, Any], log: str, split: str = "val") -> np.ndarray:
    """``T_camera_up_lidar`` as the conversion composed it from the published calibration."""

    source = conversion.get("source", {})
    camera = conversion.get("camera", {})
    if (
        source.get("dataset_family") != "argoverse2_sensor"
        or source.get("log_id") != log
        or source.get("split") != split
        or camera.get("directory") != "ring_front_center"
        or conversion.get("lidar", {}).get("sensor") != "up_lidar"
        or (conversion.get("extra_lidar") or {}).get("sensor") != "down_lidar"
    ):
        raise ValueError(
            f"{log}: conversion is not this {split} log, ring_front_center, up and down_lidar"
        )
    replay = _tool("kitti_camera_lidar_v3_replay")
    chain: np.ndarray = replay._serialized_chain(
        np.asarray(camera["t_camera_velodyne"], dtype=np.float64),
        np.asarray(camera["t_pose_velodyne"], dtype=np.float64),
    )
    return chain


def load_run(attempt: Path, name: str, manifest: dict[str, Any]) -> Any:
    """One check run as the v2 scorer reads it; the evidence must carry the recipe."""

    scorer = _tool("score_kitti_camera_lidar_v2")
    entry = manifest.get("runs", {}).get(name)
    artifact = attempt / f"{name}.json"
    if entry is None:
        return scorer.RunInput(error="not run")
    if entry.get("exit_code") != 0:
        return scorer.RunInput(error=f"exit code {entry.get('exit_code')}")
    if not artifact.is_file():
        return scorer.RunInput(error="artifact missing")
    try:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
    except ValueError as exc:
        return scorer.RunInput(error=f"artifact unreadable: {exc}")
    pairs = [item for item in payload.get("pairs", []) if item.get("pair") == "camera-lidar"]
    up = [item for item in pairs if item.get("frames", [None, None])[1] == UP_FRAME]
    down = [item for item in pairs if item.get("frames", [None, None])[1] == DOWN_FRAME]
    if len(up) != 1 or up[0].get("status") in ("planned", "skipped"):
        return scorer.RunInput(error="no up-LiDAR camera-lidar pair record")
    if len(down) != 1 or down[0].get("status") in ("planned", "skipped"):
        return scorer.RunInput(error="no down-LiDAR camera-lidar pair record")
    record = up[0]
    if any(NO_SECOND_LIDAR in note for note in record.get("notes", [])):
        return scorer.RunInput(error="the second-LiDAR rule did not apply")
    evidence_path = attempt / str(record.get("evidence_artifact"))
    if not evidence_path.is_file():
        return scorer.RunInput(error="evidence missing")
    try:
        evidence = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return scorer.RunInput(error=f"evidence unreadable: {exc}")
    for key, value in RECIPE.items():
        if evidence["options"].get(key) != value:
            raise ValueError(f"{evidence_path}: {key} is not the pre-registered {value}")
    transform = evidence.get("transform")
    return scorer.RunInput(
        verdict=record.get("verdict"),
        solver_status=str(evidence.get("solver_status")),
        candidate=scorer._quat_matrix(record["candidate_transform"]),
        estimate=None if transform is None else scorer._quat_matrix(transform),
        judged={
            item["name"]: item["status"] for item in record.get("axes", []) if item["name"] in AXES
        },
    )


def load_log(
    runs: Path, log: str, members_sha256: str, split: str = "val"
) -> tuple[Any, dict[str, Any]]:
    """The latest attempt of a log as a v2 ``DriveInput``, and its attempt record."""

    scorer = _tool("score_kitti_camera_lidar_v2")
    attempts = sorted(
        int(p.name.removeprefix("attempt_")) for p in (runs / log).glob("attempt_*") if p.is_dir()
    )
    record: dict[str, Any] = {"attempts": attempts}
    if not attempts:
        return scorer.DriveInput(error="never attempted"), record
    attempt = runs / log / f"attempt_{attempts[-1]}"
    report_path = attempt / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    record["status"] = report.get("status")
    download_path = attempt / "download.json"
    download = json.loads(download_path.read_text()) if download_path.is_file() else {}
    if not download.get("ok"):
        return scorer.DriveInput(error=f"fetch: {download.get('reason', 'not fetched')}"), record
    if download.get("members_sha256") != members_sha256:
        return scorer.DriveInput(error="fetch: members differ from the pin"), record
    manifest_path = attempt / "manifest.json"
    if not manifest_path.is_file():
        return scorer.DriveInput(error="manifest missing"), record
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("convert") or {}).get("exit_code") != 0:
        return scorer.DriveInput(error="conversion failed"), record
    conversion_path = attempt / "conversion.json"
    if not conversion_path.is_file():
        return scorer.DriveInput(error="conversion record missing"), record
    truth = reference(json.loads(conversion_path.read_text()), log, split)
    baseline = load_run(attempt, "baseline", manifest)
    if baseline.candidate is not None:
        gap = np.max(np.abs(scorer.axis_errors_deg(baseline.candidate, truth[:3, :3])))
        if gap > REFERENCE_CHECK_DEG:
            raise ValueError(f"{log}: the baseline candidate is {gap:.3g} deg off the vendor's")
    turned = {}
    for spec in INJECTIONS:
        axis, degrees = spec.split(":")
        turned[spec] = load_run(attempt, f"inject_{axis}{float(degrees):+g}", manifest)
    return scorer.DriveInput(baseline=baseline, turned=turned), record


def _requirement(failed: bool | None, observed: float | None, threshold: float) -> dict[str, Any]:
    status = "not_evaluated" if failed is None else ("fail" if failed else "pass")
    return {"status": status, "observed": observed, "threshold": threshold}


def _missed(trials: list[dict[str, Any]], maximum: float) -> dict[str, Any]:
    if not trials:
        return _requirement(None, None, maximum)
    missed = sum(1 for trial in trials if not trial["flagged"]) / len(trials)
    return _requirement(missed > maximum + TOLERANCE, missed, maximum)


def score(scores: dict[str, dict[str, Any]], order: list[str]) -> dict[str, Any]:
    """The requirements and verdict over per-log v2 scores (dicts of ``DriveScore``)."""

    scored = {log: item for log, item in scores.items() if item["state"] == "scored"}
    failed = [log for log, item in scores.items() if item["state"] == "failed"]
    judged = [
        abs(axis["error_deg"])
        for item in scored.values()
        for axis in item["axes"].values()
        if axis["judged"]
    ]
    flagged = [log for log, item in scored.items() if item["verdict"] in ("warn", "fail")]
    counted: dict[str, list[dict[str, Any]]] = {"3": [], "1": []}
    for item in scored.values():
        for spec, trial in item["trials"].items():
            if trial["counted"]:
                counted[spec.split(":")[1]].append(trial)
    turned = [
        abs(error)
        for item in scored.values()
        for trial in item["trials"].values()
        for error in trial["judged_errors_deg"].values()
    ]
    axes = 3 * len(scored)
    fraction = len(judged) / axes if axes else None
    worst = max(judged, default=None)
    worst_turned = max(turned, default=None)
    flagged_fraction = len(flagged) / len(scored) if scored else None
    right_3 = [trial for trial in counted["3"] if trial["judged_right"]]
    requirements = {
        "no-failed-logs": _requirement(bool(failed), float(len(failed)), 0.0),
        "vendor-calibration-flagged": _requirement(
            None if flagged_fraction is None else flagged_fraction > VENDOR_FLAGGED_MAX + TOLERANCE,
            flagged_fraction,
            VENDOR_FLAGGED_MAX,
        ),
        "judged-axis-accuracy": _requirement(
            None if worst is None else worst > AXIS_ERROR_MAX_DEG + TOLERANCE,
            worst,
            AXIS_ERROR_MAX_DEG,
        ),
        "judged-axis-coverage": _requirement(
            None if fraction is None else fraction < JUDGED_FRACTION_MIN - TOLERANCE,
            fraction,
            JUDGED_FRACTION_MIN,
        ),
        "turned-judged-axis-accuracy": _requirement(
            None if worst_turned is None else worst_turned > TURNED_AXIS_ERROR_MAX_DEG + TOLERANCE,
            worst_turned,
            TURNED_AXIS_ERROR_MAX_DEG,
        ),
        "turn-3deg-flagged": _missed(counted["3"], MISSED_3DEG_MAX),
        "turn-3deg-never-judged-right": _requirement(
            bool(right_3) if counted["3"] else None, float(len(right_3)), 0.0
        ),
        "turn-1deg-flagged": _missed(counted["1"], MISSED_1DEG_MAX),
        "scored-logs-coverage": _requirement(
            len(scored) < SCORED_LOGS_MIN, float(len(scored)), float(SCORED_LOGS_MIN)
        ),
    }
    statuses = {name: item["status"] for name, item in requirements.items()}
    if any(status == "fail" for name, status in statuses.items() if name not in COVERAGE):
        verdict = "refuted"
    elif all(status == "pass" for status in statuses.values()):
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return {
        "logs": list(order),
        "scored_logs": sorted(scored),
        "failed_logs": failed,
        "flagged_baselines": flagged,
        "judged_axes": len(judged),
        "scored_axes": axes,
        "judged_fraction": fraction,
        "trials": {
            f"{degrees}deg": {
                "counted": len(items),
                "flagged": sum(1 for item in items if item["flagged"]),
                "judged_right": sum(1 for item in items if item["judged_right"]),
            }
            for degrees, items in counted.items()
        },
        "requirements": requirements,
        "verdict": verdict,
    }


def score_runs(runs: Path, *, development: bool = False) -> dict[str, Any]:
    scorer = _tool("score_kitti_camera_lidar_v2")
    if development:
        pins = {item["log"]: item for item in json.loads(V4_SPLIT.read_text())["development"]}
        order = list(pins)
    else:
        pins = {item["log"]: item for item in json.loads(SPLIT.read_text())["evaluation"]}
        order = evaluation_logs()
    scores: dict[str, dict[str, Any]] = {}
    attempts: dict[str, Any] = {}
    for log in order:
        drive, attempts[log] = load_log(runs, log, pins[log]["members_sha256"], pins[log]["split"])
        scores[log] = asdict(scorer.score_drive(drive))
    return {"scores": scores, "attempts": attempts, **score(scores, order)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", action="store_true", help="score the development logs")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite")
    result = {
        "schema_version": SCHEMA,
        "development": args.development,
        **score_runs(args.runs, development=args.development),
    }
    result["provenance"] = {
        "generator": "tools/score_av2_camera_lidar_v6.py",
        "generator_sha256": _sha(Path(__file__)),
        "v2_scorer_sha256": _sha(ROOT / "tools/score_kitti_camera_lidar_v2.py"),
        "split_sha256": _sha(SPLIT),
        "v4_split_sha256": _sha(V4_SPLIT),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reference": "each Argoverse 2 log's published calibration, not ground truth",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    summary = {"verdict": result["verdict"], "requirements": result["requirements"]}
    print(json.dumps(summary, indent=1))
    return 0 if result["verdict"] == "supported" else 2


if __name__ == "__main__":
    sys.exit(main())
