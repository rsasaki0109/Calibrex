#!/usr/bin/env python3
"""One-shot development screen: cross-beam judgements withheld where the default fit disagrees.

Rule (``docs/benchmarks/camera_lidar_v4_candidates.md``, committed before this ran): for
every run of the 30 Argoverse 2 development logs, take the ``cross_beam_edges`` fit and
the default fit (along-beam edges only) of the same saved inputs. A rotation axis the
cross-beam fit judges is **withheld** (unchecked, no forced warning) when the two fits'
raw estimates of it, relative to the run's candidate, differ by more than 0.5 deg, or
when either fit returned no transform. A real calibration error moves both fits alike; a
false optimum that only one kind of edge supports does not. On the development data the
default fit stayed at a camera-x error of -2.8 deg on 0fb7276f and the cross-beam fit
stayed at a +3 deg turn on 22052525; neither failure was shared.

Inputs are the published estimator outputs only (no sensor data): ``CROSS_BEAM_DIR`` holds
``<log>/comparison.json`` and ``<log>/<log>/{current,proposed}/<run>.json``. Scored with
the frozen v2 scorer. ``CANDIDATES`` holds each run's exact candidate from its snapshot
arrays: judgements near a bound depend on it beyond the artifact's quaternion round-off.

    python tools/av2_cross_beam_agreement_screen.py CROSS_BEAM_DIR CANDIDATES OUT.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrex.check.estimators import camera_lidar_axis_estimates, transform_matrix  # noqa: E402
from calibrex.check.verdict import VerdictOptions, judge_pair  # noqa: E402
from calibrex.core.camera_lidar_edge import (  # noqa: E402
    CameraLidarEdgeArtifact,
    load_camera_lidar_edge,
)

SCHEMA = "calibrex.av2_cross_beam_agreement_screen/v0.1"
LIMIT_DEG = 0.5
AXES = ("roll", "pitch", "yaw")
RUNS = ("baseline", *(f"inject_{axis}+{angle}" for angle in (3, 1) for axis in "xyz"))
TURNS = {run: f"{run[7]}:{run[9:]}" for run in RUNS[1:]}
CRITERIA = {
    "fewer_wrong_judgements": "fewer judged baseline axes beyond 0.5 deg of the vendor "
    "calibration than the default rule",
    "no_more_vendor_fails": "no more baseline fail verdicts than the default rule",
    "detection_3deg_kept": "counted 3 deg trials flagged fraction at most 0.05 below the "
    "default rule's",
    "detection_1deg_kept": "counted 1 deg trials flagged fraction at most 0.05 below the "
    "default rule's",
    "no_more_large_turned_errors": "no more judged turned-run axes beyond 1.0 deg than the "
    "default rule",
    "coverage": "at least 0.5 of scored baseline axes judged",
    "no_3deg_judged_right": "no 3 deg trial judged right",
}


def _tool(name: str) -> ModuleType:
    key = f"_cross_beam_screen_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


_CANDIDATES: dict[str, np.ndarray] = {}


def _candidate(artifact: CameraLidarEdgeArtifact) -> np.ndarray:
    """The run's exact candidate when one was loaded for it, else its start transform."""

    assert artifact.start_transform is not None
    rebuilt = transform_matrix(
        artifact.start_transform.translation_m, artifact.start_transform.rotation_quat_xyzw
    )
    exact = _CANDIDATES.get(artifact.start_transform.model_dump_json())
    if exact is None:
        return rebuilt
    if not np.allclose(exact, rebuilt, rtol=0.0, atol=1e-8):
        raise ValueError("exact candidate differs from the artifact's start transform")
    return exact


def load_candidates(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Exact candidates by log and run (float64 4x4)."""

    raw = json.loads(path.read_text())["candidates"]
    return {
        log: {run: np.asarray(item["candidate"], dtype=np.float64) for run, item in runs.items()}
        for log, runs in raw.items()
    }


def raw_delta(artifact: CameraLidarEdgeArtifact) -> dict[str, float] | None:
    """The fit's rotation minus its candidate (deg, camera axes); None without a transform."""

    if artifact.transform is None:
        return None
    candidate = _candidate(artifact)[:3, :3]
    estimate = Rotation.from_quat(artifact.transform.rotation_quat_xyzw).as_matrix()
    delta = Rotation.from_matrix(estimate @ candidate.T).as_rotvec(degrees=True)
    return {axis: float(delta[i]) for i, axis in enumerate(AXES)}


def withheld_axes(cross: CameraLidarEdgeArtifact, default: CameraLidarEdgeArtifact) -> set[str]:
    """Axes whose two raw estimates differ by more than the limit (all, if one is missing)."""

    left, right = raw_delta(cross), raw_delta(default)
    if left is None or right is None:
        return set(AXES)
    return {axis for axis in AXES if abs(left[axis] - right[axis]) > LIMIT_DEG}


def run_input(artifact: CameraLidarEdgeArtifact, withheld: set[str]) -> Any:
    """The run as the v2 scorer reads it, with withheld axes unchecked."""

    scorer = _tool("score_kitti_camera_lidar_v2")
    candidate = _candidate(artifact)
    estimates = [
        dataclasses.replace(item, estimated=False, unchecked_code="unobservable")
        if item.name in withheld and item.estimated
        else item
        for item in camera_lidar_axis_estimates(artifact, candidate)
    ]
    judgement = judge_pair(estimates, VerdictOptions())
    rotation = (
        None
        if artifact.transform is None
        else Rotation.from_quat(artifact.transform.rotation_quat_xyzw).as_matrix()
    )
    return scorer.RunInput(
        verdict=judgement.verdict,
        solver_status=artifact.solver_status,
        candidate=candidate[:3, :3],
        estimate=rotation,
        judged={axis.name: axis.status for axis in judgement.axes},
    )


def _metrics(values: dict[str, Any]) -> dict[str, Any]:
    summarize = _tool("kitti_camera_lidar_v3_development").summarize_scores
    scored = [s for s in values.values() if s["state"] == "scored"]
    return summarize(values) | {
        "wrong_judged_baseline_axes": sum(
            1
            for s in scored
            for a in s["axes"].values()
            if a["judged"] and abs(a["error_deg"]) > 0.5
        ),
        "baseline_fails": sum(1 for s in scored if s["verdict"] == "fail"),
        "vendor_flagged": sum(1 for s in scored if s["verdict"] in ("warn", "fail")),
        "large_turned_errors": sum(
            1
            for s in scored
            for t in s["trials"].values()
            for e in t["judged_errors_deg"].values()
            if abs(e) > 1.0
        ),
        "judged_right_3deg": sum(
            1
            for s in scored
            for name, t in s["trials"].items()
            if name.endswith(":3") and t["judged_right"]
        ),
        "judged_right_1deg": sum(
            1
            for s in scored
            for name, t in s["trials"].items()
            if name.endswith(":1") and t["judged_right"]
        ),
    }


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return abs(left - right) <= 1e-9
    return bool(left == right)


def screen(
    directory: Path,
    candidates: dict[str, dict[str, np.ndarray]],
    compare_with: Path | None = None,
) -> dict[str, Any]:
    """Score default, cross-beam and agreement; the agreement compares the cross-beam fit
    with the default fit, or with ``compare_with``'s proposed fit of the same run."""

    scorer = _tool("score_kitti_camera_lidar_v2")
    rules = ("default", "cross_beam", "agreement")
    scores: dict[str, dict[str, Any]] = {rule: {} for rule in rules}
    withheld_log: dict[str, Any] = {}
    for comparison in sorted(directory.glob("*/comparison.json")):
        log = comparison.parent.name
        published = json.loads(comparison.read_text())["scores"]
        root = comparison.parent / log
        if published["current"][log]["state"] != "scored":
            for rule in rules:
                scores[rule][log] = published["current"][log]
            continue
        inputs: dict[str, dict[str, Any]] = {rule: {} for rule in rules}
        withheld_log[log] = {}
        for run in RUNS:
            default = load_camera_lidar_edge(root / "current" / f"{run}.json")
            cross = load_camera_lidar_edge(root / "proposed" / f"{run}.json")
            other = (
                default
                if compare_with is None
                else load_camera_lidar_edge(compare_with / log / log / "proposed" / f"{run}.json")
            )
            _CANDIDATES.clear()
            for fit in (default, cross, other):
                assert fit.start_transform is not None
                _CANDIDATES[fit.start_transform.model_dump_json()] = candidates[log][run]
            withheld = withheld_axes(cross, other)
            withheld_log[log][run] = {
                "default": raw_delta(default),
                "cross_beam": raw_delta(cross),
                "withheld": sorted(withheld),
            }
            if compare_with is not None:
                withheld_log[log][run]["compared_fit"] = raw_delta(other)
            inputs["default"][run] = run_input(default, set())
            inputs["cross_beam"][run] = run_input(cross, set())
            inputs["agreement"][run] = run_input(cross, withheld)
        for rule in rules:
            drive = scorer.DriveInput(
                baseline=inputs[rule]["baseline"],
                turned={TURNS[run]: inputs[rule][run] for run in RUNS[1:]},
            )
            scores[rule][log] = dataclasses.asdict(scorer.score_drive(drive))
        # The rescoring must reproduce the published scores of both fits. The candidate is
        # rebuilt from the artifact's quaternion, so floats agree to round-off (1e-9, the
        # replay tool's parity tolerance), not bit for bit.
        for rule, key in (("default", "current"), ("cross_beam", "proposed")):
            if not _same(scores[rule][log], published[key][log]):
                raise ValueError(f"{log}: {rule} rescoring differs from the published scores")
    metrics = {rule: _metrics(values) for rule, values in scores.items()}
    d, a = metrics["default"], metrics["agreement"]

    def flagged(m: dict[str, Any], key: str) -> float:
        return float(m["trials"][key]["flagged_fraction"] or 0.0)

    checks = {
        "fewer_wrong_judgements": a["wrong_judged_baseline_axes"] < d["wrong_judged_baseline_axes"],
        "no_more_vendor_fails": a["baseline_fails"] <= d["baseline_fails"],
        "detection_3deg_kept": flagged(a, "3deg") >= flagged(d, "3deg") - 0.05,
        "detection_1deg_kept": flagged(a, "1deg") >= flagged(d, "1deg") - 0.05,
        "no_more_large_turned_errors": a["large_turned_errors"] <= d["large_turned_errors"],
        "coverage": (a["judged_fraction_scored"] or 0.0) >= 0.5,
        "no_3deg_judged_right": a["judged_right_3deg"] == 0,
    }
    return {
        "logs": sorted(scores["default"]),
        "metrics": metrics,
        "criteria": checks,
        "carried_forward": all(checks.values()),
        "withheld": withheld_log,
        "scores": scores,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="replay directory whose proposed fits the cross-beam fits must agree with "
        "(default: the default fits of DIRECTORY)",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite: the screen runs once")
    found = screen(args.directory, load_candidates(args.candidates), args.compare_with)
    result = {"schema_version": SCHEMA, **found, "criteria_text": CRITERIA}
    result["provenance"] = {
        "generator": "tools/av2_cross_beam_agreement_screen.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": str(args.directory),
        "compared_with": None if args.compare_with is None else str(args.compare_with),
        "candidates_sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
        "scope": "post hoc development on the AV2 logs that motivated the rule; not a claim",
        "reference": "each Argoverse 2 log's published calibration, not ground truth",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("criteria", "carried_forward")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
