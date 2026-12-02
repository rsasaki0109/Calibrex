#!/usr/bin/env python3
"""Development screen: variants of the second-LiDAR rule, replayed on spent v5 records.

The v5 audit (``docs/benchmarks/camera_lidar_v5_candidates.md``) was refuted on its
accuracy gates. Its rule, ``flag_confirmation``, keeps a judged up-LiDAR axis that does
not pass only if the down LiDAR's fit of the same camera also deviates by more than
0.5 deg in the same direction. Two of its failures were confirmed by a down reading that
agreed in sign but not in size, or that the down fit had itself withheld.

Every v5 run published both fits' evidence, so each rule can be replayed without a new
fit: the per-axis estimates are rebuilt from the evidence with the check's own code, the
rule is applied, the axes are judged again, and the logs are scored with the frozen v5
scorer's functions. The replay of ``flag_confirmation`` must equal every published
up-LiDAR judgement (``parity``).

The data are the 30 development logs and the 120 v5 evaluation logs. All of them are
spent, so this is development evidence only: the variants were written after the v5
failures were read, and no claim follows from it.

    python tools/av2_lidar_agreement_rule_screen.py OUT.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrex.check.estimators import (  # noqa: E402
    camera_lidar_axis_estimates,
    transform_matrix,
)
from calibrex.check.verdict import AxisEstimate, VerdictOptions, judge_pair  # noqa: E402
from calibrex.core.camera_lidar_edge import load_camera_lidar_edge  # noqa: E402

SCHEMA = "calibrex.av2_lidar_agreement_rule_screen/v0.1"
LIMIT_DEG = 0.5
ROTATION = ("roll", "pitch", "yaw")
ASSETS = ROOT / "docs/assets/camera_lidar_v5"
UP_FRAME, DOWN_FRAME = "velo_link", "down_lidar"
OPTIONS = VerdictOptions()

Confirm = Callable[[AxisEstimate, AxisEstimate | None], bool]


def _beyond(this: AxisEstimate, other: AxisEstimate | None) -> bool:
    """The v5 condition: the other reading is beyond the limit, in the same direction."""

    return (
        other is not None
        and abs(other.candidate_error) > LIMIT_DEG
        and np.sign(other.candidate_error) == np.sign(this.candidate_error)
    )


def _close(this: AxisEstimate, other: AxisEstimate, bound: float) -> bool:
    return abs(other.candidate_error - this.candidate_error) <= bound


#: Each rule decides whether the other LiDAR confirms a judged axis that does not pass.
#: ``other`` is the other fit's raw estimate of the axis (None when that fit is unsolved);
#: ``other.estimated`` is that fit's own judgement, before any agreement rule.
RULES: dict[str, Confirm | None] = {
    "none": None,
    "flag_confirmation": _beyond,
    "judged_confirmation": lambda a, b: _beyond(a, b) and b is not None and b.estimated,
    "magnitude_confirmation": lambda a, b: _beyond(a, b) and b is not None and _close(a, b, 0.5),
    "judged_magnitude_confirmation": lambda a, b: (
        _beyond(a, b) and b is not None and b.estimated and _close(a, b, 0.5)
    ),
    "magnitude_1deg_confirmation": lambda a, b: (
        _beyond(a, b) and b is not None and _close(a, b, 1.0)
    ),
    "judged_magnitude_1deg_confirmation": lambda a, b: (
        _beyond(a, b) and b is not None and b.estimated and _close(a, b, 1.0)
    ),
}
PUBLISHED = "flag_confirmation"


def _load(name: str) -> ModuleType:
    key = f"_av2_rule_screen_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit(attempt: Path, record: dict[str, Any]) -> tuple[Any, list[AxisEstimate]]:
    artifact = load_camera_lidar_edge(attempt / str(record["evidence_artifact"]))
    candidate = record["candidate_transform"]
    matrix = transform_matrix(candidate["translation_m"], candidate["rotation_quat_xyzw"])
    return artifact, camera_lidar_axis_estimates(artifact, matrix)


def apply_rule(
    confirm: Confirm | None, up: Sequence[AxisEstimate], down: Sequence[AxisEstimate] | None
) -> list[AxisEstimate]:
    """``runner.apply_lidar_agreement`` with the confirmation condition as a parameter."""

    if confirm is None:
        return list(up)
    status = {axis.name: axis.status for axis in judge_pair(up, OPTIONS).axes}
    others = {item.name: item for item in down or ()}
    out = []
    for item in up:
        kept = item.unit != "deg" or not item.estimated or status.get(item.name) in (None, "pass")
        if kept or confirm(item, others.get(item.name)):
            out.append(item)
        else:
            out.append(
                dataclasses.replace(item, estimated=False, unchecked_code="lidar_disagreement")
            )
    return out


class Replay:
    """A v5 ``load_run`` that judges the up record again under one rule."""

    def __init__(self, rule: str) -> None:
        self.rule = rule
        self.runs = 0
        self.mismatches: list[str] = []

    def __call__(self, attempt: Path, name: str, manifest: dict[str, Any]) -> Any:
        v2 = _load("score_kitti_camera_lidar_v2")
        entry = manifest.get("runs", {}).get(name)
        if entry is None or entry.get("exit_code") != 0:
            return v2.RunInput(error="not run")
        payload = json.loads((attempt / f"{name}.json").read_text(encoding="utf-8"))
        pairs = [item for item in payload["pairs"] if item.get("pair") == "camera-lidar"]
        up = [item for item in pairs if item["frames"][1] == UP_FRAME]
        down = [item for item in pairs if item["frames"][1] == DOWN_FRAME]
        if len(up) != 1 or len(down) != 1:
            return v2.RunInput(error="missing camera-lidar record")
        record = up[0]
        if record["status"] in ("planned", "skipped") or down[0]["status"] in (
            "planned",
            "skipped",
        ):
            return v2.RunInput(error="missing camera-lidar record")
        artifact, estimates = _fit(attempt, record)
        failed = record.get("reason_code") == "estimator_failed"
        if artifact.transform is not None and not failed:
            other, other_estimates = _fit(attempt, down[0])
            estimates = apply_rule(
                RULES[self.rule], estimates, other_estimates if other.transform else None
            )
        judgement = judge_pair(estimates, OPTIONS)
        judged = {axis.name: axis.status for axis in judgement.axes if axis.name in ROTATION}
        verdict = record["verdict"] if failed else judgement.verdict
        if self.rule == PUBLISHED:
            self.runs += 1
            published = {
                item["name"]: item["status"]
                for item in record.get("axes", [])
                if item["name"] in ROTATION
            }
            if published != judged or record["verdict"] != verdict:
                self.mismatches.append(f"{attempt.parent.name}/{name}")
        transform = artifact.transform
        return v2.RunInput(
            verdict=verdict,
            solver_status=str(artifact.solver_status),
            candidate=v2._quat_matrix(record["candidate_transform"]),
            estimate=None if transform is None else v2._quat_matrix(transform.model_dump()),
            judged=judged,
        )


def logs() -> dict[str, tuple[Path, dict[str, Any]]]:
    """Every spent log with v5 records: the 30 development and 120 evaluation logs."""

    score = _load("score_av2_camera_lidar_v5")
    v4 = json.loads(score.V4_SPLIT.read_text())
    v5 = json.loads(score.SPLIT.read_text())
    out = {item["log"]: (ASSETS / "development", item) for item in v4["development"]}
    out |= {item["log"]: (ASSETS / "evaluation", item) for item in v5["evaluation"]}
    return out


def _largest(scores: dict[str, dict[str, Any]], count: int = 8) -> list[dict[str, Any]]:
    rows = []
    for log, item in scores.items():
        if item["state"] != "scored":
            continue
        for axis, value in item["axes"].items():
            if value["judged"]:
                rows.append(
                    {"log": log, "run": "baseline", "axis": axis, "error_deg": value["error_deg"]}
                )
        for spec, trial in item["trials"].items():
            for axis, error in trial["judged_errors_deg"].items():
                rows.append({"log": log, "run": spec, "axis": axis, "error_deg": error})
    return sorted(rows, key=lambda row: -abs(row["error_deg"]))[:count]


def screen() -> dict[str, Any]:
    score = _load("score_av2_camera_lidar_v5")
    v2 = _load("score_kitti_camera_lidar_v2")
    original = score.load_run
    selected = logs()
    results: dict[str, Any] = {}
    parity: dict[str, Any] = {}
    try:
        for rule in RULES:
            replay = Replay(rule)
            score.load_run = replay
            scores = {}
            for log, (runs, pin) in selected.items():
                drive, _ = score.load_log(runs, log, pin["members_sha256"])
                scores[log] = dataclasses.asdict(v2.score_drive(drive))
            summary = score.score(scores, list(scores))
            scored = [item for item in scores.values() if item["state"] == "scored"]
            results[rule] = {
                "requirements": summary["requirements"],
                "trials": summary["trials"],
                "judged_fraction": summary["judged_fraction"],
                "scored_logs": len(scored),
                "flagged_baselines": summary["flagged_baselines"],
                "judged_baseline_axes_over_0_5_deg": sum(
                    1
                    for item in scored
                    for axis in item["axes"].values()
                    if axis["judged"] and abs(axis["error_deg"]) > 0.5
                ),
                "largest_judged_errors": _largest(scores),
                "scores": scores,
            }
            if rule == PUBLISHED:
                parity = {"runs": replay.runs, "mismatches": replay.mismatches}
    finally:
        score.load_run = original
    if parity.get("mismatches") or not parity.get("runs"):
        raise RuntimeError(f"the replay does not reproduce the published judgements: {parity}")
    return {"logs": list(selected), "parity": parity, "rules": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite")
    result = {"schema_version": SCHEMA, "limit_deg": LIMIT_DEG, **screen()}
    result["provenance"] = {
        "generator": "tools/av2_lidar_agreement_rule_screen.py",
        "generator_sha256": _sha(Path(__file__)),
        "v5_scorer_sha256": _sha(ROOT / "tools/score_av2_camera_lidar_v5.py"),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data": "spent: the 30 Argoverse 2 development logs and the 120 v5 evaluation logs",
        "reference": "each Argoverse 2 log's published calibration, not ground truth",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    for rule, item in result["rules"].items():
        req = {k: v["observed"] for k, v in item["requirements"].items()}
        print(
            f"{rule:36s} worst {req['judged-axis-accuracy']:.2f} turned "
            f"{req['turned-judged-axis-accuracy']:.2f} miss3 {req['turn-3deg-flagged']:.3f} "
            f"miss1 {req['turn-1deg-flagged']:.3f} flags {len(item['flagged_baselines'])} "
            f"judged {item['judged_fraction']:.3f}"
        )
    print(
        "parity",
        result["parity"]["runs"],
        "runs,",
        len(result["parity"]["mismatches"]),
        "mismatches",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
