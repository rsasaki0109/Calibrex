#!/usr/bin/env python3
"""Does the v6 harness judge every development run as the rule screen replays it?

The v6 gates derive from ``tools/av2_lidar_agreement_rule_screen.py``, which replays the
``magnitude_confirmation`` rule from the published v5 evidence. The v6 evaluation runs
``calibrex check --camera-lidar-lidar-agreement-deg 0.5`` instead. This tool compares the
two on the 30 v4 development logs (spent): for each of the seven runs of a log, the up
LiDAR's judged rotation axes, their statuses and the record's verdict, as the v6 harness
wrote them (``tools/av2_camera_lidar_v6_evaluate.py development``), against the replay of
the v5 development records.

    python tools/av2_camera_lidar_v6_parity.py V6_DEVELOPMENT_RUNS OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "calibrex.av2_camera_lidar_v6_parity/v0.1"
V5_DEVELOPMENT = ROOT / "docs/assets/camera_lidar_v5/development"
RULE = "magnitude_confirmation"
ROTATION = ("roll", "pitch", "yaw")


def _load(name: str) -> ModuleType:
    key = f"_av2_v6_parity_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _latest(runs: Path, log: str) -> Path:
    attempts = sorted(
        int(p.name.removeprefix("attempt_")) for p in (runs / log).glob("attempt_*") if p.is_dir()
    )
    if not attempts:
        raise ValueError(f"{log}: no attempt")
    return runs / log / f"attempt_{attempts[-1]}"


def _harness(attempt: Path, name: str) -> dict[str, Any]:
    payload = json.loads((attempt / f"{name}.json").read_text(encoding="utf-8"))
    (record,) = [
        item
        for item in payload["pairs"]
        if item.get("pair") == "camera-lidar" and item["frames"][1] == "velo_link"
    ]
    return {
        "verdict": record["verdict"],
        "judged": {
            item["name"]: item["status"]
            for item in record.get("axes", [])
            if item["name"] in ROTATION
        },
    }


def compare(v6_runs: Path) -> dict[str, Any]:
    screen = _load("av2_lidar_agreement_rule_screen")
    evaluate = _load("av2_camera_lidar_v6_evaluate")
    replay = screen.Replay(RULE)
    rows = []
    for log in evaluate.development_logs():
        v6 = _latest(v6_runs, log)
        v5 = _latest(V5_DEVELOPMENT, log)
        manifest = json.loads((v5 / "manifest.json").read_text(encoding="utf-8"))
        for name in evaluate.run_names():
            replayed = replay(v5, name, manifest)
            expected = {"verdict": replayed.verdict, "judged": dict(replayed.judged)}
            observed = _harness(v6, name)
            rows.append(
                {
                    "log": log,
                    "run": name,
                    "harness": observed,
                    "screen": expected,
                    "match": observed == expected,
                }
            )
    return {
        "question": "does calibrex check --camera-lidar-lidar-agreement-deg 0.5 judge every "
        f"up-LiDAR axis as the rule screen's {RULE} replay does?",
        "runs": len(rows),
        "mismatches": sum(1 for row in rows if not row["match"]),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite")
    result = {"schema_version": SCHEMA, **compare(args.runs)}
    screen_json = ROOT / "docs/assets/camera_lidar_v6/rule_screen.json"
    result["provenance"] = {
        "generator": "tools/av2_camera_lidar_v6_parity.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "screen": str(screen_json.relative_to(ROOT)),
        "screen_sha256": hashlib.sha256(screen_json.read_bytes()).hexdigest(),
        "checks": "docs/assets/camera_lidar_v6/development/ "
        "(tools/av2_camera_lidar_v6_evaluate.py development)",
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result["runs"], "runs,", result["mismatches"], "mismatches")
    return 0 if result["mismatches"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
