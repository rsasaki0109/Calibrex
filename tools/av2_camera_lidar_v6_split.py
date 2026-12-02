#!/usr/bin/env python3
"""Fix the Argoverse 2 evaluation logs of the camera-LiDAR v6 check audit (metadata only).

Every Argoverse 2 validation log is spent: 30 as development data for v4, 150 test logs
by the v4 audit and the other 120 by the v5 audit. The 700 train logs have never been
read. The v6 rule takes the first ``EVALUATION_LOGS`` train logs by log ID as evaluation
logs and leaves the other train logs as reserve. The development data are the spent
logs that have v5 records of both LiDARs: the 30 v4 development logs and the 120 v5
evaluation logs.

For each evaluation log the tool lists the members a conversion reads (the two
calibration tables, the poses, every LiDAR sweep and every ``ring_front_center`` image;
one sweep holds both LiDARs) and pins them by the SHA-256 of their sorted
``key, size, ETag`` lines, with the v4 split tool's ``pin``. A log missing a member is
recorded and kept, never replaced. No feather table, sweep or image is downloaded.

    python tools/av2_camera_lidar_v6_split.py OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "calibrex.av2_camera_lidar_v6_split/v0.1"
V4_SPLIT = ROOT / "docs/assets/camera_lidar_v4/av2_split.json"
V5_SPLIT = ROOT / "docs/assets/camera_lidar_v5/av2_split_v5.json"
EVALUATION_LOGS = 120


def _v4_tool() -> ModuleType:
    key = "_av2_v6_split_v4"
    if key not in sys.modules:
        path = ROOT / "tools" / "av2_camera_lidar_v4_split.py"
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def spent(v4: dict[str, Any], v5: dict[str, Any]) -> set[str]:
    """Every Argoverse 2 log a camera-LiDAR method has read."""

    return (
        {item["log"] for item in v4["development"] + v4["evaluation"]}
        | {item["log"] for item in v5["evaluation"]}
        | set(v4["reserve_validation"])
    )


def rule(train: Sequence[str], v4: dict[str, Any], v5: dict[str, Any]) -> dict[str, Any]:
    """Evaluation: the first train logs by ID; development: the logs with v5 records."""

    if len(set(train)) != len(train):
        raise ValueError("train log IDs must be distinct")
    if set(train) & spent(v4, v5):
        raise ValueError("a train log is spent")
    if len(train) < EVALUATION_LOGS:
        raise ValueError(f"fewer than {EVALUATION_LOGS} train logs listed")
    ordered = sorted(train)
    development = [item["log"] for item in v4["development"]]
    development += [item["log"] for item in v5["evaluation"]]
    return {
        "evaluation": ordered[:EVALUATION_LOGS],
        "development": development,
        "reserve_train": len(ordered) - EVALUATION_LOGS,
    }


def build(lister: Any = None) -> dict[str, Any]:
    tool = _v4_tool()
    lister = lister or tool.s3_list
    v4 = json.loads(V4_SPLIT.read_text())
    v5 = json.loads(V5_SPLIT.read_text())
    train = tool.logs("train", lister)
    split = rule(train, v4, v5)
    return {
        "schema_version": SCHEMA,
        "rule": {
            "evaluation": f"the first {EVALUATION_LOGS} train logs by log ID",
            "development": "the 30 v4 development logs and the 120 v5 evaluation logs "
            "(spent; pins in the v4 and v5 splits)",
            "spent": "every validation and test log",
            "reserve": "the other train logs; never read",
            "camera": tool.CAMERA,
            "pin": "SHA-256 of sorted 'key NUL size NUL etag' lines of the read members",
        },
        "v4_split": str(V4_SPLIT.relative_to(ROOT)),
        "v4_split_sha256": hashlib.sha256(V4_SPLIT.read_bytes()).hexdigest(),
        "v5_split": str(V5_SPLIT.relative_to(ROOT)),
        "v5_split_sha256": hashlib.sha256(V5_SPLIT.read_bytes()).hexdigest(),
        "train_logs": len(train),
        "train_logs_sha256": hashlib.sha256("\n".join(sorted(train)).encode()).hexdigest(),
        "development": split["development"],
        "evaluation": [tool.pin("train", log, lister) for log in split["evaluation"]],
        "reserve_train_logs": split["reserve_train"],
        "sensor_payload_bytes_read": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("refuse overwrite: the split is fixed once written")
    result = build()
    result["provenance"] = {
        "generator": "tools/av2_camera_lidar_v6_split.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": _v4_tool().BUCKET + _v4_tool().PREFIX,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    incomplete = [p["log"] for p in result["evaluation"] if not p["complete"]]
    print(
        len(result["evaluation"]), "of", result["train_logs"], "train logs; incomplete:", incomplete
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
