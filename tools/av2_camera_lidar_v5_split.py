#!/usr/bin/env python3
"""Fix the Argoverse 2 evaluation logs of the camera-LiDAR v5 check audit (metadata only).

The v4 split (``docs/assets/camera_lidar_v4/av2_split.json``) left 120 validation logs as
reserve, never read. The v5 rule takes every one of them as evaluation logs, keeps the
30 v4 development logs as development data, and leaves the 700 train logs as reserve.
The 150 v4 test logs are spent and are not used.

For each evaluation log the tool lists the members a conversion reads (the two
calibration tables, the poses, every LiDAR sweep and every ``ring_front_center`` image;
one sweep holds both LiDARs) and pins them by the SHA-256 of their sorted
``key, size, ETag`` lines, with the v4 split tool's ``pin``. A log missing a member is
recorded and kept, never replaced. No feather table, sweep or image is downloaded.

    python tools/av2_camera_lidar_v5_split.py OUT.json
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
SCHEMA = "calibrex.av2_camera_lidar_v5_split/v0.1"
V4_SPLIT = ROOT / "docs/assets/camera_lidar_v4/av2_split.json"


def _v4_tool() -> ModuleType:
    key = "_av2_v5_split_v4"
    if key not in sys.modules:
        path = ROOT / "tools" / "av2_camera_lidar_v4_split.py"
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def rule(v4: dict[str, Any]) -> dict[str, list[str]]:
    """Evaluation: every v4 reserve validation log; development: the v4 development logs."""

    reserve = list(v4["reserve_validation"])
    development = [item["log"] for item in v4["development"]]
    spent = [item["log"] for item in v4["evaluation"]]
    if len(set(reserve)) != len(reserve) or set(reserve) & (set(development) | set(spent)):
        raise ValueError("reserve logs must be distinct and outside the spent v4 logs")
    return {"evaluation": sorted(reserve), "development": development}


def build(lister: Any = None) -> dict[str, Any]:
    tool = _v4_tool()
    lister = lister or tool.s3_list
    v4 = json.loads(V4_SPLIT.read_text())
    split = rule(v4)
    return {
        "schema_version": SCHEMA,
        "rule": {
            "evaluation": "every validation log the v4 split left as reserve (120)",
            "development": "the 30 v4 development logs (spent; pins in the v4 split)",
            "spent": "the 150 v4 test logs; not used",
            "reserve": "every train log; never read",
            "camera": tool.CAMERA,
            "pin": "SHA-256 of sorted 'key NUL size NUL etag' lines of the read members",
        },
        "v4_split": str(V4_SPLIT.relative_to(ROOT)),
        "v4_split_sha256": hashlib.sha256(V4_SPLIT.read_bytes()).hexdigest(),
        "development": split["development"],
        "evaluation": [tool.pin("val", log, lister) for log in split["evaluation"]],
        "train_logs": v4["train_logs"],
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
        "generator": "tools/av2_camera_lidar_v5_split.py",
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
    print(len(result["evaluation"]), "evaluation; incomplete:", incomplete)
    return 0


if __name__ == "__main__":
    sys.exit(main())
