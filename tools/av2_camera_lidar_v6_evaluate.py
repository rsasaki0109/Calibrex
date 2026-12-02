#!/usr/bin/env python3
"""Run the pre-registered camera-LiDAR v6 check audit on 120 Argoverse 2 train logs.

An evaluation harness, not part of the Calibrex package
(``docs/benchmarks/av2_camera_lidar_v6_preregistration.yaml``). It reads only the
evaluation logs of ``docs/assets/camera_lidar_v6/av2_split_v6.json``; it never names a
reserve log, and names a development log only for the dry and development runs. For
each log, one new attempt directory:

1. re-lists the log's conversion members and requires their key/size/ETag digest to
   equal the committed pin (``download.json`` records it);
2. downloads exactly those members, each under ``If-Match`` on its listed ETag with an
   exact length check;
3. converts with ``calibrex.data.av2_to_rosbag2`` (``ring_front_center``, ``up_lidar``,
   and ``down_lidar`` as the extra LiDAR; ``conversion.json``);
4. runs the seven checks of the claim in parallel: the vendor calibration
   (``baseline``) and the camera turned by 3 and 1 deg about each of its axes
   (``inject_<axis>+<deg>``), each ``calibrex check BAG --pairs camera-lidar --no-cache
   --fail-on never --camera-lidar-edge-agreement-deg 0.5
   --camera-lidar-lidar-agreement-deg 0.5`` with its output, log and evidence directory
   (``manifest.json`` records every command and exit code). Each check fits the camera
   to both LiDARs; the claim is scored on the up LiDAR's record. The command is v5's; the
   second-LiDAR rule now also requires the two readings to agree within 0.5 deg.

Raw members and the bag are then deleted; what stays holds no image, cloud or table.
A failed attempt is kept, and ``--retry-failed`` starts a new attempt only under the
pre-registered rerun policy (``RERUN_LIMIT`` attempts in all). ``--shard K/N`` runs
every N-th log from the K-th, under its own lock, so that N runners share a work root.

    python tools/av2_camera_lidar_v6_evaluate.py run WORK [--shard K/N] [--retry-failed]
    python tools/av2_camera_lidar_v6_evaluate.py publish WORK DEST
    python tools/av2_camera_lidar_v6_evaluate.py dry-run WORK DEVELOPMENT_LOG
    python tools/av2_camera_lidar_v6_evaluate.py development WORK [--shard K/N]

``dry-run`` runs the same steps on one v4 development log (spent data), to exercise the
harness before the evaluation; it refuses any other log. ``development`` runs them on
the 30 v4 development logs, to show that the harness judges every run as the rule
screen (``tools/av2_lidar_agreement_rule_screen.py``) replays it; the gates derive from
that screen over all 150 development logs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "calibrex.av2_camera_lidar_v6_evaluation/v0.1"
SPLIT = ROOT / "docs/assets/camera_lidar_v6/av2_split_v6.json"
V5_SPLIT = ROOT / "docs/assets/camera_lidar_v5/av2_split_v5.json"
V4_SPLIT = ROOT / "docs/assets/camera_lidar_v4/av2_split.json"
CAMERA = "ring_front_center"
LIDAR = "up_lidar"
EXTRA_LIDAR = "down_lidar"
EDGE_AGREEMENT_DEG = 0.5
LIDAR_AGREEMENT_DEG = 0.5
INJECTIONS = ("x:3", "y:3", "z:3", "x:1", "y:1", "z:1")
RERUN_LIMIT = 3  # attempts per log in all (the pre-registration's rerun policy)
START_FREE_BYTES = 4 * 1024**3
PUBLISHED_SUFFIXES = {".json", ".log", ".yaml", ".txt"}
FROZEN = (
    "tools/av2_camera_lidar_v6_evaluate.py",
    "tools/av2_camera_lidar_v6_split.py",
    "tools/av2_camera_lidar_v4_batch.py",
    "tools/av2_camera_lidar_v4_split.py",
    "tools/kitti_camera_lidar_sota_run.py",
    "src/calibrex/evaluation/camera_lidar_edge.py",
    "src/calibrex/check/estimators.py",
    "src/calibrex/check/runner.py",
    "src/calibrex/data/av2_to_rosbag2.py",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool(name: str) -> ModuleType:
    key = f"_av2_v6_evaluate_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _commit() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()


def evaluation_logs() -> dict[str, dict[str, Any]]:
    """The 120 evaluation logs in split order; spent logs are refused."""

    split = json.loads(SPLIT.read_text())
    v4 = json.loads(V4_SPLIT.read_text())
    v5 = json.loads(V5_SPLIT.read_text())
    logs = {item["log"]: item for item in split["evaluation"]}
    spent = {item["log"] for item in v4["development"] + v4["evaluation"] + v5["evaluation"]}
    spent |= set(v4["reserve_validation"]) | set(split["development"])
    if set(logs) & spent or any(item["split"] != "train" for item in logs.values()):
        raise ValueError("evaluation logs must be unread train logs")
    return logs


def run_names() -> dict[str, str | None]:
    """``baseline`` and ``inject_<axis><+deg>`` -> the turn (``None`` for the baseline)."""

    names: dict[str, str | None] = {"baseline": None}
    for spec in INJECTIONS:
        axis, degrees = spec.split(":")
        names[f"inject_{axis}{float(degrees):+g}"] = spec
    return names


def check_command(bag: Path, out: Path, name: str, frames: Path | None) -> list[str]:
    """The pre-registered check command of one run."""

    command = [str(Path(sys.executable).with_name("calibrex")), "check", str(bag)]
    command += ["--pairs", "camera-lidar", "--no-cache", "--fail-on", "never"]
    command += ["--camera-lidar-edge-agreement-deg", f"{EDGE_AGREEMENT_DEG:g}"]
    command += ["--camera-lidar-lidar-agreement-deg", f"{LIDAR_AGREEMENT_DEG:g}"]
    command += ["--tf", str(frames)] if frames is not None else []
    command += ["--evidence-dir", str(out / f"{name}_evidence")]
    command += ["--output", str(out / f"{name}.json")]
    return command


def _run(command: list[str], log: Path) -> dict[str, Any]:
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    wall = round(time.monotonic() - started, 1)
    return {"command": command, "exit_code": code.returncode, "wall_s": wall}


def _attempts(work: Path, log: str) -> list[int]:
    return sorted(
        int(p.name.removeprefix("attempt_")) for p in (work / log).glob("attempt_*") if p.is_dir()
    )


def latest(work: Path, log: str) -> tuple[int, dict[str, Any] | None]:
    """The latest attempt number and its report (``None`` if it never wrote one)."""

    attempts = _attempts(work, log)
    if not attempts:
        return 0, None
    report = work / log / f"attempt_{attempts[-1]}" / "report.json"
    return attempts[-1], json.loads(report.read_text()) if report.is_file() else None


def development_pin(log: str) -> dict[str, Any]:
    """A development log's pin (from the v4 split), for the dry and development runs only."""

    pins = {item["log"]: item for item in json.loads(V4_SPLIT.read_text())["development"]}
    if log not in pins:
        raise ValueError("the dry run takes a development log")
    return dict(pins[log])


def run_log(
    log: str,
    work: Path,
    *,
    free: Callable[[], int] | None = None,
    lister: Callable[..., list[Any]] | None = None,
    pin: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One new attempt for one evaluation log; the attempt directory is never reused."""

    evaluation = pin is None
    pin = evaluation_logs()[log] if pin is None else pin
    free = free or (lambda: shutil.disk_usage(work).free)
    attempt = latest(work, log)[0] + 1
    out = work / log / f"attempt_{attempt}"
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report: dict[str, Any] = {
        "schema_version": SCHEMA,
        "log": log,
        "attempt": attempt,
        "status": "RUNNING",
        "stage": "preflight",
        "error": None,
        "provenance": {
            "source_commit": _commit(),
            "frozen_modules_sha256": {name: _sha(ROOT / name) for name in FROZEN},
            "split_sha256": _sha(SPLIT),
            "v5_split_sha256": _sha(V5_SPLIT),
            "v4_split_sha256": _sha(V4_SPLIT),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "evaluation": evaluation,
        },
    }

    def save() -> None:
        report["wall_s"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")

    batch = _tool("av2_camera_lidar_v4_batch")
    manifest: dict[str, Any] = {"log": log, "convert": None, "runs": {}}
    try:
        save()
        if free() < START_FREE_BYTES:
            raise RuntimeError("insufficient free disk before acquisition")
        report["stage"] = "fetch"
        save()
        download: dict[str, Any] = {"ok": False, "members_sha256": pin["members_sha256"]}
        try:
            listed = batch.members(pin, lister)
            download["members"] = len(listed)
            download["bytes"] = batch.acquire(pin, out / "raw", listed)
            download["ok"] = True
        except Exception as exc:
            download["reason"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            (out / "download.json").write_text(json.dumps(download, indent=2) + "\n", "utf-8")
        report["stage"] = "convert"
        save()
        from calibrex.data.av2_to_rosbag2 import convert_av2_to_rosbag2

        try:
            converted = convert_av2_to_rosbag2(
                out / "raw" / pin["split"] / log,
                out / "bag",
                camera=CAMERA,
                lidar=LIDAR,
                extra_lidar=EXTRA_LIDAR,
                command=[
                    sys.executable,
                    str(Path(__file__)),
                    "run" if evaluation else "dry-run",
                    "EVALUATION" if evaluation else "DEVELOPMENT",
                ],
            )
            shutil.copyfile(converted.provenance_path, out / "conversion.json")
            manifest["convert"] = {"exit_code": 0}
        except Exception as exc:
            manifest["convert"] = {"exit_code": 1, "error": f"{type(exc).__name__}: {exc}"}
            raise
        shutil.rmtree(out / "raw")
        report["stage"] = "check"
        save()
        conversion = json.loads((out / "conversion.json").read_text())
        runner = _tool("kitti_camera_lidar_sota_run")
        camera_frame = conversion["camera"].get("frame", runner.CAMERA_FRAME)
        jobs: dict[str, tuple[list[str], dict[str, Any]]] = {}
        for name, spec in run_names().items():
            frames = None
            details: dict[str, Any] = {}
            if spec is not None:
                axis, degrees = spec.split(":")
                frames = out / f"{name}_frames.yaml"
                runner.turned_frames(out / "bag", axis, float(degrees), frames, camera_frame)
                details = {"axis": axis, "degrees": float(degrees)}
            jobs[name] = (check_command(out / "bag", out, name, frames), details)
        with ThreadPoolExecutor(len(jobs)) as pool:
            futures = {
                name: pool.submit(_run, command, out / f"{name}.log")
                for name, (command, _details) in jobs.items()
            }
        manifest["runs"] = {
            name: {**details, **futures[name].result()} for name, (_c, details) in jobs.items()
        }
        failed = sorted(n for n, r in manifest["runs"].items() if r["exit_code"] != 0)
        if failed:
            raise RuntimeError(f"checks exited non-zero: {', '.join(failed)}")
        report["stage"] = "complete"
        report["status"] = "PASS_EVALUATION"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        (out / "failure.txt").write_text(traceback.format_exc(), "utf-8")
    finally:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
        for leftover in ("raw", "bag"):
            if (out / leftover).exists():
                shutil.rmtree(out / leftover)
        save()
    return report


def shard(order: Sequence[str], spec: str | None) -> list[str]:
    """``K/N``: every N-th log from the K-th (0-based)."""

    if spec is None:
        return list(order)
    index, count = (int(part) for part in spec.split("/"))
    if not 0 <= index < count:
        raise ValueError("shard must be K/N with 0 <= K < N")
    return [log for i, log in enumerate(order) if i % count == index]


def development_logs() -> list[str]:
    """The 30 v4 development logs in split order (spent data)."""

    return [item["log"] for item in json.loads(V4_SPLIT.read_text())["development"]]


def run(
    work: Path,
    shard_spec: str | None = None,
    retry_failed: bool = False,
    *,
    development: bool = False,
) -> int:
    """Process this shard's logs in split order; earlier attempts stay untouched."""

    import fcntl

    order = shard(development_logs() if development else list(evaluation_logs()), shard_spec)
    work.mkdir(parents=True, exist_ok=True)
    lock_name = ".lock" if shard_spec is None else f".lock_{shard_spec.replace('/', '_of_')}"
    with (work / lock_name).open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("another runner holds this shard") from None
        failures = 0
        for log in order:
            attempt, previous = latest(work, log)
            if previous is not None and previous["status"] == "PASS_EVALUATION":
                continue
            if attempt and not retry_failed:
                print(log, "skip", None if previous is None else previous["status"], flush=True)
                failures += 1
                continue
            if attempt >= RERUN_LIMIT:
                print(log, "rerun limit reached", flush=True)
                failures += 1
                continue
            report = run_log(log, work, pin=development_pin(log) if development else None)
            failures += report["status"] != "PASS_EVALUATION"
            print(log, report["status"], report["stage"], report.get("wall_s"), flush=True)
    return 1 if failures else 0


def publish(work: Path, dest: Path) -> int:
    """Copy every attempt's reports and check outputs; never images, clouds, bags or tables."""

    count = 0
    for attempt in sorted(work.glob("*/attempt_*")):
        if not attempt.is_dir():
            continue
        target = dest / attempt.parent.name / attempt.name
        for path in sorted(attempt.rglob("*")):
            if path.is_file() and path.suffix in PUBLISHED_SUFFIXES:
                relative = path.relative_to(attempt)
                if relative.parts[0] in ("raw", "bag"):
                    continue
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                (target / relative).write_bytes(path.read_bytes())
                count += 1
    files = [
        {"path": p.relative_to(dest).as_posix(), "bytes": p.stat().st_size, "sha256": _sha(p)}
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    ]
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "policy": "every attempt's reports, check outputs, logs and evidence; no "
                "images, clouds, bags or feather tables",
                "files": files,
                "provenance": {
                    "generator": "tools/av2_camera_lidar_v6_evaluate.py",
                    "generator_sha256": _sha(Path(__file__)),
                    "git_commit": _commit(),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("work", type=Path)
    r.add_argument("--shard", default=None, help="K/N")
    r.add_argument("--retry-failed", action="store_true")
    p = sub.add_parser("publish")
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    d = sub.add_parser("dry-run")
    d.add_argument("work", type=Path)
    d.add_argument("log")
    v = sub.add_parser("development")
    v.add_argument("work", type=Path)
    v.add_argument("--shard", default=None, help="K/N")
    v.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args.work, args.shard, args.retry_failed)
    if args.command == "development":
        return run(args.work, args.shard, args.retry_failed, development=True)
    if args.command == "dry-run":
        report = run_log(args.log, args.work, pin=development_pin(args.log))
        print(report["status"], report["stage"], report.get("wall_s"), report.get("error"))
        return 0 if report["status"] == "PASS_EVALUATION" else 1
    print(publish(args.work, args.dest), "files published")
    return 0


if __name__ == "__main__":
    sys.exit(main())
