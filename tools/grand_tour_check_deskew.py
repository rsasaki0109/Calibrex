#!/usr/bin/env python3
"""Post hoc: ``calibrex check`` lidar-lidar on spent GrandTour missions, ``auto`` and ``both``.

An evaluation harness, not part of the Calibrex package. Input bags come from
``tools/grand_tour_zarr_to_rosbag2.py``. Only spent missions belong here
(``docs/sota_handoff.md``).

``run`` checks one bag against the development mission's estimate. ``--shift-s`` moves the
target's stamps and point times by a known amount first; ``--start-s`` skips the beginning.

    PYTHONPATH=src python tools/grand_tour_check_deskew.py run --bag WORK/bag \\
        --mode both --seconds 200 --output WORK/both.yaml --summary WORK/both.json

``same-time`` compares estimates without a map or odometry: target scans spread over the
recording, each against the reference scan nearest in time, by median point-to-plane.

    PYTHONPATH=src python tools/grand_tour_check_deskew.py same-time --bag WORK/bag \\
        --seconds 200 --artifacts WORK/auto.yaml WORK/both.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.grand_tour_same_time_alignment import artifact_transform, overlap
from tools.grand_tour_zarr_to_rosbag2 import FIELDS, POINT_DTYPE

from calibrex.cli.main import main as calibrex
from calibrex.data import ros_cdr
from calibrex.data.ros_cdr_writer import encode_pointcloud2
from calibrex.data.rosbag2 import iter_topic_messages
from calibrex.data.rosbag2_writer import Rosbag2Writer

REPO = Path(__file__).resolve().parents[1]
REFERENCE, TARGET = "/hesai_points", "/livox_points"
CANDIDATE = REPO / "docs/assets/grand_tour_lidar_lidar/hesai_livox_reference_trajectory.yaml"


def scan_points(topic: str, stamp_ns: int, payload: bytes) -> tuple[str, np.ndarray]:
    """Frame id and packed points of a scan written by ``grand_tour_zarr_to_rosbag2``."""

    cloud = ros_cdr.decode_ros2_pointcloud2(topic, stamp_ns, payload, point_time_field="time")
    times = np.asarray(cloud.point_time_offsets_s, dtype="<f8")
    offset = payload.index(times[:1].tobytes()) - POINT_DTYPE.fields["time"][1]
    points = np.frombuffer(payload, POINT_DTYPE, count=len(times), offset=offset).copy()
    if not np.array_equal(points["time"], times):
        raise ValueError(f"{topic}: unexpected point layout")
    return cloud.frame_id, points


def messages(bag: Path, topic: str, start_s: float, end_s: float) -> Iterator[tuple[int, bytes]]:
    first: int | None = None
    for _, stamp_ns, payload in iter_topic_messages(bag, topic):
        first = stamp_ns if first is None else first
        if stamp_ns - first > end_s * 1e9:
            return
        if stamp_ns - first >= start_s * 1e9:
            yield stamp_ns, payload


def edited_bag(bag: Path, output: Path, start_s: float, end_s: float, shift_s: float) -> None:
    shift_ns = round(shift_s * 1e9)
    with Rosbag2Writer(output) as writer:
        for topic in (REFERENCE, TARGET):
            writer.add_topic(topic, "sensor_msgs/msg/PointCloud2")
            for stamp_ns, payload in messages(bag, topic, start_s, end_s):
                if topic == TARGET and shift_ns:
                    frame_id, points = scan_points(topic, stamp_ns, payload)
                    points["time"] += float(shift_ns)  # the Livox field is absolute ns
                    stamp_ns += shift_ns
                    payload = encode_pointcloud2(
                        frame_id=frame_id, timestamp_ns=stamp_ns, fields=FIELDS,
                        point_step=POINT_DTYPE.itemsize, data=points.tobytes(),
                    )  # fmt: skip
                writer.write(topic, stamp_ns, payload)


def run(args: argparse.Namespace) -> int:
    transform = yaml.safe_load(CANDIDATE.read_text(encoding="utf-8"))["transform"]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as name:
        work, bag = Path(name), args.bag
        if args.start_s or args.shift_s:
            bag = work / "bag"
            edited_bag(args.bag, bag, args.start_s, args.start_s + args.seconds, args.shift_s)
        frame = {"name": "livox", "parent": "hesai"} | {
            key: transform[key] for key in ("translation_m", "rotation_quat_xyzw")
        }
        frames = work / "tf.yaml"
        frames.write_text(
            yaml.safe_dump({"schema_version": "slac.check_frames/v0.1", "frames": [frame]}),
            encoding="utf-8",
        )
        result = work / "check.json"
        code = calibrex([
            "check", str(bag), "--tf", str(frames), "--pairs", "lidar-lidar",
            "--frame-map", f"{REFERENCE}=hesai", "--frame-map", f"{TARGET}=livox",
            "--max-duration-s", str(args.seconds), "--lidar-lidar-deskew", args.mode,
            "--output", str(result), "--no-cache", "--fail-on", "never",
        ])  # fmt: skip
        if code:
            return code
        (evidence,) = (work / "check_evidence").glob("lidar-lidar_*.yaml")
        shutil.copy(evidence, args.output)
        if args.summary:
            (pair,) = [
                item
                for item in json.loads(result.read_text(encoding="utf-8"))["pairs"]
                if item["pair"] == "lidar-lidar"
            ]
            args.summary.write_text(json.dumps(pair, indent=1) + "\n", encoding="utf-8")
    return 0


def same_time(args: argparse.Namespace) -> int:
    stamps = {
        topic: np.array([stamp for stamp, _ in messages(args.bag, topic, 0.0, args.seconds)])
        for topic in (REFERENCE, TARGET)
    }
    chosen = np.linspace(5, len(stamps[TARGET]) - 6, args.scans).astype(int)
    nearest = [int(np.argmin(np.abs(stamps[REFERENCE] - stamps[TARGET][i]))) for i in chosen]
    clouds: dict[tuple[str, int], np.ndarray] = {}
    for topic, wanted in ((REFERENCE, set(nearest)), (TARGET, {int(i) for i in chosen})):
        for index, (stamp, payload) in enumerate(messages(args.bag, topic, 0.0, args.seconds)):
            if index in wanted:
                _, points = scan_points(topic, stamp, payload)
                xyz = np.stack([points[axis] for axis in "xyz"], axis=1).astype(np.float64)
                distance = np.linalg.norm(xyz, axis=1)
                clouds[topic, index] = xyz[(distance > 1.0) & (distance < 40.0)]
    for path in args.artifacts:
        matrix = artifact_transform(path)
        values = [
            overlap(clouds[REFERENCE, h], clouds[TARGET, int(i)], matrix)[1] * 1e3
            for i, h in zip(chosen, nearest, strict=True)
        ]
        report = {"artifact": path.name, "median_mm": round(float(np.median(values)), 2)}
        print(json.dumps(report | {"scans_mm": [round(v, 2) for v in values]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run")
    one.add_argument("--mode", choices=["auto", "both"], default="auto")
    one.add_argument("--shift-s", type=float, default=0.0)
    one.add_argument("--start-s", type=float, default=0.0)
    one.add_argument("--output", type=Path, required=True, help="lidar-lidar artifact to write")
    one.add_argument("--summary", type=Path, help="the check's pair record, as JSON")
    one.set_defaults(func=run)
    other = commands.add_parser("same-time")
    other.add_argument("--artifacts", type=Path, nargs="+", required=True)
    other.add_argument("--scans", type=int, default=40)
    other.set_defaults(func=same_time)
    for command in (one, other):
        command.add_argument("--bag", type=Path, required=True)
        command.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
