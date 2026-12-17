"""A synthetic dual-LiDAR rig in a furnished room, for the browser calibration simulator.

Two 16-beam spinning LiDARs are mounted on one hand-held rig that moves through a
12 x 8 x 4 m room with boxes, pillars and a shelf. Each scan is ray-cast analytically
against the room's axis-aligned boxes, so the truth is exact: ``T_lidar_lidar2`` is known,
and ``calibrex check``'s lidar-lidar pair can be run on a deployed value turned or shifted
away from it. Both LiDARs scan at 10 Hz on the same clock, and the scans are rigid
snapshots (no per-point time), so the check uses its rigid-scan floors.

The data is simulated: it shows how the verdicts respond to the error, the noise and the
motion, not how well the check does on a real recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

LIDAR_PAIR = "lidar-lidar"
REFERENCE_FRAME = "lidar"
TARGET_FRAME = "lidar2"
REFERENCE_TOPIC = "/lidar/points"
TARGET_TOPIC = "/lidar2/points"
SCAN_RATE_HZ = 10.0
_START_S = 1.7e9
_FIELDS = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1)]

ROOM: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.0, 0.0, 0.0),
    (12.0, 8.0, 4.0),
)
"""The room's interior (min, max corners, m): the scans hit its walls, floor and ceiling."""
OBSTACLES: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((3.0, 2.0, 0.0), (4.5, 3.0, 1.2)),  # box
    ((8.0, 5.0, 0.0), (9.0, 6.2, 1.6)),  # box
    ((10.0, 1.5, 0.0), (11.0, 2.5, 0.8)),  # low box
    ((6.0, 0.0, 0.0), (6.4, 0.4, 4.0)),  # pillar in the wall
    ((2.0, 6.5, 0.0), (2.4, 6.9, 4.0)),  # pillar
    ((5.0, 4.5, 2.6), (7.0, 5.5, 4.0)),  # duct under the ceiling
    ((0.0, 3.0, 1.0), (0.5, 5.0, 2.5)),  # shelf on the wall
)
"""Solid boxes in the room (min, max corners, m)."""

TRUE_ROTATION_DEG = (20.0, -10.0, 100.0)
"""``T_lidar_lidar2``'s rotation as xyz Euler angles: the second LiDAR is tilted and turned."""
TRUE_TRANSLATION_M = (0.35, -0.25, -0.12)

_ELEVATIONS = np.radians(np.linspace(-15.0, 15.0, 16))
_AZIMUTHS = np.radians(np.arange(0.0, 360.0, 1.0))


def _beams() -> np.ndarray:
    elevation: np.ndarray = np.repeat(_ELEVATIONS, len(_AZIMUTHS))
    azimuth: np.ndarray = np.tile(_AZIMUTHS, len(_ELEVATIONS))
    beams: np.ndarray = np.column_stack(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    return beams


BEAMS = _beams()
"""Unit beam directions of one scan in the sensor frame: 16 rings x 360 azimuths."""


def raycast(origin: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Range (m) along each unit direction from ``origin`` to the first surface it hits."""

    safe = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
    inverse = 1.0 / safe
    low, high = (np.asarray(corner) for corner in ROOM)
    near, far = (low - origin) * inverse, (high - origin) * inverse
    ranges: np.ndarray = np.max(np.maximum(near, far), axis=1)  # leaving the room
    for box_low, box_high in OBSTACLES:
        near = (np.asarray(box_low) - origin) * inverse
        far = (np.asarray(box_high) - origin) * inverse
        enter = np.max(np.minimum(near, far), axis=1)
        leave = np.min(np.maximum(near, far), axis=1)
        hit = (enter <= leave) & (enter > 0.0) & (enter < ranges)
        ranges = np.where(hit, enter, ranges)
    return ranges


def rig_pose(times_s: np.ndarray, excitation: float = 1.0) -> tuple[Rotation, np.ndarray]:
    """The reference LiDAR's attitude ``R_world_lidar`` and position (m) at ``times_s``.

    The rig walks a smooth loop through the free part of the room, turning about the
    vertical; ``excitation`` scales its roll and pitch sway (0 keeps it level).
    """

    t = np.asarray(times_s, dtype=float)
    position = np.column_stack(
        [
            6.0 + 2.5 * np.sin(0.21 * t),
            4.0 + 1.6 * np.sin(0.29 * t + 1.0),
            1.5 + 0.25 * np.sin(0.5 * t),
        ]
    )
    angles = np.column_stack(
        [
            0.15 * excitation * np.sin(0.7 * t),
            0.12 * excitation * np.sin(0.9 * t + 0.5),
            1.2 * np.sin(0.15 * t),
        ]
    )
    return Rotation.from_euler("xyz", angles), position


def true_extrinsic() -> tuple[Rotation, np.ndarray]:
    """``T_lidar_lidar2``: rotation and translation (m) of the second LiDAR on the first."""

    return Rotation.from_euler("xyz", TRUE_ROTATION_DEG, degrees=True), np.array(TRUE_TRANSLATION_M)


def deployed_extrinsic(
    error_deg: tuple[float, float, float], error_m: tuple[float, float, float]
) -> tuple[Rotation, np.ndarray]:
    """``T_lidar_lidar2`` turned by ``error_deg`` (xyz Euler) and shifted by ``error_m``.

    Both are about and along the reference LiDAR's axes, the axes ``calibrex check``
    reports this pair's roll, pitch, yaw, x, y and z in.
    """

    rotation, translation = true_extrinsic()
    turn = Rotation.from_euler("xyz", error_deg, degrees=True)
    return turn * rotation, translation + np.asarray(error_m, dtype=float)


@dataclass(frozen=True)
class LidarRig:
    times_s: np.ndarray  # scan times (both LiDARs scan together)
    reference_points: list[np.ndarray]  # per scan, in the reference LiDAR frame (float32)
    target_points: list[np.ndarray]  # per scan, in the second LiDAR's frame (float32)
    excitation: float
    noise_m: float


def synthetic_lidar_rig(
    *,
    duration_s: float = 20.0,
    noise_m: float = 0.01,
    excitation: float = 1.0,
    seed: int = 0,
) -> LidarRig:
    """Ray-cast both LiDARs at 10 Hz for ``duration_s``, with Gaussian range noise."""

    rng = np.random.default_rng(seed)
    times = np.arange(0.0, duration_s, 1.0 / SCAN_RATE_HZ)
    attitude, position = rig_pose(times, excitation)
    mount, lever = true_extrinsic()
    clouds: dict[str, list[np.ndarray]] = {"reference": [], "target": []}
    for index in range(len(times)):
        sensor = attitude[index]
        for name, rotation, origin in (
            ("reference", sensor, position[index]),
            ("target", sensor * mount, position[index] + sensor.apply(lever)),
        ):
            ranges = raycast(origin, rotation.apply(BEAMS))
            keep = (ranges > 0.3) & (ranges < 30.0)
            measured = ranges[keep] + rng.normal(0.0, noise_m, int(keep.sum()))
            clouds[name].append((BEAMS[keep] * measured[:, None]).astype("<f4"))
    return LidarRig(times, clouds["reference"], clouds["target"], excitation, noise_m)


def write_lidar_bag(rig: LidarRig, directory: Path) -> Path:
    """The rig as a ROS 2 bag with ``/lidar/points`` and ``/lidar2/points`` (PointCloud2)."""

    from calibrex.data.ros_cdr_writer import encode_pointcloud2
    from calibrex.data.rosbag2_writer import Rosbag2Writer

    bag = directory / "lidar_rig"
    with Rosbag2Writer(bag) as writer:
        writer.add_topic(REFERENCE_TOPIC, "sensor_msgs/msg/PointCloud2")
        writer.add_topic(TARGET_TOPIC, "sensor_msgs/msg/PointCloud2")
        for t, reference, target in zip(
            rig.times_s, rig.reference_points, rig.target_points, strict=True
        ):
            ns = round((t + _START_S) * 1e9)
            for topic, frame, points in (
                (REFERENCE_TOPIC, REFERENCE_FRAME, reference),
                (TARGET_TOPIC, TARGET_FRAME, target),
            ):
                writer.write(
                    topic,
                    ns,
                    encode_pointcloud2(
                        frame_id=frame,
                        timestamp_ns=ns,
                        fields=_FIELDS,
                        point_step=12,
                        data=points.tobytes(),
                    ),
                )
    return bag


def write_lidar_frames(rotation: Rotation, translation: np.ndarray, path: Path) -> Path:
    """A ``--tf`` frames file with ``lidar2`` mounted on ``lidar`` by this transform."""

    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "slac.check_frames/v0.1",
                "frames": [
                    {
                        "name": TARGET_FRAME,
                        "parent": REFERENCE_FRAME,
                        "translation_m": [float(v) for v in translation],
                        "rotation_quat_xyzw": [float(v) for v in rotation.as_quat()],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path
