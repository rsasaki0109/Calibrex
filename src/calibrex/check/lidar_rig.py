"""A synthetic dual-LiDAR rig in a furnished room or a corridor, for the browser simulator.

Two LiDARs are mounted on one hand-held rig that moves through a 12 x 8 x 4 m room with
boxes, pillars and a shelf, or walks along an empty 80 m corridor (``PLACES``). The
corridor's end walls are out of range, so its walls, floor and ceiling hardly constrain a
shift along it: the case where a check has to say what it cannot judge. The first LiDAR is a
16-beam spinning one; the second is either another one or a solid-state LiDAR with a 70 deg
circular field of view and a Livox-like non-repetitive rosette scan (``SCANNERS``). Each
scan is ray-cast analytically against the place's axis-aligned boxes, so the truth is exact:
``T_lidar_lidar2`` is known, and ``calibrex check``'s lidar-lidar pair can be run on a
deployed value turned or shifted away from it. Both LiDARs scan at 10 Hz on the same clock,
and the scans are rigid snapshots (no per-point time), so the check uses its rigid-scan
floors.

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

PLACES = ("room", "corridor")
"""Where the rig is recorded: the furnished room, or an empty corridor."""
CORRIDOR: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.0, 0.0, 0.0),
    (80.0, 2.4, 3.0),
)
"""The corridor's interior (min, max corners, m): 80 m long, so its end walls lie beyond the
LiDARs' 30 m range wherever the rig walks (34-46 m along it)."""


def place_boxes(
    place: str,
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...],
]:
    """The interior box and the solid boxes of ``place`` (one of ``PLACES``)."""

    if place == "room":
        return ROOM, OBSTACLES
    if place == "corridor":
        return CORRIDOR, ()
    msg = f"place must be one of {', '.join(PLACES)}, got {place!r}"
    raise ValueError(msg)


TRUE_ROTATION_DEG = (20.0, -10.0, 100.0)
"""``T_lidar_lidar2``'s rotation as xyz Euler angles: the second LiDAR is tilted and turned."""
TRUE_TRANSLATION_M = (0.35, -0.25, -0.12)

SCANNERS = ("spinning", "solid-state")
"""The second LiDAR's model: a 16-beam spinning LiDAR, or a forward-looking solid-state one."""
SOLID_STATE_FOV_DEG = 70.0
"""The solid-state LiDAR's circular field of view (full angle) about its +x axis."""
SOLID_STATE_POINTS = 6000
"""Beams per solid-state scan (about as many as the spinning LiDAR's 16 x 360)."""
_ROSETTE_LOOPS = 4
_ROSETTE_PETALS = 5.5
_GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))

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


def solid_state_beams(scan: int) -> np.ndarray:
    """Unit beam directions of solid-state scan number ``scan`` in its sensor frame.

    A rose curve (``_ROSETTE_PETALS`` petals traced ``_ROSETTE_LOOPS`` times) fills a cone
    of ``SOLID_STATE_FOV_DEG`` about +x, like a Livox rosette; each scan turns the pattern by
    the golden angle, so successive scans fill in different gaps (a non-repetitive scan).
    """

    phase = 2.0 * np.pi * _ROSETTE_LOOPS * np.arange(SOLID_STATE_POINTS) / SOLID_STATE_POINTS
    off_axis = np.radians(SOLID_STATE_FOV_DEG / 2.0) * np.sqrt(
        np.abs(np.sin(_ROSETTE_PETALS * phase))
    )
    around = phase + scan * _GOLDEN_ANGLE
    beams: np.ndarray = np.column_stack(
        [
            np.cos(off_axis),
            np.sin(off_axis) * np.cos(around),
            np.sin(off_axis) * np.sin(around),
        ]
    )
    return beams


def scanner_beams(scanner: str, scan: int) -> np.ndarray:
    """Unit beam directions of scan number ``scan`` of a ``scanner`` (one of ``SCANNERS``)."""

    if scanner == "spinning":
        return BEAMS
    if scanner == "solid-state":
        return solid_state_beams(scan)
    msg = f"scanner must be one of {', '.join(SCANNERS)}, got {scanner!r}"
    raise ValueError(msg)


def beam_times(scanner: str, sweep_s: float) -> np.ndarray:
    """Seconds after the stamp at which each of ``scanner_beams`` fires.

    The spinning LiDAR turns once from azimuth 0 in ``sweep_s``, all rings together; the
    solid-state one traces its rosette over it.
    """

    if scanner == "spinning":
        turn: np.ndarray = np.tile(_AZIMUTHS / (2.0 * np.pi), len(_ELEVATIONS))
        return turn * sweep_s
    return np.arange(SOLID_STATE_POINTS) / SOLID_STATE_POINTS * sweep_s


def raycast(origin: np.ndarray, directions: np.ndarray, place: str = "room") -> np.ndarray:
    """Range (m) along each unit direction from ``origin`` to the first surface it hits.

    ``origin`` is one position, or one per direction.
    """

    interior, obstacles = place_boxes(place)
    safe = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
    inverse = 1.0 / safe
    low, high = (np.asarray(corner) for corner in interior)
    near, far = (low - origin) * inverse, (high - origin) * inverse
    ranges: np.ndarray = np.min(np.maximum(near, far), axis=1)  # leaving the room
    for box_low, box_high in obstacles:
        near = (np.asarray(box_low) - origin) * inverse
        far = (np.asarray(box_high) - origin) * inverse
        enter = np.max(np.minimum(near, far), axis=1)
        leave = np.min(np.maximum(near, far), axis=1)
        hit = (enter <= leave) & (enter > 0.0) & (enter < ranges)
        ranges = np.where(hit, enter, ranges)
    return ranges


def rig_pose(
    times_s: np.ndarray, excitation: float = 1.0, place: str = "room"
) -> tuple[Rotation, np.ndarray]:
    """The reference LiDAR's attitude ``R_world_lidar`` and position (m) at ``times_s``.

    In the room the rig walks a smooth loop through its free part, turning about the
    vertical; in the corridor it walks back and forth along it, facing down it. ``excitation``
    scales its roll and pitch sway (0 keeps it level).
    """

    place_boxes(place)
    t = np.asarray(times_s, dtype=float)
    if place == "corridor":
        middle = (CORRIDOR[0][0] + CORRIDOR[1][0]) / 2.0
        width = CORRIDOR[1][1] - CORRIDOR[0][1]
        position = np.column_stack(
            [
                middle + 6.0 * np.sin(0.21 * t),
                width / 2.0 + 0.25 * np.sin(0.29 * t + 1.0),
                1.4 + 0.15 * np.sin(0.5 * t),
            ]
        )
        angles = np.column_stack(
            [
                0.15 * excitation * np.sin(0.7 * t),
                0.12 * excitation * np.sin(0.9 * t + 0.5),
                0.05 * np.sin(0.15 * t),
            ]
        )
        return Rotation.from_euler("xyz", angles), position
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
    times_s: np.ndarray  # scan stamps (both LiDARs'; taken together when offset_s is 0)
    reference_points: list[np.ndarray]  # per scan, in the reference LiDAR frame (float32)
    target_points: list[np.ndarray]  # per scan, in the second LiDAR's frame (float32)
    excitation: float
    noise_m: float
    scanner2: str = "spinning"  # the second LiDAR's model, one of SCANNERS
    place: str = "room"  # where the rig is recorded, one of PLACES
    offset_s: float = 0.0  # a target scan stamped t was taken at t + offset
    # Each point's capture time (s after the stamp), when a scan takes time; else None.
    reference_times: list[np.ndarray] | None = None
    target_times: list[np.ndarray] | None = None


def synthetic_lidar_rig(
    *,
    duration_s: float = 20.0,
    noise_m: float = 0.01,
    excitation: float = 1.0,
    seed: int = 0,
    scanner2: str = "spinning",
    place: str = "room",
    offset_s: float = 0.0,
    sweep_s: float = 0.0,
) -> LidarRig:
    """Ray-cast both LiDARs at 10 Hz for ``duration_s`` in ``place`` (one of ``PLACES``),
    with Gaussian range noise; the second LiDAR is a ``scanner2`` (one of ``SCANNERS``).

    With ``offset_s`` the second LiDAR's clock is off: its scan stamped ``t`` was taken at
    ``t + offset_s``, as the radar's in :mod:`calibrex.check.demo`.

    With ``sweep_s`` a scan is no snapshot: each beam fires at its own time in the sweep
    (``beam_times``) from wherever the rig then is, and every point carries that time.
    """

    scanner_beams(scanner2, 0)  # refuses an unknown scanner before any ray-casting
    rng = np.random.default_rng(seed)
    times = np.arange(0.0, duration_s, 1.0 / SCAN_RATE_HZ)
    attitude, position = rig_pose(times, excitation, place)
    late_attitude, late_position = rig_pose(times + offset_s, excitation, place)
    mount, lever = true_extrinsic()
    clouds: dict[str, list[np.ndarray]] = {"reference": [], "target": []}
    captured: dict[str, list[np.ndarray]] = {"reference": [], "target": []}
    for index in range(len(times)):
        sensor, late = attitude[index], late_attitude[index]
        spot, late_spot = position[index], late_position[index]
        if sweep_s > 0.0:
            fired = beam_times("spinning", sweep_s), beam_times(scanner2, sweep_s)
            sensor, spot = rig_pose(times[index] + fired[0], excitation, place)
            late, late_spot = rig_pose(times[index] + offset_s + fired[1], excitation, place)
        for number, (name, rotation, origin, beams) in enumerate(
            (
                ("reference", sensor, spot, BEAMS),
                (
                    "target",
                    late * mount,
                    late_spot + late.apply(lever),
                    scanner_beams(scanner2, index),
                ),
            )
        ):
            ranges = raycast(origin, rotation.apply(beams), place)
            keep = (ranges > 0.3) & (ranges < 30.0)
            measured = ranges[keep] + rng.normal(0.0, noise_m, int(keep.sum()))
            clouds[name].append((beams[keep] * measured[:, None]).astype("<f4"))
            if sweep_s > 0.0:
                captured[name].append(fired[number][keep].astype("<f4"))
    return LidarRig(
        times,
        clouds["reference"],
        clouds["target"],
        excitation,
        noise_m,
        scanner2,
        place,
        offset_s,
        captured["reference"] if sweep_s > 0.0 else None,
        captured["target"] if sweep_s > 0.0 else None,
    )


def write_lidar_bag(rig: LidarRig, directory: Path) -> Path:
    """The rig as a ROS 2 bag with ``/lidar/points`` and ``/lidar2/points`` (PointCloud2).

    Points that carry a capture time get a ``time`` field (seconds after the stamp).
    """

    from calibrex.data.ros_cdr_writer import encode_pointcloud2
    from calibrex.data.rosbag2_writer import Rosbag2Writer

    bag = directory / "lidar_rig"
    with Rosbag2Writer(bag) as writer:
        writer.add_topic(REFERENCE_TOPIC, "sensor_msgs/msg/PointCloud2")
        writer.add_topic(TARGET_TOPIC, "sensor_msgs/msg/PointCloud2")
        for index, t in enumerate(rig.times_s):
            ns = round((t + _START_S) * 1e9)
            for topic, frame, clouds, captured in (
                (REFERENCE_TOPIC, REFERENCE_FRAME, rig.reference_points, rig.reference_times),
                (TARGET_TOPIC, TARGET_FRAME, rig.target_points, rig.target_times),
            ):
                points, fields = clouds[index], _FIELDS
                if captured is not None:
                    points = np.column_stack([points, captured[index]])
                    fields = [*_FIELDS, ("time", 12, 7, 1)]
                writer.write(
                    topic,
                    ns,
                    encode_pointcloud2(
                        frame_id=frame,
                        timestamp_ns=ns,
                        fields=fields,
                        point_step=4 * len(fields),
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
