"""Livox LiDAR scans and built-in IMU samples from ROS 2 bags, without ROS.

Livox drivers and recordings disagree on conventions, so a
:class:`LivoxStreamProfile` states them explicitly per dataset:

* the per-point time field and whether it holds an offset after the header
  stamp (seconds), an absolute time in nanoseconds, or an absolute time in
  seconds (for example a Hesai PandarXT ``timestamp`` float64); and
* whether the IMU reports acceleration in m/s^2 or in g.

Scans come from a ``sensor_msgs/PointCloud2`` or a Livox ``CustomMsg`` topic
(:func:`decode_lidar_scan`). A ``CustomMsg`` carries each point's
``offset_time`` in nanoseconds after its ``timebase``; it is read as seconds
after the header stamp (the convention of the Livox drivers and of FAST-LIO,
which stamp the header at the scan start), and points at the origin (no
return) are dropped.

The MID360 manual places the built-in IMU at (11.0, 23.29, -44.12) mm in the
LiDAR frame with axes aligned to it; :data:`MID360_T_LIDAR_IMU` encodes that
design value as a reference, not a measurement.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from calibrex.core.progress import emit_stage, emit_tick
from calibrex.data import ros_cdr
from calibrex.data.imu_read_end import ImuReadEnd
from calibrex.data.livox_profile_fields import LIVOX_PROFILE_FIELDS
from calibrex.data.rosbag2 import LIVOX_CUSTOMMSG_TYPES, iter_messages, require_cdr_connection

FloatArray: TypeAlias = NDArray[np.float64]
STANDARD_GRAVITY_MPS2 = 9.80665

MID360_T_LIDAR_IMU: FloatArray = np.array(
    [
        [1.0, 0.0, 0.0, 0.011],
        [0.0, 1.0, 0.0, 0.02329],
        [0.0, 0.0, 1.0, -0.04412],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


@dataclass(frozen=True)
class LivoxStreamProfile:
    """Topic names and unit conventions of one Livox recording."""

    name: str
    point_topic: str
    imu_topic: str
    point_time_field: str | None
    point_time_encoding: Literal["offset_s", "absolute_ns", "absolute_s"]
    acceleration_unit: Literal["mps2", "g"]


LIVOX_PROFILES: dict[str, LivoxStreamProfile] = {
    name: LivoxStreamProfile(name, *fields) for name, fields in LIVOX_PROFILE_FIELDS.items()
}


LIVOX_POINT_TIME_FIELD = "offset_time"
"""The per-point time of a Livox ``CustomMsg`` (see the module docstring)."""


@dataclass(frozen=True)
class LidarScan:
    """One decoded LiDAR scan, whatever message carried it."""

    timestamp_ns: int
    frame_id: str
    xyz: FloatArray
    """``(N, 3)`` finite float64 points in the LiDAR frame."""
    offsets_s: FloatArray | None
    """Seconds after the header stamp per point, when a point-time field was asked for."""


def decode_lidar_scan(
    message_type: str,
    topic: str,
    timestamp_ns: int,
    payload: bytes,
    *,
    point_time_field: str | None = None,
    point_time_encoding: Literal["offset_s", "absolute_ns", "absolute_s"] = "offset_s",
) -> LidarScan:
    """Decode a ``PointCloud2`` or Livox ``CustomMsg`` payload into a :class:`LidarScan`.

    ``point_time_field`` names the PointCloud2 time field (read with
    ``point_time_encoding``); for a ``CustomMsg`` any non-``None`` value asks for
    its ``offset_time``.
    """

    if message_type in LIVOX_CUSTOMMSG_TYPES:
        message = ros_cdr.decode_ros2_livox_custommsg(topic, timestamp_ns, payload)
        xyz = np.asarray(message.xyz, dtype=np.float64).reshape(-1, 3)
        keep = np.all(np.isfinite(xyz), axis=1) & np.any(xyz != 0.0, axis=1)
        offsets: FloatArray | None = None
        if point_time_field is not None and message.offset_time_ns is not None:
            offsets = np.asarray(message.offset_time_ns, dtype=np.float64)[keep] * 1.0e-9
        return LidarScan(message.timestamp_ns, message.frame_id, xyz[keep], offsets)
    cloud = ros_cdr.decode_ros2_pointcloud2(
        topic, timestamp_ns, payload, point_time_field=point_time_field
    )
    offsets = None
    if cloud.point_time_offsets_s is not None:
        raw = np.asarray(cloud.point_time_offsets_s, dtype=np.float64)
        if point_time_encoding == "absolute_ns":
            offsets = (raw - float(cloud.timestamp_ns)) * 1.0e-9
        elif point_time_encoding == "absolute_s":
            offsets = raw - cloud.timestamp_ns * 1.0e-9
        else:
            offsets = raw
    return LidarScan(
        cloud.timestamp_ns, cloud.frame_id, np.asarray(cloud.xyz, dtype=np.float64), offsets
    )


@dataclass(frozen=True)
class ImuSamples:
    """Time-sorted IMU samples: seconds, rad/s, m/s^2."""

    times_s: FloatArray
    gyro_rps: FloatArray
    accel_mps2: FloatArray


def resolve_profile(profile: str | LivoxStreamProfile) -> LivoxStreamProfile:
    """Return a named built-in profile, or pass a custom profile through."""

    if isinstance(profile, LivoxStreamProfile):
        return profile
    return LIVOX_PROFILES[profile]


def iter_livox_points(
    bag_dir: str | Path,
    profile: LivoxStreamProfile,
    *,
    max_seconds: float | None = None,
) -> Iterator[tuple[float, FloatArray, FloatArray | None]]:
    """Yield ``(header time s, (N, 3) points, per-point offsets s or None)``.

    ``max_seconds`` stops after the scans within that many seconds of the
    first scan's header time.
    """

    first_s: float | None = None
    messages = iter_messages(bag_dir, topics={profile.point_topic})
    for scans_read, (connection, timestamp_ns, payload) in enumerate(messages, start=1):
        require_cdr_connection(connection)
        scan = decode_lidar_scan(
            connection.message_type,
            profile.point_topic,
            timestamp_ns,
            payload,
            point_time_field=profile.point_time_field,
            point_time_encoding=profile.point_time_encoding,
        )
        header_s = scan.timestamp_ns * 1.0e-9
        first_s = header_s if first_s is None else first_s
        if max_seconds is not None and header_s - first_s > max_seconds:
            break
        # Under a duration cap the scan count is not known up front: project it from the
        # scan rate so far (display only; a bag shorter than the cap ends before it).
        total = None
        if max_seconds is not None and header_s - first_s > 1.0:
            total = max(scans_read, round(scans_read * max_seconds / (header_s - first_s)))
        emit_tick(scans_read, total)
        yield header_s, scan.xyz, scan.offsets_s


LivoxScan: TypeAlias = tuple[float, FloatArray, "FloatArray | None"]


class ScanStore:
    """Decode a bag's scans and IMU once and replay them from memory.

    The IMU-LiDAR estimators read the same scans several times (an odometry pass
    per gyro-deskew iteration, the feedback check, the lever-arm pass). Passing
    one store to all of them removes the repeated bag read and CDR decode; the
    replayed values are bit-identical to a fresh read. Scans are held as decoded
    (float32 when that is lossless) up to ``budget_bytes``; beyond that, or when a
    consumer stops early, the stream is simply read from the bag again.
    """

    def __init__(self, budget_bytes: int = 2 << 30) -> None:
        self.budget_bytes = budget_bytes
        self.bytes_held = 0
        self.hits = 0
        self.reads = 0
        self._scans: dict[tuple[object, ...], list[LivoxScan]] = {}
        self._oversize: set[tuple[object, ...]] = set()
        self._imu: dict[tuple[object, ...], ImuSamples] = {}

    def scans(
        self,
        bag_dir: str | Path,
        profile: LivoxStreamProfile,
        *,
        max_seconds: float | None = None,
    ) -> Iterator[LivoxScan]:
        """Yield what :func:`iter_livox_points` yields, replayed from memory when held."""

        key: tuple[object, ...] = (
            str(bag_dir),
            profile.point_topic,
            profile.point_time_field,
            profile.point_time_encoding,
            max_seconds,
        )
        held = self._scans.get(key)
        if held is not None:
            self.hits += 1
            emit_stage("replaying decoded scans from memory")
            for replayed, (header_s, xyz, offsets) in enumerate(held, start=1):
                emit_tick(replayed, len(held))
                yield header_s, np.asarray(xyz, dtype=np.float64), offsets
            return
        self.reads += 1
        collected: list[LivoxScan] | None = None if key in self._oversize else []
        size = 0
        complete = False
        try:
            for header_s, xyz, offsets in iter_livox_points(
                bag_dir, profile, max_seconds=max_seconds
            ):
                if collected is not None:
                    packed = _pack_points(xyz)
                    size += packed.nbytes + (0 if offsets is None else offsets.nbytes)
                    if self.bytes_held + size > self.budget_bytes:
                        collected = None
                        self._oversize.add(key)
                    else:
                        collected.append((header_s, packed, offsets))
                yield header_s, xyz, offsets
            complete = True
        finally:
            if complete and collected is not None:
                self._scans[key] = collected
                self.bytes_held += size

    def imu(
        self, bag_dir: str | Path, profile: LivoxStreamProfile, *, read_end_s: float | None = None
    ) -> ImuSamples:
        """Return the IMU samples of a bag (up to ``read_end_s``), reading them once."""

        key: tuple[object, ...] = (
            str(bag_dir),
            profile.imu_topic,
            profile.acceleration_unit,
            read_end_s,
        )
        samples = self._imu.get(key)
        if samples is None:
            samples = load_livox_imu(bag_dir, profile, read_end_s=read_end_s)
            self._imu[key] = samples
        return samples


def _pack_points(xyz: FloatArray) -> FloatArray:
    """Store points as float32 when that reproduces them exactly (it does for decoded clouds)."""

    narrow = xyz.astype(np.float32)
    if np.array_equal(narrow.astype(np.float64), xyz):
        return narrow
    return xyz


def load_livox_imu(
    bag_dir: str | Path, profile: LivoxStreamProfile, *, read_end_s: float | None = None
) -> ImuSamples:
    """Read every IMU sample of a bag into SI units.

    With ``read_end_s`` (see :func:`~calibrex.data.imu_read_end.imu_read_end_s`) the reading
    stops a little after that time.
    """

    end = ImuReadEnd(read_end_s)
    times: list[float] = []
    gyro: list[tuple[float, float, float]] = []
    accel: list[tuple[float, float, float]] = []
    for connection, timestamp_ns, payload in iter_messages(bag_dir, topics={profile.imu_topic}):
        require_cdr_connection(connection)
        message = ros_cdr.decode_ros2_imu(profile.imu_topic, timestamp_ns, payload)
        time_s = message.timestamp_ns * 1.0e-9
        if end.passed(time_s):
            break
        times.append(time_s)
        gyro.append(message.angular_velocity)
        accel.append(message.linear_acceleration)
    if len(times) < 2:
        raise ValueError(f"{bag_dir} has fewer than two IMU samples on {profile.imu_topic}")
    order = np.argsort(times)
    scale = STANDARD_GRAVITY_MPS2 if profile.acceleration_unit == "g" else 1.0
    return ImuSamples(
        times_s=np.asarray(times, dtype=np.float64)[order],
        gyro_rps=np.asarray(gyro, dtype=np.float64)[order],
        accel_mps2=np.asarray(accel, dtype=np.float64)[order] * scale,
    )


def bag_input_digest(bag_dirs: Sequence[str | Path]) -> tuple[str, str]:
    """Digest ROS 2 bags by full metadata plus each database's size and first 64 MiB."""

    digest = hashlib.sha256()
    for bag_dir in bag_dirs:
        root = Path(bag_dir)
        digest.update(root.name.encode("utf-8"))
        if root.is_dir():
            metadata = root / "metadata.yaml"
            if metadata.is_file():  # a directory holding only the storage file is read too
                digest.update(metadata.read_bytes())
            databases = sorted(root.glob("*.db3")) + sorted(root.glob("*.mcap"))
        else:  # a bare .db3 / .mcap / ROS 1 .bag has no metadata.yaml
            databases = [root]
        for database in databases:
            digest.update(database.name.encode("utf-8"))
            digest.update(str(database.stat().st_size).encode("ascii"))
            with database.open("rb") as stream:
                digest.update(stream.read(64 << 20))
    return digest.hexdigest(), "bag metadata.yaml in full; bag databases by size and first 64 MiB"
