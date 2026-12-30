"""Pure-Python ROS 2 bag (rosbag2) reader.

The core package stays ROS-independent: this module parses rosbag2 container
formats directly with the standard library and (optionally) numpy. It never
imports ``rclpy``, ``rosbag2_py``, or other ROS packages.

Supported storage backends:

* **sqlite3** (``.db3``) — default through ROS 2 Humble; messages are streamed
  with ``ORDER BY timestamp`` so multi-gigabyte bags are never fully loaded.
* **mcap** (``.mcap``) — default from Iron; a minimal MCAP reader implements
  Header, Schema, Channel, Message, Chunk, and DataEnd records. Chunk
  compression ``none`` works out of the box; ``lz4`` and ``zstd`` require the
  optional ``calibrex[rosbag2-compression]`` extra.

When ``metadata.yaml`` declares ``compression_mode: message``, each stored
message payload is decompressed individually (``zstd`` or ``lz4``) before CDR
decode. ``compression_mode: file`` is rejected — decompress the bag first.
Bare storage files without ``metadata.yaml`` are read as stored.

CDR decoding supports ``sensor_msgs/msg/PointCloud2``, Livox
``livox_interfaces/msg/CustomMsg`` and compatible driver aliases,
``nav_msgs/msg/Odometry``, and
``sensor_msgs/msg/Imu``. ``tf2_msgs/msg/TFMessage`` and
``sensor_msgs/msg/NavSatFix`` decode through ``decode_rosbag2_message`` only (they
are not part of ``calibrex inspect``). Standard ``sensor_msgs/msg/Image`` and
``sensor_msgs/msg/CameraInfo`` payloads, and the pinned standard
``radar_msgs/msg/RadarScan`` payload are also decoded without importing ROS.
Livox custom points are normalized without importing
ROS or the vendor driver, preserving ``timebase`` and ``offset_time``.
"""

from __future__ import annotations

import heapq
import io
import math
import sqlite3
import struct
import sys
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from calibrex.core.exceptions import DatasetError
from calibrex.data._compression import decompress_lz4_frames
from calibrex.data.bag_formats import (
    ROSBAG1_STORAGE_ID,
    iter_ros1_messages,
    list_ros1_connections,
    sniff_bag_file,
)
from calibrex.data.base import StreamSummary, TimestampedRecord
from calibrex.data.ros_cdr import (
    decode_ros2_camera_info,
    decode_ros2_image,
    decode_ros2_imu,
    decode_ros2_livox_custommsg,
    decode_ros2_navsatfix,
    decode_ros2_odometry,
    decode_ros2_pointcloud2,
    decode_ros2_radar_scan,
    decode_ros2_tf_message,
    decode_ros2_twist,
)
from calibrex.data.ros_messages import (
    CameraInfoMessage,
    ImageMessage,
    ImuMessage,
    LivoxCustomMessage,
    NavSatFixMessage,
    OdometryMessage,
    PointCloud2Message,
    RadarScanMessage,
    TfMessage,
    TwistMessage,
    require_numpy,
)

MCAP_MAGIC = b"\x89MCAP0\r\n"
MAX_MCAP_SUMMARY_BYTES = 256 * 1024 * 1024
"""A larger summary is not read; the file is then read from its start."""

OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
OP_MESSAGE_INDEX = 0x07
OP_CHUNK_INDEX = 0x08
OP_STATISTICS = 0x0B
OP_DATA_END = 0x0F
# Not records of the format, but what _iter_indexed_mcap_records makes of a chunk. The content
# is the chunk's first time, and for an expanded one its records.
SKIPPED_CHUNK = -1
EXPANDED_CHUNK = -2
_MCAP_DATA_RECORDS = frozenset(
    {OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK, OP_FOOTER, OP_DATA_END}
)

POINTCLOUD2_TYPE = "sensor_msgs/msg/PointCloud2"
IMAGE_TYPE = "sensor_msgs/msg/Image"
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"
ODOMETRY_TYPE = "nav_msgs/msg/Odometry"
IMU_TYPE = "sensor_msgs/msg/Imu"
RADAR_SCAN_TYPE = "radar_msgs/msg/RadarScan"
TF_MESSAGE_TYPE = "tf2_msgs/msg/TFMessage"
NAVSATFIX_TYPE = "sensor_msgs/msg/NavSatFix"
TWIST_STAMPED_TYPE = "geometry_msgs/msg/TwistStamped"
TWIST_COVARIANCE_STAMPED_TYPE = "geometry_msgs/msg/TwistWithCovarianceStamped"
LIVOX_CUSTOMMSG_TYPE = "livox_interfaces/msg/CustomMsg"
LIVOX_CUSTOMMSG_TYPES = frozenset(
    {
        LIVOX_CUSTOMMSG_TYPE,
        "livox_ros_driver/msg/CustomMsg",
        "livox_ros_driver2/msg/CustomMsg",
    }
)
LIDAR_MESSAGE_TYPES = frozenset({POINTCLOUD2_TYPE, *LIVOX_CUSTOMMSG_TYPES})
DECODED_MESSAGE_TYPES = frozenset(
    {
        *LIDAR_MESSAGE_TYPES,
        ODOMETRY_TYPE,
        IMU_TYPE,
        RADAR_SCAN_TYPE,
        IMAGE_TYPE,
        CAMERA_INFO_TYPE,
    }
)
_INSPECT_MESSAGE_TYPES = DECODED_MESSAGE_TYPES
_DEFAULT_DISTANCE_BIN_EDGES_M = (0.0, 10.0, 20.0, 40.0, 80.0)


@dataclass(frozen=True)
class Rosbag2Connection:
    """A rosbag2 topic binding (sqlite topic row or MCAP channel)."""

    topic_id: int
    topic: str
    message_type: str
    serialization_format: str = "cdr"
    offered_qos_profiles: str | None = None


Rosbag2DecodedMessage = (
    PointCloud2Message
    | LivoxCustomMessage
    | OdometryMessage
    | ImuMessage
    | ImageMessage
    | CameraInfoMessage
    | RadarScanMessage
    | TfMessage
    | NavSatFixMessage
    | TwistMessage
)


@dataclass(frozen=True)
class Rosbag2TopicStreamStats:
    """Per-topic statistics sampled from a rosbag2 bag."""

    topic: str
    message_type: str
    message_count: int
    sampled_message_count: int
    sampled_point_count: int | None = None
    sampled_raw_point_count: int | None = None
    sampled_nonfinite_xyz_count: int = 0
    has_intensity: bool | None = None
    sample_frame_id: str | None = None
    bounds_min_m: tuple[float, float, float] | None = None
    bounds_max_m: tuple[float, float, float] | None = None
    range_min_m: float | None = None
    range_max_m: float | None = None
    fov_azimuth_deg: float | None = None
    fov_elevation_deg: float | None = None
    distance_bin_edges_m: tuple[float, ...] = _DEFAULT_DISTANCE_BIN_EDGES_M
    distance_bin_counts: tuple[int, ...] | None = None
    first_timestamp_ns: int | None = None
    last_timestamp_ns: int | None = None
    sample_pose_position_m: tuple[float, float, float] | None = None
    sample_pose_orientation_xyzw: tuple[float, float, float, float] | None = None
    point_time_available: bool | None = None
    point_time_reference: str | None = None
    sampled_point_time_min_s: float | None = None
    sampled_point_time_max_s: float | None = None
    sampled_point_time_reference_first_ns: int | None = None
    sampled_point_time_reference_last_ns: int | None = None
    # RadarScan evidence is kept separate from LiDAR point geometry because
    # RadarReturn has no xyz payload and carries signed Doppler velocity.
    sampled_radar_return_count: int | None = None
    radar_range_min_m: float | None = None
    radar_range_max_m: float | None = None
    radar_azimuth_span_rad: float | None = None
    radar_elevation_span_rad: float | None = None
    radar_doppler_min_mps: float | None = None
    radar_doppler_max_mps: float | None = None
    radar_doppler_span_mps: float | None = None
    radar_duplicate_return_count: int | None = None
    radar_diversity_status: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON/YAML-friendly representation."""

        return {
            "topic": self.topic,
            "message_type": self.message_type,
            "message_count": self.message_count,
            "sampled_message_count": self.sampled_message_count,
            "sampled_point_count": self.sampled_point_count,
            "sampled_raw_point_count": self.sampled_raw_point_count,
            "sampled_nonfinite_xyz_count": self.sampled_nonfinite_xyz_count,
            "has_intensity": self.has_intensity,
            "sample_frame_id": self.sample_frame_id,
            "bounds_min_m": list(self.bounds_min_m) if self.bounds_min_m else None,
            "bounds_max_m": list(self.bounds_max_m) if self.bounds_max_m else None,
            "range_min_m": self.range_min_m,
            "range_max_m": self.range_max_m,
            "fov_azimuth_deg": self.fov_azimuth_deg,
            "fov_elevation_deg": self.fov_elevation_deg,
            "distance_bin_edges_m": list(self.distance_bin_edges_m),
            "distance_bin_counts": (
                list(self.distance_bin_counts)
                if self.distance_bin_counts is not None
                else None
            ),
            "first_timestamp_ns": self.first_timestamp_ns,
            "last_timestamp_ns": self.last_timestamp_ns,
            "sample_pose_position_m": (
                list(self.sample_pose_position_m) if self.sample_pose_position_m else None
            ),
            "sample_pose_orientation_xyzw": (
                list(self.sample_pose_orientation_xyzw)
                if self.sample_pose_orientation_xyzw
                else None
            ),
            "point_time_available": self.point_time_available,
            "point_time_reference": self.point_time_reference,
            "sampled_point_time_min_s": self.sampled_point_time_min_s,
            "sampled_point_time_max_s": self.sampled_point_time_max_s,
            "sampled_point_time_reference_first_ns": (
                self.sampled_point_time_reference_first_ns
            ),
            "sampled_point_time_reference_last_ns": (
                self.sampled_point_time_reference_last_ns
            ),
            "sampled_radar_return_count": self.sampled_radar_return_count,
            "radar_range_min_m": self.radar_range_min_m,
            "radar_range_max_m": self.radar_range_max_m,
            "radar_azimuth_span_rad": self.radar_azimuth_span_rad,
            "radar_elevation_span_rad": self.radar_elevation_span_rad,
            "radar_doppler_min_mps": self.radar_doppler_min_mps,
            "radar_doppler_max_mps": self.radar_doppler_max_mps,
            "radar_doppler_span_mps": self.radar_doppler_span_mps,
            "radar_duplicate_return_count": self.radar_duplicate_return_count,
            "radar_diversity_status": self.radar_diversity_status,
        }


@dataclass(frozen=True)
class Rosbag2OdometryMotionStats:
    """Motion-quality summary derived from a decoded Odometry stream."""

    topic: str
    message_count: int
    frame_id: str | None
    child_frame_id: str | None
    first_timestamp_ns: int | None
    last_timestamp_ns: int | None
    time_span_s: float | None
    duplicate_timestamp_count: int
    position_min_m: tuple[float, float, float] | None
    position_max_m: tuple[float, float, float] | None
    path_length_m: float | None
    linear_speed_p95_mps: float | None
    linear_speed_max_mps: float | None
    angular_speed_p95_dps: float | None
    angular_speed_max_dps: float | None
    quality_status: str
    quality_reason: str

    def as_dict(self) -> dict[str, object]:
        """Return a JSON/YAML-friendly representation."""

        return {
            "topic": self.topic,
            "message_count": self.message_count,
            "frame_id": self.frame_id,
            "child_frame_id": self.child_frame_id,
            "first_timestamp_ns": self.first_timestamp_ns,
            "last_timestamp_ns": self.last_timestamp_ns,
            "time_span_s": self.time_span_s,
            "duplicate_timestamp_count": self.duplicate_timestamp_count,
            "position_min_m": list(self.position_min_m) if self.position_min_m else None,
            "position_max_m": list(self.position_max_m) if self.position_max_m else None,
            "path_length_m": self.path_length_m,
            "linear_speed_p95_mps": self.linear_speed_p95_mps,
            "linear_speed_max_mps": self.linear_speed_max_mps,
            "angular_speed_p95_dps": self.angular_speed_p95_dps,
            "angular_speed_max_dps": self.angular_speed_max_dps,
            "quality_status": self.quality_status,
            "quality_reason": self.quality_reason,
        }


@dataclass(frozen=True)
class Rosbag2DatasetStats:
    """Bag-level statistics returned to ``calibrex inspect``."""

    status: str
    storage_identifier: str | None
    connection_count: int
    topic_count: int
    streams: tuple[Rosbag2TopicStreamStats, ...] = ()
    odometry_motion: dict[str, Rosbag2OdometryMotionStats] = field(default_factory=dict)
    reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON/YAML-friendly representation."""

        return {
            "status": self.status,
            "storage_identifier": self.storage_identifier,
            "connection_count": self.connection_count,
            "topic_count": self.topic_count,
            "streams": [stream.as_dict() for stream in self.streams],
            "odometry_motion": {
                topic: stats.as_dict() for topic, stats in self.odometry_motion.items()
            },
            "reason": self.reason,
        }


class Rosbag2Reader:
    """Reader for rosbag2 bags exposing the dataset adapter surface."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def streams(self) -> list[StreamSummary]:
        """Return one stream per decoded topic in the bag."""

        counts, connections = _topic_counts(self.path)
        summaries: list[StreamSummary] = []
        for topic in sorted(counts):
            connection = connections[topic]
            kind = (
                "pointcloud"
                if connection.message_type in LIDAR_MESSAGE_TYPES
                else "imu"
                if connection.message_type == IMU_TYPE
                else "image"
                if connection.message_type == IMAGE_TYPE
                else "camera_info"
                if connection.message_type == CAMERA_INFO_TYPE
                else "radar"
                if connection.message_type == RADAR_SCAN_TYPE
                else "odometry"
            )
            summaries.append(
                StreamSummary(
                    name=topic,
                    kind=kind,
                    message_count=counts[topic],
                    topic=topic,
                    sensor=connection.message_type,
                )
            )
        return summaries

    def records(self, stream: str) -> Iterable[TimestampedRecord]:
        """Yield one normalized record per message on ``stream`` (a topic)."""

        for connection, timestamp_ns, _data in iter_messages(self.path, topics={stream}):
            yield TimestampedRecord(
                stream=stream,
                timestamp_ns=timestamp_ns,
                payload_path=None,
                metadata={
                    "format": "rosbag2",
                    "message_type": connection.message_type,
                    "topic": connection.topic,
                },
            )

    def read_pointclouds(self, topic: str) -> Iterator[PointCloud2Message]:
        """Yield decoded ``PointCloud2`` messages for ``topic``."""

        yield from read_pointcloud2_messages(self.path, topic=topic)

    def read_lidar_messages(
        self,
        topic: str | None = None,
    ) -> Iterator[PointCloud2Message | LivoxCustomMessage]:
        """Yield normalized PointCloud2 or Livox CustomMsg messages."""

        yield from read_lidar_messages(self.path, topic=topic)

    def read_images(self, topic: str | None = None) -> Iterator[ImageMessage]:
        """Yield validated ROS 2 Image messages without pixel copies."""

        yield from read_image_messages(self.path, topic=topic)

    def read_camera_info(self, topic: str | None = None) -> Iterator[CameraInfoMessage]:
        """Yield validated ROS 2 CameraInfo messages."""

        yield from read_camera_info_messages(self.path, topic=topic)

    def read_radar_scans(self, topic: str | None = None) -> Iterator[RadarScanMessage]:
        """Yield normalized ROS 2 ``radar_msgs/msg/RadarScan`` messages."""

        yield from read_radar_scan_messages(self.path, topic=topic)

    def read_radar_messages(self, topic: str | None = None) -> Iterator[RadarScanMessage]:
        """Compatibility alias for :meth:`read_radar_scans`."""

        yield from self.read_radar_scans(topic=topic)



def open_sqlite_readonly(path: str | Path) -> sqlite3.Connection:
    """Open a rosbag2 ``.db3`` read-only.

    The normal ``mode=ro`` open is tried first, so a bag on a regular disk behaves
    exactly as before (including a bag whose ``-wal`` file holds recent messages).
    A bag that sqlite cannot open in place, such as a WAL-mode database on a
    read-only file system that cannot create the ``-shm`` file, is reopened with
    ``immutable=1``, which skips locking and journal files. That is what lets the
    browser check page read a multi-gigabyte ``.db3`` mounted lazily with
    Emscripten WORKERFS.
    """

    quoted = quote(str(path), safe="/:\\")
    connection = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)
    try:
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.OperationalError:
        connection.close()
        return sqlite3.connect(f"file:{quoted}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def iter_messages(
    path: str | Path,
    *,
    topics: set[str] | None = None,
) -> Iterator[tuple[Rosbag2Connection, int, bytes]]:
    """Yield ``(connection, timestamp_ns, cdr_payload)`` in timestamp order."""

    storage_path, storage_id, decompress_message = _resolve_storage(path)
    if storage_id == ROSBAG1_STORAGE_ID:
        yield from iter_ros1_messages(storage_path, topics=topics)
        return
    if storage_id == "sqlite3":
        yield from _iter_sqlite_messages(
            storage_path,
            topics=topics,
            decompress_message=decompress_message,
        )
        return
    if storage_id == "mcap":
        yield from _iter_mcap_messages(
            storage_path,
            topics=topics,
            decompress_message=decompress_message,
        )
        return
    msg = f"unsupported rosbag2 storage identifier: {storage_id!r}"
    raise DatasetError(msg)


def list_rosbag2_connections(
    path: str | Path,
    *,
    check_data: bool = True,
) -> list[tuple[Rosbag2Connection, int | None]]:
    """List ``(connection, message_count)`` per topic without reading messages.

    SQLite bags read the ``topics`` table; ``metadata.yaml`` (when present)
    supplies message counts. MCAP bags without metadata are scanned for their
    channel records, which reads the file once and checks every chunk's CRC; with
    ``check_data=False`` the summary at the file's end is used instead when it is
    complete, and damaged chunks are found only by reading their messages.
    The count is ``None`` when it is not cheaply known.
    """

    storage_path, storage_id = resolve_storage(path)
    if storage_id == ROSBAG1_STORAGE_ID:
        return list_ros1_connections(storage_path)
    counts: dict[str, int] = {}
    bag_path = Path(path)
    metadata_path = bag_path / "metadata.yaml" if bag_path.is_dir() else None
    metadata_topics: dict[str, Rosbag2Connection] = {}
    if metadata_path is not None and metadata_path.is_file():
        for entry in _load_metadata(metadata_path).get("topics_with_message_count", []):
            meta = entry.get("topic_metadata", {}) if isinstance(entry, dict) else {}
            name = meta.get("name")
            if not isinstance(name, str):
                continue
            counts[name] = int(entry.get("message_count", 0))
            metadata_topics[name] = Rosbag2Connection(
                topic_id=len(metadata_topics) + 1,
                topic=name,
                message_type=str(meta.get("type", "")),
                serialization_format=str(meta.get("serialization_format", "cdr")),
            )
    connections: list[Rosbag2Connection]
    if storage_id == "sqlite3":
        connections = _sqlite_connections(storage_path)
    elif storage_id == "mcap":
        connections = (
            list(metadata_topics.values())
            if metadata_topics
            else _mcap_connections(storage_path, check_data=check_data)
        )
    else:
        msg = f"unsupported rosbag2 storage identifier: {storage_id!r}"
        raise DatasetError(msg)
    unique: dict[str, Rosbag2Connection] = {}
    for connection in connections:
        unique.setdefault(connection.topic, connection)
    return [(connection, counts.get(topic)) for topic, connection in sorted(unique.items())]


def recording_duration_s(path: str | Path) -> float | None:
    """Seconds between the bag's first and last message, when cheaply known.

    rosbag2 bags read ``metadata.yaml`` (or, for SQLite, the message table's time
    range, and for MCAP, the statistics at the file's end); ROS 1 bags read their
    index. ``None`` when it is not cheaply known (an MCAP file whose recording was cut
    off or that is compressed as a whole, an unindexed ROS 1 bag) or the bag cannot be read.
    """

    try:
        storage_path, storage_id = resolve_storage(path)
        if storage_id == ROSBAG1_STORAGE_ID:
            from calibrex.data.bag_formats import ros1_duration_s

            return ros1_duration_s(storage_path)
        bag_path = Path(path)
        metadata_path = bag_path / "metadata.yaml" if bag_path.is_dir() else None
        if metadata_path is not None and metadata_path.is_file():
            duration = _load_metadata(metadata_path).get("duration")
            if isinstance(duration, dict) and isinstance(duration.get("nanoseconds"), int):
                return max(int(duration["nanoseconds"]), 0) / 1e9
        if storage_id == "sqlite3":
            conn = open_sqlite_readonly(storage_path)
            try:
                first, last = conn.execute(
                    "SELECT MIN(timestamp), MAX(timestamp) FROM messages"
                ).fetchone()
            finally:
                conn.close()
            if first is not None and last is not None:
                return max(int(last) - int(first), 0) / 1e9
        if storage_id == "mcap" and storage_path.suffix.lower() != ".zstd":
            return _mcap_duration_s(storage_path)
    except (DatasetError, OSError, sqlite3.Error, ValueError):
        return None
    return None


def _sqlite_connections(db_path: Path) -> list[Rosbag2Connection]:
    conn = open_sqlite_readonly(db_path)
    try:
        try:
            rows = conn.execute(
                "SELECT id, name, type, serialization_format, offered_qos_profiles FROM topics"
            ).fetchall()
        except sqlite3.OperationalError:
            rows = [
                (*row, None)
                for row in conn.execute(
                    "SELECT id, name, type, serialization_format FROM topics"
                ).fetchall()
            ]
    finally:
        conn.close()
    return [
        Rosbag2Connection(
            topic_id=int(row[0]),
            topic=str(row[1]),
            message_type=str(row[2]),
            serialization_format=str(row[3]),
            offered_qos_profiles=str(row[4]) if row[4] else None,
        )
        for row in rows
    ]


def _mcap_connections(mcap_path: Path, *, check_data: bool) -> list[Rosbag2Connection]:
    index = None if check_data else _mcap_index(mcap_path)
    if index is not None:
        return [index.channels[channel_id] for channel_id in sorted(index.channels)]
    channels: dict[int, Rosbag2Connection] = {}
    schemas: dict[int, str] = {}
    with _open_mcap(mcap_path) as source:
        if source.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            msg = "not an MCAP file (bad magic header)"
            raise DatasetError(msg)
        for opcode, content in _iter_mcap_records(source):
            records = [(opcode, content)]
            if opcode == OP_CHUNK:
                _compression, chunk_records = _parse_mcap_chunk(content)
                records = list(_iter_mcap_record_bytes(chunk_records))
            for inner_opcode, inner_content in records:
                if inner_opcode == OP_SCHEMA:
                    schema_id, schema_name = _parse_mcap_schema(inner_content)
                    schemas[schema_id] = schema_name
                elif inner_opcode == OP_CHANNEL:
                    channel = _parse_mcap_channel(inner_content, schemas)
                    channels[channel.topic_id] = channel
            if opcode in {OP_FOOTER, OP_DATA_END}:
                break
    return list(channels.values())


def _mcap_duration_s(mcap_path: Path) -> float | None:
    """Seconds between the first and last message by the summary's Statistics record.

    ``None`` without a footer, a summary or statistics.
    """

    with mcap_path.open("rb") as source:
        for opcode, content in _iter_mcap_summary(source):
            if opcode != OP_STATISTICS:
                continue
            if len(content) < 42:
                return None
            # message, schema, channel, attachment, metadata and chunk counts; first, last time
            messages, *_, first, last = struct.unpack_from("<QHIIIIQQ", content)
            return (last - first) / 1e9 if messages and last >= first else None
    return None


def _iter_mcap_summary(source: Any) -> Iterator[tuple[int, bytes]]:
    """The records of an open MCAP file's summary: the footer says where it starts.

    Nothing is yielded without a footer (the recording was cut off) or a summary; a
    summary that does not fill its place exactly, or fails its CRC, ends early.
    """

    footer_size = 9 + 20 + len(MCAP_MAGIC)  # the last record, then the closing magic
    size = source.seek(0, io.SEEK_END)
    if size < len(MCAP_MAGIC) + footer_size:
        return
    footer_start = source.seek(size - footer_size)
    footer = source.read(footer_size)
    if footer[:9] != struct.pack("<BQ", OP_FOOTER, 20) or not footer.endswith(MCAP_MAGIC):
        return
    start, _offsets_start, crc = struct.unpack_from("<QQI", footer, 9)
    if not len(MCAP_MAGIC) <= start <= footer_start:  # 0: the file has no summary
        return
    if footer_start - start > MAX_MCAP_SUMMARY_BYTES:
        return
    source.seek(start)
    summary = source.read(footer_start - start)
    if crc and zlib.crc32(footer[:25], zlib.crc32(summary)) != crc:
        return
    try:
        yield from _iter_mcap_record_bytes(summary)
    except DatasetError:
        return


@dataclass(frozen=True)
class _McapChunk:
    """Where a chunk lies, which channels have messages in it, and where their indexes are."""

    offset: int
    end: int  # of the chunk record
    index_end: int  # of the message index records after it
    first_time_ns: int
    index_offsets: dict[int, int]  # of the message index record, by channel id


class _SmallMessages:
    """The small messages of the chunks of one file that had to be read whole.

    An IMU or odometry message shares its chunk with images and clouds, and every estimator
    reads its topics again: this saves expanding the chunk each time for a few of its bytes.
    """

    MAX_MESSAGE_BYTES = 4096
    MAX_CHUNK_SHARE = 8  # keep at most 1/8 of a chunk: else reading it again costs little more
    MAX_TOTAL_BYTES = 32 * 2**20  # of one file

    def __init__(self) -> None:
        self._records: dict[int, tuple[frozenset[int], bytes]] = {}  # by offset of the chunk
        self._total_bytes = 0

    def records(self, chunk: _McapChunk, wanted: set[int]) -> bytes | None:
        """The kept records of a chunk, if they hold every message of the ``wanted`` channels."""

        large, records = self._records.get(chunk.offset, (None, b""))
        return None if large is None or large & wanted else records

    def keep(self, chunk: _McapChunk, records: bytes) -> None:
        """Keep the records of a chunk but for the channels that have a large message in it."""

        if chunk.offset in self._records:
            return
        large: set[int] = set()
        small: list[tuple[int | None, int, int]] = []  # channel of a message, start, end
        position = 0
        while position + 9 <= len(records):
            opcode, length = struct.unpack_from("<BQ", records, position)
            end = position + 9 + length
            if end > len(records) or (opcode == OP_MESSAGE and length < 2):
                return  # malformed: the reader reports it
            channel = _read_mcap_uint16(records, position + 9)[0] if opcode == OP_MESSAGE else None
            if channel is not None and length > self.MAX_MESSAGE_BYTES:
                large.add(channel)
            else:
                small.append((channel, position, end))
            position = end
        kept = [(start, end) for channel, start, end in small if channel not in large]
        size = sum(end - start for start, end in kept)
        if size * self.MAX_CHUNK_SHARE > len(records):
            return
        if self._total_bytes + size > self.MAX_TOTAL_BYTES:
            return
        data = b"".join(records[start:end] for start, end in kept)
        self._records[chunk.offset] = (frozenset(large), data)
        self._total_bytes += size


@dataclass(frozen=True)
class _McapIndex:
    """What an MCAP file's summary says of its data: every channel, and the indexed chunks."""

    schemas: dict[int, str]
    channels: dict[int, Rosbag2Connection]
    chunks: dict[int, _McapChunk]  # by offset
    small_messages: _SmallMessages = field(default_factory=_SmallMessages, compare=False)


def _mcap_index(mcap_path: Path) -> _McapIndex | None:
    """The file's index, or ``None`` when its summary does not hold a complete one."""

    if mcap_path.suffix.lower() == ".zstd":
        return None  # a stream: its end is not reachable without reading it
    stat = mcap_path.stat()
    return _read_mcap_index(mcap_path.absolute(), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _read_mcap_index(mcap_path: Path, size: int, _mtime_ns: int) -> _McapIndex | None:
    schemas: dict[int, str] = {}
    channels: dict[int, Rosbag2Connection] = {}
    schema_ids: set[int] = set()  # the channels' own; 0 stands for none
    chunks: list[_McapChunk] = []
    statistics: tuple[int, ...] | None = None
    with mcap_path.open("rb") as source:
        if source.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            return None
        try:
            for opcode, content in _iter_mcap_summary(source):
                if opcode == OP_SCHEMA:
                    schema_id, schema_name = _parse_mcap_schema(content)
                    schemas[schema_id] = schema_name
                elif opcode == OP_CHANNEL:
                    channel = _parse_mcap_channel(content, schemas)
                    channels[channel.topic_id] = channel
                    schema_ids.add(_read_mcap_uint16(content, 2)[0])
                elif opcode == OP_CHUNK_INDEX:
                    chunks.append(_parse_mcap_chunk_index(content))
                elif opcode == OP_STATISTICS and len(content) >= 42:
                    statistics = struct.unpack_from("<QHIIIIQQ", content)
        except DatasetError:
            return None
        # A writer may leave any of these records out: use the summary only when it says itself
        # that it lists every channel (with its schema) and every chunk.
        if statistics is None or statistics[2] != len(channels) or statistics[5] != len(chunks):
            return None
        if schema_ids - {0} - schemas.keys():
            return None
        chunks.sort(key=lambda chunk: chunk.offset)
        position = len(MCAP_MAGIC)
        for chunk in chunks:
            if not position <= chunk.offset < chunk.end <= chunk.index_end <= size:
                return None
            position = chunk.index_end
        for chunk in (*chunks[:1], *chunks[-1:]):
            source.seek(chunk.offset)
            if source.read(9) != struct.pack("<BQ", OP_CHUNK, chunk.end - chunk.offset - 9):
                return None
    return _McapIndex(schemas, channels, {chunk.offset: chunk for chunk in chunks})


def _parse_mcap_chunk_index(content: bytes) -> _McapChunk:
    offset = 0
    first_time_ns, offset = _read_mcap_uint64(content, offset)
    _last_time_ns, offset = _read_mcap_uint64(content, offset)
    start, offset = _read_mcap_uint64(content, offset)
    length, offset = _read_mcap_uint64(content, offset)
    entries, offset = _read_mcap_uint32(content, offset)  # bytes of (channel id, offset) pairs
    _require_mcap_range(content, offset, entries)
    if entries % 10:
        raise DatasetError("malformed MCAP chunk index")
    pairs = struct.iter_unpack("<HQ", content[offset : offset + entries])
    index_length, _offset = _read_mcap_uint64(content, offset + entries)
    return _McapChunk(
        offset=start,
        end=start + length,
        index_end=start + length + index_length,
        first_time_ns=first_time_ns,
        index_offsets=dict(pairs),
    )


def _iter_indexed_mcap_records(
    source: Any, index: _McapIndex, topics: set[str]
) -> Iterator[tuple[int, bytes]]:
    """The data records of an open file, reading only what ``topics`` need as far as it can tell.

    A chunk that holds none of them is yielded as ``SKIPPED_CHUNK`` with its first time, so
    that messages come out in the same order as from reading everything. A chunk is skipped
    only when its index names its channels, all of them known, and none wanted. A chunk that
    also holds other topics is yielded without their messages where
    :func:`_read_mcap_chunk_messages` can tell them apart. Where it cannot, as in a compressed
    chunk, the chunk is read whole, and its small messages are kept for the next reader.
    """

    others = frozenset(
        channel_id for channel_id, channel in index.channels.items() if channel.topic not in topics
    )
    position = len(MCAP_MAGIC)
    while True:
        chunk = index.chunks.get(position)
        if chunk is not None and chunk.index_offsets and chunk.index_offsets.keys() <= others:
            yield SKIPPED_CHUNK, struct.pack("<Q", chunk.first_time_ns)
            position = chunk.index_end
            continue
        mixed = chunk is not None and bool(chunk.index_offsets.keys() & others)
        if chunk is not None and mixed:
            wanted = chunk.index_offsets.keys() - others
            kept = index.small_messages.records(chunk, wanted)
            if kept is not None:
                yield EXPANDED_CHUNK, struct.pack("<Q", chunk.first_time_ns) + kept
                position = chunk.index_end
                continue
            part = _read_mcap_chunk_messages(source, chunk, wanted)
            if part is not None:
                yield OP_CHUNK, part
                position = chunk.index_end
                continue
        source.seek(position)
        header = source.read(9)
        if len(header) != 9:
            raise DatasetError("truncated MCAP record header")
        opcode, length = struct.unpack("<BQ", header)
        if chunk is not None and (opcode != OP_CHUNK or position + 9 + length != chunk.end):
            raise DatasetError("the MCAP file's chunk index does not match its chunks")
        if chunk is not None and mixed:
            content = _read_mcap_record_content(source, length)
            _compression, records = _parse_mcap_chunk(content)
            index.small_messages.keep(chunk, records)
            yield EXPANDED_CHUNK, content[:8] + records
        elif opcode in _MCAP_DATA_RECORDS:
            yield opcode, _read_mcap_record_content(source, length)
        if opcode in {OP_FOOTER, OP_DATA_END}:
            return
        position = position + 9 + length if chunk is None else chunk.index_end


def _read_mcap_chunk_messages(
    source: Any, chunk: _McapChunk, channel_ids: set[int]
) -> bytes | None:
    """The content of a chunk record with only the messages of ``channel_ids``.

    ``None`` when the chunk has to be read whole: it is compressed, has a CRC to check (which
    covers all of it), is mostly wanted anyway, or its message indexes do not match it.
    """

    head_size = 40  # of a chunk without compression: times, size, CRC, "", length
    source.seek(chunk.offset)
    head = source.read(9 + head_size)
    size = chunk.end - chunk.offset - len(head)
    if len(head) != 9 + head_size or size < 0:
        return None
    opcode, length, first_ns, last_ns, raw_size, crc, compression, stored_size = struct.unpack(
        "<BQQQQIIQ", head
    )
    if (opcode, length) != (OP_CHUNK, head_size + size) or compression or crc:
        return None
    if raw_size != size or stored_size != size:
        return None
    wanted: list[tuple[int, int, int]] = []  # offset in the chunk, time, channel id
    for channel_id in channel_ids:
        offset = chunk.index_offsets[channel_id]
        if not chunk.end <= offset <= chunk.index_end - 15:
            return None
        source.seek(offset)
        opcode, length, indexed_id, entries = struct.unpack("<BQHI", source.read(15))
        if (opcode, length, indexed_id) != (OP_MESSAGE_INDEX, 6 + entries, channel_id):
            return None
        if entries % 16 or offset + 15 + entries > chunk.index_end:
            return None
        wanted.extend(
            (at, time_ns, channel_id)
            for time_ns, at in struct.iter_unpack("<QQ", source.read(entries))
        )
    if not wanted or len(wanted) * io.DEFAULT_BUFFER_SIZE >= size:
        return None
    wanted.sort()  # the order in the file decides between messages of the same time
    records: list[bytes] = []
    position = 0
    for at, time_ns, channel_id in wanted:
        if not position <= at <= size - 31:
            return None
        source.seek(chunk.offset + len(head) + at)
        message = source.read(31)
        opcode, length, found_id, _sequence, log_time_ns = struct.unpack_from("<BQHIQ", message)
        position = at + 9 + length
        if (opcode, found_id, log_time_ns) != (OP_MESSAGE, channel_id, time_ns):
            return None
        if length < 22 or position > size:
            return None
        records += [message, _read_mcap_record_content(source, length - 22)]
    data = b"".join(records)
    return struct.pack("<QQQIIQ", first_ns, last_ns, len(data), 0, 0, len(data)) + data


def iter_topic_messages(
    path: str | Path,
    topic: str,
    *,
    limit: int | None = None,
) -> Iterator[tuple[Rosbag2Connection, int, bytes]]:
    """Yield the first ``limit`` messages of one topic in timestamp order.

    SQLite bags filter by topic in the database so a single sparse topic does
    not require streaming the whole bag; MCAP bags stop reading early.
    """

    storage_path, storage_id, decompress_message = _resolve_storage(path)
    if storage_id == "sqlite3":
        connection = next(
            (item for item in _sqlite_connections(storage_path) if item.topic == topic), None
        )
        if connection is None:
            return
        conn = open_sqlite_readonly(storage_path)
        try:
            query = (
                "SELECT timestamp, data FROM messages WHERE topic_id = ? "
                "ORDER BY timestamp ASC, id ASC"
            )
            parameters: tuple[int, ...] = (connection.topic_id,)
            if limit is not None:
                query += " LIMIT ?"
                parameters = (connection.topic_id, limit)
            for timestamp, data in conn.execute(query, parameters):
                yield (
                    connection,
                    int(timestamp),
                    _maybe_decompress_message(bytes(data), decompress_message),
                )
        finally:
            conn.close()
        return
    for emitted, (connection, timestamp_ns, data) in enumerate(
        iter_messages(path, topics={topic}), start=1
    ):
        yield connection, timestamp_ns, data
        if limit is not None and emitted >= limit:
            return


def _resolve_storage(
    path: str | Path,
) -> tuple[Path, str, Callable[[bytes], bytes] | None]:
    """Resolve storage and optional per-message decompression."""

    storage_path, storage_id = resolve_storage(path)
    decompress_message = _message_decompressor_from_path(path)
    return storage_path, storage_id, decompress_message


def resolve_storage(path: str | Path) -> tuple[Path, str]:
    """Resolve a bag directory (with optional metadata.yaml) or bare storage file."""

    bag_path = Path(path)
    if not bag_path.exists():
        msg = (
            f"bag not found: {bag_path} (looked for {bag_path.absolute()}). "
            f"Give the path of {BAG_KINDS}"
        )
        raise DatasetError(msg)

    if bag_path.is_file():
        suffix = bag_path.suffix.lower()
        if suffix == ".db3":
            return bag_path, "sqlite3"
        if suffix == ".mcap":
            return bag_path, "mcap"
        if suffix == ".bag":
            return bag_path, ROSBAG1_STORAGE_ID
        sniffed = sniff_bag_file(bag_path)
        if sniffed is not None:
            return bag_path, sniffed
        msg = f"not a bag file: {bag_path} (extension {suffix!r}). Give the path of {BAG_KINDS}"
        raise DatasetError(msg)

    metadata_path = bag_path / "metadata.yaml"
    storage_id: str | None = None
    relative_paths: list[str] = []
    if metadata_path.is_file():
        metadata = _load_metadata(metadata_path)
        storage_id = metadata.get("storage_identifier")
        relative_paths = metadata.get("relative_file_paths", [])

    if storage_id == "mcap" or (storage_id is None and list(bag_path.glob("*.mcap"))):
        storage_file = _pick_storage_file(bag_path, relative_paths, ".mcap")
        return storage_file, "mcap"

    storage_file = _pick_storage_file(bag_path, relative_paths, ".db3")
    if storage_file.suffix.lower() == ".zstd":
        msg = (
            f"{storage_file.name} is a file-compressed sqlite3 rosbag2; decompress it first "
            "(zstd -d) or convert it with `ros2 bag convert`. File-compressed MCAP "
            "(.mcap.zstd) is read directly."
        )
        raise DatasetError(msg)
    return storage_file, storage_id or "sqlite3"


BAG_KINDS = "a rosbag2 directory, a .db3 or .mcap file, or a ROS 1 .bag file"
_BAG_SUFFIXES = frozenset({".db3", ".mcap", ".bag"})


def _no_storage_message(bag_dir: Path, suffix: str, *, declared: bool) -> str:
    """Say why a directory is not a bag, naming the bags in it or one level below."""

    if declared:  # metadata.yaml names a storage file that is not there
        return f"no {suffix} storage file found under rosbag2 directory: {bag_dir}"
    nearby = [
        entry
        for entry in sorted(bag_dir.iterdir())
        if (entry.is_file() and entry.suffix.lower() in _BAG_SUFFIXES)
        or (entry.is_dir() and (entry / "metadata.yaml").is_file())
    ]
    message = f"no bag in this directory: {bag_dir}. "
    if not nearby:
        return message + f"Give the path of {BAG_KINDS}"
    shown = ", ".join(str(path) for path in nearby[:3])
    more = f" and {len(nearby) - 3} more" if len(nearby) > 3 else ""
    return message + f"Did you mean: {shown}{more}?"


def _pick_storage_file(
    bag_dir: Path,
    relative_paths: list[str],
    suffix: str,
) -> Path:
    if relative_paths:
        candidate = bag_dir / relative_paths[0]
        if candidate.is_file():
            return candidate
    matches = sorted(bag_dir.glob(f"*{suffix}"))
    if not matches:
        raise DatasetError(_no_storage_message(bag_dir, suffix, declared=bool(relative_paths)))
    return matches[0]


_METADATA_PARSE_MAX_BYTES = 1024 * 1024


def _metadata_entry_fits(value: object, max_bytes: int) -> bool:
    """Bound one ordinary parsed object graph, including keys and shared objects."""

    pending = [value]
    seen: set[int] = set()
    remaining = max_bytes
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        if type(current) not in (
            dict,
            list,
            tuple,
            set,
            frozenset,
            str,
            bytes,
            int,
            float,
            bool,
            type(None),
        ):
            return False
        try:
            remaining -= sys.getsizeof(current)
        except (TypeError, NotImplementedError):
            return False
        if remaining < 0:
            return False
        if isinstance(current, dict):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            pending.extend(current)
    return True


@dataclass(slots=True)
class _MetadataReadCache:
    max_bytes: int
    entry: tuple[str, dict[str, Any]] | None = None

    def remember(self, text: str, parsed: dict[str, Any]) -> None:
        try:
            if type(text) is not str or len(text) > self.max_bytes:
                return
            if not _metadata_entry_fits((text, parsed), self.max_bytes):
                return
            # The caller owns the first return value too: retain an independent copy.
            owned = (text, deepcopy(parsed))
            if _metadata_entry_fits(owned, self.max_bytes):
                self.entry = owned
        except (MemoryError, RecursionError):
            # A valid YAML alias graph need not be suitable for recursive copying.
            self.entry = None


_METADATA_READ_CACHE: ContextVar[_MetadataReadCache | None] = ContextVar(
    "calibrex_metadata_read_cache", default=None
)


@contextmanager
def _metadata_read_scope() -> Iterator[None]:
    """Reuse one bounded parsed document during a single request, then release it."""

    cache = _MetadataReadCache(max_bytes=_METADATA_PARSE_MAX_BYTES)
    token = _METADATA_READ_CACHE.set(cache)
    try:
        yield
    finally:
        cache.entry = None
        _METADATA_READ_CACHE.reset(token)


def _load_metadata(metadata_path: Path) -> dict[str, Any]:
    # Read on every call, including hits: same-size edits and restored mtimes must
    # be observed. Bag digests continue to read the actual file independently.
    text = metadata_path.read_text(encoding="utf-8")
    cache = _METADATA_READ_CACHE.get()
    if cache is not None:
        entry = cache.entry
        if entry is not None and type(text) is str and entry[0] == text:
            try:
                return deepcopy(entry[1])
            except (MemoryError, RecursionError):
                entry = None
        cache.entry = None
    parsed = _parse_metadata(text, metadata_path)
    if cache is not None:
        cache.remember(text, parsed)
    return parsed


def _parse_metadata(text: str, metadata_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        msg = f"malformed rosbag2 metadata.yaml: {metadata_path}"
        raise DatasetError(msg)
    info = raw.get("rosbag2_bagfile_information")
    if not isinstance(info, dict):
        msg = f"rosbag2 metadata.yaml missing rosbag2_bagfile_information: {metadata_path}"
        raise DatasetError(msg)
    storage_id = info.get("storage_identifier")
    relative_paths = info.get("relative_file_paths", [])
    if relative_paths is not None and not isinstance(relative_paths, list):
        msg = "rosbag2 metadata relative_file_paths must be a list"
        raise DatasetError(msg)
    return {
        "storage_identifier": str(storage_id) if storage_id is not None else None,
        "relative_file_paths": [str(item) for item in relative_paths or []],
        "topics_with_message_count": info.get("topics_with_message_count", []),
        "duration": info.get("duration"),
        "compression_format": _normalize_metadata_token(info.get("compression_format")),
        "compression_mode": _normalize_metadata_token(info.get("compression_mode")),
    }


def _normalize_metadata_token(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return text.lower()


def _message_decompressor_from_path(path: str | Path) -> Callable[[bytes], bytes] | None:
    bag_path = Path(path)
    if not bag_path.is_dir():
        return None
    metadata_path = bag_path / "metadata.yaml"
    if not metadata_path.is_file():
        return None
    metadata = _load_metadata(metadata_path)
    if metadata["compression_mode"] == "file" and metadata["compression_format"] == "zstd":
        storage_file, storage_id = resolve_storage(bag_path)
        if storage_id == "mcap" and storage_file.suffix.lower() == ".zstd":
            return None  # a .mcap.zstd is streamed decompressed by _open_mcap
    return _message_decompressor(
        compression_format=metadata["compression_format"],
        compression_mode=metadata["compression_mode"],
    )


def _message_decompressor(
    *,
    compression_format: str,
    compression_mode: str,
) -> Callable[[bytes], bytes] | None:
    if not compression_format or not compression_mode:
        return None
    if compression_mode == "file":
        msg = (
            "rosbag2 file-mode compression is not supported; "
            "decompress the bag before reading"
        )
        raise DatasetError(msg)
    if compression_mode != "message":
        msg = f"unsupported rosbag2 compression_mode: {compression_mode!r}"
        raise DatasetError(msg)
    if compression_format == "zstd":
        return _zstd_decompress_message
    if compression_format == "lz4":
        return _lz4_decompress_message
    msg = f"unsupported rosbag2 message compression format: {compression_format!r}"
    raise DatasetError(msg)


def _maybe_decompress_message(
    data: bytes,
    decompress_message: Callable[[bytes], bytes] | None,
) -> bytes:
    if decompress_message is None:
        return data
    return decompress_message(data)


def _iter_sqlite_messages(
    db_path: Path,
    *,
    topics: set[str] | None,
    decompress_message: Callable[[bytes], bytes] | None = None,
) -> Iterator[tuple[Rosbag2Connection, int, bytes]]:
    conn = open_sqlite_readonly(db_path)
    try:
        try:
            topic_rows = conn.execute(
                "SELECT id, name, type, serialization_format, offered_qos_profiles FROM topics"
            ).fetchall()
            has_qos_profiles = True
        except sqlite3.OperationalError:
            topic_rows = conn.execute(
                "SELECT id, name, type, serialization_format FROM topics"
            ).fetchall()
            has_qos_profiles = False
        connections: dict[int, Rosbag2Connection] = {}
        for row in topic_rows:
            topic_id, name, message_type, serialization_format = row[:4]
            qos_profiles = row[4] if has_qos_profiles and len(row) > 4 else None
            connections[int(topic_id)] = Rosbag2Connection(
                topic_id=int(topic_id),
                topic=str(name),
                message_type=str(message_type),
                serialization_format=str(serialization_format),
                offered_qos_profiles=(
                    str(qos_profiles) if qos_profiles else None
                ),
            )
        allowed_topic_ids: set[int] | None = None
        if topics is not None:
            allowed_topic_ids = {
                connection.topic_id
                for connection in connections.values()
                if connection.topic in topics
            }
        parameters: tuple[int, ...] = ()
        if allowed_topic_ids is None:
            query = (
                "SELECT topic_id, timestamp, data FROM messages "
                "ORDER BY timestamp ASC, id ASC"
            )
        elif not allowed_topic_ids:
            return
        else:
            # Filtering in SQL keeps the payloads of other topics (images, point
            # clouds) from being read when only one topic is wanted.
            parameters = tuple(sorted(allowed_topic_ids))
            marks = ",".join("?" * len(parameters))
            query = (
                "SELECT topic_id, timestamp, data FROM messages "
                f"WHERE topic_id IN ({marks}) ORDER BY timestamp ASC, id ASC"
            )
        for topic_id, timestamp, data in conn.execute(query, parameters):
            resolved = connections.get(int(topic_id))
            if resolved is None:
                continue
            if allowed_topic_ids is not None and int(topic_id) not in allowed_topic_ids:
                continue
            payload = _maybe_decompress_message(bytes(data), decompress_message)
            yield resolved, int(timestamp), payload
    finally:
        conn.close()


def _iter_mcap_messages(
    mcap_path: Path,
    *,
    topics: set[str] | None,
    decompress_message: Callable[[bytes], bytes] | None = None,
) -> Iterator[tuple[Rosbag2Connection, int, bytes]]:
    channels: dict[int, Rosbag2Connection] = {}
    schemas: dict[int, str] = {}
    ordered: list[tuple[int, int, Rosbag2Connection, int, bytes]] = []
    sequence = 0
    # With some topics asked for, the file's own index tells which chunks need no reading.
    index = _mcap_index(mcap_path) if topics is not None else None
    with _open_mcap(mcap_path) as source:
        magic = source.read(len(MCAP_MAGIC))
        if magic != MCAP_MAGIC:
            msg = "not an MCAP file (bad magic header)"
            raise DatasetError(msg)
        if index is not None and index.chunks and topics is not None:
            channels.update(index.channels)  # a skipped chunk can hold a channel's record
            schemas.update(index.schemas)
            stream = _iter_indexed_mcap_records(source, index, topics)
        else:
            stream = _iter_mcap_records(source)
        for opcode, content in stream:
            if opcode == SKIPPED_CHUNK:
                chunk_start, _ = _read_mcap_uint64(content, 0)
                while ordered and ordered[0][0] < chunk_start:
                    yield heapq.heappop(ordered)[2:]
            elif opcode == OP_SCHEMA:
                schema_id, schema_name = _parse_mcap_schema(content)
                schemas[schema_id] = schema_name
            elif opcode == OP_CHANNEL:
                channel = _parse_mcap_channel(content, schemas)
                channels[channel.topic_id] = channel
            elif opcode in {OP_CHUNK, EXPANDED_CHUNK}:
                # Chunks may overlap in time: hold messages in a heap and release those
                # older than the next chunk's start so the output stays time-ordered.
                chunk_start, _ = _read_mcap_uint64(content, 0)
                while ordered and ordered[0][0] < chunk_start:
                    yield heapq.heappop(ordered)[2:]
                records = content[8:] if opcode == EXPANDED_CHUNK else _parse_mcap_chunk(content)[1]
                for inner_opcode, inner_content in _iter_mcap_record_bytes(records):
                    if inner_opcode == OP_SCHEMA:
                        schema_id, schema_name = _parse_mcap_schema(inner_content)
                        schemas[schema_id] = schema_name
                    elif inner_opcode == OP_CHANNEL:
                        channel = _parse_mcap_channel(inner_content, schemas)
                        channels[channel.topic_id] = channel
                    elif inner_opcode == OP_MESSAGE:
                        for item in _yield_mcap_message(
                            inner_content,
                            channels=channels,
                            topics=topics,
                            decompress_message=decompress_message,
                        ):
                            sequence += 1
                            heapq.heappush(ordered, (item[1], sequence, *item))
            elif opcode == OP_MESSAGE:
                while ordered:
                    yield heapq.heappop(ordered)[2:]
                yield from _yield_mcap_message(
                    content,
                    channels=channels,
                    topics=topics,
                    decompress_message=decompress_message,
                )
            elif opcode in {OP_FOOTER, OP_DATA_END}:
                break
    while ordered:
        yield heapq.heappop(ordered)[2:]


def _yield_mcap_message(
    content: bytes,
    *,
    channels: dict[int, Rosbag2Connection],
    topics: set[str] | None,
    decompress_message: Callable[[bytes], bytes] | None = None,
) -> Iterator[tuple[Rosbag2Connection, int, bytes]]:
    channel_id, log_time, payload = _parse_mcap_message(content)
    connection = channels.get(channel_id)
    if connection is None:
        return
    if topics is not None and connection.topic not in topics:
        return
    payload = _maybe_decompress_message(payload, decompress_message)
    yield connection, log_time, payload


def _open_mcap(path: Path) -> Any:
    """Open an MCAP file; a rosbag2 file-compressed ``.mcap.zstd`` is streamed decompressed."""

    if path.suffix.lower() != ".zstd":
        return path.open("rb")
    try:
        import zstandard
    except ImportError as exc:  # pragma: no cover - exercised via error path test
        msg = (
            "file-compressed rosbag2 (.mcap.zstd) requires the optional dependency "
            "calibrex[rosbag2-compression]"
        )
        raise DatasetError(msg) from exc
    return io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(path.open("rb")))


def _iter_mcap_records(source: Any) -> Iterator[tuple[int, bytes]]:
    while True:
        header = source.read(9)
        if len(header) == 0:
            break
        if len(header) != 9:
            msg = "truncated MCAP record header"
            raise DatasetError(msg)
        opcode = header[0]
        (length,) = struct.unpack("<Q", header[1:9])
        content = _read_mcap_record_content(source, length)
        yield opcode, content
        if opcode == OP_FOOTER:
            break


def _read_mcap_record_content(source: Any, length: int) -> bytes:
    # The uint64 length is untrusted. Bound each allocation request, including
    # for non-seekable decompression streams, without limiting valid record sizes.
    parts: list[bytes] = []
    remaining = length
    while remaining:
        part = source.read(min(remaining, 1024 * 1024))
        if not part:
            raise DatasetError("truncated MCAP record content")
        parts.append(part)
        remaining -= len(part)
    return b"".join(parts)


def _iter_mcap_record_bytes(buffer: bytes) -> Iterator[tuple[int, bytes]]:
    offset = 0
    total = len(buffer)
    while offset < total:
        if offset + 9 > total:
            msg = "truncated MCAP chunk records"
            raise DatasetError(msg)
        opcode = buffer[offset]
        (length,) = struct.unpack_from("<Q", buffer, offset + 1)
        offset += 9
        if offset + length > total:
            msg = "truncated MCAP chunk record content"
            raise DatasetError(msg)
        content = buffer[offset : offset + length]
        offset += length
        yield opcode, content


def _parse_mcap_schema(content: bytes) -> tuple[int, str]:
    offset = 0
    schema_id, offset = _read_mcap_uint16(content, offset)
    name, offset = _read_mcap_string(content, offset)
    _encoding, offset = _read_mcap_string(content, offset)
    data_length, offset = _read_mcap_uint32(content, offset)
    _require_mcap_range(content, offset, data_length)
    return schema_id, name


def _parse_mcap_channel(
    content: bytes,
    schemas: dict[int, str],
) -> Rosbag2Connection:
    offset = 0
    channel_id, offset = _read_mcap_uint16(content, offset)
    schema_id, offset = _read_mcap_uint16(content, offset)
    topic, offset = _read_mcap_string(content, offset)
    encoding, offset = _read_mcap_string(content, offset)
    offset = _skip_mcap_string_map(content, offset)
    return Rosbag2Connection(
        topic_id=channel_id,
        topic=topic,
        message_type=schemas.get(schema_id, ""),
        serialization_format=encoding,
    )


def _parse_mcap_message(content: bytes) -> tuple[int, int, bytes]:
    offset = 0
    channel_id, offset = _read_mcap_uint16(content, offset)
    _sequence, offset = _read_mcap_uint32(content, offset)
    log_time, offset = _read_mcap_uint64(content, offset)
    _publish_time, offset = _read_mcap_uint64(content, offset)
    payload = content[offset:]
    return channel_id, log_time, payload


def _parse_mcap_chunk(content: bytes) -> tuple[str, bytes]:
    offset = 0
    _start, offset = _read_mcap_uint64(content, offset)
    _end, offset = _read_mcap_uint64(content, offset)
    uncompressed_size, offset = _read_mcap_uint64(content, offset)
    crc, offset = _read_mcap_uint32(content, offset)
    compression, offset = _read_mcap_string(content, offset)
    records, _offset = _read_mcap_length_prefixed_bytes(content, offset)
    if compression:
        records = _decompress_mcap_chunk(compression, records, int(uncompressed_size))
    if len(records) != uncompressed_size:
        raise DatasetError("MCAP chunk decompressed to an unexpected size")
    if crc and zlib.crc32(records) != crc:
        raise DatasetError("MCAP chunk CRC mismatch")
    return compression, records


def _decompress_mcap_chunk(compression: str, data: bytes, uncompressed_size: int) -> bytes:
    if compression == "" or compression == "none":
        return data
    if compression == "lz4":
        return _lz4_decompress(data, uncompressed_size)
    if compression == "zstd":
        return _zstd_decompress(data, uncompressed_size)
    msg = f"unsupported MCAP chunk compression: {compression!r}"
    raise DatasetError(msg)


_LZ4_FRAME_MAGIC = b"\x04\x22\x4d\x18"


def _lz4_decompress(data: bytes, size: int) -> bytes:
    """Decompress an MCAP ``lz4`` chunk: LZ4 frame format (spec), or a raw block."""

    try:
        import lz4.block
        import lz4.frame
    except ImportError as exc:  # pragma: no cover - exercised via error path test
        msg = (
            "lz4-compressed MCAP chunks require the optional dependency "
            "calibrex[rosbag2-compression]"
        )
        raise DatasetError(msg) from exc
    try:
        if data.startswith(_LZ4_FRAME_MAGIC) or (
            len(data) >= 4 and 0x50 <= data[0] <= 0x5F and data[1:4] == b"\x2a\x4d\x18"
        ):
            decompressed = decompress_lz4_frames(data)
        else:
            decompressed = lz4.block.decompress(data, uncompressed_size=size)
    except (RuntimeError, ValueError, lz4.block.LZ4BlockError) as exc:
        raise DatasetError("invalid or truncated lz4-compressed MCAP chunk") from exc
    if size and len(decompressed) != size:
        msg = "lz4 chunk decompressed to an unexpected size"
        raise DatasetError(msg)
    return decompressed


def _zstd_decompress(data: bytes, size: int) -> bytes:
    decompressed = _zstd_decompress_payload(data, "MCAP chunks")
    if size and len(decompressed) != size:
        msg = "zstd chunk decompressed to an unexpected size"
        raise DatasetError(msg)
    return decompressed


def _zstd_decompress_payload(data: bytes, context: str) -> bytes:
    """Decode all Zstandard frames, requiring completion even for unknown sizes."""
    try:
        import zstandard
    except ImportError as exc:  # pragma: no cover - exercised via error path test
        msg = (
            f"zstd-compressed {context} require the optional dependency "
            "calibrex[rosbag2-compression]"
        )
        raise DatasetError(msg) from exc
    parts: list[bytes] = []
    remaining = data
    while True:
        decoder = zstandard.ZstdDecompressor().decompressobj()
        try:
            parts.append(decoder.decompress(remaining))
        except zstandard.ZstdError as exc:
            raise DatasetError(f"invalid zstd-compressed {context}") from exc
        if not decoder.eof:
            raise DatasetError(f"truncated zstd-compressed {context}")
        remaining = decoder.unused_data
        if not remaining:
            return b"".join(parts)


def _zstd_decompress_message(data: bytes) -> bytes:
    return _zstd_decompress_payload(data, "rosbag2 messages")


def _lz4_decompress_message(data: bytes) -> bytes:
    try:
        decompressed = decompress_lz4_frames(data)
    except ImportError as exc:  # pragma: no cover - exercised via error path test
        msg = (
            "lz4-compressed rosbag2 messages require the optional dependency "
            "calibrex[rosbag2-compression]"
        )
        raise DatasetError(msg) from exc
    except (RuntimeError, ValueError) as exc:
        raise DatasetError("invalid or truncated lz4-compressed rosbag2 message") from exc
    return decompressed


def _require_mcap_range(buffer: bytes, offset: int, size: int) -> None:
    """Check declared fields before unpacking or silently shortening a slice."""
    if offset < 0 or size < 0 or offset > len(buffer) or size > len(buffer) - offset:
        raise DatasetError("truncated MCAP record field")


def _read_mcap_uint16(buffer: bytes, offset: int) -> tuple[int, int]:
    _require_mcap_range(buffer, offset, 2)
    (value,) = struct.unpack_from("<H", buffer, offset)
    return int(value), offset + 2


def _read_mcap_uint32(buffer: bytes, offset: int) -> tuple[int, int]:
    _require_mcap_range(buffer, offset, 4)
    (value,) = struct.unpack_from("<I", buffer, offset)
    return int(value), offset + 4


def _read_mcap_uint64(buffer: bytes, offset: int) -> tuple[int, int]:
    _require_mcap_range(buffer, offset, 8)
    (value,) = struct.unpack_from("<Q", buffer, offset)
    return int(value), offset + 8


def _read_mcap_string(buffer: bytes, offset: int) -> tuple[str, int]:
    length, offset = _read_mcap_uint32(buffer, offset)
    _require_mcap_range(buffer, offset, length)
    try:
        text = buffer[offset : offset + length].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError("invalid UTF-8 in MCAP string field") from exc
    return text, offset + length


def _read_mcap_length_prefixed_bytes(buffer: bytes, offset: int) -> tuple[bytes, int]:
    length, offset = _read_mcap_uint64(buffer, offset)
    _require_mcap_range(buffer, offset, length)
    payload = buffer[offset : offset + length]
    return payload, offset + length


def _skip_mcap_string_map(buffer: bytes, offset: int) -> int:
    length, offset = _read_mcap_uint32(buffer, offset)
    _require_mcap_range(buffer, offset, length)
    # Validate entries within the map's own boundary, not the enclosing record.
    entries = buffer[offset : offset + length]
    entry_offset = 0
    while entry_offset < length:
        _key, entry_offset = _read_mcap_string(entries, entry_offset)
        _value, entry_offset = _read_mcap_string(entries, entry_offset)
    return offset + length


def require_cdr_connection(connection: Rosbag2Connection) -> None:
    """Reject non-CDR connections before passing their bytes to a ROS decoder."""
    _require_cdr_serialization(connection.topic, connection.serialization_format)


def _require_cdr_serialization(topic: str, serialization_format: str) -> None:
    if serialization_format != "cdr":
        raise DatasetError(
            f"unsupported serialization format {serialization_format!r} "
            f"for topic {topic!r}; expected 'cdr'"
        )


def read_pointcloud2_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[PointCloud2Message]:
    """Yield decoded ``PointCloud2`` messages, optionally filtered by ``topic``."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type != POINTCLOUD2_TYPE:
            continue
        require_cdr_connection(connection)
        yield decode_pointcloud2(connection.topic, timestamp_ns, data)


def read_image_messages(
    path: str | Path,
    *,
    topic: str | None = None,
    include_data: bool = False,
) -> Iterator[ImageMessage]:
    """Yield validated ROS 2 Image messages, optionally retaining image bytes."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type != IMAGE_TYPE:
            continue
        require_cdr_connection(connection)
        yield decode_image(
            connection.topic,
            timestamp_ns,
            data,
            include_data=include_data,
        )


def read_camera_info_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[CameraInfoMessage]:
    """Yield validated ROS 2 CameraInfo messages, optionally by topic."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type != CAMERA_INFO_TYPE:
            continue
        require_cdr_connection(connection)
        yield decode_camera_info(connection.topic, timestamp_ns, data)


def read_radar_scan_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[RadarScanMessage]:
    """Yield decoded ROS 2 ``radar_msgs/msg/RadarScan`` messages."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type != RADAR_SCAN_TYPE:
            continue
        require_cdr_connection(connection)
        yield decode_radar_scan(connection.topic, timestamp_ns, data)


def read_radar_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[RadarScanMessage]:
    """Compatibility alias for :func:`read_radar_scan_messages`."""

    yield from read_radar_scan_messages(path, topic=topic)


def read_lidar_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[PointCloud2Message | LivoxCustomMessage]:
    """Yield normalized LiDAR messages, including Livox ``CustomMsg``."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type not in LIDAR_MESSAGE_TYPES:
            continue
        require_cdr_connection(connection)
        yield decode_lidar_message(connection.topic, connection.message_type, timestamp_ns, data)


def decode_rosbag2_message(
    topic: str,
    message_type: str,
    timestamp_ns: int,
    data: bytes,
    *,
    include_image_data: bool = False,
    serialization_format: str = "cdr",
) -> Rosbag2DecodedMessage:
    """Decode a supported rosbag2 CDR payload.

    Image bytes are omitted by default so inspection remains bounded while
    still validating the serialized payload completely.
    Pass the connection's serialization format when available; non-CDR formats
    are rejected before interpreting the payload.
    """

    _require_cdr_serialization(topic, serialization_format)
    if message_type == POINTCLOUD2_TYPE:
        return decode_pointcloud2(topic, timestamp_ns, data)
    if message_type in LIVOX_CUSTOMMSG_TYPES:
        return decode_livox_custommsg(topic, timestamp_ns, data)
    if message_type == ODOMETRY_TYPE:
        return decode_odometry(topic, timestamp_ns, data)
    if message_type == IMU_TYPE:
        return decode_imu(topic, timestamp_ns, data)
    if message_type == IMAGE_TYPE:
        return decode_image(
            topic,
            timestamp_ns,
            data,
            include_data=include_image_data,
        )
    if message_type == CAMERA_INFO_TYPE:
        return decode_camera_info(topic, timestamp_ns, data)
    if message_type == RADAR_SCAN_TYPE:
        return decode_radar_scan(topic, timestamp_ns, data)
    if message_type == TF_MESSAGE_TYPE:
        return decode_ros2_tf_message(topic, timestamp_ns, data)
    if message_type == NAVSATFIX_TYPE:
        return decode_ros2_navsatfix(topic, timestamp_ns, data)
    if message_type == TWIST_STAMPED_TYPE:
        return decode_ros2_twist(topic, timestamp_ns, data)
    if message_type == TWIST_COVARIANCE_STAMPED_TYPE:
        return decode_ros2_twist(topic, timestamp_ns, data, with_covariance=True)
    msg = f"unsupported rosbag2 message type: {message_type!r}"
    raise DatasetError(msg)


def decode_lidar_message(
    topic: str,
    message_type: str,
    timestamp_ns: int,
    data: bytes,
    *,
    point_time_field: str | None = None,
) -> PointCloud2Message | LivoxCustomMessage:
    """Decode a ROS 2 LiDAR message into the normalized adapter model."""

    if message_type == POINTCLOUD2_TYPE:
        return decode_pointcloud2(
            topic,
            timestamp_ns,
            data,
            point_time_field=point_time_field,
        )
    if message_type in LIVOX_CUSTOMMSG_TYPES:
        return decode_livox_custommsg(topic, timestamp_ns, data)
    msg = f"unsupported rosbag2 LiDAR message type: {message_type!r}"
    raise DatasetError(msg)


def decode_pointcloud2(
    topic: str,
    timestamp_ns: int,
    data: bytes,
    *,
    point_time_field: str | None = None,
) -> PointCloud2Message:
    """Decode a CDR ``sensor_msgs/msg/PointCloud2`` payload."""

    return decode_ros2_pointcloud2(
        topic, timestamp_ns, data, point_time_field=point_time_field
    )


def decode_livox_custommsg(
    topic: str,
    timestamp_ns: int,
    data: bytes,
) -> LivoxCustomMessage:
    """Decode a ROS 2 Livox ``CustomMsg`` payload."""

    return decode_ros2_livox_custommsg(topic, timestamp_ns, data)


def decode_odometry(topic: str, timestamp_ns: int, data: bytes) -> OdometryMessage:
    """Decode a CDR ``nav_msgs/msg/Odometry`` payload."""

    return decode_ros2_odometry(topic, timestamp_ns, data)


def decode_imu(topic: str, timestamp_ns: int, data: bytes) -> ImuMessage:
    """Decode a CDR ``sensor_msgs/msg/Imu`` payload."""

    return decode_ros2_imu(topic, timestamp_ns, data)


def decode_image(
    topic: str,
    timestamp_ns: int,
    data: bytes,
    *,
    include_data: bool = True,
) -> ImageMessage:
    """Decode a ROS 2 Image payload through the CDR adapter."""

    return decode_ros2_image(
        topic,
        timestamp_ns,
        data,
        include_data=include_data,
    )


def decode_camera_info(topic: str, timestamp_ns: int, data: bytes) -> CameraInfoMessage:
    """Decode a ROS 2 CameraInfo payload through the CDR adapter."""

    return decode_ros2_camera_info(topic, timestamp_ns, data)


def decode_radar_scan(topic: str, timestamp_ns: int, data: bytes) -> RadarScanMessage:
    """Decode a CDR ``radar_msgs/msg/RadarScan`` payload."""

    return decode_ros2_radar_scan(topic, timestamp_ns, data)


def decode_radar(topic: str, timestamp_ns: int, data: bytes) -> RadarScanMessage:
    """Compatibility alias for :func:`decode_radar_scan`."""

    return decode_radar_scan(topic, timestamp_ns, data)


def read_imu_messages(
    path: str | Path,
    *,
    topic: str | None = None,
) -> Iterator[ImuMessage]:
    """Yield decoded ``Imu`` messages, optionally filtered by ``topic``."""

    topics = {topic} if topic is not None else None
    for connection, timestamp_ns, data in iter_messages(path, topics=topics):
        if connection.message_type != IMU_TYPE:
            continue
        require_cdr_connection(connection)
        yield decode_imu(connection.topic, timestamp_ns, data)


def summarize_rosbag2(
    path: str | Path,
    *,
    sample_limit: int = 4,
) -> Rosbag2DatasetStats:
    """Summarize decoded topics in a rosbag2 bag for ``calibrex inspect``."""

    bag_path = Path(path)
    if not bag_path.exists():
        return Rosbag2DatasetStats(
            status="missing",
            storage_identifier=None,
            connection_count=0,
            topic_count=0,
            reason="rosbag2 path does not exist",
        )

    storage_id: str | None = None
    try:
        _storage_path, storage_id = resolve_storage(bag_path)
    except DatasetError:
        storage_id = None

    counts: dict[str, int] = {}
    connections: dict[str, Rosbag2Connection] = {}
    sampled_counts: dict[str, int] = {}
    sampled_points: dict[str, int] = {}
    sampled_raw_points: dict[str, int] = {}
    sampled_nonfinite_xyz: dict[str, int] = {}
    has_intensity: dict[str, bool] = {}
    sample_frame_id: dict[str, str] = {}
    bounds_min: dict[str, tuple[float, float, float]] = {}
    bounds_max: dict[str, tuple[float, float, float]] = {}
    first_ts: dict[str, int] = {}
    last_ts: dict[str, int] = {}
    sample_pose_position: dict[str, tuple[float, float, float]] = {}
    sample_pose_orientation: dict[str, tuple[float, float, float, float]] = {}
    point_time_available: dict[str, bool] = {}
    point_time_reference: dict[str, str] = {}
    point_time_min_s: dict[str, float] = {}
    point_time_max_s: dict[str, float] = {}
    point_time_reference_first_ns: dict[str, int] = {}
    point_time_reference_last_ns: dict[str, int] = {}
    range_min: dict[str, float] = {}
    range_max: dict[str, float] = {}
    azimuth_samples: dict[str, list[float]] = {}
    elevation_min: dict[str, float] = {}
    elevation_max: dict[str, float] = {}
    distance_bin_counts: dict[str, list[int]] = {}
    odometry_samples: dict[str, list[OdometryMessage]] = {}
    radar_return_count: dict[str, int] = {}
    radar_range_min: dict[str, float] = {}
    radar_range_max: dict[str, float] = {}
    radar_azimuth_span: dict[str, float] = {}
    radar_elevation_span: dict[str, float] = {}
    radar_doppler_min: dict[str, float] = {}
    radar_doppler_max: dict[str, float] = {}
    radar_doppler_span: dict[str, float] = {}
    radar_duplicate_count: dict[str, int] = {}
    radar_diversity_status: dict[str, str] = {}

    try:
        for connection, timestamp_ns, data in iter_messages(bag_path):
            if connection.message_type not in _INSPECT_MESSAGE_TYPES:
                continue
            require_cdr_connection(connection)
            topic = connection.topic
            counts[topic] = counts.get(topic, 0) + 1
            connections.setdefault(topic, connection)
            first_ts.setdefault(topic, timestamp_ns)
            last_ts[topic] = timestamp_ns
            if connection.message_type == ODOMETRY_TYPE:
                odom_message = decode_odometry(topic, timestamp_ns, data)
                odometry_samples.setdefault(topic, []).append(odom_message)
                if sampled_counts.get(topic, 0) < sample_limit:
                    sampled_counts[topic] = sampled_counts.get(topic, 0) + 1
                    sample_pose_position.setdefault(topic, odom_message.position)
                    sample_pose_orientation.setdefault(topic, odom_message.orientation_xyzw)
                    if odom_message.frame_id:
                        sample_frame_id.setdefault(topic, odom_message.frame_id)
                continue
            if sampled_counts.get(topic, 0) >= sample_limit:
                continue
            message = decode_rosbag2_message(
                topic,
                connection.message_type,
                timestamp_ns,
                data,
            )
            sampled_counts[topic] = sampled_counts.get(topic, 0) + 1
            if isinstance(message, PointCloud2Message):
                if message.frame_id:
                    sample_frame_id.setdefault(topic, message.frame_id)
                sampled_points[topic] = sampled_points.get(topic, 0) + message.point_count
                sampled_raw_points[topic] = sampled_raw_points.get(topic, 0) + (
                    message.raw_point_count
                    if message.raw_point_count is not None
                    else message.point_count
                )
                sampled_nonfinite_xyz[topic] = (
                    sampled_nonfinite_xyz.get(topic, 0) + message.nonfinite_xyz_count
                )
                has_intensity[topic] = has_intensity.get(topic, False) or (
                    message.intensity is not None
                )
                _accumulate_pointcloud_bounds(message, topic, bounds_min, bounds_max)
                _accumulate_geometry(
                    message.xyz,
                    topic,
                    range_min,
                    range_max,
                    azimuth_samples,
                    elevation_min,
                    elevation_max,
                    distance_bin_counts,
                )
            elif isinstance(message, LivoxCustomMessage):
                if message.frame_id:
                    sample_frame_id.setdefault(topic, message.frame_id)
                sampled_points[topic] = sampled_points.get(topic, 0) + message.point_count
                has_intensity[topic] = has_intensity.get(topic, False) or (
                    message.intensity is not None
                )
                _accumulate_xyz_bounds(message.xyz, topic, bounds_min, bounds_max)
                _accumulate_geometry(
                    message.xyz,
                    topic,
                    range_min,
                    range_max,
                    azimuth_samples,
                    elevation_min,
                    elevation_max,
                    distance_bin_counts,
                )
                _accumulate_livox_point_time(
                    message,
                    topic,
                    point_time_available,
                    point_time_reference,
                    point_time_min_s,
                    point_time_max_s,
                    point_time_reference_first_ns,
                    point_time_reference_last_ns,
                )
            elif isinstance(message, (ImageMessage, CameraInfoMessage)):
                if message.frame_id:
                    sample_frame_id.setdefault(topic, message.frame_id)
            elif isinstance(message, RadarScanMessage):
                if message.frame_id:
                    sample_frame_id.setdefault(topic, message.frame_id)
                _accumulate_radar_evidence(
                    message,
                    topic,
                    radar_return_count,
                    radar_range_min,
                    radar_range_max,
                    radar_azimuth_span,
                    radar_elevation_span,
                    radar_doppler_min,
                    radar_doppler_max,
                    radar_doppler_span,
                    radar_duplicate_count,
                    radar_diversity_status,
                )
    except DatasetError as exc:
        return Rosbag2DatasetStats(
            status="malformed",
            storage_identifier=storage_id,
            connection_count=len(connections),
            topic_count=len(counts),
            odometry_motion={},
            reason=str(exc),
        )

    streams = tuple(
        Rosbag2TopicStreamStats(
            topic=topic,
            message_type=connections[topic].message_type,
            message_count=counts[topic],
            sampled_message_count=sampled_counts.get(topic, 0),
            sampled_point_count=sampled_points.get(topic),
            sampled_raw_point_count=sampled_raw_points.get(topic),
            sampled_nonfinite_xyz_count=sampled_nonfinite_xyz.get(topic, 0),
            has_intensity=has_intensity.get(topic),
            sample_frame_id=sample_frame_id.get(topic),
            bounds_min_m=bounds_min.get(topic),
            bounds_max_m=bounds_max.get(topic),
            range_min_m=range_min.get(topic),
            range_max_m=range_max.get(topic),
            fov_azimuth_deg=_azimuth_fov_deg(azimuth_samples.get(topic, [])),
            fov_elevation_deg=_fov_span_deg(
                elevation_min.get(topic), elevation_max.get(topic)
            ),
            distance_bin_counts=(
                tuple(distance_bin_counts[topic])
                if topic in distance_bin_counts
                else None
            ),
            first_timestamp_ns=first_ts.get(topic),
            last_timestamp_ns=last_ts.get(topic),
            sample_pose_position_m=sample_pose_position.get(topic),
            sample_pose_orientation_xyzw=sample_pose_orientation.get(topic),
            point_time_available=point_time_available.get(topic),
            point_time_reference=point_time_reference.get(topic),
            sampled_point_time_min_s=point_time_min_s.get(topic),
            sampled_point_time_max_s=point_time_max_s.get(topic),
            sampled_point_time_reference_first_ns=point_time_reference_first_ns.get(topic),
            sampled_point_time_reference_last_ns=point_time_reference_last_ns.get(topic),
            sampled_radar_return_count=radar_return_count.get(topic),
            radar_range_min_m=radar_range_min.get(topic),
            radar_range_max_m=radar_range_max.get(topic),
            radar_azimuth_span_rad=radar_azimuth_span.get(topic),
            radar_elevation_span_rad=radar_elevation_span.get(topic),
            radar_doppler_min_mps=radar_doppler_min.get(topic),
            radar_doppler_max_mps=radar_doppler_max.get(topic),
            radar_doppler_span_mps=radar_doppler_span.get(topic),
            radar_duplicate_return_count=radar_duplicate_count.get(topic),
            radar_diversity_status=radar_diversity_status.get(topic),
        )
        for topic in sorted(counts)
    )
    status = "scored" if streams else "empty"
    return Rosbag2DatasetStats(
        status=status,
        storage_identifier=storage_id,
        connection_count=len(connections),
        topic_count=len(counts),
        streams=streams,
        odometry_motion={
            topic: _summarize_odometry_motion(topic, samples)
            for topic, samples in sorted(odometry_samples.items())
        },
        reason=None if streams else "no supported decoded topics found",
    )


def _accumulate_radar_evidence(
    message: RadarScanMessage,
    topic: str,
    return_counts: dict[str, int],
    range_min: dict[str, float],
    range_max: dict[str, float],
    azimuth_span: dict[str, float],
    elevation_span: dict[str, float],
    doppler_min: dict[str, float],
    doppler_max: dict[str, float],
    doppler_span: dict[str, float],
    duplicate_counts: dict[str, int],
    diversity_status: dict[str, str],
) -> None:
    """Merge one bounded RadarScan into topic-level intake evidence."""

    return_counts[topic] = return_counts.get(topic, 0) + message.return_count
    if message.range_min_m is not None:
        range_min[topic] = min(range_min.get(topic, message.range_min_m), message.range_min_m)
    if message.range_max_m is not None:
        range_max[topic] = max(range_max.get(topic, message.range_max_m), message.range_max_m)
    if message.azimuth_span_rad is not None:
        azimuth_span[topic] = max(
            azimuth_span.get(topic, message.azimuth_span_rad), message.azimuth_span_rad
        )
    if message.elevation_span_rad is not None:
        elevation_span[topic] = max(
            elevation_span.get(topic, message.elevation_span_rad), message.elevation_span_rad
        )
    if message.doppler_min_mps is not None:
        doppler_min[topic] = min(
            doppler_min.get(topic, message.doppler_min_mps), message.doppler_min_mps
        )
    if message.doppler_max_mps is not None:
        doppler_max[topic] = max(
            doppler_max.get(topic, message.doppler_max_mps), message.doppler_max_mps
        )
    if message.doppler_span_mps is not None:
        doppler_span[topic] = max(
            doppler_span.get(topic, message.doppler_span_mps), message.doppler_span_mps
        )
    duplicate_counts[topic] = duplicate_counts.get(topic, 0) + message.duplicate_return_count
    previous = diversity_status.get(topic)
    # Strong dominates weak, while empty remains visible until a non-empty
    # sample proves otherwise.
    if previous == "strong" or message.diversity_status == "strong":
        diversity_status[topic] = "strong"
    elif previous == "weak" or message.diversity_status == "weak":
        diversity_status[topic] = "weak"
    else:
        diversity_status[topic] = message.diversity_status


def _summarize_odometry_motion(
    topic: str,
    samples: list[OdometryMessage],
) -> Rosbag2OdometryMotionStats:
    """Summarize timestamp, path, and finite-difference kinematics."""

    if not samples:
        return Rosbag2OdometryMotionStats(
            topic=topic,
            message_count=0,
            frame_id=None,
            child_frame_id=None,
            first_timestamp_ns=None,
            last_timestamp_ns=None,
            time_span_s=None,
            duplicate_timestamp_count=0,
            position_min_m=None,
            position_max_m=None,
            path_length_m=None,
            linear_speed_p95_mps=None,
            linear_speed_max_mps=None,
            angular_speed_p95_dps=None,
            angular_speed_max_dps=None,
            quality_status="inconclusive",
            quality_reason="odometry stream is empty",
        )

    ordered = sorted(samples, key=lambda sample: sample.timestamp_ns)
    positions = [sample.position for sample in ordered]
    position_min: tuple[float, float, float] = (
        min(position[0] for position in positions),
        min(position[1] for position in positions),
        min(position[2] for position in positions),
    )
    position_max: tuple[float, float, float] = (
        max(position[0] for position in positions),
        max(position[1] for position in positions),
        max(position[2] for position in positions),
    )
    duplicate_count = sum(
        right.timestamp_ns == left.timestamp_ns
        for left, right in pairwise(ordered)
    )
    linear_speeds: list[float] = []
    angular_speeds: list[float] = []
    path_length_m = 0.0
    for left, right in pairwise(ordered):
        dt_s = (right.timestamp_ns - left.timestamp_ns) / 1_000_000_000.0
        translation_m = math.dist(left.position, right.position)
        path_length_m += translation_m
        if dt_s <= 0.0:
            continue
        linear_speeds.append(translation_m / dt_s)
        dot = abs(sum(a * b for a, b in zip(
            left.orientation_xyzw, right.orientation_xyzw, strict=True
        )))
        angle_rad = 2.0 * math.acos(min(1.0, dot))
        angular_speeds.append(math.degrees(angle_rad) / dt_s)

    first_timestamp_ns = ordered[0].timestamp_ns
    last_timestamp_ns = ordered[-1].timestamp_ns
    time_span_s = (last_timestamp_ns - first_timestamp_ns) / 1_000_000_000.0
    if not linear_speeds or not angular_speeds:
        quality_status = "inconclusive"
        quality_reason = "fewer than two strictly time-ordered odometry samples"
        linear_p95 = linear_max = angular_p95 = angular_max = None
    else:
        linear_p95 = _percentile(linear_speeds, 95.0)
        linear_max = max(linear_speeds)
        angular_p95 = _percentile(angular_speeds, 95.0)
        angular_max = max(angular_speeds)
        if linear_max > 3.0 or angular_max > 120.0:
            quality_status = "warn"
            quality_reason = (
                "kinematic outlier exceeds default replay gates "
                "(3.0 m/s or 120 deg/s)"
            )
        else:
            quality_status = "pass"
            quality_reason = "finite-difference kinematics are within default replay gates"

    return Rosbag2OdometryMotionStats(
        topic=topic,
        message_count=len(ordered),
        frame_id=ordered[0].frame_id or None,
        child_frame_id=ordered[0].child_frame_id or None,
        first_timestamp_ns=first_timestamp_ns,
        last_timestamp_ns=last_timestamp_ns,
        time_span_s=time_span_s,
        duplicate_timestamp_count=duplicate_count,
        position_min_m=position_min,
        position_max_m=position_max,
        path_length_m=path_length_m,
        linear_speed_p95_mps=linear_p95,
        linear_speed_max_mps=linear_max,
        angular_speed_p95_dps=angular_p95,
        angular_speed_max_dps=angular_max,
        quality_status=quality_status,
        quality_reason=quality_reason,
    )


def _percentile(values: list[float], percentile: float) -> float:
    """Return a linearly interpolated percentile for a non-empty list."""

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _topic_counts(
    path: str | Path,
) -> tuple[dict[str, int], dict[str, Rosbag2Connection]]:
    counts: dict[str, int] = {}
    connections: dict[str, Rosbag2Connection] = {}
    for connection, _timestamp_ns, _data in iter_messages(path):
        if connection.message_type not in _INSPECT_MESSAGE_TYPES:
            continue
        counts[connection.topic] = counts.get(connection.topic, 0) + 1
        connections.setdefault(connection.topic, connection)
    return counts, connections


def _accumulate_pointcloud_bounds(
    message: PointCloud2Message,
    topic: str,
    bounds_min: dict[str, tuple[float, float, float]],
    bounds_max: dict[str, tuple[float, float, float]],
) -> None:
    """Accumulate finite PointCloud2 bounds."""

    _accumulate_xyz_bounds(message.xyz, topic, bounds_min, bounds_max)


def _accumulate_geometry(
    xyz: Any,
    topic: str,
    range_min: dict[str, float],
    range_max: dict[str, float],
    azimuth_samples: dict[str, list[float]],
    elevation_min: dict[str, float],
    elevation_max: dict[str, float],
    distance_bin_counts: dict[str, list[int]],
) -> None:
    """Accumulate finite range and angular-coverage diagnostics."""

    if int(xyz.shape[0]) == 0:
        return
    np_mod = require_numpy(extra_name="rosbag2")
    finite = np_mod.isfinite(xyz).all(axis=1)
    points = xyz[finite]
    if points.shape[0] == 0:
        return
    horizontal = np_mod.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
    ranges = np_mod.sqrt(horizontal**2 + points[:, 2] ** 2)
    current_min = float(ranges.min())
    current_max = float(ranges.max())
    range_min[topic] = min(current_min, range_min.get(topic, current_min))
    range_max[topic] = max(current_max, range_max.get(topic, current_max))
    bins = distance_bin_counts.setdefault(
        topic, [0] * (len(_DEFAULT_DISTANCE_BIN_EDGES_M) - 1)
    )
    for lower_index, lower in enumerate(_DEFAULT_DISTANCE_BIN_EDGES_M[:-1]):
        upper = _DEFAULT_DISTANCE_BIN_EDGES_M[lower_index + 1]
        in_bin = (ranges >= lower) & (
            (ranges < upper) | ((lower_index == len(bins) - 1) & (ranges == upper))
        )
        bins[lower_index] += int(in_bin.sum())

    # Keep inspect output bounded while preserving angular coverage evidence.
    step = max(1, math.ceil(points.shape[0] / 4096))
    azimuths = np_mod.degrees(np_mod.arctan2(points[::step, 1], points[::step, 0]))
    samples = azimuth_samples.setdefault(topic, [])
    samples.extend(float(value) % 360.0 for value in azimuths)
    if len(samples) > 8192:
        del samples[8192:]
    elevation = np_mod.degrees(np_mod.arctan2(points[:, 2], horizontal))
    elevation_min[topic] = min(
        float(elevation.min()), elevation_min.get(topic, float(elevation.min()))
    )
    elevation_max[topic] = max(
        float(elevation.max()), elevation_max.get(topic, float(elevation.max()))
    )


def _azimuth_fov_deg(values: list[float]) -> float | None:
    """Return circular azimuth coverage in degrees."""

    if not values:
        return None
    if len(values) == 1:
        return 0.0
    ordered = sorted(values)
    largest_gap = max(
        [right - left for left, right in pairwise(ordered)]
        + [ordered[0] + 360.0 - ordered[-1]]
    )
    return max(0.0, min(360.0, 360.0 - largest_gap))


def _fov_span_deg(lower: float | None, upper: float | None) -> float | None:
    """Return linear elevation coverage in degrees."""

    if lower is None or upper is None:
        return None
    return max(0.0, upper - lower)


def _accumulate_livox_point_time(
    message: LivoxCustomMessage,
    topic: str,
    available: dict[str, bool],
    references: dict[str, str],
    minimums_s: dict[str, float],
    maximums_s: dict[str, float],
    reference_first_ns: dict[str, int],
    reference_last_ns: dict[str, int],
) -> None:
    """Accumulate sampled Livox timebase/offset-time audit statistics."""

    offsets = message.offset_time_ns
    if offsets is None or int(offsets.shape[0]) == 0:
        available.setdefault(topic, False)
        return
    np_mod = require_numpy(extra_name="rosbag2")
    finite = offsets[np_mod.isfinite(offsets)]
    if finite.shape[0] == 0:
        available.setdefault(topic, False)
        return
    available[topic] = True
    references[topic] = "timebase"
    minimum = float(finite.min()) / 1_000_000_000.0
    maximum = float(finite.max()) / 1_000_000_000.0
    minimums_s[topic] = min(minimums_s.get(topic, minimum), minimum)
    maximums_s[topic] = max(maximums_s.get(topic, maximum), maximum)
    reference_ns = message.point_time_reference_ns
    reference_first_ns[topic] = min(
        reference_first_ns.get(topic, reference_ns), reference_ns
    )
    reference_last_ns[topic] = max(
        reference_last_ns.get(topic, reference_ns), reference_ns
    )


def _accumulate_xyz_bounds(
    xyz: Any,
    topic: str,
    bounds_min: dict[str, tuple[float, float, float]],
    bounds_max: dict[str, tuple[float, float, float]],
) -> None:
    """Accumulate finite xyz bounds for any normalized LiDAR message."""

    if int(xyz.shape[0]) == 0:
        return
    np_mod = require_numpy(extra_name="rosbag2")
    finite = np_mod.isfinite(xyz).all(axis=1)
    finite_xyz = xyz[finite]
    if finite_xyz.shape[0] == 0:
        return
    mins = finite_xyz.min(axis=0)
    maxs = finite_xyz.max(axis=0)
    frame_min = (float(mins[0]), float(mins[1]), float(mins[2]))
    frame_max = (float(maxs[0]), float(maxs[1]), float(maxs[2]))
    existing_min = bounds_min.get(topic)
    existing_max = bounds_max.get(topic)
    bounds_min[topic] = frame_min if existing_min is None else _elementwise_min(
        existing_min, frame_min
    )
    bounds_max[topic] = frame_max if existing_max is None else _elementwise_max(
        existing_max, frame_max
    )


def _elementwise_min(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (min(left[0], right[0]), min(left[1], right[1]), min(left[2], right[2]))


def _elementwise_max(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (max(left[0], right[0]), max(left[1], right[1]), max(left[2], right[2]))
