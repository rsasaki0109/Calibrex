"""How far an IMU has to be read when only the start of the other sensor is analysed."""

from __future__ import annotations

import math
from pathlib import Path

from calibrex.core.exceptions import DatasetError
from calibrex.data import ros_cdr
from calibrex.data.rosbag2 import iter_topic_messages, require_cdr_connection

IMU_READ_MARGIN_S = 10.0
"""Seconds of IMU read beyond the analysed span of the other sensor.

The estimators look for clock offsets of up to 5 s
(:data:`calibrex.evaluation.clock_offset_scan.FAR_SCAN_BOUND_S`), so no estimate uses later
samples. Post hoc on spent recordings, a margin of 5 or 10 s gave the results of reading the
whole IMU, bit for bit, for imu-lidar, camera-imu, camera-focal and radar-imu.
"""
_END_STEP_S = 10.0  # sensors that start together share an end, and so one read of the IMU
_LATE_SAMPLES = 100  # this many in a row past the end stop the reading; a stray stamp does not
_FIRST_STAMPS: dict[tuple[object, ...], float | None] = {}
_FIRST_STAMPS_KEPT = 32


def bag_files_key(root: Path) -> tuple[object, ...]:
    """The bag's files by name, size and modification time."""

    files = sorted(item for item in root.iterdir() if item.is_file()) if root.is_dir() else [root]
    return (
        str(root.resolve()),
        *((item.name, item.stat().st_size, item.stat().st_mtime_ns) for item in files),
    )


def imu_read_end_s(bag: str | Path, sensor_topic: str, max_seconds: float | None) -> float | None:
    """The time after which an analysis of ``sensor_topic``'s first seconds uses no IMU sample.

    ``None``, to read the whole IMU, without a limit or when the topic's first stamp cannot be
    read here.
    """

    if max_seconds is None:
        return None
    try:
        key = (*bag_files_key(Path(bag)), sensor_topic)
        if key not in _FIRST_STAMPS:
            _FIRST_STAMPS[key] = _first_stamp_s(bag, sensor_topic)
            while len(_FIRST_STAMPS) > _FIRST_STAMPS_KEPT:
                _FIRST_STAMPS.pop(next(iter(_FIRST_STAMPS)))
        first_s = _FIRST_STAMPS[key]
    except (DatasetError, OSError, ValueError):
        return None
    if first_s is None:
        return None
    return math.ceil((first_s + max_seconds + IMU_READ_MARGIN_S) / _END_STEP_S) * _END_STEP_S


def _first_stamp_s(bag: str | Path, topic: str) -> float | None:
    for connection, timestamp_ns, payload in iter_topic_messages(bag, topic, limit=1):
        require_cdr_connection(connection)
        return ros_cdr.decode_ros2_header_stamp_ns(timestamp_ns, payload) * 1.0e-9
    return None


class ImuReadEnd:
    """Tells a reader when every sample up to ``end_s`` has been read.

    An IMU whose stamps are all past ``end_s`` runs on another clock: it is read whole, as
    without an end.
    """

    def __init__(self, end_s: float | None) -> None:
        self._end_s = math.inf if end_s is None else end_s
        self._reached = False
        self._late = 0

    def passed(self, time_s: float) -> bool:
        """Whether to stop at the sample stamped ``time_s``."""

        if time_s <= self._end_s:
            self._reached = True
            self._late = 0
            return False
        self._late += 1
        return self._reached and self._late >= _LATE_SAMPLES
