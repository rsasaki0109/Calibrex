"""What ``--plan`` can tell about a pair that a run would skip for a sensor that is too slow.

The estimators check the rates themselves, but only once they run. A plan reads the first
messages of the topic, so it can say so within seconds instead of promising minutes of work.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from calibrex.check.motion_summary import read_gyro
from calibrex.core.calibration_check import CheckPairRecord

PROBE_S = 5.0
"""Seconds of the IMU stream read to tell its rate."""
WOULD_SKIP = "a run would skip it: "
"""Starts the reason of a ``planned`` pair that a run would skip."""

SensorTopics = Mapping[str, Sequence[str]]


def _imu_interval_s(bag: Path, topic: str) -> float | None:
    gyro = read_gyro(bag, topic, max_duration_s=PROBE_S)
    return None if gyro is None else float(np.median(np.diff(gyro[0])))


def _too_slow(bag: Path, pair: str, topics: SensorTopics) -> str | None:
    from calibrex.solvers.imu_lidar_rotation_solver import MAX_GYRO_GAP_S, RotationOptions

    if pair == "imu-lidar" and topics.get("imu"):
        topic, limit = topics["imu"][0], MAX_GYRO_GAP_S
        interval = _imu_interval_s(bag, topic)
    elif pair in {"camera-imu", "camera-focal"} and topics.get("camera"):
        from calibrex.evaluation.camera_imu_rotation import camera_frame_interval_s

        topic, limit = topics["camera"][0], RotationOptions().max_step_s
        interval = camera_frame_interval_s(bag, topic)
    else:
        return None
    if interval is None or interval <= limit:
        return None
    return (
        f"{WOULD_SKIP}{topic} runs at about {1.0 / interval:.1f} Hz, and {pair} needs at least "
        f"{1.0 / limit:g} Hz"
    )


def note_slow_sensors(
    bag: Path,
    pairs: Sequence[CheckPairRecord],
    sensor_topics: Callable[[CheckPairRecord], SensorTopics],
) -> list[CheckPairRecord]:
    """``pairs`` with a reason on each planned pair whose sensor is too slow for it."""

    noted: list[CheckPairRecord] = []
    for record in pairs:
        reason = (
            _too_slow(bag, record.pair, sensor_topics(record))
            if record.status == "planned"
            else None
        )
        noted.append(record if reason is None else record.model_copy(update={"reason": reason}))
    return noted


def would_skip(pair: CheckPairRecord) -> bool:
    return pair.status == "planned" and (pair.reason or "").startswith(WOULD_SKIP)
