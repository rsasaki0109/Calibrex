"""What ``--plan`` can tell about a pair that a run would skip for its data.

A sensor can be too slow, no GNSS fix accurate enough, or the recording too short. The
estimators check this themselves, but only once they run. A plan reads the first messages of the
topic, so it can say so within seconds instead of promising minutes of work.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from calibrex.check.motion_summary import read_gyro
from calibrex.core.calibration_check import CheckPairRecord
from calibrex.core.exceptions import DatasetError
from calibrex.data.ros_cdr import decode_ros2_navsatfix
from calibrex.data.ros_messages import NavSatFixMessage
from calibrex.data.rosbag2 import (
    NAVSATFIX_TYPE,
    iter_topic_messages,
    recording_duration_s,
    require_cdr_connection,
)

PROBE_S = 5.0
"""Seconds of the IMU stream read to tell its rate."""
GNSS_PROBE_S = 30.0
"""Seconds of GNSS fixes read at most; fixes can become accurate later in a recording."""
WOULD_SKIP = "a run would skip it: "
"""Starts the reason of a ``planned`` pair that a run would skip."""
MAY_SKIP = "a run may skip it: "
"""The same for what the start of a longer recording suggests; the pair keeps its run time."""
MAY_NOT_JUDGE = "a run may not judge it: "
"""For a pair that runs but is likely to end inconclusive; it keeps its run time too."""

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


def _too_short(pair: str, recording_s: float | None) -> str | None:
    """A recording that cannot fill the windows ``camera-imu`` needs without a tracking loss.

    Not certain: a loss starts a new window, so a short recording can still give enough of them.
    """

    if pair not in {"camera-imu", "camera-focal"} or recording_s is None:
        return None
    from calibrex.evaluation.camera_imu_rotation import MIN_WINDOWS, TRACKING_RATE_HZ
    from calibrex.evaluation.visual_rotation import VisualRotationOptions

    options = VisualRotationOptions()
    window_s = options.window_duration_s
    needed_s = (MIN_WINDOWS - 1) * window_s + options.min_window_frames / TRACKING_RATE_HZ
    if recording_s >= needed_s:
        return None
    subject = "camera-imu" if pair == "camera-imu" else "camera-focal reuses camera-imu, which"
    return (
        f"{MAY_NOT_JUDGE}the recording is {recording_s:.0f} s long, and {subject} needs "
        f"{MIN_WINDOWS} windows of {window_s:g} s (at least about {needed_s:.0f} s)"
    )


def _gnss_unusable(bag: Path, topics: SensorTopics) -> str | None:
    """Why ``gnss-lidar`` finds no track, read until two fixes are usable or the probe ends."""

    from calibrex.data.navsatfix_track import track_from_navsatfix

    for topic in topics.get("gnss", ()):
        fixes: list[NavSatFixMessage] = []
        attempt = 2
        whole = True
        try:
            for connection, timestamp_ns, payload in iter_topic_messages(bag, topic):
                if connection.message_type != NAVSATFIX_TYPE:
                    break
                require_cdr_connection(connection)
                fix = decode_ros2_navsatfix(topic, timestamp_ns, payload)
                if fixes and (fix.timestamp_ns - fixes[0].timestamp_ns) * 1e-9 > GNSS_PROBE_S:
                    whole = False
                    break
                fixes.append(fix)
                if len(fixes) == attempt:
                    attempt *= 2
                    if _track_problem(track_from_navsatfix, topic, fixes) is None:
                        return None
        except DatasetError:
            return None
        if not fixes:
            continue
        problem = _track_problem(track_from_navsatfix, topic, fixes)
        if problem is None:
            return None
        if whole:
            return f"{WOULD_SKIP}{problem}"
        return f"{MAY_SKIP}in the first {GNSS_PROBE_S:g} s, {problem}"
    return None


def _track_problem(
    build: Callable[..., object], topic: str, fixes: Sequence[NavSatFixMessage]
) -> str | None:
    try:
        build(fixes, topic=topic)
    except ValueError as error:
        return str(error)
    return None


def _composed_from_skipped(
    record: CheckPairRecord, noted: Sequence[CheckPairRecord]
) -> CheckPairRecord:
    """``gnss-imu`` is computed from ``gnss-lidar`` and ``imu-lidar`` of the same run."""

    if record.pair != "gnss-imu" or record.status != "planned":
        return record
    for name, frame in zip(("gnss-lidar", "imu-lidar"), record.frames, strict=True):
        inputs = [p for p in noted if p.pair == name and p.status == "planned"]
        inputs = [p for p in inputs if p.frames[0] == frame]
        if inputs and all(would_skip(p) for p in inputs):
            reason = f"{WOULD_SKIP}it is computed from {name}, which would be skipped"
            return record.model_copy(update={"reason": reason})
    return record


def note_skips(
    bag: Path,
    pairs: Sequence[CheckPairRecord],
    sensor_topics: Callable[[CheckPairRecord], SensorTopics],
) -> list[CheckPairRecord]:
    """``pairs`` with a reason on each planned pair that a run would skip or may not judge."""

    recording_s = recording_duration_s(bag)
    gnss: dict[tuple[str, ...], str | None] = {}
    noted: list[CheckPairRecord] = []
    for record in pairs:
        reason = None
        if record.status == "planned":
            topics = sensor_topics(record)
            if record.pair == "gnss-lidar":
                key = tuple(topics.get("gnss", ()))
                if key not in gnss:
                    gnss[key] = _gnss_unusable(bag, topics)
                reason = gnss[key]
            else:
                reason = _too_slow(bag, record.pair, topics) or _too_short(record.pair, recording_s)
        noted.append(record if reason is None else record.model_copy(update={"reason": reason}))
    return [_composed_from_skipped(record, noted) for record in noted]


def would_skip(pair: CheckPairRecord) -> bool:
    return pair.status == "planned" and (pair.reason or "").startswith(WOULD_SKIP)
