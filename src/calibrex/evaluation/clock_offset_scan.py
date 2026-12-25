"""The coarse clock-offset scan of the rotation estimators ``calibrex check`` runs."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from calibrex.core.clock_offset_scan import ClockOffsetScanRecord
from calibrex.solvers.gnss_lever_arm_solver import OdometryWindow
from calibrex.solvers.imu_lidar_rotation_solver import GyroSeries, RotationOptions, rate_intervals
from calibrex.solvers.rate_offset_scan import (
    RATE_SCAN_BOUND_S,
    RATE_SCAN_MIN_MARGIN,
    RateOffsetScan,
    scan_rate_offset,
)
from calibrex.solvers.trajectory_hand_eye_solver import ReferenceTrajectory, SensorMotion

FloatArray: TypeAlias = NDArray[np.float64]


FAR_SCAN_BOUND_S = 5.0
"""How far a second, coarser scan looks for an offset that the first cannot reach."""
FAR_SCAN_STEP_S = 0.02
MIN_EXPLAINED_SHARE = 0.5
"""A far offset that explains less of the motion than this is not taken: on real recordings
the true offset explained 0.62 or more, and a wrong one taken for it 0.44 or less."""
CORRECTED_MIN_EXPLAINED_SHARE = 0.6
"""The same limit once the sweeps were corrected with the gyro at the offset in question. That
lends the odometry some of the gyro's own motion, so a wrong offset gains too: on a walking
robot to 0.45 at most, against 0.69 or more for most right ones."""
SAME_OFFSET_S = 0.05


@dataclass(frozen=True)
class OffsetScan:
    """A scan's record before the estimate is known, and the mounting it found."""

    record: ClockOffsetScanRecord
    rotation: FloatArray

    @property
    def centre_s(self) -> float:
        """Where the estimator should search: zero unless the scan is sure of a far offset."""

        return self.record.search_centre_s or 0.0

    def against(self, estimate: FloatArray | None) -> ClockOffsetScanRecord:
        """The record with the angle to ``estimate`` (the same rotation as the scan's)."""

        if estimate is None:
            return self.record
        angle = Rotation.from_matrix(estimate.T @ self.rotation).magnitude()
        return self.record.model_copy(update={"estimate_rotation_deg": math.degrees(angle)})


def scan_is_sure(record: ClockOffsetScanRecord) -> bool:
    """Whether the scan tells its best offset from another one, and from one out of reach."""

    return (
        record.margin >= RATE_SCAN_MIN_MARGIN
        and not scan_out_of_reach(record)
        and not scan_explains_little(record)
    )


def scan_out_of_reach(record: ClockOffsetScanRecord) -> bool:
    """Whether the rates agree best at the scan's last offset or further out."""

    return abs(record.time_offset_s) >= RATE_SCAN_BOUND_S - 1e-6


def scan_explains_little(record: ClockOffsetScanRecord) -> bool:
    """Whether a far offset leaves most of the motion unexplained: the true one may be elsewhere."""

    return (
        _is_far(record)
        and record.explained_share is not None
        and record.explained_share < MIN_EXPLAINED_SHARE
    )


def scan_stopped_by_share(record: ClockOffsetScanRecord) -> bool:
    """Whether the share alone keeps the scan from being sure: better odometry may settle it."""

    return (
        record.margin >= RATE_SCAN_MIN_MARGIN
        and not scan_out_of_reach(record)
        and scan_explains_little(record)
    )


def corrected_scan_confirms(first: ClockOffsetScanRecord, corrected: ClockOffsetScanRecord) -> bool:
    """Whether a scan on sweeps corrected at ``first``'s offset is sure of that same offset."""

    return (
        scan_is_sure(corrected)
        and corrected.explained_share is not None
        and corrected.explained_share >= CORRECTED_MIN_EXPLAINED_SHARE
        and abs(corrected.time_offset_s - first.time_offset_s) <= SAME_OFFSET_S
    )


def _is_far(record: ClockOffsetScanRecord) -> bool:
    # An offset in the inner half of the usual search is reached from zero, as always.
    return abs(record.time_offset_s) > 0.5 * record.search_bound_s + 1e-6


def scan_gyro_offset(
    gyro: GyroSeries,
    windows: Sequence[OdometryWindow],
    options: RotationOptions,
) -> OffsetScan | None:
    """Scan the offset between scan odometry (or tracked images) and a gyro.

    The rotation is ``R_sensor_imu``. ``None`` when too little of the recording is covered a
    scan bound either way.
    """

    def mean_gyro(start: FloatArray, end: FloatArray) -> FloatArray:
        mean = (gyro.integral_at(end) - gyro.integral_at(start)) / (end - start)[:, None]
        return np.asarray(mean, dtype=np.float64)

    def scan(bound_s: float, step_s: float) -> RateOffsetScan | None:
        wide = replace(options, estimate_time_offset=True, time_offset_bound_s=bound_s)
        intervals = rate_intervals(windows, gyro, wide)
        if not len(intervals):
            return None
        return scan_rate_offset(
            intervals.start_s,
            intervals.end_s,
            intervals.lidar_rate_rps,
            mean_gyro,
            search_bound_s=options.time_offset_bound_s,
            scan_bound_s=bound_s,
            step_s=step_s,
        )

    return _scan(scan, options.time_offset_bound_s)


def scan_trajectory_offset(
    reference: ReferenceTrajectory,
    motions: Sequence[SensorMotion],
    search_bound_s: float,
) -> OffsetScan | None:
    """Scan the offset between a sensor's motions and a reference trajectory.

    Only the shortest motions are used: they show quick turns best. The rotation is
    ``R_reference_sensor``.
    """

    if not motions:
        return None
    shortest = min(item.end_s - item.start_s for item in motions)
    epoch = float(reference.times_s[0])
    reference = reference.rebased(epoch)
    short = [item for item in motions if item.end_s - item.start_s <= 1.5 * shortest]

    def reference_rates(first: FloatArray, last: FloatArray) -> FloatArray:
        before = Rotation.from_matrix(reference.poses_at(first)[:, :3, :3])
        after = Rotation.from_matrix(reference.poses_at(last)[:, :3, :3])
        rates = (before.inv() * after).as_rotvec() / (last - first)[:, None]
        return np.asarray(rates, dtype=np.float64)

    def scan(bound_s: float, step_s: float) -> RateOffsetScan | None:
        used = [
            item
            for item in short
            if reference.continuous(item.start_s - epoch - bound_s, item.end_s - epoch + bound_s)
        ]
        if not used:
            return None
        start = np.array([item.start_s for item in used]) - epoch
        end = np.array([item.end_s for item in used]) - epoch
        turns = Rotation.from_matrix(np.stack([item.motion[:3, :3] for item in used]))
        return scan_rate_offset(
            start,
            end,
            turns.as_rotvec() / (end - start)[:, None],
            reference_rates,
            search_bound_s=search_bound_s,
            scan_bound_s=bound_s,
            step_s=step_s,
        )

    found = _scan(scan, search_bound_s)
    return None if found is None else replace(found, rotation=found.rotation.T)


def _scan(
    scan: Callable[[float, float], RateOffsetScan | None], search_bound_s: float
) -> OffsetScan | None:
    near = scan(RATE_SCAN_BOUND_S, 0.01)
    if near is None:
        return None
    # A motion that nearly repeats fits well at a wrong offset, so look further out too. This
    # needs more of the recording on either side: a short one goes without.
    far = scan(FAR_SCAN_BOUND_S, FAR_SCAN_STEP_S)
    best = far if far is not None and abs(far.time_offset_s) > RATE_SCAN_BOUND_S else near
    record = ClockOffsetScanRecord(
        time_offset_s=best.time_offset_s,
        margin=best.margin,
        rival_offset_s=best.rival_offset_s,
        rival_rotation_deg=best.rival_rotation_deg,
        explained_share=best.explained,
        search_bound_s=search_bound_s,
    )
    if scan_is_sure(record) and _is_far(record):
        record = record.model_copy(update={"search_centre_s": best.time_offset_s})
    return OffsetScan(record, best.rotation)
