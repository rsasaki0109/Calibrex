"""The coarse clock-offset scan of the rotation estimators ``calibrex check`` runs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from calibrex.core.clock_offset_scan import ClockOffsetScanRecord
from calibrex.solvers.gnss_lever_arm_solver import OdometryWindow
from calibrex.solvers.imu_lidar_rotation_solver import GyroSeries, RotationOptions, rate_intervals
from calibrex.solvers.rate_offset_scan import RATE_SCAN_BOUND_S, RateOffsetScan, scan_rate_offset
from calibrex.solvers.trajectory_hand_eye_solver import ReferenceTrajectory, SensorMotion

FloatArray: TypeAlias = NDArray[np.float64]


def scan_gyro_offset(
    gyro: GyroSeries,
    windows: Sequence[OdometryWindow],
    options: RotationOptions,
    estimate: FloatArray | None,
) -> ClockOffsetScanRecord | None:
    """Scan the offset between scan odometry (or tracked images) and a gyro.

    ``estimate`` is the estimator's rotation ``R_sensor_imu``. ``None`` when too little of
    the recording is covered a scan bound either way.
    """

    wide = replace(options, estimate_time_offset=True, time_offset_bound_s=RATE_SCAN_BOUND_S)
    intervals = rate_intervals(windows, gyro, wide)
    if not len(intervals):
        return None

    def mean_gyro(start: FloatArray, end: FloatArray) -> FloatArray:
        mean = (gyro.integral_at(end) - gyro.integral_at(start)) / (end - start)[:, None]
        return np.asarray(mean, dtype=np.float64)

    scan = scan_rate_offset(
        intervals.start_s,
        intervals.end_s,
        intervals.lidar_rate_rps,
        mean_gyro,
        search_bound_s=options.time_offset_bound_s,
    )
    return _record(scan, estimate, options.time_offset_bound_s)


def scan_trajectory_offset(
    reference: ReferenceTrajectory,
    motions: Sequence[SensorMotion],
    search_bound_s: float,
    estimate: FloatArray | None,
) -> ClockOffsetScanRecord | None:
    """Scan the offset between a sensor's motions and a reference trajectory.

    Only the shortest motions are used: they show quick turns best. ``estimate`` is the
    estimator's rotation ``R_reference_sensor``.
    """

    if not motions:
        return None
    shortest = min(item.end_s - item.start_s for item in motions)
    epoch = float(reference.times_s[0])
    reference = reference.rebased(epoch)
    used = [
        item
        for item in motions
        if item.end_s - item.start_s <= 1.5 * shortest
        and reference.continuous(
            item.start_s - epoch - RATE_SCAN_BOUND_S, item.end_s - epoch + RATE_SCAN_BOUND_S
        )
    ]
    if not used:
        return None
    start = np.array([item.start_s for item in used]) - epoch
    end = np.array([item.end_s for item in used]) - epoch
    turns = Rotation.from_matrix(np.stack([item.motion[:3, :3] for item in used]))

    def reference_rates(first: FloatArray, last: FloatArray) -> FloatArray:
        before = Rotation.from_matrix(reference.poses_at(first)[:, :3, :3])
        after = Rotation.from_matrix(reference.poses_at(last)[:, :3, :3])
        rates = (before.inv() * after).as_rotvec() / (last - first)[:, None]
        return np.asarray(rates, dtype=np.float64)

    scan = scan_rate_offset(
        start,
        end,
        turns.as_rotvec() / (end - start)[:, None],
        reference_rates,
        search_bound_s=search_bound_s,
    )
    return _record(scan, None if estimate is None else estimate.T, search_bound_s)


def _record(
    scan: RateOffsetScan | None, estimate: FloatArray | None, search_bound_s: float
) -> ClockOffsetScanRecord | None:
    if scan is None:
        return None
    angle = None
    if estimate is not None:
        angle = math.degrees(Rotation.from_matrix(estimate.T @ scan.rotation).magnitude())
    return ClockOffsetScanRecord(
        time_offset_s=scan.time_offset_s,
        margin=scan.margin,
        rival_offset_s=scan.rival_offset_s,
        rival_rotation_deg=scan.rival_rotation_deg,
        estimate_rotation_deg=angle,
        search_bound_s=search_bound_s,
    )
