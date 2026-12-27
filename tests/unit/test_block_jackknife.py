"""camera-imu's std: leave-one-out over half windows, pooled over the rotation axes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from tests.unit.test_imu_lidar_rotation import TRUE_ROTATION, synthetic

from calibrex.evaluation.camera_imu_rotation import default_camera_evaluation_options
from calibrex.evaluation.imu_lidar_rotation import (
    ImuLidarRunOptions,
    _block_labels,
    evaluate_imu_lidar_rotation,
)
from calibrex.solvers.imu_lidar_rotation_solver import RotationOptions, rate_intervals

AXES = ("roll", "pitch", "yaw")
CAMERA = default_camera_evaluation_options()


def test_blocks_split_every_window_and_never_join_two() -> None:
    gyro, windows = synthetic(planar=False)
    intervals = rate_intervals(windows, gyro, RotationOptions())
    labels = _block_labels(intervals, 5.0)

    for label in np.unique(labels):
        members = labels == label
        assert len(np.unique(intervals.window_ids[members])) == 1
        span = intervals.end_s[members].max() - intervals.start_s[members].min()
        assert 3.0 < span < 7.0
    assert len(np.unique(labels)) == 2 * len(np.unique(intervals.window_ids))


def test_three_windows_are_enough_for_a_jackknife() -> None:
    gyro, windows = synthetic(planar=False, seed=3)
    windows = windows[:3]
    whole = evaluate_imu_lidar_rotation(gyro, windows, replace(CAMERA, jackknife_block_s=None))
    blocks = evaluate_imu_lidar_rotation(gyro, windows, CAMERA)

    assert whole.jackknife_fits == 0  # two training windows
    assert blocks.jackknife_fits == 4
    assert all(record.std_jackknife is not None for record in blocks.records)


def test_pooling_scales_every_rotation_axis_by_one_factor() -> None:
    gyro, windows = synthetic(planar=False, seed=3)
    alone = evaluate_imu_lidar_rotation(
        gyro, windows, replace(CAMERA, jackknife_pooled_rotation=False)
    )
    pooled = evaluate_imu_lidar_rotation(gyro, windows, CAMERA)

    assert alone.result.rotation is not None and pooled.result.rotation is not None
    assert np.array_equal(alone.result.rotation, pooled.result.rotation)
    records = [r for r in pooled.records if r.name in AXES]
    ratios = [(r.std_jackknife or 0.0) / r.std_analytic for r in records]
    factor = max(1.0, float(np.sqrt(np.mean(np.square(ratios)))))
    for before, after in zip(alone.records, pooled.records, strict=True):
        if after.name in AXES:
            expected = max(factor * after.std_analytic, after.std_jackknife or 0.0)
            assert after.std_reported == pytest.approx(expected)
            assert after.std_reported >= before.std_reported
        else:
            assert after == before


def test_imu_lidar_keeps_whole_windows() -> None:
    gyro, windows = synthetic(planar=False, seed=3)
    result = evaluate_imu_lidar_rotation(gyro, windows, reference_rotation=TRUE_ROTATION)

    assert ImuLidarRunOptions().jackknife_block_s is None
    assert not ImuLidarRunOptions().jackknife_pooled_rotation
    for record in result.records:
        assert record.std_reported == max(record.std_analytic, record.std_jackknife or 0.0)
