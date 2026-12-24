"""The coarse clock-offset scan beside the rotation estimators of ``calibrex check``."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from calibrex.check.estimators import (
    PAIR_RUN_KEY,
    AxisEstimate,
    CheckSkipError,
    _camera_imu_dependency,
    _without_edge_translations,
    beyond_search_s,
    scan_is_unclear,
    with_offset_scan,
)
from calibrex.core.clock_offset_scan import ClockOffsetScanRecord
from calibrex.evaluation.clock_offset_scan import scan_gyro_offset, scan_trajectory_offset
from calibrex.solvers.gnss_lever_arm_solver import (
    GnssLeverArmSolver,
    GnssTrackModel,
    OdometryWindow,
)
from calibrex.solvers.imu_lidar_rotation_solver import (
    GyroSeries,
    ImuLidarRotationSolver,
    RotationOptions,
    rate_intervals,
)
from calibrex.solvers.trajectory_hand_eye_solver import ReferenceTrajectory, SensorMotion

UNIX_S = 1.7e9
STEP_S = 0.005
TIMES = np.arange(-3.0, 63.0, STEP_S)
MOUNT = Rotation.from_euler("zyx", [1.0, 0.2, 3.0]).as_matrix()  # R_body_lidar, upside down


def rates(kind: str) -> np.ndarray:
    """Body rates: a robot that swings quickly and turns, or a swing that only repeats."""

    phase = 2.0 * np.pi * TIMES
    if kind == "periodic":
        return np.column_stack(
            [0.3 * np.sin(phase / 0.8), 0.3 * np.cos(phase / 0.4), 0.4 * np.sin(phase / 0.8 + 1.0)]
        )
    return np.column_stack(
        [
            0.05 * np.sin(1.3 * phase),
            0.08 * np.sin(1.7 * phase + 0.4),
            0.35 * np.sin(phase / 0.9)
            + 0.15 * np.sin(0.05 * phase)
            + 0.1 * np.sin(0.11 * phase + 2.0),
        ]
    )


def recording(kind: str = "robot") -> tuple[np.ndarray, Slerp, list[OdometryWindow]]:
    body = rates(kind)
    attitude = [Rotation.identity()]
    for step in Rotation.from_rotvec(body[:-1] * STEP_S):
        attitude.append(attitude[-1] * step)
    slerp = Slerp(TIMES, Rotation.concatenate(attitude))
    times = np.arange(0.0, 60.0, 0.1)
    rng = np.random.default_rng(0)
    noise = Rotation.from_rotvec(rng.normal(0.0, math.radians(0.05), (len(times), 3)))
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, :3] = (slerp(times) * Rotation.from_matrix(MOUNT) * noise).as_matrix()
    windows = [
        OdometryWindow(str(k), k, times[k * 100 : k * 100 + 100] + UNIX_S, poses[k * 100 :][:100])
        for k in range(6)
    ]
    return body + rng.normal(0.0, 0.005, body.shape), slerp, windows


def gyro_scan(offset_s: float, kind: str = "robot") -> tuple[ClockOffsetScanRecord, float, str]:
    body, _, windows = recording(kind)
    gyro = GyroSeries(TIMES + UNIX_S + offset_s, body)
    options = RotationOptions()
    fit = ImuLidarRotationSolver().solve(gyro, rate_intervals(windows, gyro, options), options)
    scan = scan_gyro_offset(gyro, windows, options, fit.rotation)
    assert scan is not None
    return scan, fit.time_offset_s, fit.dof("time_offset").status


@pytest.mark.parametrize("offset_s", [-0.8, -0.5, 0.25, 0.8])
def test_the_scan_finds_an_offset_the_gyro_fit_cannot_reach(offset_s: float) -> None:
    scan, _, _ = gyro_scan(offset_s)
    assert scan.time_offset_s == pytest.approx(offset_s, abs=0.011)
    assert beyond_search_s(scan) == scan.time_offset_s


def test_the_fit_alone_calls_a_far_offset_estimated() -> None:
    """Regression: at -800 ms the fit reads +97 ms, "estimated", with the LiDAR upside down."""

    scan, fitted, status = gyro_scan(-0.8)
    assert status == "estimated" and 0.05 < fitted < 0.0999
    assert scan.estimate_rotation_deg is not None and scan.estimate_rotation_deg > 90.0


@pytest.mark.parametrize("offset_s", [-0.08, 0.0, 0.05])
def test_an_offset_inside_the_search_raises_no_alarm(offset_s: float) -> None:
    scan, fitted, _ = gyro_scan(offset_s)
    assert fitted == pytest.approx(offset_s, abs=0.003)
    assert beyond_search_s(scan) is None and not scan_is_unclear(scan)
    assert scan.estimate_rotation_deg is not None and scan.estimate_rotation_deg < 1.0


def test_a_motion_that_only_repeats_is_unclear() -> None:
    assert scan_is_unclear(gyro_scan(0.0, "periodic")[0])


@pytest.mark.parametrize("offset_s", [-0.6, 0.1, 0.4])
def test_the_scan_against_a_reference_trajectory(offset_s: float) -> None:
    _, slerp, windows = recording()
    times = np.arange(-2.5, 62.5, 0.02)
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, :3] = slerp(times).as_matrix()
    motions = [
        SensorMotion(
            f"{w.window_id}-{i}-{step}",
            w.block,
            float(w.times_s[i]),
            float(w.times_s[i + step]),
            np.linalg.inv(w.poses[i]) @ w.poses[i + step],
        )
        for w in windows
        for step in (5, 20)
        for i in range(0, 80, step)
    ]
    reference = ReferenceTrajectory(times + UNIX_S + offset_s, poses)
    scan = scan_trajectory_offset(reference, motions, 0.2, MOUNT)
    assert scan is not None
    assert scan.time_offset_s == pytest.approx(offset_s, abs=0.021)
    assert (beyond_search_s(scan) is not None) == (abs(offset_s) > 0.2)
    assert scan.estimate_rotation_deg is not None and scan.estimate_rotation_deg < 1.0


def record(**changes: float) -> ClockOffsetScanRecord:
    values = {
        "time_offset_s": 0.5,
        "margin": 9.0,
        "rival_offset_s": 0.1,
        "rival_rotation_deg": 30.0,
        "estimate_rotation_deg": 30.0,
        "search_bound_s": 0.1,
    }
    return ClockOffsetScanRecord(**{**values, **changes})


@pytest.mark.parametrize(
    ("scan", "judged"),
    [
        (None, {"yaw", "x"}),
        (record(time_offset_s=0.02), {"yaw", "x"}),
        (record(), set()),
        (record(estimate_rotation_deg=0.2), {"yaw"}),
        (record(margin=1.0), set()),
        (record(margin=1.0, rival_rotation_deg=0.2), {"yaw"}),
    ],
)
def test_only_axes_the_offset_moves_are_left_unjudged(
    scan: ClockOffsetScanRecord | None, judged: set[str]
) -> None:
    axes = [
        AxisEstimate(
            name="yaw", unit="deg", candidate_error=0.1, std=0.05, estimated=True, floor=0.5
        ),
        AxisEstimate(
            name="x", unit="m", candidate_error=0.01, std=0.01, estimated=True, floor=0.05
        ),
    ]
    out = with_offset_scan(axes, scan)
    assert {item.name for item in out if item.estimated} == judged
    assert all(item.unchecked_code == "unobservable" for item in out if not item.estimated)


def test_a_gnss_offset_at_the_edge_of_the_search_does_not_crash() -> None:
    """Regression: the std's difference step looked up odometry past the end of a window."""

    _, _, windows = recording()
    times = np.arange(-2.4, 62.4, 0.2)
    ramp = np.column_stack([5.0 * times, np.sin(0.4 * times), np.zeros_like(times)])

    def place(at: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(at, times, column) for column in ramp.T])

    moved = []
    for window in windows:
        poses = window.poses.copy()
        poses[:, :3, 3] = place(window.times_s - UNIX_S)
        moved.append(OdometryWindow(window.window_id, window.block, window.times_s, poses))
    # an epoch 50 us inside the first usable one: less than the 100 us step
    track = GnssTrackModel(times + UNIX_S + 0.60005, ramp, np.full(len(times), 0.01))
    result = GnssLeverArmSolver().solve(track, moved)
    assert result.time_offset_s == pytest.approx(0.2, abs=1e-3)


def test_a_pair_built_on_an_untrusted_offset_is_skipped() -> None:
    artifact = SimpleNamespace(rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0], offset_scan=record())
    run = SimpleNamespace(
        artifacts=[SimpleNamespace(role="rotation", artifact=artifact)],
        solved=True,
        policy_status="pass",
        estimates=(),
    )
    memo = {(PAIR_RUN_KEY, "camera-imu", ("cam", "imu")): run}
    ctx = SimpleNamespace(
        controls=SimpleNamespace(memo=memo), pair=SimpleNamespace(frames=["cam", "imu"])
    )
    with pytest.raises(CheckSkipError, match="clock offset lies outside the search"):
        _camera_imu_dependency(ctx)
    artifact.offset_scan = record(time_offset_s=0.02)
    assert _camera_imu_dependency(ctx)[1] is artifact


def test_translations_at_the_edge_of_the_offset_search_are_unjudged() -> None:
    axes = [
        AxisEstimate(name="yaw", unit="deg", candidate_error=0.1, std=0.05, estimated=True),
        AxisEstimate(name="x", unit="m", candidate_error=0.01, std=0.01, estimated=True),
    ]
    assert _without_edge_translations(axes, 0.12, 0.2) == axes
    yaw, x = _without_edge_translations(axes, -0.2, 0.2)
    assert yaw.estimated and not x.estimated and x.unchecked_code == "unobservable"
