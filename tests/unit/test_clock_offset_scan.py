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
    offset_scan_problem,
    scan_is_unclear,
    time_offset_of,
    with_offset_scan,
)
from calibrex.core.clock_offset_scan import ClockOffsetScanRecord
from calibrex.evaluation.clock_offset_scan import scan_gyro_offset, scan_trajectory_offset
from calibrex.evaluation.imu_lidar_rotation import ImuLidarRunOptions, evaluate_imu_lidar_rotation
from calibrex.evaluation.ins_lidar_hand_eye import InsLidarRunOptions, evaluate_ins_lidar_hand_eye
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
TIMES = np.arange(-7.0, 67.0, STEP_S)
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
    scan = scan_gyro_offset(gyro, windows, options)
    assert scan is not None
    return scan.against(fit.rotation), fit.time_offset_s, fit.dof("time_offset").status


@pytest.mark.parametrize("offset_s", [-0.8, -0.5, 0.25, 0.8])
def test_the_scan_finds_an_offset_the_gyro_fit_cannot_reach(offset_s: float) -> None:
    scan, _, _ = gyro_scan(offset_s)
    assert scan.time_offset_s == pytest.approx(offset_s, abs=0.011)
    assert scan.search_centre_s == scan.time_offset_s


@pytest.mark.parametrize("offset_s", [-0.8, -0.13, -0.1, 0.1, 0.8])
def test_the_fit_around_the_scan_gives_the_offset_and_the_mounting(offset_s: float) -> None:
    body, _, windows = recording()
    gyro = GyroSeries(TIMES + UNIX_S + offset_s, body)
    options = ImuLidarRunOptions(solver=RotationOptions(observable_rotation_std_deg=1.0))
    scan = scan_gyro_offset(gyro, windows, options.solver)
    assert scan is not None
    found = evaluate_imu_lidar_rotation(gyro, windows, options, search_centre_s=scan.centre_s)
    near = evaluate_imu_lidar_rotation(GyroSeries(TIMES + UNIX_S, body), windows, options)
    shift_s = found.result.time_offset_s - near.result.time_offset_s
    assert shift_s == pytest.approx(offset_s, abs=1e-4)
    assert near.result.time_offset_s == pytest.approx(0.0, abs=0.003)
    assert found.policy_status == near.policy_status
    for records in (found.records, found.result.dofs):
        offset = next(item for item in records if item.name == "time_offset")
        assert offset.value == found.result.time_offset_s and offset.status == "estimated"
    assert found.result.rotation is not None and near.result.rotation is not None
    turn = Rotation.from_matrix(found.result.rotation.T @ near.result.rotation).magnitude()
    assert math.degrees(turn) < 0.05
    for ours, theirs in zip(found.records, near.records, strict=True):
        assert ours.std_reported == pytest.approx(theirs.std_reported, rel=0.2)


def test_the_fit_alone_calls_a_far_offset_estimated() -> None:
    """Regression: at -800 ms the fit reads +97 ms, "estimated", with the LiDAR upside down."""

    scan, fitted, status = gyro_scan(-0.8)
    assert status == "estimated" and 0.05 < fitted < 0.0999
    assert scan.estimate_rotation_deg is not None and scan.estimate_rotation_deg > 90.0


@pytest.mark.parametrize("offset_s", [-0.08, 0.0, 0.05])
def test_an_offset_inside_the_search_raises_no_alarm(offset_s: float) -> None:
    scan, fitted, _ = gyro_scan(offset_s)
    assert fitted == pytest.approx(offset_s, abs=0.003)
    assert not scan_is_unclear(scan)
    assert (scan.search_centre_s is None) == (abs(offset_s) <= 0.05)
    assert scan.estimate_rotation_deg is not None and scan.estimate_rotation_deg < 1.0


def test_a_motion_that_only_repeats_is_unclear() -> None:
    scan, _, _ = gyro_scan(0.0, "periodic")
    assert scan_is_unclear(scan) and scan.search_centre_s is None


@pytest.mark.parametrize("offset_s", [-1.3, 1.05, 1.2, 2.0])
def test_an_offset_beyond_the_scan_is_not_taken_for_another(offset_s: float) -> None:
    """Regression: within +/-1 s alone the motion looks like itself at another offset."""

    scan, _, _ = gyro_scan(offset_s)
    assert scan_is_unclear(scan) and scan.search_centre_s is None
    assert scan.time_offset_s == pytest.approx(offset_s, abs=0.021)


@pytest.mark.parametrize("offset_s", [-0.6, 0.1, 0.4])
def test_the_scan_against_a_reference_trajectory(offset_s: float) -> None:
    _, slerp, windows = recording()
    times = np.arange(-6.5, 66.5, 0.02)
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
    scan = scan_trajectory_offset(reference, motions, 0.2)
    assert scan is not None
    assert scan.record.time_offset_s == pytest.approx(offset_s, abs=0.021)
    assert (scan.record.search_centre_s is not None) == (abs(offset_s) > 0.1)
    found = evaluate_ins_lidar_hand_eye(
        reference, motions, InsLidarRunOptions(), search_centre_s=scan.centre_s
    )
    assert found.result.transform is not None
    assert found.result.time_offset_s == pytest.approx(offset_s, abs=0.003)
    near = evaluate_ins_lidar_hand_eye(
        ReferenceTrajectory(times + UNIX_S, poses), motions, InsLidarRunOptions()
    )
    assert near.result.transform is not None
    assert found.policy_status == near.policy_status
    np.testing.assert_allclose(found.result.transform, near.result.transform, atol=1e-3)
    angle = scan.against(found.result.transform[:3, :3]).estimate_rotation_deg
    assert angle is not None and angle < 2.0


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
        (record(), {"yaw", "x"}),
        (record(time_offset_s=1.0), set()),
        (record(explained_share=0.3), set()),
        (record(time_offset_s=0.02, explained_share=0.3), {"yaw", "x"}),
        (record(margin=1.0), set()),
        (record(margin=1.0, rival_rotation_deg=0.2, estimate_rotation_deg=0.2), {"yaw"}),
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


@pytest.mark.parametrize(
    ("scan", "estimate_s", "status", "says"),
    [
        (record(search_centre_s=0.5), 0.503, "estimated", "check the sensors' time sync"),
        (record(search_centre_s=0.5), 0.6, "unobservable", "search around +500 ms"),
        (record(time_offset_s=0.02), 0.021, "estimated", "a note of the pair"),
        (record(margin=1.0), 0.02, "unobservable", "from one of about +100 ms"),
        (record(time_offset_s=-1.0), 0.02, "unobservable", "further than the"),
        (record(explained_share=0.3), 0.02, "unobservable", "unexplained"),
    ],
)
def test_the_clock_offset_says_what_the_scan_found(
    scan: ClockOffsetScanRecord, estimate_s: float, status: str, says: str
) -> None:
    dof = SimpleNamespace(name="time_offset", std_reported=0.001, status="estimated")
    found = time_offset_of([dof], estimate_s, 0.1, "a note of the pair", scan=scan)
    assert found is not None and found.status == status and says in found.note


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
    artifact = SimpleNamespace(
        rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0], offset_scan=record(margin=1.0)
    )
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
    with pytest.raises(CheckSkipError, match="the motions do not tell its clock offset"):
        _camera_imu_dependency(ctx)
    artifact.offset_scan = record()
    assert _camera_imu_dependency(ctx)[1] is artifact
    assert offset_scan_problem(None) is None


def test_translations_at_the_edge_of_the_offset_search_are_unjudged() -> None:
    axes = [
        AxisEstimate(name="yaw", unit="deg", candidate_error=0.1, std=0.05, estimated=True),
        AxisEstimate(name="x", unit="m", candidate_error=0.01, std=0.01, estimated=True),
    ]
    assert _without_edge_translations(axes, 0.12, 0.2) == axes
    yaw, x = _without_edge_translations(axes, -0.2, 0.2)
    assert yaw.estimated and not x.estimated and x.unchecked_code == "unobservable"
