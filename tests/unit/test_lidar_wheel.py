from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrex.cli.main import main
from calibrex.core.lidar_wheel_odometry import load_lidar_wheel_odometry
from calibrex.core.validation import validate_file
from calibrex.solvers.lidar_wheel_solver import (
    CHECK_MIN_SPEED_MPS,
    YAW_SCAN_MIN_MARGIN,
    IntervalMeanWheelOptions,
    LidarWheelOptions,
    WheelOdometry,
    parse_wheel_csv,
    solve_lidar_wheel,
    wheel_std,
    yaw_rate_scan,
    yaw_rate_time_offset,
)
from calibrex.solvers.vehicle_frame_solver import motions_from_poses

TRUE_R_VS = Rotation.from_euler("xyz", [-0.8, 0.5, -0.3], degrees=True).as_matrix()
LEVER = np.array([1.2, 0.0, 1.5])
SCALE = 1.03  # true speed = SCALE x wheel speed (tyre radius error)
OFFSET = 0.035  # t_wheel = t_lidar + OFFSET


def speed(time: np.ndarray) -> np.ndarray:
    return 8.0 + 2.0 * np.sin(0.05 * time) + 1.5 * np.sin(0.7 * time)


def yaw_rate(time: np.ndarray) -> np.ndarray:
    return 0.15 * np.sin(0.2 * time) + 0.05 * np.sin(1.1 * time)


def robot_speed(time: np.ndarray) -> np.ndarray:
    return 1.2 + 0.3 * np.sin(0.05 * time) + 0.2 * np.sin(0.7 * time)


def drive(
    seed: int = 0, r_vs: np.ndarray = TRUE_R_VS, speed=speed
) -> tuple[np.ndarray, list[np.ndarray], WheelOdometry]:
    rng = np.random.default_rng(seed)
    fine = np.arange(0.0, 120.0, 0.001)
    heading = np.concatenate(
        [[0.0], np.cumsum(0.5 * (yaw_rate(fine[1:]) + yaw_rate(fine[:-1])) * 0.001)]
    )
    vx = speed(fine) * np.cos(heading)
    vy = speed(fine) * np.sin(heading)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * 0.001)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) * 0.001)])
    times = np.arange(0.0, 120.0, 0.1)
    index = np.round(times / 0.001).astype(int)
    poses = []
    for k, i in enumerate(index):
        vehicle = np.eye(4)
        vehicle[:3, :3] = Rotation.from_euler(
            "ZYX", [heading[i], 0.002 * np.sin(3.0 * times[k]), 0.003 * np.sin(2.3 * times[k])]
        ).as_matrix()
        vehicle[:3, 3] = [x[i], y[i], 0.0]
        sensor = np.eye(4)
        sensor[:3, :3] = r_vs
        sensor[:3, 3] = LEVER
        noise = np.eye(4)
        noise[:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.0003, 3)).as_matrix()
        noise[:3, 3] = rng.normal(0, 0.005, 3)
        poses.append(vehicle @ sensor @ noise)
    wheel_times = np.arange(-1.0, 121.0, 0.02)
    wheel = WheelOdometry(
        wheel_times,
        speed(wheel_times - OFFSET) / SCALE + rng.normal(0, 0.02, len(wheel_times)),
        yaw_rate(wheel_times - OFFSET) + rng.normal(0, 0.002, len(wheel_times)),
    )
    return times, poses, wheel


def test_recovers_rotation_scale_offset_and_lever() -> None:
    times, poses, wheel = drive()
    result = solve_lidar_wheel(motions_from_poses(times, poses), wheel)

    assert result.rotation is not None
    error = np.degrees(np.abs(Rotation.from_matrix(result.rotation @ TRUE_R_VS.T).as_rotvec()))
    assert error.max() < 0.05
    assert result.speed_scale == pytest.approx(SCALE, abs=0.002)
    assert result.time_offset_s == pytest.approx(OFFSET, abs=0.005)
    assert result.lever_m == pytest.approx(LEVER[0], abs=0.1)
    assert np.all(np.isfinite(wheel_std(result)))


def test_the_clock_offset_is_solved_with_unix_stamps() -> None:
    """A recording's stamps are ~1e9 s, which cannot resolve the solver's difference step.

    With them the offset stayed on the 2 ms scan that starts the fit, with a zero std.
    """

    times, poses, wheel = drive()
    options = IntervalMeanWheelOptions()
    near_zero = solve_lidar_wheel(motions_from_poses(times, poses), wheel, options=options)
    epoch = 1_328_000_000.0
    stamped = solve_lidar_wheel(
        motions_from_poses(times + epoch, poses),
        WheelOdometry(wheel.times_s + epoch, wheel.speed_mps, wheel.yaw_rate_rps),
        options=options,
    )

    assert near_zero.time_offset_s is not None
    assert stamped.time_offset_s == pytest.approx(near_zero.time_offset_s, abs=2e-5)
    assert abs(stamped.time_offset_s / 0.002 - round(stamped.time_offset_s / 0.002)) > 1e-3
    np.testing.assert_allclose(wheel_std(stamped), wheel_std(near_zero), rtol=0.02)
    assert wheel_std(stamped)[5] > 1e-5


def test_an_upside_down_lidar_on_a_slow_robot() -> None:
    """NCLT's Segway: the LiDAR mounted upside down, driving at about 1.2 m/s.

    The LiDAR's motion gives the turning axis but not which way is up; the wheel yaw rate
    decides it, so the sensor's own z pointing down does not turn the answer by 180 deg.
    """

    upside_down = TRUE_R_VS @ np.diag([1.0, -1.0, -1.0])
    times, poses, wheel = drive(r_vs=upside_down, speed=robot_speed)
    options = LidarWheelOptions(min_speed_mps=CHECK_MIN_SPEED_MPS)
    result = solve_lidar_wheel(motions_from_poses(times, poses), wheel, options=options)

    assert result.rotation is not None
    error = Rotation.from_matrix(result.rotation @ upside_down.T).magnitude()
    assert np.degrees(error) < 0.2
    assert result.speed_scale == pytest.approx(SCALE, abs=0.01)
    assert result.time_offset_s == pytest.approx(OFFSET, abs=0.02)


def test_an_offset_beyond_the_search_stops_at_its_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the coarse scan's last step overshot the bound and the fit refused it."""

    monkeypatch.setattr(sys.modules[__name__], "OFFSET", 0.6)
    times, poses, wheel = drive()
    result = solve_lidar_wheel(motions_from_poses(times, poses), wheel)

    assert result.time_offset_s == pytest.approx(LidarWheelOptions().time_offset_bound_s, abs=1e-6)


def noisy_wheels(offset_s: float, rate_hz: float, seed: int) -> WheelOdometry:
    """Wheel odometry with 0.02 rad/s of yaw-rate noise, sampled at ``rate_hz``."""

    rng = np.random.default_rng(seed)
    times = np.arange(-1.0, 121.0, 1.0 / rate_hz) + rng.uniform(0.0, 1.0 / rate_hz)
    return WheelOdometry(
        times,
        speed(times - offset_s) / SCALE + rng.normal(0, 0.04, len(times)),
        yaw_rate(times - offset_s) + rng.normal(0, 0.02, len(times)),
    )


def test_the_interval_mean_is_the_mean_of_the_interpolated_signal() -> None:
    wheel = noisy_wheels(0.0, 7.0, 0)
    start = np.array([-3.0, -1.05, 0.31, 5.0, 118.0, 125.0])
    end = start + np.array([0.5, 0.4, 0.01, 2.0, 6.0, 0.3])
    means = wheel.mean_over(start, end)
    for index, (first, last) in enumerate(zip(start, end, strict=True)):
        dense = np.linspace(first, last, 200_001)
        for mean, values in zip(means, wheel.at(dense), strict=True):
            assert mean[index] == pytest.approx(np.trapezoid(values, dense) / (last - first))


@pytest.mark.parametrize("rate_hz", [10.0, 50.0])
def test_the_interval_mean_keeps_wheel_noise_from_drawing_the_offset(rate_hz: float) -> None:
    """Interpolated wheel noise is smallest halfway between samples, which drew the offset there."""

    times, poses, _ = drive()
    motions = motions_from_poses(times, poses)
    errors: dict[bool, list[float]] = {False: [], True: []}
    for seed in range(3):
        wheel = noisy_wheels(0.25, rate_hz, seed)
        for mean, found in errors.items():
            options = IntervalMeanWheelOptions() if mean else LidarWheelOptions()
            offset = solve_lidar_wheel(motions, wheel, options).time_offset_s
            assert offset is not None
            found.append(abs(offset - 0.25))
    assert max(errors[True]) < 0.02
    assert max(errors[True]) < 0.5 * max(errors[False])


def test_an_offset_just_beyond_the_search_reaches_its_edge() -> None:
    """Regression: 315 ms stopped short of the 300 ms edge, and so read as an estimate."""

    times, poses, _ = drive()
    options = IntervalMeanWheelOptions()
    for seed in range(3):
        result = solve_lidar_wheel(
            motions_from_poses(times, poses), noisy_wheels(0.33, 50.0, seed), options
        )
        assert result.time_offset_s == pytest.approx(options.time_offset_bound_s, abs=1e-6)


@pytest.mark.parametrize("offset_s", [-0.7, -0.4, 0.0, 0.25, 0.4, 0.7])
def test_the_wide_yaw_scan_finds_offsets_the_fit_cannot_reach(offset_s: float) -> None:
    times, poses, _ = drive()
    motions = motions_from_poses(times, poses)
    for seed in range(2):
        found = yaw_rate_time_offset(motions, noisy_wheels(offset_s, 50.0, seed))
        assert found == pytest.approx(offset_s, abs=0.03)
    assert yaw_rate_time_offset(motions[:5], noisy_wheels(offset_s, 50.0, 0)) is None


def test_the_yaw_scan_says_how_sure_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """A regular swing repeats every 0.8 s, so another offset fits as well; real turns tell."""

    times, poses, _ = drive()
    clear = yaw_rate_scan(motions_from_poses(times, poses), noisy_wheels(0.1, 50.0, 0))
    assert clear is not None
    assert min(clear.offset_margin, clear.up_margin) > 5.0

    def swing(time: np.ndarray) -> np.ndarray:
        return 0.3 * np.sin(2.0 * np.pi * time / 0.8)

    monkeypatch.setattr(sys.modules[__name__], "yaw_rate", swing)
    times, poses, _ = drive()
    unclear = yaw_rate_scan(motions_from_poses(times, poses), noisy_wheels(0.1, 50.0, 0))
    assert unclear is not None
    assert max(unclear.offset_margin, unclear.up_margin) < YAW_SCAN_MIN_MARGIN

    # without turns there is nothing to compare: no scan, and no false alarm from noise
    monkeypatch.setattr(sys.modules[__name__], "yaw_rate", np.zeros_like)
    times, poses, _ = drive()
    wheel_times = np.arange(-1.0, 121.0, 0.02)
    straight = WheelOdometry(wheel_times, speed(wheel_times), np.zeros_like(wheel_times))
    assert yaw_rate_scan(motions_from_poses(times, poses), straight) is None


def swinging_yaw_rate(time: np.ndarray) -> np.ndarray:
    return 0.3 * np.sin(2.0 * np.pi * time / 0.9) + 0.1 * np.sin(1.1 * time)


def test_a_clock_offset_does_not_turn_the_lidar_upside_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NCLT's Segway swings quickly: at 230 ms the wheels agreed better with a flipped LiDAR."""

    monkeypatch.setattr(sys.modules[__name__], "yaw_rate", swinging_yaw_rate)
    monkeypatch.setattr(sys.modules[__name__], "OFFSET", 0.28)
    times, poses, wheel = drive()
    motions = motions_from_poses(times, poses)

    flipped = solve_lidar_wheel(motions, wheel, LidarWheelOptions()).rotation
    assert flipped is not None  # the frozen benchmarks keep the old choice
    assert np.degrees(Rotation.from_matrix(flipped @ TRUE_R_VS.T).magnitude()) > 170.0

    result = solve_lidar_wheel(motions, wheel, IntervalMeanWheelOptions())
    assert result.rotation is not None
    assert np.degrees(Rotation.from_matrix(result.rotation @ TRUE_R_VS.T).magnitude()) < 0.5
    assert result.time_offset_s == pytest.approx(0.28, abs=0.01)


def test_parse_wheel_csv_accepts_headers_and_sorts() -> None:
    wheel = parse_wheel_csv("t,v,w\n2, 5.0, 0.1\n1, 4.0, 0.0\n")
    assert wheel.times_s.tolist() == [1.0, 2.0]
    assert wheel.at(np.array([1.5]))[0][0] == pytest.approx(4.5)
    with pytest.raises(ValueError):
        parse_wheel_csv("t,v,w\n1,2,3\n")


def test_trajectory_cli_estimates_scale_and_offset(tmp_path: Path) -> None:
    times, poses, wheel = drive(seed=1)
    trajectory = tmp_path / "lidar.tum"
    rows = []
    for time, pose in zip(times, poses, strict=True):
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
        rows.append(" ".join(f"{value:.9f}" for value in [time, *pose[:3, 3], *quat]))
    trajectory.write_text("\n".join(rows), encoding="utf-8")
    wheel_csv = tmp_path / "wheel.csv"
    wheel_csv.write_text(
        "t,speed,yaw_rate\n"
        + "\n".join(
            f"{t:.4f},{v:.6f},{w:.6f}"
            for t, v, w in zip(wheel.times_s, wheel.speed_mps, wheel.yaw_rate_rps, strict=True)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out.yaml"

    exit_code = main(
        ["lidar-wheel", "trajectory", "--trajectory", str(trajectory), "--wheel", str(wheel_csv),
         "--output", str(output)]
    )  # fmt: skip

    assert exit_code == 0
    assert validate_file(output).kind == "lidar-wheel-odometry"
    artifact = load_lidar_wheel_odometry(output)
    records = {item.name: item for item in artifact.parameters}
    assert records["speed_scale"].status == "estimated"
    assert artifact.speed_scale == pytest.approx(SCALE, abs=0.003)
    assert artifact.time_offset_s == pytest.approx(OFFSET, abs=0.005)
    # The mild synthetic dynamics constrain the clock offset only weakly, so its
    # 20 ms control need not be detected; the policy then says so (warn).
    assert records["time_offset"].known_bad_control is not None
    if not records["time_offset"].known_bad_control.detected:
        assert artifact.policy_status in {"warn", "inconclusive"}
