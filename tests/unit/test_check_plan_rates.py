"""``--plan`` names the pairs a run would skip because a sensor is too slow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.unit.check_fixtures import default_tf, write_check_bag

from calibrex.check import build_calibration_check, format_check_table, plan_rates
from calibrex.check.run_estimates import format_run_estimates
from calibrex.cli.main import main


def _stub_rates(monkeypatch: pytest.MonkeyPatch, imu_hz: float, camera_hz: float) -> None:
    times = list(np.arange(0.0, 5.0, 1.0 / imu_hz))
    monkeypatch.setattr(plan_rates, "read_gyro", lambda *a, **k: (times, np.zeros((len(times), 3))))
    monkeypatch.setattr(
        "calibrex.evaluation.camera_imu_rotation.camera_frame_interval_s",
        lambda bag, topic: 1.0 / camera_hz,
    )


def test_the_plan_says_which_pairs_are_too_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    _stub_rates(monkeypatch, imu_hz=10.0, camera_hz=2.0)
    plan = build_calibration_check(bag)
    reasons = {p.pair: p.reason for p in plan.pairs if plan_rates.would_skip(p)}
    assert set(reasons) == {"imu-lidar", "camera-imu", "camera-focal"}
    assert "/imu runs at about 10.0 Hz, and imu-lidar needs at least 20 Hz" in str(
        reasons["imu-lidar"]
    )
    assert "/camera/image_raw runs at about 2.0 Hz" in str(reasons["camera-imu"])
    assert "a run would skip it: /imu" in format_check_table(plan)
    times = "\n".join(format_run_estimates(plan, recording_s=60.0))
    assert "camera-lidar" in times
    assert "imu-lidar" not in times and "camera-imu" not in times


def test_a_fast_enough_sensor_gets_no_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    _stub_rates(monkeypatch, imu_hz=100.0, camera_hz=10.0)
    plan = build_calibration_check(bag)
    assert not any(plan_rates.would_skip(p) for p in plan.pairs)
    assert "imu-lidar" in "\n".join(format_run_estimates(plan, recording_s=60.0))


def test_the_estimate_plan_leaves_the_pair_out_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    _stub_rates(monkeypatch, imu_hz=10.0, camera_hz=10.0)
    assert main(["estimate", str(bag), "--plan"]) == 0
    out = capsys.readouterr().out
    assert "a run would skip it: /imu" in out
    would_run = out.split("estimate would run:")[1]
    assert "camera-lidar" in would_run and "imu-lidar" not in would_run
