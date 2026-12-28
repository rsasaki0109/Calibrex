"""``--plan`` names the pairs a run would skip for their data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.unit.check_fixtures import (
    CLOUD_TYPE,
    IMU_TYPE,
    NAVSAT_TYPE,
    TF_TYPE,
    _write_sqlite_bag,
    default_tf,
    encode_navsatfix,
    encode_tf_message,
    header_payload,
    write_check_bag,
)

from calibrex.check import build_calibration_check, format_check_table, plan_skips
from calibrex.check.run_estimates import format_run_estimates
from calibrex.cli.main import main


def _stub_rates(monkeypatch: pytest.MonkeyPatch, imu_hz: float, camera_hz: float) -> None:
    times = list(np.arange(0.0, 5.0, 1.0 / imu_hz))
    monkeypatch.setattr(plan_skips, "read_gyro", lambda *a, **k: (times, np.zeros((len(times), 3))))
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
    reasons = {p.pair: p.reason for p in plan.pairs if plan_skips.would_skip(p)}
    assert set(reasons) == {"imu-lidar", "camera-imu", "camera-focal", "gnss-imu"}
    assert "computed from imu-lidar" in str(reasons["gnss-imu"])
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
    assert not any(plan_skips.would_skip(p) for p in plan.pairs)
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


def _gnss_bag(path: Path, stds_m: list[float], step_s: float = 1.0) -> Path:
    """A bag with a LiDAR topic and one fix per entry of ``stds_m``, ``step_s`` apart."""

    messages = [("/tf_static", 1, encode_tf_message(default_tf()))]
    messages += [("/lidar_front/points", 2, header_payload("lidar_front"))]
    messages += [("/imu", 3, header_payload("imu_link"))]
    for index, std in enumerate(stds_m):
        when = int((1.0 + index * step_s) * 1e9)
        fix = encode_navsatfix(
            frame_id="gnss_link",
            secs=when // 10**9,
            nsecs=when % 10**9,
            covariance=(std**2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
        messages.append(("/gnss/fix", when, fix))
    topics = [("/tf_static", TF_TYPE), ("/lidar_front/points", CLOUD_TYPE)]
    topics += [("/imu", IMU_TYPE), ("/gnss/fix", NAVSAT_TYPE)]
    _write_sqlite_bag(path, topics=topics, messages=messages)
    return path


def _gnss_reasons(bag: Path) -> tuple[str | None, str | None]:
    pairs = {p.pair: p for p in build_calibration_check(bag).pairs}
    assert pairs["gnss-lidar"].status == pairs["gnss-imu"].status == "planned"
    return pairs["gnss-lidar"].reason, pairs["gnss-imu"].reason


def test_a_recording_without_an_accurate_fix_is_named_with_what_is_computed_from_it(
    tmp_path: Path,
) -> None:
    lidar, imu = _gnss_reasons(_gnss_bag(tmp_path / "bag.db3", [2.0] * 9 + [0.02]))
    assert lidar is not None and lidar.startswith(plan_skips.WOULD_SKIP)
    assert "fewer than two usable GNSS fixes of 10 (no fix 0, std over 0.15 m 9" in lidar
    assert imu == f"{plan_skips.WOULD_SKIP}it is computed from gnss-lidar, which would be skipped"


def test_accurate_fixes_get_no_note_even_when_they_come_late(tmp_path: Path) -> None:
    assert _gnss_reasons(_gnss_bag(tmp_path / "good.db3", [0.02] * 5)) == (None, None)
    assert _gnss_reasons(_gnss_bag(tmp_path / "late.db3", [2.0] * 9 + [0.02] * 2)) == (None, None)


def test_the_start_of_a_longer_recording_only_says_may(tmp_path: Path) -> None:
    bag = _gnss_bag(tmp_path / "bag.db3", [2.0] * 40 + [0.02] * 20)
    lidar, imu = _gnss_reasons(bag)
    assert lidar is not None and lidar.startswith(f"{plan_skips.MAY_SKIP}in the first 30 s, ")
    assert imu is None
    plan = build_calibration_check(bag)
    assert "gnss-lidar" in "\n".join(format_run_estimates(plan, recording_s=60.0))


@pytest.mark.parametrize(("seconds", "noted"), [(15.0, True), (23.0, False), (None, False)])
def test_a_recording_too_short_for_the_camera_windows_is_named_but_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float | None, noted: bool
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    _stub_rates(monkeypatch, imu_hz=100.0, camera_hz=10.0)
    monkeypatch.setattr(plan_skips, "recording_duration_s", lambda bag: seconds)
    plan = build_calibration_check(bag)
    reasons = {p.pair: p.reason for p in plan.pairs if p.status == "planned" and p.reason}
    assert set(reasons) == ({"camera-imu", "camera-focal"} if noted else set())
    if noted:
        assert reasons["camera-imu"] == (
            f"{plan_skips.MAY_NOT_JUDGE}the recording is 15 s long, and camera-imu needs "
            "3 windows of 10 s (at least about 22 s)"
        )
        assert "camera-focal reuses camera-imu" in str(reasons["camera-focal"])
        assert "camera-imu" in "\n".join(format_run_estimates(plan, recording_s=15.0))
