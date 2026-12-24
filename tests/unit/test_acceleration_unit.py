"""An accelerometer whose stated unit contradicts the gravity in its samples."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from tests.unit.test_check_cache import _imu_lidar_context, _rotation_artifact
from tests.unit.test_imu_lidar_rotation import TRUE_ROTATION

from calibrex.check import estimators
from calibrex.check.demo import write_demo
from calibrex.check.estimators import EstimatorRun, RunControls
from calibrex.check.hints import collect_next_steps
from calibrex.check.runner import CheckRunOptions, build_calibration_check
from calibrex.data import livox_ros2
from calibrex.data.acceleration_unit import (
    acceleration_unit_problem,
    contradicting_acceleration_unit,
)
from calibrex.data.livox_ros2 import STANDARD_GRAVITY_MPS2, ImuSamples
from calibrex.evaluation import imu_lidar_rotation as rotation_module
from calibrex.evaluation import imu_lidar_translation as translation_module

Unit = Literal["mps2", "g"]


def _samples(recorded: Unit, stated: Unit, *, gravity: bool = True) -> ImuSamples:
    """A hand-held IMU that records ``recorded``, read as ``stated``."""

    rng = np.random.default_rng(3)
    times = np.arange(0.0, 20.0, 0.005)
    force = rng.normal(0.0, 0.6, (len(times), 3))
    if gravity:
        turn = 0.5 * np.sin(times)
        level = np.c_[np.sin(turn), 0.0 * turn, np.cos(turn)]
        force += STANDARD_GRAVITY_MPS2 * level
    raw = force / (STANDARD_GRAVITY_MPS2 if recorded == "g" else 1.0)
    scale = STANDARD_GRAVITY_MPS2 if stated == "g" else 1.0
    return ImuSamples(times, np.zeros((len(times), 3)), raw * scale)


@pytest.mark.parametrize("stated", ["mps2", "g"])
@pytest.mark.parametrize("recorded", ["mps2", "g"])
def test_only_a_unit_that_gravity_contradicts_is_reported(recorded: Unit, stated: Unit) -> None:
    found = contradicting_acceleration_unit(_samples(recorded, stated), stated)
    assert found == (None if recorded == stated else recorded)


@pytest.mark.parametrize("level", [0.1, 0.65, 1.0, 1.6, 5.0])
def test_gravity_free_acceleration_is_not_taken_for_1_g(level: float) -> None:
    samples = _samples("mps2", "mps2", gravity=False)
    norm = float(np.median(np.linalg.norm(samples.accel_mps2, axis=1)))
    scaled = dataclasses.replace(samples, accel_mps2=samples.accel_mps2 * level / norm)
    assert contradicting_acceleration_unit(scaled, "mps2") is None


def test_missing_samples_say_nothing() -> None:
    nothing = ImuSamples(np.zeros(2), np.zeros((2, 3)), np.full((2, 3), np.nan))
    assert contradicting_acceleration_unit(nothing, "mps2") is None
    assert acceleration_unit_problem(nothing, "mps2", "/imu") is None


def _run(
    monkeypatch: pytest.MonkeyPatch, recorded: Unit, stated: Unit, *, translation: bool = True
) -> tuple[EstimatorRun, list[str]]:
    lever_arm_runs: list[str] = []

    def lever_arm(*args: Any, **kwargs: Any) -> Any:
        lever_arm_runs.append("ran")
        raise RuntimeError("lever-arm pass")

    monkeypatch.setattr(livox_ros2, "load_livox_imu", lambda *a, **k: _samples(recorded, stated))
    monkeypatch.setattr(
        rotation_module,
        "run_livox_imu_lidar_rotation",
        lambda *a, **k: _rotation_artifact(k["reference_rotation"]),
    )
    monkeypatch.setattr(translation_module, "run_livox_imu_lidar_translation", lever_arm)
    monkeypatch.setattr(estimators, "detect_point_time", lambda *a: ("t", "offset_s"))
    truth = np.eye(4)
    truth[:3, :3] = TRUE_ROTATION.T
    ctx = dataclasses.replace(
        _imu_lidar_context(truth, None),
        controls=RunControls(imu_lidar_translation=translation, acceleration_unit=stated),
    )
    return estimators.run_imu_lidar(ctx), lever_arm_runs


@pytest.mark.parametrize(("recorded", "stated"), [("g", "mps2"), ("mps2", "g")])
def test_a_wrong_unit_leaves_the_lever_arm_unjudged_and_the_rotation_judged(
    monkeypatch: pytest.MonkeyPatch, recorded: Unit, stated: Unit
) -> None:
    run, lever_arm_runs = _run(monkeypatch, recorded, stated)
    assert not lever_arm_runs
    lever_arm = [item for item in run.estimates if item.unit == "m"]
    assert [item.name for item in lever_arm] == ["x", "y", "z"]
    for item in lever_arm:
        assert not item.estimated and item.unchecked_code == "no_estimate"
        assert f"--acceleration-unit {recorded}" in (item.unchecked_reason or "")
    assert all(item.estimated for item in run.estimates if item.unit == "deg")

    rotation_only, _ = _run(monkeypatch, recorded, stated, translation=False)
    assert all(item.unit == "deg" for item in rotation_only.estimates)


def test_the_right_unit_runs_the_lever_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="lever-arm pass"):
        _run(monkeypatch, "g", "g")


def test_radar_imu_with_a_wrong_unit_is_inconclusive_and_names_the_option(tmp_path: Path) -> None:
    from calibrex.check import estimate

    bag, frames = write_demo(tmp_path)  # in m/s^2
    artifact = build_calibration_check(
        bag,
        tf_files=[frames["good"]],
        wired_pairs=frozenset({"radar-imu"}),
        run=CheckRunOptions(evidence_dir=tmp_path / "evidence", acceleration_unit="g"),
    )
    radar = next(p for p in artifact.pairs if p.pair == "radar-imu")
    assert radar.status == "inconclusive" and artifact.overall_verdict == "inconclusive"
    assert "/imu records acceleration in m/s^2, not in g" in (radar.reason or "")
    steps = [step for step in collect_next_steps(artifact) if "radar-imu" in step]
    assert steps == [
        "radar-imu: the IMU's acceleration is in the other unit; run again with "
        "--acceleration-unit mps2"
    ]
    assert not any("did not converge" in step for step in collect_next_steps(artifact))

    estimated = estimate.build_bag_estimate(
        bag,
        output_dir=tmp_path / "estimate",
        run=CheckRunOptions(pairs=("radar-imu",), acceleration_unit="g"),
    )
    assert any("--acceleration-unit mps2" in step for step in estimated.next_steps)
    assert not any("did not converge" in step for step in estimated.next_steps)
