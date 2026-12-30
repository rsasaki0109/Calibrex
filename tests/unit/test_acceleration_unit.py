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
from calibrex.check.runner import CheckRunOptions, build_calibration_check, format_check_table
from calibrex.data import livox_ros2
from calibrex.data.acceleration_unit import (
    UNIT_NOTE,
    AccelerationUnitOption,
    acceleration_unit_problem,
    contradicting_acceleration_unit,
    detected_acceleration_unit,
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


def test_auto_takes_the_unit_that_shows_1_g_and_says_when_it_is_not_the_default() -> None:
    assert detected_acceleration_unit(_samples("mps2", "mps2"), "/imu") == ("mps2", None)
    unit, note = detected_acceleration_unit(_samples("g", "mps2"), "/imu")
    assert unit == "g" and (note or "").startswith(UNIT_NOTE + "detected: /imu")
    unit, note = detected_acceleration_unit(_samples("mps2", "mps2", gravity=False), "/imu")
    assert unit == "mps2" and "assumed: /imu" in (note or "")


def _run(
    monkeypatch: pytest.MonkeyPatch,
    recorded: Unit,
    stated: AccelerationUnitOption,
    *,
    translation: bool = True,
) -> tuple[EstimatorRun, list[str]]:
    lever_arm_runs: list[str] = []

    def lever_arm(*args: Any, **kwargs: Any) -> Any:
        lever_arm_runs.append("ran")
        raise RuntimeError(f"lever-arm pass in {args[1].acceleration_unit}")

    monkeypatch.setattr(
        livox_ros2,
        "load_livox_imu",
        lambda bag, profile, **_kwargs: _samples(recorded, profile.acceleration_unit),
    )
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


@pytest.mark.parametrize("recorded", ["mps2", "g"])
def test_auto_runs_the_lever_arm_in_the_unit_of_the_recording(
    monkeypatch: pytest.MonkeyPatch, recorded: Unit
) -> None:
    with pytest.raises(RuntimeError, match=f"lever-arm pass in {recorded}"):
        _run(monkeypatch, recorded, "auto")


def _demo_in_g(monkeypatch: pytest.MonkeyPatch) -> None:
    """The demo's IMU as a driver that writes g would record it."""

    from calibrex.data import ros2_camera_imu

    load = ros2_camera_imu.load_ros2_imu

    def in_g(
        bag: Any, topic: str, *, acceleration_unit: Unit = "mps2", **options: Any
    ) -> ImuSamples:
        samples = load(bag, topic, acceleration_unit=acceleration_unit, **options)
        return dataclasses.replace(samples, accel_mps2=samples.accel_mps2 / STANDARD_GRAVITY_MPS2)

    monkeypatch.setattr(ros2_camera_imu, "load_ros2_imu", in_g)


def test_radar_imu_in_g_needs_no_option_and_gives_the_result_of_m_per_s2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag, frames = write_demo(tmp_path)

    def check(name: str) -> Any:
        artifact = build_calibration_check(
            bag,
            tf_files=[frames["good"]],
            wired_pairs=frozenset({"radar-imu"}),
            run=CheckRunOptions(evidence_dir=tmp_path / name),
        )
        return artifact, next(p for p in artifact.pairs if p.pair == "radar-imu")

    _, plain = check("plain")
    _demo_in_g(monkeypatch)
    artifact, radar = check("g")
    assert plain.status == radar.status == "pass"
    assert [a.name for a in radar.axes] == [a.name for a in plain.axes]
    for ours, theirs in zip(radar.axes, plain.axes, strict=True):
        assert ours.candidate_error == pytest.approx(theirs.candidate_error, abs=1e-6)
    assert not any("acceleration unit" in note for note in plain.notes)
    text = format_check_table(artifact)
    assert f"radar-imu: {UNIT_NOTE}detected: /imu records acceleration in g" in text
    assert artifact.options is not None and artifact.options.acceleration_unit == "mps2"
