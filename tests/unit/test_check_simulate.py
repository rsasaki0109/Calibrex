"""The browser calibration simulator: injected errors are caught, and weak data is not judged."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from jsonschema import validate as validate_json_schema

from calibrex.check.demo import rig_candidates, synthetic_rig
from calibrex.check.simulate import (
    SIMULATION_SCHEMA,
    SimulationSettings,
    deployed_rotation,
    simulate_request_json,
)
from calibrex.core.calibration_check import CalibrationCheckArtifact

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((REPO_ROOT / "tools/schemas/check_simulation.schema.json").read_text())


def _run(**settings: Any) -> dict[str, Any]:
    reply = json.loads(simulate_request_json(json.dumps(settings)))
    assert reply["ok"], reply
    return reply


def _pair(reply: dict[str, Any]) -> dict[str, Any]:
    return next(p for p in reply["artifact"]["pairs"] if p["pair"] == "radar-imu")


def test_default_excitation_keeps_the_demo_rig_unchanged() -> None:
    default = synthetic_rig(duration_s=20.0)
    explicit = synthetic_rig(duration_s=20.0, excitation=1.0)
    np.testing.assert_array_equal(default.imu.gyro_rps, explicit.imu.gyro_rps)
    np.testing.assert_array_equal(default.radar_velocities, explicit.radar_velocities)


def test_a_pure_pitch_error_is_the_demo_turned_candidate() -> None:
    rig = synthetic_rig(duration_s=20.0)
    candidates = rig_candidates(rig, turn_deg=4.0)
    turned = deployed_rotation(candidates["good"], (0.0, 4.0, 0.0))
    assert (turned.inv() * candidates["turned"]).magnitude() < 1e-12


def test_the_true_mounting_passes_and_the_reply_carries_provenance() -> None:
    reply = _run()
    assert _pair(reply)["verdict"] == "pass"
    CalibrationCheckArtifact.model_validate(reply["artifact"])
    simulation = reply["simulation"]
    validate_json_schema(simulation, SCHEMA)
    assert simulation["schema_version"] == SIMULATION_SCHEMA
    assert simulation["injected_error_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    assert "Simulated data" in simulation["note"]
    assert reply["artifact"]["provenance"]


@pytest.mark.parametrize(("axis", "error_deg"), [("roll", 3.0), ("pitch", 4.0), ("yaw", -2.0)])
def test_an_injected_error_fails_its_axis_and_is_measured_close_to_the_truth(
    axis: str, error_deg: float
) -> None:
    reply = _run(**{f"{axis}_error_deg": error_deg})
    pair = _pair(reply)
    assert pair["verdict"] == "fail"
    axes = {a["name"]: a for a in pair["axes"]}
    assert axes[axis]["status"] == "fail"
    # measured within 3 sigma (plus the euler coupling of a few tenths) of the injected error
    assert abs(axes[axis]["candidate_error"] - error_deg) < 3 * axes[axis]["estimate_std"] + 0.3
    for other, value in axes.items():
        if other != axis:
            assert value["status"] == "pass"
    validate_json_schema(reply["simulation"], SCHEMA)
    assert reply["simulation"]["injected_error_angle_deg"] == pytest.approx(abs(error_deg))


@pytest.mark.parametrize(
    "settings",
    [
        {"pitch_error_deg": 4.0, "duration_s": 30.0},  # too few radar windows
        {"pitch_error_deg": 4.0, "excitation": 0.3},  # too little motion to observe rotation
    ],
)
def test_weak_recordings_are_inconclusive_not_pass_or_fail(settings: dict[str, float]) -> None:
    pair = _pair(_run(**settings))
    assert pair["verdict"] == "inconclusive"
    assert pair["reason"]


@pytest.mark.parametrize(
    "request_json",
    [
        json.dumps({"pitch_error_deg": 99}),
        json.dumps({"duration_s": 1}),
        json.dumps({"bag_dir": "/etc"}),
        json.dumps({"noise_mps": float("nan")}),
    ],
)
def test_out_of_range_or_unknown_settings_are_refused(request_json: str) -> None:
    reply = json.loads(simulate_request_json(request_json))
    assert reply["ok"] is False and reply["error"]


def test_settings_defaults_match_the_page() -> None:
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    defaults = SimulationSettings()
    for name in ("roll_error_deg", "pitch_error_deg", "yaw_error_deg", "duration_s"):
        assert f'id="{name}"' in page
    assert f"duration_s: {defaults.duration_s:g}" in page
    assert f"noise_mps: {defaults.noise_mps:g}" in page
    worker = (REPO_ROOT / "docs/app/check-worker.js").read_text(encoding="utf-8")
    assert "from calibrex.check.simulate import simulate_request_json" in worker
    assert '<script src="sim-scene.js"></script>' in page
    assert (REPO_ROOT / "docs/app/sim-scene.js").exists()


def test_the_3d_scene_is_the_rig_s_own_motion() -> None:
    from scipy.spatial.transform import Rotation

    simulation = _run(pitch_error_deg=4.0, noise_mps=0.0)["simulation"]
    scene = simulation["scene"]
    times = np.asarray(scene["times_s"])
    attitude = Rotation.from_quat(scene["imu_quat_xyzw"])
    radar_position = np.asarray(scene["imu_position_m"]) + attitude.apply(
        simulation["truth"]["translation_m"]
    )
    measured = np.asarray(scene["radar_velocity_mps"])
    truth = Rotation.from_quat(simulation["truth"]["rotation_quat_xyzw"])
    deployed = Rotation.from_quat(simulation["deployed"]["rotation_quat_xyzw"])
    world_true = (attitude * truth).apply(measured)
    world_deployed = (attitude * deployed).apply(measured)

    # turned with the true mounting, the radar's velocity is its world position's derivative
    differenced = (radar_position[2:] - radar_position[:-2]) / (times[2:] - times[:-2])[:, None]
    relative = np.linalg.norm(world_true[1:-1] - differenced, axis=1) / np.linalg.norm(
        differenced, axis=1
    )
    assert np.median(relative) < 0.05

    # the arrows' angle never exceeds the injected error and reaches it when motion allows
    cosine = np.sum(world_true * world_deployed, axis=1) / (
        np.linalg.norm(world_true, axis=1) * np.linalg.norm(world_deployed, axis=1)
    )
    gap = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    assert gap.max() <= 4.0 + 1e-6
    assert gap.max() > 3.5
    assert gap.min() < 2.0  # motion along the error axis hides it


def test_the_3d_radar_model_faces_where_the_simulated_radar_sees() -> None:
    # write_rig_bag draws radar points at x = 1..12 m in the radar frame: the model's radome
    # (the teal face) and its field of view must point along +x for the picture to be right.
    demo = (REPO_ROOT / "src/calibrex/check/demo.py").read_text(encoding="utf-8")
    assert "rng.uniform([1.0, -4.0, -2.0], [12.0, 4.0, 2.0], (64, 3))" in demo
    scene = (REPO_ROOT / "docs/app/sim-scene.js").read_text(encoding="utf-8")
    assert 'faces: { "+x": "#0d9488" } },  // housing, radome at +x' in scene
    assert "[[1, a, e], [1, -a, e], [1, -a, -e], [1, a, -e]]" in scene  # FOV corners along +x
