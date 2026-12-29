"""The browser calibration simulator: injected errors are caught, and weak data is not judged."""

from __future__ import annotations

import json
import re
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


def _pair_named(reply: dict[str, Any], name: str) -> dict[str, Any]:
    return next(p for p in reply["artifact"]["pairs"] if p["pair"] == name)


def _pair(reply: dict[str, Any]) -> dict[str, Any]:
    return _pair_named(reply, "radar-imu")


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
    assert 'faces: { "+x": "#0d9488" } };  // radome at +x' in scene
    assert "[[1, a, e], [1, -a, e], [1, -a, -e], [1, a, -e]]" in scene  # FOV corners along +x


# ------------------------------------------------------------------ lidar-lidar


def _lidar(**settings: Any) -> dict[str, Any]:
    return _run(pair="lidar-lidar", duration_s=10.0, **settings)


def test_lidar_true_extrinsic_passes_on_all_six_axes() -> None:
    reply = _lidar()
    pair = _pair_named(reply, "lidar-lidar")
    assert pair["verdict"] == "pass"
    assert {a["name"] for a in pair["axes"]} == {"roll", "pitch", "yaw", "x", "y", "z"}
    CalibrationCheckArtifact.model_validate(reply["artifact"])
    validate_json_schema(reply["simulation"], SCHEMA)
    assert reply["simulation"]["scene"]["kind"] == "lidar_clouds"


@pytest.mark.parametrize(
    ("setting", "axis", "value", "unit_tolerance"),
    [
        ("roll_error_deg", "roll", 2.0, 0.1),
        ("yaw_error_deg", "yaw", -1.5, 0.1),
        ("y_error_m", "y", 0.08, 0.005),
        ("z_error_m", "z", -0.07, 0.005),
    ],
)
def test_lidar_injected_error_fails_its_own_axis_and_is_measured(
    setting: str, axis: str, value: float, unit_tolerance: float
) -> None:
    reply = _lidar(**{setting: value})
    pair = _pair_named(reply, "lidar-lidar")
    axes = {a["name"]: a for a in pair["axes"]}
    assert pair["verdict"] == "fail"
    assert axes[axis]["status"] == "fail"
    assert axes[axis]["candidate_error"] == pytest.approx(value, abs=unit_tolerance)
    assert all(a["status"] == "pass" for name, a in axes.items() if name != axis)
    validate_json_schema(reply["simulation"], SCHEMA)


def test_lidar_error_inside_the_tolerance_passes() -> None:
    pair = _pair_named(_lidar(yaw_error_deg=0.3, x_error_m=0.015), "lidar-lidar")
    assert pair["verdict"] == "pass"


def test_lidar_scene_clouds_lie_on_the_room_and_a_wrong_extrinsic_lifts_them_off() -> None:
    from scipy.spatial.transform import Rotation

    from calibrex.check import lidar_rig

    simulation = _lidar(roll_error_deg=5.0, noise_m=0.0)["simulation"]
    scene = simulation["scene"]

    def surface_distance(points: np.ndarray) -> np.ndarray:
        # distance to the nearest face of the room (from inside) or of an obstacle box
        low, high = (np.asarray(c) for c in lidar_rig.ROOM)
        best = np.min(np.minimum(np.abs(points - low), np.abs(points - high)), axis=1)
        for box_low, box_high in lidar_rig.OBSTACLES:
            lo, hi = np.asarray(box_low), np.asarray(box_high)
            outside = np.linalg.norm(np.maximum(0, np.maximum(lo - points, points - hi)), axis=1)
            inside = np.min(np.minimum(np.abs(points - lo), np.abs(points - hi)), axis=1)
            within = np.all((points >= lo) & (points <= hi), axis=1)
            best = np.minimum(best, np.where(within, inside, outside))
        return best

    def placed(transform: dict[str, Any], points: list[list[float]]) -> np.ndarray:
        rotation = Rotation.from_quat(transform["rotation_quat_xyzw"])
        return rotation.apply(points) + transform["translation_m"]

    times = np.asarray(scene["times_s"])
    for keyframe in scene["keyframes"]:
        sample = int(np.argmin(np.abs(times - keyframe["time_s"])))
        pose = Rotation.from_quat(scene["reference_quat_xyzw"][sample])
        origin = np.asarray(scene["reference_position_m"][sample])
        world = pose.apply(keyframe["reference_points_m"]) + origin
        true_target = pose.apply(placed(simulation["truth"], keyframe["target_points_m"])) + origin
        wrong = pose.apply(placed(simulation["deployed"], keyframe["target_points_m"])) + origin
        # within the 1 cm rounding of the scene's coordinates
        assert np.percentile(surface_distance(world), 95) < 0.02
        # on the room's own walls, floor and ceiling, not on their planes beyond it
        low, high = (np.asarray(c) for c in lidar_rig.ROOM)
        for points in (world, true_target):
            assert np.all((points > low - 0.02) & (points < high + 0.02))
        assert np.percentile(surface_distance(true_target), 95) < 0.02
        assert np.median(surface_distance(wrong)) > 0.03  # beyond the truth's 0.02 above


def test_lidar_settings_are_bounded() -> None:
    for request in (
        {"pair": "lidar-lidar", "duration_s": 120},
        {"pair": "lidar-lidar", "noise_m": 0.5},
        {"pair": "camera-imu"},
    ):
        reply = json.loads(simulate_request_json(json.dumps(request)))
        assert reply["ok"] is False and reply["error"]


# --------------------------------------------------- lidar-lidar, solid-state second


def test_solid_state_beams_stay_in_their_cone_and_fill_in_scan_by_scan() -> None:
    from calibrex.check import lidar_rig

    first, second = lidar_rig.solid_state_beams(0), lidar_rig.solid_state_beams(1)
    assert first.shape == (lidar_rig.SOLID_STATE_POINTS, 3)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    off_axis = np.degrees(np.arccos(np.clip(first[:, 0], -1, 1)))
    assert off_axis.max() <= lidar_rig.SOLID_STATE_FOV_DEG / 2 + 1e-9
    assert off_axis.max() > lidar_rig.SOLID_STATE_FOV_DEG / 2 - 1  # the cone is used to its rim
    assert not np.allclose(first, second)  # non-repetitive: each scan lands elsewhere
    with pytest.raises(ValueError):
        lidar_rig.scanner_beams("flash", 0)


def test_solid_state_true_extrinsic_passes_on_every_judged_axis() -> None:
    from calibrex.check import lidar_rig

    reply = _lidar(scanner2="solid-state")
    pair = _pair_named(reply, "lidar-lidar")
    assert pair["verdict"] == "pass"
    assert all(a["status"] == "pass" for a in pair["axes"])
    simulation = reply["simulation"]
    validate_json_schema(simulation, SCHEMA)
    assert simulation["settings"]["scanner2"] == "solid-state"
    assert simulation["scene"]["target_scanner"] == {
        "model": "solid-state",
        "fov_deg": lidar_rig.SOLID_STATE_FOV_DEG,
    }
    assert _lidar()["simulation"]["scene"]["target_scanner"] == {"model": "spinning"}


@pytest.mark.parametrize(
    ("setting", "axis", "value", "unit_tolerance"),
    [
        ("roll_error_deg", "roll", 2.0, 0.1),
        ("y_error_m", "y", 0.08, 0.005),
        ("z_error_m", "z", -0.07, 0.005),
    ],
)
def test_solid_state_injected_error_fails_its_own_axis_and_is_measured(
    setting: str, axis: str, value: float, unit_tolerance: float
) -> None:
    reply = _lidar(scanner2="solid-state", **{setting: value})
    pair = _pair_named(reply, "lidar-lidar")
    axes = {a["name"]: a for a in pair["axes"]}
    assert pair["verdict"] == "fail"
    assert axes[axis]["status"] == "fail"
    assert axes[axis]["candidate_error"] == pytest.approx(value, abs=unit_tolerance)
    assert all(a["status"] == "pass" for name, a in axes.items() if name != axis)
    validate_json_schema(reply["simulation"], SCHEMA)


def test_solid_state_pitch_needs_a_longer_recording_to_be_judged() -> None:
    # 10 s train on one 10 s block: the solid-state cone's map-window shift in pitch is
    # over the 0.1 deg observability bound, so pitch is left unjudged, not guessed
    pair = _pair_named(_lidar(scanner2="solid-state", pitch_error_deg=1.5), "lidar-lidar")
    assert [a["name"] for a in pair["unchecked_axes"]] == ["pitch"]
    assert pair["unchecked_axes"][0]["reason_code"] == "unobservable"
    # 40 s trains on three blocks: pitch is judged, and the error fails it
    reply = _run(pair="lidar-lidar", duration_s=40.0, scanner2="solid-state", pitch_error_deg=1.5)
    axes = {a["name"]: a for a in _pair_named(reply, "lidar-lidar")["axes"]}
    assert axes["pitch"]["status"] == "fail"
    assert axes["pitch"]["candidate_error"] == pytest.approx(1.5, abs=0.1)
    assert all(a["status"] == "pass" for name, a in axes.items() if name != "pitch")


def test_the_scanner_choice_is_refused_off_the_lidar_pair_or_unknown() -> None:
    for request in (
        {"pair": "lidar-lidar", "scanner2": "flash"},
        {"pair": "radar-imu", "scanner2": "solid-state"},
        {"pair": "camera-lidar", "scanner2": "solid-state"},
    ):
        reply = json.loads(simulate_request_json(json.dumps(request)))
        assert reply["ok"] is False and reply["error"]


def test_the_page_offers_the_second_lidar_s_scanner() -> None:
    from calibrex.check import lidar_rig

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    values = re.findall(r'<input type="radio" name="scanner2" value="([\w-]+)"', page)
    assert tuple(values) == lidar_rig.SCANNERS
    (fov,) = re.findall(r"const SOLID_STATE_FOV_DEG = ([.\d]+);", page)
    assert float(fov) == lidar_rig.SOLID_STATE_FOV_DEG
    # the choice rides in settings, links and the runs table, and only for lidar-lidar
    assert 'if (pair === "lidar-lidar") { out.scanner2 = scanner2(); out.place = place();' in page
    assert "out.sweep_s = scanTime(); out.deskew = deskew(); }" in page
    assert 'setScanner(params.get("scanner2"));' in page
    assert "setScanner(run.simulation.settings.scanner2);" in page


# ------------------------------------------------------- lidar-lidar, in a corridor


def _corridor(**settings: Any) -> dict[str, Any]:
    return _lidar(place="corridor", **settings)


def test_the_corridor_s_clouds_lie_on_its_walls_and_its_ends_are_out_of_range() -> None:
    from calibrex.check import lidar_rig

    rig = lidar_rig.synthetic_lidar_rig(duration_s=2.0, noise_m=0.0, place="corridor")
    attitude, position = lidar_rig.rig_pose(rig.times_s, rig.excitation, "corridor")
    low, high = (np.asarray(c) for c in lidar_rig.CORRIDOR)
    for index in range(len(rig.times_s)):
        world = attitude[index].apply(rig.reference_points[index]) + position[index]
        assert np.all((world > low - 1e-3) & (world < high + 1e-3))
        # nothing comes back from the end walls: no point lies on x = 0 or x = 80 m
        assert np.min(np.minimum(world[:, 0] - low[0], high[0] - world[:, 0])) > 1.0
    with pytest.raises(ValueError):
        lidar_rig.place_boxes("hall")


def test_the_corridor_leaves_x_unjudged_and_judges_the_rest() -> None:
    reply = _corridor()
    pair = _pair_named(reply, "lidar-lidar")
    simulation = reply["simulation"]
    validate_json_schema(simulation, SCHEMA)
    assert simulation["settings"]["place"] == "corridor"
    assert simulation["scene"]["room"] == [[0.0, 0.0, 0.0], [80.0, 2.4, 3.0]]
    assert pair["verdict"] == "pass"
    assert {a["name"] for a in pair["axes"]} == {"roll", "pitch", "yaw", "y", "z"}
    (x,) = pair["unchecked_axes"]
    assert x["name"] == "x" and x["reason_code"] == "unobservable"
    assert x["std"] > 0.02  # above the 2 cm observability bound, not a 1 mm guess


def test_in_the_corridor_an_x_error_is_not_judged_but_others_still_fail() -> None:
    pair = _pair_named(_corridor(x_error_m=0.1), "lidar-lidar")
    assert pair["verdict"] == "pass"  # over the judged axes only
    assert [a["name"] for a in pair["unchecked_axes"]] == ["x"]
    for setting, axis, value in (("y_error_m", "y", 0.08), ("yaw_error_deg", "yaw", 2.0)):
        pair = _pair_named(_corridor(**{setting: value}), "lidar-lidar")
        axes = {a["name"]: a for a in pair["axes"]}
        assert pair["verdict"] == "fail"
        assert axes[axis]["status"] == "fail"
        assert all(a["status"] == "pass" for name, a in axes.items() if name != axis)


def test_the_room_still_judges_all_six_axes_with_the_window_sensitivity() -> None:
    pair = _pair_named(_lidar(), "lidar-lidar")
    assert not pair.get("unchecked_axes")
    assert all(
        a["tolerance"] == pytest.approx(0.5 if a["unit"] == "deg" else 0.03) for a in pair["axes"]
    )  # the floors, not 3 x the std, still bind


def test_the_place_is_refused_off_the_lidar_pair_or_unknown() -> None:
    for request in (
        {"pair": "lidar-lidar", "place": "hall"},
        {"pair": "radar-imu", "place": "corridor"},
        {"pair": "camera-lidar", "place": "corridor"},
    ):
        reply = json.loads(simulate_request_json(json.dumps(request)))
        assert reply["ok"] is False and reply["error"]


def test_the_page_offers_the_place_and_grades_an_error_it_cannot_see() -> None:
    from calibrex.check import lidar_rig

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    values = re.findall(r'<input type="radio" name="place" value="([\w-]+)"', page)
    assert tuple(values) == lidar_rig.PLACES
    assert "out.place = place();" in page
    assert 'setPlace(params.get("place"));' in page
    assert "setPlace(run.simulation.settings.place);" in page
    # a pass with the error on an unjudged axis is neither "right" nor "missed"
    assert 'unseen.length ? "unseen" : "passed"' in page
    assert "Not judged on this recording" in page


def test_the_page_says_how_many_axes_a_verdict_covers() -> None:
    from calibrex.check import simulate

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    # the axes a pair sets out to judge are the page's error sliders, and Python refuses an
    # error on the others, so camera-lidar's translation is "by design", not a missing axis
    fields = dict(re.findall(r'"([\w-]+)": \{\n(?:(?!fields:).)*?fields: \[([^\]]+)\]', page, re.S))
    assert set(fields) == set(simulate.PAIRS)
    for pair, names in fields.items():
        assert ("x_error_m" in names) == (pair not in simulate._ROTATION_ONLY)
        assert all(f"{axis}_error_deg" in names for axis in ("roll", "pitch", "yaw"))
    assert "coverage.missing.includes(a.name)" in page
    # the badge and every verdict table carry the share
    assert page.count("verdictText(") >= 5
    assert ".verdict-badge.pass.partial" in page


def test_radar_imu_estimates_a_clock_offset_and_still_judges_the_mounting() -> None:
    reply = _run(pitch_error_deg=4.0, offset_s=0.05)
    item = _pair(reply)
    assert item["verdict"] == "fail"
    assert {a["name"]: a["status"] for a in item["axes"]}["pitch"] == "fail"
    assert item["time_offset"]["status"] == "estimated"
    assert abs(item["time_offset"]["estimate_s"] - 0.05) < 0.006
    assert reply["simulation"]["truth"]["time_offset_s"] == 0.05


def test_radar_imu_does_not_claim_a_clock_offset_beyond_its_search() -> None:
    reply = _run(offset_s=0.12)
    item = _pair(reply)
    assert item["verdict"] == "pass"  # the mounting axes stay right, with wider tolerances
    assert item["time_offset"]["status"] == "unobservable"
    assert "edge of its +/-100 ms search" in item["time_offset"]["note"]
    assert "edge of its +/-100 ms search" in reply["text"]


def test_a_clock_offset_costs_lidar_lidar_an_axis_and_hides_an_error_on_it() -> None:
    # the pair's axes trust the stamps: on 40 s, 50 ms leaves yaw unjudged, so a 2 deg yaw
    # error goes unseen (the pass must not claim yaw); the offset itself is reported
    reply = _run(pair="lidar-lidar", duration_s=40.0, yaw_error_deg=2.0, offset_s=0.05)
    item = _pair_named(reply, "lidar-lidar")
    assert item["verdict"] == "pass" and item["coverage"] == "partial"
    assert "yaw" in [a["name"] for a in item["unchecked_axes"]]
    assert all(a["status"] == "pass" for a in item["axes"])
    assert item["time_offset"]["status"] == "estimated"
    assert abs(item["time_offset"]["estimate_s"] - 0.05) < 0.01
    assert reply["simulation"]["truth"]["time_offset_s"] == 0.05


def test_on_a_short_recording_a_clock_offset_passes_for_a_mounting_error() -> None:
    # 10 s of the rig turning mostly one way: 100 ms of offset reads as a steady yaw error
    # on a correct mounting. The verdict trusts the stamps; the note names the clock instead.
    def yaw(offset_s: float, stamps: str) -> dict[str, Any]:
        reply = _run(pair="lidar-lidar", duration_s=10.0, offset_s=offset_s)
        item = _pair_named(reply, "lidar-lidar")
        assert item["time_offset"]["status"] == "estimated"
        assert abs(item["time_offset"]["estimate_s"] - offset_s) < 0.02
        found = re.search(rf"ms {stamps},.* the yaw error reads (\S+) deg", reply["text"])
        assert found is not None and abs(float(found[1])) < 0.15
        return next(a for a in item["axes"] if a["name"] == "yaw")

    late, early = yaw(0.1, "early"), yaw(-0.1, "late")
    assert late["status"] == early["status"] == "warn"
    assert late["candidate_error"] < -0.5 and early["candidate_error"] > 0.5


def test_lidar_lidar_does_not_blame_the_clock_for_a_mounting_error() -> None:
    reply = _run(pair="lidar-lidar", duration_s=20.0, yaw_error_deg=2.0)
    item = _pair_named(reply, "lidar-lidar")
    yaw = next(a for a in item["axes"] if a["name"] == "yaw")
    assert item["verdict"] == "fail" and yaw["candidate_error"] > 1.8
    assert abs(item["time_offset"]["estimate_s"]) < 0.015
    assert item["time_offset"]["note"] == "reported only; not judged"


def test_a_sweep_is_not_reported_as_a_clock_offset() -> None:
    # A scan takes 0.1 s and the rig moves through it. Read as rigid scans, this forward-looking
    # LiDAR looked 37 ms early with perfect clocks; the points' own times take that out.
    reply = _run(pair="lidar-lidar", duration_s=20.0, seed=1, scanner2="solid-state", sweep_s=0.1)
    item = _pair_named(reply, "lidar-lidar")
    assert item["verdict"] == "pass"
    assert abs(item["time_offset"]["estimate_s"]) < 0.02
    assert item["time_offset"]["note"] == "reported only; not judged"


def test_correcting_the_sweeps_takes_their_bias_out_of_the_estimate(tmp_path: Path) -> None:
    from calibrex.check import lidar_rig
    from calibrex.cli.main import main

    rig = lidar_rig.synthetic_lidar_rig(duration_s=10.0, seed=1, sweep_s=0.1)
    bag = lidar_rig.write_lidar_bag(rig, tmp_path)
    frames = lidar_rig.write_lidar_frames(*lidar_rig.true_extrinsic(), tmp_path / "tf.yaml")

    def errors(mode: str) -> dict[str, float]:
        out = tmp_path / f"{mode}.json"
        flags = ["--tf", str(frames), "--output", str(out), "--no-cache", "--fail-on", "never"]
        assert main(["check", str(bag), *flags, "--lidar-lidar-deskew", mode]) == 0
        artifact = json.loads(out.read_text(encoding="utf-8"))
        assert artifact["options"]["lidar_lidar_deskew"] == mode
        (item,) = [p for p in artifact["pairs"] if p["pair"] == "lidar-lidar"]
        assert item["verdict"] == "pass" and len(item["axes"]) == 6
        return {axis["name"]: abs(axis["candidate_error"]) for axis in item["axes"]}

    given, corrected = errors("auto"), errors("both")
    assert given["x"] > 0.005 and given["y"] > 0.004  # metres, on a correct mounting
    assert max(corrected[axis] for axis in ("x", "y", "z")) < 0.002
    assert max(corrected[axis] for axis in ("roll", "pitch", "yaw")) < 0.1


def test_a_clock_offset_is_still_found_through_the_sweeps() -> None:
    reply = _run(pair="lidar-lidar", duration_s=10.0, seed=1, sweep_s=0.1, offset_s=0.1)
    offset = _pair_named(reply, "lidar-lidar")["time_offset"]
    assert offset["status"] == "estimated" and abs(offset["estimate_s"] - 0.1) < 0.02
    assert "Check the clocks before changing the mounting" in offset["note"]


@pytest.mark.parametrize(
    ("value", "std", "corrected", "status", "text"),
    [
        (0.0895, 0.0157, True, "estimated", "90 ms early"),  # a wide std, but far from zero
        (0.0895, 0.0157, False, "estimated", "the clocks and the stamping"),
        (0.0264, 0.0211, True, "unobservable", "under about 70 ms would not show"),
        (0.0033, 0.0950, True, "unobservable", "cannot show even a 200 ms clock offset"),
        (0.0130, 0.0040, True, "estimated", None),  # clear, but too small to matter
        (0.2, 0.0, True, "unobservable", "stopped at the edge"),
        (0.2, 0.3700, True, "unobservable", "the clocks are unchecked"),  # standing still
    ],
)
def test_when_lidar_lidar_names_the_clock(
    value: float, std: float, corrected: bool, status: str, text: str | None
) -> None:
    from calibrex.check.estimators import lidar_lidar_time_offset
    from calibrex.core.lidar_lidar_extrinsic import (
        LidarLidarClockOffsetProbe,
        LidarLidarTransform,
    )

    probe = LidarLidarClockOffsetProbe(
        value_s=value,
        std_jackknife_s=std,
        at_search_edge=value == 0.2,
        search_half_width_s=0.2,
        search_step_s=0.05,
        sweep_corrected=corrected,
        samples=9,
        profile=[],
        transform=LidarLidarTransform(
            parent_frame="a",
            child_frame="b",
            translation_m=[0.0, 0.0, 0.0],
            rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        ),
    )
    found = lidar_lidar_time_offset(probe, np.eye(4), np.eye(4))
    assert found.status == status
    assert (text in found.note) if text else found.note == "reported only; not judged"


def test_a_swept_scan_records_when_each_point_was_seen() -> None:
    from calibrex.check import lidar_rig

    rig = lidar_rig.synthetic_lidar_rig(duration_s=0.5, noise_m=0.0, sweep_s=0.1)
    assert rig.target_times is not None
    points, times = rig.target_points[3], rig.target_times[3]
    assert len(points) == len(times) and times.min() >= 0.0 and 0.09 < times.max() < 0.1
    # placed by the pose at its own time, every point lies on a surface seen from there
    mount, lever = lidar_rig.true_extrinsic()
    attitude, position = lidar_rig.rig_pose(rig.times_s[3] + times)
    rays = (attitude * mount).apply(points)
    ranges = np.linalg.norm(rays, axis=1)
    origin = position + attitude.apply(lever)
    assert np.allclose(lidar_rig.raycast(origin, rays / ranges[:, None]), ranges, atol=1e-3)
    assert lidar_rig.synthetic_lidar_rig(duration_s=0.5).target_times is None


def test_the_sweep_is_for_the_lidar_pair_and_the_page_offers_it() -> None:
    for request in ({"pair": "radar-imu", "sweep_s": 0.1}, {"pair": "lidar-lidar", "sweep_s": 0.2}):
        assert json.loads(simulate_request_json(json.dumps(request)))["ok"] is False
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    assert re.findall(r'name="sweep_s" value="([\d.]+)"', page) == ["0", "0.1"]
    assert 'setScanTime(params.get("sweep_s"));' in page
    assert "setScanTime(run.simulation.settings.sweep_s);" in page


def test_the_simulator_runs_check_with_every_point_corrected() -> None:
    settings: dict[str, Any] = {"pair": "lidar-lidar", "duration_s": 10.0, "sweep_s": 0.1}
    given, corrected = _run(**settings, seed=1), _run(**settings, seed=1, deskew="both")
    assert given["artifact"]["options"]["lidar_lidar_deskew"] == "auto"
    assert "--lidar-lidar-deskew" not in given["command"]
    assert corrected["artifact"]["options"]["lidar_lidar_deskew"] == "both"
    assert "--lidar-lidar-deskew both" in corrected["command"]
    assert corrected["simulation"]["settings"]["deskew"] == "both"

    def worst_shift(reply: dict[str, Any]) -> float:
        axes = _pair_named(reply, "lidar-lidar")["axes"]
        return max(abs(axis["candidate_error"]) for axis in axes if axis["unit"] == "m")

    assert worst_shift(corrected) < 0.002 < 0.005 < worst_shift(given)


def test_the_sweep_correction_needs_sweeps_and_the_page_offers_it() -> None:
    from calibrex.check.simulate import DESKEWS

    for request in (
        {"pair": "lidar-lidar", "deskew": "both"},  # a snapshot has nothing to correct
        {"pair": "radar-imu", "deskew": "both"},
        {"pair": "lidar-lidar", "sweep_s": 0.1, "deskew": "none"},
    ):
        assert json.loads(simulate_request_json(json.dumps(request)))["ok"] is False
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    assert tuple(re.findall(r'name="deskew" value="(\w+)"', page)) == DESKEWS
    assert 'setDeskew(params.get("deskew"));' in page
    assert "setDeskew(run.simulation.settings.deskew);" in page
    assert "html += sweepNote(payload);" in page


def test_a_clock_offset_leaves_camera_lidar_without_a_verdict() -> None:
    reply = _run(pair="camera-lidar", duration_s=20.0, pitch_error_deg=2.0, offset_s=0.05)
    assert _pair_named(reply, "camera-lidar")["verdict"] == "inconclusive"


def test_a_clock_offset_moves_only_the_second_sensor_s_scan() -> None:
    from calibrex.check import camera_rig, lidar_rig

    late = lidar_rig.synthetic_lidar_rig(duration_s=1.0, noise_m=0.0, offset_s=0.1)
    true = lidar_rig.synthetic_lidar_rig(duration_s=1.0, noise_m=0.0)
    assert np.array_equal(late.reference_points[3], true.reference_points[3])
    # 100 ms late is the next scan of a 10 Hz sensor, stamped one scan early
    assert np.allclose(late.target_points[3], true.target_points[4], atol=1e-5)
    camera_late = camera_rig.synthetic_camera_rig(duration_s=2.0, noise_m=0.0, offset_s=1.0)
    camera_true = camera_rig.synthetic_camera_rig(duration_s=2.0, noise_m=0.0)
    assert np.array_equal(camera_late.images[0], camera_true.images[0])
    assert np.allclose(camera_late.points[0], camera_true.points[1], atol=1e-5)


def test_the_clock_offset_default_is_the_pair_s_own_and_matches_the_page() -> None:
    from calibrex.check import simulate

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    defaults = [float(v) for v in re.findall(r"defaults: \{[^}]*offset_s: ([\d.]+)", page)]
    assert defaults == [simulate.SimulationSettings(pair=p).offset_s for p in simulate.PAIRS]
    limit = simulate.MAX_OFFSET_S
    assert f'id="offset_s" type="range" min="-{limit}" max="{limit}"' in page
    assert "this pair's axes trust the stamps" in page


def test_radar_imu_refuses_a_translation_error() -> None:
    reply = json.loads(simulate_request_json(json.dumps({"x_error_m": 0.05})))
    assert reply["ok"] is False and "does not judge translation" in reply["error"]


# ------------------------------------------------------------------ camera-lidar


def _camera(**settings: Any) -> dict[str, Any]:
    return _run(pair="camera-lidar", duration_s=12.0, **settings)


def test_camera_true_extrinsic_passes_and_translation_is_never_judged() -> None:
    reply = _camera()
    pair = _pair_named(reply, "camera-lidar")
    assert pair["verdict"] == "pass"
    assert {a["name"] for a in pair["axes"]} == {"roll", "pitch", "yaw"}
    unchecked = {u["name"]: u["reason_code"] for u in pair["unchecked_axes"]}
    assert unchecked == {"x": "unobservable", "y": "unobservable", "z": "unobservable"}
    simulation = reply["simulation"]
    validate_json_schema(simulation, SCHEMA)
    assert simulation["schema_version"] == SIMULATION_SCHEMA
    assert simulation["injected_error_m"] == 0.0
    assert simulation["provenance"]["camera_rate_hz"] == 1.0


@pytest.mark.parametrize(("axis", "error_deg"), [("roll", 2.0), ("pitch", -2.0), ("yaw", 1.5)])
def test_camera_injected_error_fails_its_own_axis_and_is_measured(
    axis: str, error_deg: float
) -> None:
    reply = _camera(**{f"{axis}_error_deg": error_deg})
    pair = _pair_named(reply, "camera-lidar")
    assert pair["verdict"] == "fail"
    axes = {a["name"]: a for a in pair["axes"]}
    assert axes[axis]["status"] == "fail"
    # about and along the camera's optical axes, the axes the check reports
    assert axes[axis]["candidate_error"] == pytest.approx(error_deg, abs=0.2)
    assert all(a["status"] == "pass" for name, a in axes.items() if name != axis)
    validate_json_schema(reply["simulation"], SCHEMA)


def test_camera_error_inside_the_tolerance_passes() -> None:
    pair = _pair_named(_camera(roll_error_deg=0.2, yaw_error_deg=-0.2), "camera-lidar")
    assert pair["verdict"] == "pass"


def test_camera_scene_projects_the_scan_onto_its_own_image_only_with_the_truth() -> None:
    import base64

    from scipy.spatial.transform import Rotation

    from calibrex.check import camera_rig

    simulation = _camera(pitch_error_deg=3.0, noise_m=0.0)["simulation"]
    scene = simulation["scene"]
    camera = scene["camera"]
    assert (camera["width"], camera["height"]) == (camera_rig.WIDTH, camera_rig.HEIGHT)

    def agreement(transform: dict[str, Any], keyframe: dict[str, Any], sample: int) -> float:
        """Share of the projected points whose pixel shows the surface the point lies on."""

        image = np.frombuffer(base64.b64decode(keyframe["image_mono8_base64"]), dtype=np.uint8)
        image = image.reshape(camera["height"], camera["width"]).astype(float)
        points = np.asarray(keyframe["lidar_points_m"])
        rotation = Rotation.from_quat(transform["rotation_quat_xyzw"])
        in_camera = rotation.apply(points) + transform["translation_m"]
        front = in_camera[:, 2] > 0.5
        u = camera["fx"] * in_camera[front, 0] / in_camera[front, 2] + camera["cx"]
        v = camera["fy"] * in_camera[front, 1] / in_camera[front, 2] + camera["cy"]
        inside = (u >= 0) & (u < camera["width"] - 1) & (v >= 0) & (v < camera["height"] - 1)
        # the grey of each point's surface, seen from the true camera centre
        lidar = Rotation.from_quat(scene["lidar_quat_xyzw"][sample])
        lidar_origin = np.asarray(scene["lidar_position_m"][sample])
        world = lidar.apply(points[front][inside]) + lidar_origin
        _, cam_origin = camera_rig.camera_pose(lidar, lidar_origin)
        rays = world - cam_origin
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        _, grey = camera_rig.raycast_shaded(cam_origin, rays)
        shown = image[np.round(v[inside]).astype(int), np.round(u[inside]).astype(int)]
        return float(np.mean(np.abs(shown - grey) < 10.0))

    times = np.asarray(scene["times_s"])
    true_share, wrong_share = [], []
    for keyframe in scene["keyframes"]:
        sample = int(np.argmin(np.abs(times - keyframe["time_s"])))
        true_share.append(agreement(simulation["truth"], keyframe, sample))
        wrong_share.append(agreement(simulation["deployed"], keyframe, sample))
    assert np.median(true_share) > 0.9
    assert np.median(wrong_share) < np.median(true_share) - 0.1


def test_camera_settings_are_bounded_and_rotation_only() -> None:
    for request in (
        {"pair": "camera-lidar", "duration_s": 5},
        {"pair": "camera-lidar", "yaw_error_deg": 15},
    ):
        reply = json.loads(simulate_request_json(json.dumps(request)))
        assert reply["ok"] is False and reply["error"]
    request = {"pair": "camera-lidar", "z_error_m": 0.1}
    reply = json.loads(simulate_request_json(json.dumps(request)))
    assert reply["ok"] is False and "does not judge translation" in reply["error"]


# ------------------------------------------------------------------ sweeps


def test_a_sweep_reuses_one_recording_and_only_the_deployed_value_changes() -> None:
    from calibrex.check import simulate as simulate_module

    simulate_module._RIG_CACHE.clear()
    first = _camera(pitch_error_deg=0.0)
    rig = simulate_module._RIG_CACHE["camera-lidar"][1]
    second = _camera(pitch_error_deg=2.0)
    assert simulate_module._RIG_CACHE["camera-lidar"][1] is rig  # reused, not rebuilt
    assert first["simulation"]["scene"]["keyframes"] == second["simulation"]["scene"]["keyframes"]
    assert first["simulation"]["truth"] == second["simulation"]["truth"]
    assert first["simulation"]["deployed"] != second["simulation"]["deployed"]
    assert _pair_named(second, "camera-lidar")["verdict"] == "fail"
    # a cached recording judges as a freshly built one does
    simulate_module._RIG_CACHE.clear()
    fresh = _camera(pitch_error_deg=2.0)
    assert _pair_named(fresh, "camera-lidar")["axes"] == _pair_named(second, "camera-lidar")["axes"]
    # any recording setting builds a new rig
    _camera(pitch_error_deg=2.0, noise_m=0.02)
    assert simulate_module._RIG_CACHE["camera-lidar"][1] is not rig


def test_the_page_offers_a_sweep_over_every_error_axis() -> None:
    from calibrex.check.simulate import CAMERA_MAX_ERROR_DEG

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    for element in ("sweep-axis", "sweep-max", "sweep-steps", "sweep-run", "sweep-card"):
        assert f'id="{element}"' in page
    # each pair's default sweep limit lies inside the page's sliders and the Python bounds
    sliders = {
        name: float(limit)
        for name, limit in re.findall(
            r'<input id="(\w+)_error_[a-z]+" type="range" min="[-.\d]+" max="([.\d]+)"', page
        )
    }
    limits = dict(re.findall(r'"([a-z-]+)": \{ deg: ([.\d]+)', page))
    assert set(limits) == {"radar-imu", "lidar-lidar", "camera-lidar"}
    assert all(0 < float(v) <= sliders["roll"] for v in limits.values())
    assert float(limits["camera-lidar"]) <= CAMERA_MAX_ERROR_DEG
    (shift,) = re.findall(r'"lidar-lidar": \{ deg: [.\d]+, m: ([.\d]+)', page)
    assert 0 < float(shift) <= sliders["x"]


def test_the_page_s_links_name_only_its_own_settings() -> None:
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    for element in ("copy-link", "sweep-link", "sweep-box"):
        assert f'id="{element}"' in page
    # a link starts a run only through the two buttons the page already has
    assert 'run === "check" || (run === "sweep" && field)' in page
    assert '$(run === "sweep" ? "sweep-run" : "run").click()' in page
    # every setting a link can carry is a slider on the page, so the browser clamps it
    fields = set(re.findall(r"fields: \[([^\]]+)\]", page))
    names = {name for group in fields for name in re.findall(r'"(\w+)"', group)}
    assert names
    for name in names:
        assert re.search(rf'<input id="{name}" type="range" min="[-.\d]+" max="[-.\d]+"', page), (
            name
        )


def test_the_page_opens_on_a_worked_example() -> None:
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    (example,) = re.findall(r'const EXAMPLE = "([^"]+)";', page)
    params = dict(item.split("=") for item in example.split("&"))
    # the example is a link like any other: a known pair, its own settings, and a run
    assert params.pop("run") == "check"
    assert params.pop("pair") == "camera-lidar"
    assert params and all(f'id="{name}"' in page for name in params)
    shortcut = (REPO_ROOT / "docs/sim/index.html").read_text(encoding="utf-8")
    assert 'location.replace("../app/simulate.html" + location.search + location.hash)' in shortcut


def test_the_3d_preview_mounts_the_sensors_as_python_does() -> None:
    import json

    import numpy as np
    from scipy.spatial.transform import Rotation

    from calibrex.check import camera_rig, lidar_rig
    from calibrex.check.demo import synthetic_rig
    from calibrex.check.simulate import deployed_rotation

    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    (block,) = re.findall(r"const RIGS = (\{.*?\n\});", page, re.S)
    rigs = json.loads(block)
    radar = synthetic_rig(duration_s=10.0)
    truths = {
        "radar-imu": (Rotation.from_matrix(radar.radar_to_imu), radar.lever_m),
        "lidar-lidar": lidar_rig.true_extrinsic(),
        "camera-lidar": camera_rig.true_extrinsic(),
    }
    assert set(rigs) == set(truths)
    error_deg, error_m = (1.5, -2.0, 3.0), (0.02, -0.03, 0.01)
    deployed = {
        "radar-imu": (deployed_rotation(truths["radar-imu"][0], error_deg), radar.lever_m),
        "lidar-lidar": lidar_rig.deployed_extrinsic(error_deg, error_m),
        "camera-lidar": camera_rig.deployed_extrinsic(error_deg),
    }
    turn = Rotation.from_euler("xyz", error_deg, degrees=True)
    for pair, rig in rigs.items():
        rotation, translation = truths[pair]
        page_rotation = Rotation.from_quat(rig["rotation_quat_xyzw"])
        np.testing.assert_allclose(page_rotation.as_matrix(), rotation.as_matrix(), atol=1e-9)
        np.testing.assert_allclose(rig["translation_m"], translation, atol=1e-12)
        # the page's rule for the sliders gives Python's deployed rotation
        page_deployed = (
            page_rotation * turn.inv() if rig["turn"] == "right" else turn * page_rotation
        )
        np.testing.assert_allclose(
            page_deployed.as_matrix(), deployed[pair][0].as_matrix(), atol=1e-9
        )
        shift = np.asarray(error_m) if pair == "lidar-lidar" else np.zeros(3)
        np.testing.assert_allclose(
            np.asarray(rig["translation_m"]) + shift, deployed[pair][1], atol=1e-12
        )
    camera = rigs["camera-lidar"]["camera"]
    assert (camera["width"], camera["height"]) == (camera_rig.WIDTH, camera_rig.HEIGHT)
    assert (camera["fx"], camera["fy"], camera["cx"], camera["cy"]) == (
        camera_rig.FOCAL_PX,
        camera_rig.FOCAL_PX,
        camera_rig.CX,
        camera_rig.CY,
    )
    assert "preview(rig)" in (REPO_ROOT / "docs/app/sim-scene.js").read_text(encoding="utf-8")


def test_the_page_sweeps_two_axes_on_a_grid() -> None:
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    for element in ("sweep-axis2", "sweep-max2", "sweep-second", "sweep-count"):
        assert f'id="{element}"' in page
    # a grid keeps to a few steps per axis, so the runs stay in the tens
    (grid,) = re.findall(r"grid: \[([\d, ]+)\]", page)
    assert max(int(n) for n in grid.split(",")) ** 2 <= 49
    # a link carries the second axis, and it is read back only for an axis the pair has
    assert 'params.set("sweep2", axisName($("sweep-axis2").value))' in page
    assert 'f !== field && axisName(f) === params.get("sweep2")' in page


def test_the_page_grades_each_verdict_against_the_injected_truth() -> None:
    page = (REPO_ROOT / "docs/app/simulate.html").read_text(encoding="utf-8")
    assert "function truthCheck(payload)" in page
    # the grade follows the check's own bands: within tolerance should pass, beyond it be flagged
    assert (
        'size <= tolerance + 1e-9 ? "pass" : size <= 2 * tolerance + 1e-9 ? "warn" : "fail"' in page
    )
    for kind in ("caught", "passed", "missed", "strict", "declined"):
        assert f"{kind}:" in page
    # the result, the line sweep and the grid all carry the grade
    assert page.count("truthCheck(payload)") >= 4
    # axes a pair leaves unjudged by design are a note, not a warning
    assert "Not judged by this pair</b> (by design, not an error)" in page
