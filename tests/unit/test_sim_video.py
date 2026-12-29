"""The 3D simulation video draws the recordings its verdicts come from, and says it is simulated."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from calibrex.check.simulate import SimulationSettings

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import sim_video_scene as video  # noqa: E402

STAGE = (REPO / "tools/sim_video_stage.html").read_text(encoding="utf-8")


def test_the_checks_are_of_the_recordings_the_video_draws() -> None:
    settings = {k: SimulationSettings.from_request(r) for k, r in video.CHECKS.items()}
    assert settings["camera_off"].error_deg == (0.0, video.ERROR_DEG, 0.0)
    assert settings["lidars_off"].error_deg == (0.0, 0.0, video.ERROR_DEG)
    assert settings["radar_off"].error_deg == (0.0, video.RADAR_ERROR_DEG, 0.0)
    for name in ("camera_right", "lidars_right", "radar_right", "corridor", "clock"):
        assert settings[name].error_deg == settings[name].error_m == (0.0, 0.0, 0.0)
    assert settings["corridor"].place == "corridor"
    assert settings["clock"].clock_offset_s == video.CLOCK_OFFSET_S


def test_the_radar_arrows_follow_the_path_with_the_true_mounting() -> None:
    from scipy.spatial.transform import Rotation

    scene = video.radar_scene()
    attitude = Rotation.from_quat([s["quat_xyzw"] for s in scene["scans"]])
    position = np.array([s["position_m"] for s in scene["scans"]])
    radar = position + attitude.apply(scene["truth"]["translation_m"])
    measured = np.array([s["velocity_mps"] for s in scene["scans"]])
    path = (radar[2:] - radar[:-2]) / 0.2

    def angle(quat: list[float]) -> float:
        world = (attitude * Rotation.from_quat(quat)).apply(measured)[1:-1]
        cosine = np.sum(world * path, axis=1) / np.linalg.norm(world, axis=1)
        return float(np.median(np.degrees(np.arccos(cosine / np.linalg.norm(path, axis=1)))))

    assert angle(scene["truth"]["quat_xyzw"]) < 3.0
    assert angle(scene["deployed_quat_xyzw"]) > 6.0


def test_the_stage_refuses_an_error_the_check_was_not_run_with() -> None:
    assert "the drawn error is not the one the check was run with" in STAGE


def test_both_languages_say_the_same_and_name_the_simulation() -> None:
    japanese, english = STAGE.split("const TEXT = {")[1].split("const quatToR")[0].split("  en: {")
    keys = [re.findall(r"^\s+(\w+): ", part, re.M) for part in (japanese, english)]
    assert [k for k in keys[0] if k != "ja"] == keys[1]
    assert "シミュレーション" in japanese
    assert "simulation" in english


def test_the_simulator_offers_the_night_view_and_keeps_the_day_view_as_default() -> None:
    page = (REPO / "docs/app/simulate.html").read_text(encoding="utf-8")
    assert '<script src="sim-night.js"></script>' in page
    scene = (REPO / "docs/app/sim-scene.js").read_text(encoding="utf-8")
    assert '<input type="checkbox" class="scene-night-box"> Night view' in scene
