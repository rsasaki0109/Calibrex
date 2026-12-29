"""The 3D simulation video draws the recordings its verdicts come from, and says it is simulated."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert '<input type="checkbox" class="scene-night-box"> <span data-i18n>Night view' in scene


RECORDS = {
    "en": REPO / "docs/assets/calibrex-simulation.json",
    "ja": REPO / "docs/assets/calibrex-simulation-ja.json",
}


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_video_matches_its_provenance(lang: str) -> None:
    record = json.loads(RECORDS[lang].read_text(encoding="utf-8"))
    assert record["schema"] == "calibrex.simulation_video/v0"
    assert record["captions"] == lang
    for file, digest in (("video", "sha256"), ("poster", "poster_sha256")):
        content = (REPO / record[file]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == record[digest]
    assert len(record["git_commit"]) == 40
    assert "not accuracy evidence" in record["data"]
    assert [scene["name"] for scene in record["scenes"]] == [
        "camera",
        "lidars",
        "radar",
        "corridor",
        "clock",
        "end",
    ]


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_video_shows_what_the_checks_said(lang: str) -> None:
    checks = json.loads(RECORDS[lang].read_text(encoding="utf-8"))["checks_shown"]
    assert {name: check["request"] for name, check in checks.items()} == video.CHECKS
    for name, axis, error in (("camera", "pitch", 4), ("lidars", "yaw", 4), ("radar", "pitch", 10)):
        off = {a["name"]: a for a in checks[f"{name}_off"]["axes"]}
        assert checks[f"{name}_off"]["verdict"] == "fail"
        assert [a for a in off if off[a]["status"] == "fail"] == [axis]
        assert abs(off[axis]["error"] - error) < 0.2
        assert checks[f"{name}_right"]["verdict"] == "pass"
    # the captions: 5 of 6 axes judged, and a clock offset the check does not pass over
    assert checks["corridor"]["verdict"] == "pass"
    assert len(checks["corridor"]["axes"]) == 5
    assert checks["corridor"]["not_judged"] == ["x"]
    assert checks["clock"]["verdict"] == "inconclusive"
    assert round(1000 * checks["clock"]["time_offset"]["estimate_s"]) == 99
    assert "yaw error reads +0.00 deg instead of -0.70" in checks["clock"]["time_offset"]["note"]


def test_the_docs_play_the_video() -> None:
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert '<source src="assets/calibrex-simulation.mp4" type="video/mp4">' in home
    assert 'poster="assets/calibrex-simulation-poster.jpg"' in home
    japanese = (REPO / "docs/getting_started_ja.md").read_text(encoding="utf-8")
    assert '<source src="../assets/calibrex-simulation-ja.mp4" type="video/mp4">' in japanese
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "Calibrex/#calibrex-in-a-minute" in readme


def test_the_simulator_offers_full_screen_and_an_auto_camera_that_starts_off() -> None:
    scene = (REPO / "docs/app/sim-scene.js").read_text(encoding="utf-8")
    assert '<input type="checkbox" class="scene-tour-box"> <span data-i18n>Auto camera' in scene
    assert 'class="scene-full-button" data-i18n>Full screen</button>' in scene
    page = (REPO / "docs/app/simulate.html").read_text(encoding="utf-8")
    # Without the browser's full screen (iPhones), the page's own style fills the window.
    assert ".scene-full { position: fixed; inset: 0;" in page
