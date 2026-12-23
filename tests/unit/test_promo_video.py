"""The committed promo video matches its provenance, and the docs home page plays it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROVENANCE = REPO / "docs/assets/calibrex-promo.json"


RECORDS = {
    "en": PROVENANCE,
    "ja": REPO / "docs/assets/calibrex-promo-ja.json",
}


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_promo_video_matches_its_provenance(lang: str) -> None:
    record = json.loads(RECORDS[lang].read_text(encoding="utf-8"))
    assert record.get("captions", "en") == lang
    assert record["schema"] == "calibrex.promo_video/v0"
    video = REPO / record["video"]
    assert hashlib.sha256(video.read_bytes()).hexdigest() == record["sha256"]
    assert video.stat().st_size == record["size_bytes"]
    poster = REPO / record["poster"]
    assert hashlib.sha256(poster.read_bytes()).hexdigest() == record["poster_sha256"]
    assert len(record["git_commit"]) == 40
    assert set(record["generator_sha256"]) == {
        "tools/promo_video.py",
        "tools/promo_video_capture.mjs",
    }
    assert "not accuracy evidence" in record["data"]
    assert record["video_format"]["width"] == 1920
    assert record["video_format"]["height"] == 1080


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_promo_video_shows_real_graded_results(lang: str) -> None:
    shown = json.loads(RECORDS[lang].read_text(encoding="utf-8"))["results_shown"]
    single = shown["camera_lidar_pitch_4deg"]
    assert single["verdict"] == "fail"
    assert single["truth"].startswith("✓ Caught it")
    grid = shown["camera_lidar_pitch_yaw_grid_5x5_0_to_1p6deg"]
    assert len(grid["rows"]) == 25
    assert "25 of 25 run(s)" in grid["summary"]
    assert all(row[-1].startswith("✓") for row in grid["rows"])


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_promo_lidar_scenes_show_what_check_said(lang: str) -> None:
    """The captions say 5 of 6 axes, x not judged, and a yaw error the clock offset explains."""

    shown = json.loads(RECORDS[lang].read_text(encoding="utf-8"))["results_shown"]
    corridor = shown["lidar_lidar_empty_corridor"]
    assert corridor["verdict"] == "pass · 5/6 axes"
    assert corridor["not_judged"] == "x"
    offset = shown["lidar_lidar_clock_offset_100ms"]["time_offset"]
    assert offset["status"] == "estimated"
    assert abs(offset["estimate_s"] - 0.1) < 0.005
    assert "the yaw error reads +0.00 deg instead of -0.70" in offset["note"]


def _band(injected_deg: float, tolerance_deg: float = 0.5) -> str:
    size = abs(injected_deg)
    return "pass" if size <= tolerance_deg else "warn" if size <= 2 * tolerance_deg else "fail"


@pytest.mark.parametrize("lang", sorted(RECORDS))
def test_the_promo_sweep_stays_clear_of_the_verdict_boundaries(lang: str) -> None:
    """Every grid cell is >= 0.1 deg (over 3 sigma) from the 0.5 / 1.0 deg boundaries, and each
    axis's status matches the band of its injected error, not only the overall verdict."""

    rows = json.loads(RECORDS[lang].read_text(encoding="utf-8"))["results_shown"][
        "camera_lidar_pitch_yaw_grid_5x5_0_to_1p6deg"
    ]["rows"]
    for row in rows:
        injected = [float(row[0].split()[0]), float(row[1].split()[0])]
        statuses = [row[2].rsplit("(", 1)[1].rstrip(")"), row[3].rsplit("(", 1)[1].rstrip(")")]
        for value, status in zip(injected, statuses, strict=True):
            assert min(abs(abs(value) - 0.5), abs(abs(value) - 1.0)) >= 0.1 - 1e-9
            assert status == _band(value), row


def test_the_docs_home_page_embeds_the_promo_video() -> None:
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert '<source src="assets/calibrex-promo.mp4" type="video/mp4">' in home
    assert 'poster="assets/calibrex-promo-poster.jpg"' in home
    assert '<a href="assets/calibrex-promo-ja.mp4">' in home
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "Calibrex/#calibrex-in-a-minute" in readme


def test_the_promo_cards_show_no_made_up_verdicts() -> None:
    """The decorative tile wall behind the title and end cards carries no verdict words: the end
    card says every verdict shown came from a real check run."""

    capture = (REPO / "tools/promo_video_capture.mjs").read_text(encoding="utf-8")
    assert "tile.textContent" not in capture
    assert "every verdict shown came from a real calibrex check run" in capture
