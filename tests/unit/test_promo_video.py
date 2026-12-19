"""The committed promo video matches its provenance, and the docs home page plays it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROVENANCE = REPO / "docs/assets/calibrex-promo.json"


def test_the_promo_video_matches_its_provenance() -> None:
    record = json.loads(PROVENANCE.read_text(encoding="utf-8"))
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


def test_the_promo_video_shows_real_graded_results() -> None:
    shown = json.loads(PROVENANCE.read_text(encoding="utf-8"))["results_shown"]
    single = shown["camera_lidar_pitch_4deg"]
    assert single["verdict"] == "fail"
    assert single["truth"].startswith("✓ Caught it")
    grid = shown["camera_lidar_pitch_yaw_grid_5x5_0_to_2deg"]
    assert len(grid["rows"]) == 25
    assert "25 of 25 run(s)" in grid["summary"]
    assert all(row[-1].startswith("✓") for row in grid["rows"])


def test_the_docs_home_page_embeds_the_promo_video() -> None:
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert '<source src="assets/calibrex-promo.mp4" type="video/mp4">' in home
    assert 'poster="assets/calibrex-promo-poster.jpg"' in home
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "Calibrex/#calibrex-in-40-seconds" in readme
