"""The committed clock-offset videos match their provenance, and the docs play them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "docs/assets/clock_offset_video"


def test_the_clock_offset_videos_match_their_provenance() -> None:
    record = json.loads((ASSETS / "provenance.json").read_text(encoding="utf-8"))
    assert len(record["git_commit"]) == 40
    committed = {path.name for path in ASSETS.iterdir()} - {"provenance.json"}
    assert set(record["files"]) == committed
    for name, expected in record["files"].items():
        content = (ASSETS / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected["sha256"], name
        assert len(content) == expected["size_bytes"], name


def test_the_docs_play_the_clock_offset_videos() -> None:
    page = (REPO / "docs/tutorials/calibrex_check.md").read_text(encoding="utf-8")
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert "clock_offset_video/calibrex-0.7.4-en.mp4" in page
    assert "clock_offset_video/calibrex-0.7.4-ja.mp4" in page
    assert "tutorials/calibrex_check/#clock-offsets-beyond-the-search" in home
