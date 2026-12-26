"""The README opens with the committed montage, which matches its provenance and its sources."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
RECORD = json.loads((REPO / "docs/assets/calibrex-montage.json").read_text(encoding="utf-8"))


def _tool() -> ModuleType:
    pytest.importorskip("PIL")
    path = REPO / "tools/readme_montage.py"
    spec = importlib.util.spec_from_file_location("readme_montage", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: str) -> str:
    return hashlib.sha256((REPO / path).read_bytes()).hexdigest()


def test_the_montage_matches_its_provenance() -> None:
    assert RECORD["schema"] == "calibrex.readme_montage/v0"
    assert _sha256(RECORD["output"]) == RECORD["sha256"]
    assert (REPO / RECORD["output"]).stat().st_size == RECORD["size_bytes"] <= 5_000_000
    assert _sha256(RECORD["generator"]) == RECORD["generator_sha256"]
    # The verdicts and the clouds come from files in the repository, unchanged since.
    assert len(RECORD["inputs"]) == 7
    for path, digest in RECORD["inputs"].items():
        assert _sha256(path) == digest, path
    assert not any(Path(name).is_absolute() for name in RECORD["kitti_inputs"])
    assert "not accuracy evidence" in RECORD["data"]["sweep"]


def test_the_verdicts_shown_are_those_of_the_stored_runs() -> None:
    runs = REPO / "docs/assets/calibrex_check_camera_lidar"
    for name, verdict in (("perturbed", "fail"), ("reference", "pass")):
        run = json.loads((runs / f"{name}.json").read_text(encoding="utf-8"))
        assert run["status"] == run["axes"]["pitch"]["status"] == verdict


def test_every_cell_of_the_sweep_shown_is_graded_right() -> None:
    cells = _tool().sweep_cells()
    assert len(cells) == len({(pitch, yaw) for pitch, yaw, *_ in cells}) == 25
    for pitch, yaw, verdict, grade in cells:
        worst = max(pitch, yaw)
        assert verdict == ("pass" if worst <= 0.5 else "warn" if worst <= 1.0 else "fail")
        assert grade.startswith("✓")


def test_the_readme_opens_with_the_montage() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert readme.index(RECORD["output"]) == readme.index("docs/assets/")
    assert "sweep is simulated" in readme


def test_the_docs_home_page_opens_with_the_montage() -> None:
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert home.index(RECORD["output"].removeprefix("docs/")) == home.index("assets/")
    assert "sweep is simulated" in home


def test_the_japanese_captions_carry_the_same_numbers_and_labels() -> None:
    words = _tool().WORDS
    assert words["ja"].keys() == words["en"].keys()
    for key, english in words["en"].items():
        fields = [set(re.findall(r"{[^}]*}", text)) for text in (english, words["ja"][key])]
        assert fields[0] == fields[1], key
    assert "シミュレーション" in words["ja"]["simulated"]
    assert all("実データ" in words["ja"][key] for key in ("kitti", "ntu", "rtk", "hilti"))
