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
SIMULATED = "The radar, the two LiDARs seen from above and the 25-cell sweep are simulated."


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
    assert (REPO / RECORD["output"]).stat().st_size == RECORD["size_bytes"] <= 7_000_000
    assert _sha256(RECORD["generator"]) == RECORD["generator_sha256"]
    # The verdicts and the clouds come from files in the repository, unchanged since.
    assert len(RECORD["inputs"]) == 7
    for path, digest in RECORD["inputs"].items():
        assert _sha256(path) == digest, path
    assert not any(Path(name).is_absolute() for name in RECORD["kitti_inputs"])
    for shot in ("radar_imu", "lidars_simulated", "sweep"):
        assert RECORD["data"][shot].startswith("simulated")
        assert "not accuracy evidence" in RECORD["data"][shot]
    for path, digest in RECORD["simulated_generator_sha256"].items():
        if path.startswith("tools/"):
            assert _sha256(path) == digest, path


def test_the_verdicts_shown_are_those_of_the_stored_runs() -> None:
    runs = REPO / "docs/assets/calibrex_check_camera_lidar"
    for name, verdict in (("perturbed", "fail"), ("reference", "pass")):
        run = json.loads((runs / f"{name}.json").read_text(encoding="utf-8"))
        assert run["status"] == run["axes"]["pitch"]["status"] == verdict


def test_the_simulated_verdicts_are_those_of_the_checks_run() -> None:
    checks = RECORD["simulated_checks"]
    assert checks.keys() == {"radar_off", "radar_right", "lidars_off", "lidars_right"}
    for scene, axis, error in (("radar", "pitch", 10), ("lidars", "yaw", 4)):
        off = {a["name"]: a for a in checks[f"{scene}_off"]["axes"]}
        assert checks[f"{scene}_off"]["verdict"] == "fail"
        assert [name for name in off if off[name]["status"] == "fail"] == [axis]
        assert abs(off[axis]["error"] - error) < 0.2
        assert checks[f"{scene}_right"]["verdict"] == "pass"


def test_the_simulated_shots_are_as_long_as_the_frames_picked() -> None:
    tool = _tool()
    for shot in tool.SIMULATED:
        picks = tool.simulated_picks(shot)
        assert len(picks) == dict(tool.SHOTS)[shot]
        assert picks == sorted(picks, key=lambda pick: int(pick.split(":")[1]))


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
    assert SIMULATED in " ".join(readme.split())


def test_the_docs_home_page_opens_with_the_montage() -> None:
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert home.index(RECORD["output"].removeprefix("docs/")) == home.index("assets/")
    assert SIMULATED in " ".join(home.split())


def test_the_japanese_captions_carry_the_same_numbers_and_labels() -> None:
    words = _tool().WORDS
    assert words["ja"].keys() == words["en"].keys()
    for key, english in words["en"].items():
        fields = [set(re.findall(r"{[^}]*}", text)) for text in (english, words["ja"][key])]
        assert fields[0] == fields[1], key
    for key in ("simulated", "drawn"):
        assert "シミュレーション" in words["ja"][key]
        assert "simulated" in words["en"][key]
    assert all("実データ" in words["ja"][key] for key in ("kitti", "ntu", "rtk", "hilti"))
