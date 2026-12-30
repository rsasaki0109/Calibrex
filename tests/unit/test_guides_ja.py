"""The Japanese guides to calibrex check, estimate and drift must follow the commands."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import get_args

import pytest

from calibrex.check import estimate
from calibrex.check.drift import DEFAULT_TIME_OFFSET_FLOORS_S, DriftOptions
from calibrex.check.runner import CheckRunOptions
from calibrex.cli.main import _build_parser
from calibrex.core.bag_estimate import EstimateAxisStatus
from calibrex.core.calibration_check import CHECK_PAIR_NAMES, CheckReasonCode

TUTORIALS = Path(__file__).resolve().parents[2] / "docs/tutorials"
GUIDES = {"check": "calibrex_check", "estimate": "estimate", "drift": "calibrex_drift"}


def _page(command: str) -> str:
    return (TUTORIALS / f"{GUIDES[command]}_ja.md").read_text(encoding="utf-8")


def _section(command: str, anchor: str) -> str:
    return re.split(r"^#{2,3} ", _page(command).split(f"{{ #{anchor} }}")[1], flags=re.M)[0]


def _first_cells(command: str, anchor: str) -> list[str]:
    """The code span that starts each row of a section's tables, without the header rows."""

    rows = [r for r in _section(command, anchor).splitlines() if r.startswith("|")]
    header = {i - 1 for i, row in enumerate(rows) if set(row) <= set("|-")}
    cells = [row.split("|")[1] for i, row in enumerate(rows) if i not in header]
    return [found[1] for cell in cells if (found := re.match(r"\s*`([^`]+)`", cell))]


def _parser(command: str) -> argparse.ArgumentParser:
    parser = _build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return commands.choices[command]


def test_every_pair_and_reason_code_is_listed() -> None:
    assert sorted(_first_cells("check", "pairs")) == sorted(CHECK_PAIR_NAMES)
    # method_not_wired is kept for older artifacts only
    codes = set(get_args(CheckReasonCode)) - {"method_not_wired"}
    assert sorted(_first_cells("check", "reasons")) == sorted(codes)


def test_the_estimate_guide_names_the_pairs_that_differ_the_states_and_the_files() -> None:
    different = (set(CHECK_PAIR_NAMES) - estimate.ESTIMATE_PAIRS) | estimate.NEEDS_INITIAL_GUESS
    assert set(_first_cells("estimate", "pairs")) == different
    # the *_disagreement states come from experimental options only
    states = {s for s in get_args(EstimateAxisStatus) if not s.endswith("_disagreement")}
    assert set(_first_cells("estimate", "read")) == states
    files = {value for name, value in vars(estimate).items() if name.endswith("_FILENAME")}
    assert set(_first_cells("estimate", "files")) == files


@pytest.mark.parametrize("command", GUIDES)
def test_the_options_exist(command: str) -> None:
    known = {o for name in (*GUIDES, "render") for o in _parser(name)._option_string_actions}
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]+", _page(command)))
    assert len(named) >= 9 and named <= known


@pytest.mark.parametrize("command", ["check", "drift"])
def test_the_fail_on_choices_are_all_explained(command: str) -> None:
    action = _parser(command)._option_string_actions["--fail-on"]
    assert sorted(_first_cells(command, "ci")) == sorted(action.choices or ())
    assert f"| `{action.default}`(標準) |" in _section(command, "ci")


@pytest.mark.parametrize("command", GUIDES)
def test_the_commands_parse(command: str) -> None:
    blocks = "".join(re.findall(r"^```bash\n(.*?)^```", _page(command), flags=re.M | re.S))
    lines = [line.split("  #")[0].split() for line in blocks.splitlines() if line]
    assert len(lines) >= 3
    for words in lines:
        assert words[0] == "calibrex"
        _build_parser().parse_args(words[1:])


def test_the_thresholds_are_the_defaults() -> None:
    run, drift = CheckRunOptions(), DriftOptions()
    for options in (run.verdict, drift):
        assert (options.sigma_k, options.rotation_floor_deg) == (3.0, 0.5)
        assert options.translation_floor_m == pytest.approx(0.02)
    for command, rigid in (
        ("check", run.rigid_scan_rotation_floor_deg),
        ("drift", drift.rigid_scan_rotation_floor_deg),
    ):
        text = _section(command, "verdicts")
        assert "向きが 0.5 度、位置が 0.02 m" in text
        assert rigid == pytest.approx(1.5) and "1.5 度" in text
    assert run.verdict.focal_scale_floor == pytest.approx(0.005)
    assert "0.5 %" in _section("check", "verdicts")
    assert drift.chi2_alpha == pytest.approx(0.01) and "0.01" in _section("drift", "verdicts")
    floors_ms = {pair: round(s * 1e3, 6) for pair, s in DEFAULT_TIME_OFFSET_FLOORS_S.items()}
    assert floors_ms.pop("camera-imu") == 1.0 and set(floors_ms.values()) <= {2.0}
    assert "2 ミリ秒(`camera-imu` は 1 ミリ秒)" in _section("drift", "verdicts")


@pytest.mark.parametrize("name", GUIDES.values())
def test_the_pages_link_to_each_other(name: str) -> None:
    japanese = (TUTORIALS / f"{name}_ja.md").read_text(encoding="utf-8")
    assert f"({name}.md)" in japanese
    assert f"({name}_ja.md)" in (TUTORIALS / f"{name}.md").read_text(encoding="utf-8")
    assert all(f"({other}_ja.md" in japanese for other in GUIDES.values() if other != name)
