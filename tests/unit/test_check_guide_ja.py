"""The Japanese guide to ``calibrex check`` must follow the command."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import get_args

import pytest

from calibrex.check.runner import CheckRunOptions
from calibrex.cli.main import _build_parser
from calibrex.core.calibration_check import CHECK_PAIR_NAMES, CheckReasonCode

DOCS = Path(__file__).resolve().parents[2] / "docs"
PAGE = (DOCS / "tutorials/calibrex_check_ja.md").read_text(encoding="utf-8")


def _section(anchor: str) -> str:
    return re.split(r"^#{2,3} ", PAGE.split(f"{{ #{anchor} }}")[1], flags=re.M)[0]


def _first_cells(anchor: str) -> list[str]:
    rows = [line.split("|")[1] for line in _section(anchor).splitlines() if line.startswith("|")]
    return [found[1] for row in rows if (found := re.match(r"\s*`([^`]+)`", row))]


def _parser(command: str) -> argparse.ArgumentParser:
    parser = _build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return commands.choices[command]


def test_every_pair_and_reason_code_is_listed() -> None:
    assert sorted(_first_cells("pairs")) == sorted(CHECK_PAIR_NAMES)
    # method_not_wired is kept for older artifacts only
    codes = set(get_args(CheckReasonCode)) - {"method_not_wired"}
    assert sorted(_first_cells("reasons")) == sorted(codes)


def test_the_options_exist() -> None:
    known = {
        option for name in ("check", "render") for option in _parser(name)._option_string_actions
    }
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]+", PAGE))
    assert len(named) > 15 and named <= known


def test_the_fail_on_choices_are_all_explained() -> None:
    action = _parser("check")._option_string_actions["--fail-on"]
    assert sorted(_first_cells("ci")[1:]) == sorted(action.choices or ())
    assert action.default == "fail"


def test_the_commands_parse() -> None:
    blocks = "".join(re.findall(r"^```bash\n(.*?)^```", PAGE, flags=re.M | re.S))
    lines = [line.split("  #")[0].split() for line in blocks.splitlines() if line]
    assert len(lines) >= 6
    for words in lines:
        assert words[0] == "calibrex"
        _build_parser().parse_args(words[1:])


def test_the_thresholds_are_the_defaults() -> None:
    run = CheckRunOptions()
    options = run.verdict
    assert (options.sigma_k, options.rotation_floor_deg, options.translation_floor_m) == (
        3.0,
        0.5,
        0.02,
    )
    text = _section("verdicts")
    assert "向きが 0.5 度、位置が 0.02 m" in text
    assert run.rigid_scan_rotation_floor_deg == pytest.approx(1.5) and "1.5 度" in text
    assert options.focal_scale_floor == pytest.approx(0.005) and "0.5 %" in text


def test_the_pages_link_to_each_other() -> None:
    assert "(calibrex_check.md)" in PAGE
    english = (DOCS / "tutorials/calibrex_check.md").read_text(encoding="utf-8")
    assert "(calibrex_check_ja.md)" in english
