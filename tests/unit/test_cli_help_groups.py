from __future__ import annotations

import argparse
import re
import shlex
from pathlib import Path

import pytest

from calibrex.cli.help import COMMAND_GROUPS, STARTER_EXAMPLES, WELCOME
from calibrex.cli.main import _build_parser, main

# Snapshot of every top-level command registered before the help regrouping.
EXPECTED_COMMANDS = [
    "doctor",
    "schema",
    "validate",
    "benchmark",
    "ci",
    "replay",
    "multi-lidar-service",
    "camera-imu-service",
    "radar-service",
    "verify",
    "assess",
    "evidence",
    "init",
    "calibrate",
    "compile",
    "evaluate",
    "render",
    "report",
    "compare",
    "report-compare",
    "window-consistency",
    "trajectory-window-drift",
    "calibration-readiness",
    "continuous-time-lidar-pair",
    "metrics",
    "public-datasets",
    "demo",
    "convert",
    "kitti",
    "gnss-lidar",
    "imu-lidar",
    "camera-imu",
    "lidar-lidar",
    "lidar-vehicle",
    "imu-vehicle",
    "gnss-imu",
    "lidar-wheel",
    "ins-lidar",
    "sota",
    "camera-lidar",
    "external-run",
    "trajectory",
    "lifecycle",
    "visualize",
    "capture",
    "autoware",
    "check",
    "estimate",
    "drift",
    "inspect",
    "export",
    "intrinsics",
]


def _commands() -> list[str]:
    parser = _build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return list(action.choices)
    raise AssertionError("no subparsers")


def test_every_previous_command_is_still_registered() -> None:
    assert set(EXPECTED_COMMANDS) <= set(_commands())


def test_every_command_is_in_a_help_group() -> None:
    grouped = [name for _, names in COMMAND_GROUPS for name in names]
    assert sorted(grouped) == sorted(set(grouped))
    assert set(_commands()) <= set(grouped)


def test_top_level_help_has_sections_and_no_giant_choices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for header in ("Start here:", "Per-pair calibration:", "Evidence and CI:", "examples:"):
        assert header in out
    assert "<command>" in out
    assert "{doctor," not in out
    assert "calibrex check bag/ --plan" in out


def test_check_help_has_argument_groups(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["check", "--help"])
    out = capsys.readouterr().out
    for header in ("basic:", "topic mapping:", "duration and performance:", "advanced thresholds"):
        assert header in out


def test_check_flags_keep_defaults() -> None:
    parser = _build_parser()
    args = parser.parse_args(["check", "bag", "--plan"])
    assert args.plan is True
    assert args.sigma_k == 3.0
    assert args.fail_on == "fail"


def test_unknown_command_suggests_closest(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["chek", "bag"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unknown command 'chek'" in err
    assert "Did you mean: check" in err


def test_no_arguments_prints_the_guide_and_stays_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([]) == 2
    err = capsys.readouterr().err
    for command in ("demo check", "check my_bag/ --plan", "estimate my_bag/", "drift day1/"):
        assert f"calibrex {command}" in err


@pytest.mark.parametrize("command", ["demo", "check", "estimate", "drift"])
def test_missing_arguments_print_examples_instead_of_the_full_usage(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main([command])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"calibrex {command}: error: the following arguments are required" in err
    assert "try:\n" in err and f"calibrex {command} --help" in err
    assert len(err.splitlines()) < 12


def test_starter_commands_parse() -> None:
    """Every command the guide and the examples suggest is a valid command line."""

    lines = [line for line in WELCOME.splitlines() if line.startswith("      calibrex ")]
    lines += [example for examples in STARTER_EXAMPLES.values() for example in examples]
    assert len(lines) >= 10
    for line in lines:
        command = re.split(r"\s{2,}", line.strip())[0]
        _build_parser().parse_args(shlex.split(command)[1:])


def test_beginner_demos_come_first(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["demo", "--help"])
    out = capsys.readouterr().out
    assert out.index("  check ") < out.index("  kitti-check ") < out.index("  livox-evidence ")


def test_a_wrong_bag_path_says_what_to_give(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def error(path: Path) -> str:
        assert main(["check", str(path), "--plan"]) == 2
        return capsys.readouterr().err

    assert "bag not found" in error(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "no bag in this directory" in error(empty) and "Did you mean" not in error(empty)
    (tmp_path / "notes.txt").write_text("not a bag", encoding="utf-8")
    assert "not a bag file" in error(tmp_path / "notes.txt")
    day = tmp_path / "recordings" / "day1"
    day.mkdir(parents=True)
    (day / "metadata.yaml").write_text("{}", encoding="utf-8")
    (tmp_path / "recordings" / "old.bag").write_bytes(b"")
    message = error(tmp_path / "recordings")
    assert f"Did you mean: {day}, {tmp_path / 'recordings' / 'old.bag'}?" in message
