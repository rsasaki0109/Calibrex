"""Grouped ``--help`` output and unknown-command suggestions for the Calibrex CLI.

This only changes how the command list is *presented*. Every subcommand keeps its
name and dispatch (``set_defaults(func=...)``); commands not listed in
``COMMAND_GROUPS`` are shown under "Other commands" so a new command is never hidden.
"""

from __future__ import annotations

import argparse
import difflib
import re
from collections.abc import Iterable
from typing import NoReturn

COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Start here",
        ("demo", "check", "estimate", "drift", "doctor"),
    ),
    (
        "Calibrate from a config file",
        ("init", "inspect", "calibrate", "render"),
    ),
    (
        "Per-pair calibration",
        (
            "imu-lidar",
            "camera-imu",
            "intrinsics",
            "lidar-lidar",
            "lidar-vehicle",
            "imu-vehicle",
            "gnss-lidar",
            "gnss-imu",
            "lidar-wheel",
            "ins-lidar",
            "camera-lidar",
        ),
    ),
    (
        "Evidence and CI",
        (
            "validate",
            "verify",
            "assess",
            "evidence",
            "ci",
            "evaluate",
            "compare",
            "report-compare",
            "window-consistency",
            "calibration-readiness",
            "lifecycle",
            "schema",
            "metrics",
            "report",
        ),
    ),
    (
        "Data and conversion",
        (
            "convert",
            "kitti",
            "public-datasets",
            "capture",
            "export",
            "autoware",
            "visualize",
            "external-run",
        ),
    ),
    (
        "Research, benchmarking and services",
        (
            "benchmark",
            "sota",
            "compile",
            "trajectory",
            "trajectory-window-drift",
            "continuous-time-lidar-pair",
            "replay",
            "multi-lidar-service",
            "camera-imu-service",
            "radar-service",
        ),
    ),
)

DOCS_URL = "https://rsasaki0109.github.io/Calibrex/getting_started/"

WELCOME = f"""\
Calibrex checks the sensor calibration of a robot against a recording (ROS 2 or ROS 1 bag).
Which one are you?

  No bag at hand, just looking
      calibrex demo check                       simulated data, no download, a few seconds
  I have a bag and a calibration
      calibrex check my_bag/ --plan             which sensor pairs can be checked, in seconds
      calibrex check my_bag/ --max-duration-s 120 --html check.html
  I have a bag but no calibration
      calibrex estimate my_bag/ --output est/   measure one from the bag
  I have several bags of one rig
      calibrex drift day1/ day2/ --output drift/

All commands: calibrex --help
Guide:        {DOCS_URL}
"""

# Shown when a command is run without the arguments it needs.
STARTER_EXAMPLES: dict[str, tuple[str, ...]] = {
    "calibrex demo": (
        "calibrex demo check         simulated data, no download, a few seconds",
        "calibrex demo kitti-check   a real car recording, about 650 MB to download",
    ),
    "calibrex check": (
        "calibrex check my_bag/ --plan               which pairs can be checked, in seconds",
        "calibrex check my_bag/ --html check.html    check them (--tf FILE: your calibration)",
        "calibrex demo check                         no bag yet? try simulated data",
    ),
    "calibrex estimate": (
        "calibrex estimate my_bag/ --plan            which pairs can be estimated, in seconds",
        "calibrex estimate my_bag/ --output est/     estimate them, export est/frames.yaml",
    ),
    "calibrex drift": ("calibrex drift day1/ day2/ --output drift/  two or more bags of one rig",),
}

HELP_EPILOG = f"""\
examples:
  calibrex demo check                   see a pass and a fail on simulated data
  calibrex check bag/ --plan            list which sensor pairs a bag can check
  calibrex check bag/ --html out.html   audit the deployed calibration against a bag
  calibrex doctor                       verify the environment
  calibrex <command> --help             options of one command

new here? {DOCS_URL}
"""


def _grouped(names: Iterable[str]) -> list[tuple[str, list[str]]]:
    remaining = list(names)
    sections: list[tuple[str, list[str]]] = []
    for title, members in COMMAND_GROUPS:
        present = [name for name in members if name in remaining]
        if present:
            sections.append((title, present))
    placed = {name for _, members in sections for name in members}
    other = [name for name in remaining if name not in placed]
    if other:
        sections.append(("Other commands", other))
    return sections


class GroupedHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Render the top-level subcommand list in titled sections."""

    def _format_action(self, action: argparse.Action) -> str:
        if not isinstance(action, argparse._SubParsersAction):
            return super()._format_action(action)
        helps = {choice.dest: choice for choice in action._choices_actions}
        parts: list[str] = []
        for title, names in _grouped(action.choices):
            parts.append(f"{title}:\n")
            self._indent()
            for name in names:
                sub = helps.get(name)
                if sub is None:
                    parts.append(f"{' ' * self._current_indent}{name}\n")
                else:
                    parts.append(self._format_action(sub))
            self._dedent()
            parts.append("\n")
        return "".join(parts)


class CalibrexArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that suggests the closest command for a mistyped one."""

    def format_help(self) -> str:
        text = super().format_help()
        if self.formatter_class is GroupedHelpFormatter:
            # The grouped command list carries its own section titles.
            text = text.replace("positional arguments:\n", "", 1)
        return text

    def error(self, message: str) -> NoReturn:
        match = re.search(r"invalid choice: '([^']*)'", message)
        choices: list[str] = []
        for action in self._actions:
            if isinstance(action, argparse._SubParsersAction):
                choices = list(action.choices)
        if match and choices:
            typed = match.group(1)
            close = difflib.get_close_matches(typed, choices, n=3, cutoff=0.7)
            message = f"unknown command '{typed}'"
            if close:
                message += f". Did you mean: {', '.join(close)}?"
            message += f"\nRun '{self.prog} --help' to list the commands."
        examples = STARTER_EXAMPLES.get(self.prog)
        if message.startswith("the following arguments are required") and examples:
            # The full usage of these commands is dozens of lines and would bury the examples.
            lines = [f"{self.prog}: error: {message}", "", "try:"]
            lines += [f"  {example}" for example in examples]
            lines += ["", f"all options: {self.prog} --help"]
            self.exit(2, "\n".join(lines) + "\n")
        super().error(message)


CHECK_ARGUMENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "basic",
        (
            "--tf",
            "--vehicle-frame",
            "--plan",
            "--write-frames-template",
            "--pairs",
            "--output",
            "--html",
            "--json",
            "--quiet",
            "--fail-on",
        ),
    ),
    ("topic mapping", ("--frame-map", "--topic-kind", "--camera")),
    (
        "duration and performance",
        (
            "--max-duration-s",
            "--gnss-max-duration-s",
            "--cache-dir",
            "--no-cache",
            "--scan-memory-mb",
            "--evidence-dir",
        ),
    ),
)
CHECK_ADVANCED_TITLE = "advanced thresholds and estimator modes"


def group_arguments(
    parser: argparse.ArgumentParser,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    rest_title: str,
) -> None:
    """Regroup an already-populated parser's optional arguments for ``--help``.

    Flags not named in ``groups`` (including ones added later) land in ``rest_title``.
    Names, defaults and parsing are untouched; only help sections change.
    """

    movable = [
        a for a in parser._actions if a.option_strings and not isinstance(a, argparse._HelpAction)
    ]
    for default_group in parser._action_groups:
        default_group._group_actions = [a for a in default_group._group_actions if a not in movable]
    by_flag = {a.option_strings[0]: a for a in movable}
    used: set[str] = set()
    for title, flags in groups:
        group = parser.add_argument_group(title)
        for flag in flags:
            action = by_flag.get(flag)
            if action is not None:
                group._group_actions.append(action)
                used.add(flag)
    rest = [a for flag, a in by_flag.items() if flag not in used]
    if rest:
        parser.add_argument_group(rest_title)._group_actions.extend(rest)
