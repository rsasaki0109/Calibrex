#!/usr/bin/env python3
"""Record the commands and options of a released version in ``tools/released_cli.json``.

The site shows the documentation of ``main``, while ``pip install calibrex`` gives the last
release. ``tests/unit/test_docs_fit_the_release.py`` compares the two through this file.

Run it when the version is raised for a release::

    python tools/released_cli.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUTPUT = Path(__file__).with_name("released_cli.json")


def command_options(parser: argparse.ArgumentParser, name: str = "") -> dict[str, list[str]]:
    """The long options of every command below ``parser``, by its words after ``calibrex``."""

    found: dict[str, list[str]] = {name: []}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for word, command in action.choices.items():
                found |= command_options(command, f"{name} {word}".strip())
        else:
            found[name] += [option for option in action.option_strings if option.startswith("--")]
    found[name].sort()
    return found


def main() -> None:
    from calibrex import __version__
    from calibrex.cli.main import _build_parser

    record = {"version": __version__, "commands": command_options(_build_parser())}
    OUTPUT.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{OUTPUT}: calibrex {__version__}, {len(record['commands'])} commands")


if __name__ == "__main__":
    main()
