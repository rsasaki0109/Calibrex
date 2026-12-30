"""The pages must work with the released version, which is what ``pip install`` gives.

The site shows the pages of ``main``. A command to copy may use only what the release has, and
a page that mentions a newer option has to say so.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

import calibrex
from calibrex.cli.main import _build_parser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from released_cli import OUTPUT, command_options  # noqa: E402

RELEASE = json.loads(OUTPUT.read_text(encoding="utf-8"))
RELEASED: dict[str, list[str]] = RELEASE["commands"]
CURRENT = command_options(_build_parser())
INTERNAL = {"changelog.md", "development_roadmap.md", "sota_handoff.md", "browser_demo_backlog.md"}
PAGES = sorted(
    page
    for pattern in ("README.md", "docs/*.md", "docs/tutorials/*.md", "examples/**/*.md")
    for page in ROOT.glob(pattern)
    if page.name not in INTERNAL
)
WORKFLOWS = sorted(ROOT.glob("examples/**/*.yml"))


def _commands(text: str) -> list[str]:
    """The ``calibrex`` command lines of a code block, with continued lines joined."""

    lines = [re.sub(r"\s#.*", "", x) for x in re.sub(r"\\\n\s*", " ", text).splitlines()]
    found = [re.search(r"(?:^|[\s'\"(])calibrex\s+([a-z-].*)", line) for line in lines]
    return [match[1] for match in found if match]


def _code_blocks(page: str) -> str:
    return "\n".join(re.findall(r"^\s*```[^\n]*\n(.*?)^\s*```", page, flags=re.M | re.S))


def _problems(text: str) -> list[str]:
    """What the release does not have in the commands of ``text``."""

    problems = []
    for line in _commands(text):
        words = line.split()
        command = ""
        while words and f"{command} {words[0]}".strip() in RELEASED | CURRENT:
            command = f"{command} {words.pop(0)}".strip()
        if not command and not words[0].startswith("-"):
            continue  # a sentence or an output line, not a command
        if command not in RELEASED:
            problems.append(f"calibrex {command}")
            continue
        known = {*RELEASED[command], "--help"}
        used = {word.split("=")[0] for word in words if word.startswith("--") and len(word) > 2}
        problems += [f"calibrex {command}: {option}" for option in sorted(used - known)]
    return problems


def test_the_record_is_of_this_version() -> None:
    # between releases the version stays that of the last one
    assert RELEASE["version"] == calibrex.__version__, "run: python tools/released_cli.py"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_commands_to_copy_work_with_the_release(page: Path) -> None:
    assert _problems(_code_blocks(page.read_text(encoding="utf-8"))) == []


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda p: p.name)
def test_the_example_workflows_work_with_the_release(workflow: Path) -> None:
    assert _problems(workflow.read_text(encoding="utf-8")) == []


def test_a_page_with_a_newer_option_says_so() -> None:
    def options(commands: dict[str, list[str]]) -> set[str]:
        return {option for known in commands.values() for option in known}

    newer = options(CURRENT) - options(RELEASED)
    version = re.escape(RELEASE["version"])
    says_so = re.compile(rf"after {version}|{version} より後")
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        named = {option for option in newer if re.search(rf"{option}(?![\w-])", text)}
        assert not named or says_so.search(text), (
            f"{page.relative_to(ROOT)} names {sorted(named)}, which {RELEASE['version']} does not "
            f'have: say that it needs a version "after {RELEASE["version"]}"'
        )


def test_an_unreleased_option_or_command_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    page = "```bash\ncalibrex check bag/ \\\n  --brand-new x --html a.html  # --other\n```\n--prose"
    assert _problems(_code_blocks(page)) == ["calibrex check: --brand-new"]
    monkeypatch.delitem(RELEASED, "drift")
    assert _problems("calibrex drift day1/ day2/") == ["calibrex drift"]
