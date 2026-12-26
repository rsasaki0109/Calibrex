"""The Japanese getting-started page must follow the English one."""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _page(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def _blocks(page: str) -> list[str]:
    """The fenced blocks, without the shell comments, which are translated."""

    blocks = re.findall(r"^```\w+\n(.*?)^```", page, flags=re.M | re.S)
    return [re.sub(r"\s+# .*$", "", block, flags=re.M) for block in blocks]


def _first_cells(page: str) -> list[list[str]]:
    """The code spans of the first cell of each table row: verdicts and messages."""

    rows = [line.split("|")[1] for line in page.splitlines() if line.startswith("|")]
    return [re.findall(r"`([^`]+)`", row) for row in rows]


def test_the_japanese_page_has_the_same_commands_verdicts_and_messages() -> None:
    english, japanese = _page("getting_started.md"), _page("getting_started_ja.md")
    assert len(_blocks(english)) >= 7
    assert _blocks(japanese) == _blocks(english)
    assert _first_cells(japanese) == _first_cells(english)


def test_the_two_pages_link_to_each_other() -> None:
    assert "(getting_started_ja.md)" in _page("getting_started.md")
    assert "(getting_started.md)" in _page("getting_started_ja.md")
