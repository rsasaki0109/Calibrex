"""The SOTA tables of the README and the results overview match the committed leaderboard."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEADERBOARD = ROOT / "docs/assets/sota_leaderboard.json"
PAIRS = json.loads(LEADERBOARD.read_text(encoding="utf-8"))["pairs"]
ROW = re.compile(r"^\| `([a-z_-]+)`[^|]*\| ([^|]+) \|", flags=re.MULTILINE)


def _rows(path: str, heading: str) -> list[tuple[str, str]]:
    text = (ROOT / path).read_text(encoding="utf-8")
    section = text.split(f"{heading}\n", maxsplit=1)[1].split("\n#", maxsplit=1)[0]
    return ROW.findall(section)


def _counts(pair: dict[str, object]) -> str:
    counts = [
        f"{word} {pair[f'{word}_claims']}"
        for word in ("supported", "refuted")
        if pair[f"{word}_claims"]
    ]
    return ", ".join(counts) or "no_claim"


def test_the_readme_lists_the_standing_of_every_target_pair() -> None:
    rows = _rows("README.md", "### Pre-registered SOTA audits")
    expected = {pair["pair_id"]: pair["standing"] for pair in PAIRS if pair["target"]}
    assert len(rows) == len(expected)
    assert dict(rows) == expected


def test_the_overview_counts_the_audits_of_every_target_pair() -> None:
    rows = _rows("docs/benchmarks/overview.md", "## Pre-registered SOTA audits")
    expected = {pair["pair_id"]: _counts(pair) for pair in PAIRS if pair["target"]}
    assert len(rows) == len(expected)
    assert dict(rows) == expected
