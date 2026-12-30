"""``--report-lang ja``: the HTML reports in Japanese, and their dictionary."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from tests.unit import test_check_drift as drift_fixture
from tests.unit.check_fixtures import default_tf, write_check_bag
from tests.unit.test_check_estimate import _imu_lidar_full, _install

from calibrex.cli.main import main
from calibrex.visualization.japanese import japanese_report

ROOT = Path(__file__).resolve().parents[2]
TEXTS: dict[str, dict[str, str]] = json.loads(
    (ROOT / "src/calibrex/resources/japanese_reports.json").read_text(encoding="utf-8")
)
JAPANESE = re.compile("[ぁ-んァ-ヶ一-龠]")
HOLE = re.compile(r"\{(\w+)\}")


def _prose(page: str) -> list[str]:
    """The English sentences a reader sees: texts of three words or more without Japanese."""

    body = re.sub(r"<(style|script|pre|code)\b.*?</\1>", "", page, flags=re.DOTALL)
    body = re.sub(r"&\w+;", " ", body)
    texts = [" ".join(text.split()) for text in re.split(r"<[^>]*>", body)]
    word = re.compile(r"(?<![\w/.-])(?!roll|pitch|yaw)[a-z]{2,}(?![\w/.-])")
    return [t for t in texts if len(word.findall(t)) >= 3 and not JAPANESE.search(t)]


def _outline(page: str) -> list[str]:
    """The elements of a page with their classes, in order,"""

    return re.findall(r"<[a-z0-9]+(?: class=[\"'][^\"']*[\"'])?", page)


def test_the_reports_of_check_estimate_and_drift_come_in_japanese(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    _install(monkeypatch, {"imu-lidar": _imu_lidar_full})
    check = ["check", str(bag), "--no-cache", "-q", "--fail-on", "never", "--output", "check.json"]
    estimate = ["estimate", str(bag), "--no-cache", "-q", "--output", "est"]
    assert main([*check, "--html", "check_ja.html", "--report-lang", "ja"]) == 0
    main([*estimate, "--html", "estimate_ja.html", "--report-lang", "ja"])
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, {"imu-lidar": drift_fixture._stub})
    bags = [str(write_check_bag(tmp_path / f"rec{n}.db3")) for n in (1, 2, 3)]
    drift_fixture._set_errors((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
    drift = ["drift", *bags, "--no-cache", "-q", "--output", "drift", "--fail-on", "never"]
    assert main([*drift, "--html", "drift_ja.html", "--report-lang", "ja"]) == 0
    sources = {
        "check": "check.json",
        "estimate": "est/bag_estimate.json",
        "drift": "drift/calibration_drift.json",
    }
    for name, source in sources.items():
        for lang in ("en", "ja"):
            argv = ["render", source, "--html", str(tmp_path / f"{name}_{lang}_again.html")]
            assert main([*argv, "--report-lang", lang]) == 0
        english = Path(f"{name}_en_again.html").read_text(encoding="utf-8")
        japanese = Path(f"{name}_ja_again.html").read_text(encoding="utf-8")
        assert not JAPANESE.search(re.sub("<script>.*?</script>", "", english, flags=re.DOTALL))
        assert re.search("lang=[\"']en[\"']", english) and re.search("lang=[\"']ja[\"']", japanese)
        assert _outline(japanese) == _outline(english)
        assert _prose(english) and [t for t in _prose(japanese) if "stub" not in t] == []
    page = Path("check_ja.html").read_text(encoding="utf-8")
    assert "総合判定" in page and "設定されている値のずれ / 許容範囲" in page
    assert "計画" not in page and "推定できた" in Path("estimate_ja.html").read_text(
        encoding="utf-8"
    )


def test_unknown_texts_code_and_names_stay_as_they_were_written() -> None:
    page = (
        '<!doctype html><html lang="en"><style>.none { a: b; }</style><h2>Pairs</h2><p>A new note.'
        " None.</p><code>none</code><pre>none</pre><td data-label='x'>/none</td>"
        '<td data-label="verdict">a &lt; b; the estimator produced no estimate</td>'
        "<li><b>roll</b> unchecked: not constrained by the data (reported std 1 deg)</li></html>"
    )
    assert japanese_report(page) == (
        '<!doctype html><html lang="ja"><style>th{word-break:keep-all}.none { a: b; }</style>'
        "<h2>センサーの組</h2><p>A new note. ありません。</p><code>none</code>"
        "<pre>none</pre><td data-label='x'>/none</td>"
        '<td data-label="判定">a &lt; b; 推定値がありません</td>'
        "<li><b>roll</b> 判定なし: この記録では値を十分に絞り込めません"
        "(推定値の標準偏差 1 deg)</li></html>"
    )


def test_values_with_markup_in_them_stay_escaped() -> None:
    text = "topic /a&lt;img src=x&gt; maps to no frame in the candidate tree"
    out = japanese_report(f"<p>{text}</p>")
    assert "<img" not in out and "/a&lt;img src=x&gt;" in out and JAPANESE.search(out)


@pytest.mark.parametrize(
    "argv",
    [["check", "bag"], ["estimate", "bag", "--output", "x"], ["drift", "a", "b", "--output", "x"]],
)
def test_the_language_needs_a_report(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*argv, "--report-lang", "ja"]) != 0
    assert "--report-lang needs --html FILE" in capsys.readouterr().err


def test_translations_keep_the_values_and_the_markup() -> None:
    def tags(text: str) -> list[str]:
        return sorted(re.findall(r"</?(?:b|code|strong)>", text))

    seen: set[str] = set()
    for texts in TEXTS.values():
        for english, japanese in texts.items():
            assert english not in seen, f"translated twice: {english}"
            seen.add(english)
            # {axes} of one sentence repeats the list shown below it
            assert set(HOLE.findall(japanese)) == set(HOLE.findall(english)) - {"axes"}, english
            assert tags(japanese) == tags(english), english
            assert JAPANESE.search(japanese) or english == "{rest}", english


def test_the_english_is_still_what_calibrex_writes() -> None:
    written = "\n".join(
        " ".join(re.sub(r"[\"']\s*\+?\s*\n\s*[rf]*[\"']", "", path.read_text("utf-8")).split())
        for path in sorted((ROOT / "src/calibrex").rglob("*.py"))
        if path.name != "japanese.py"
    )
    composed = {  # put together from words
        "translation not closed: {pairs} do not estimate it",
        "turned by an undetermined rotation deg about its own axes",
        "{n} pair(s) ran: none judged",
        "<b>{pair}</b>: derived ({rest})",
        "<b>{pair}</b>: unusable ({rest})",
        "{bag} vs the others: {deltas}",
        "{bag} vs the other bag: {deltas}",
        "{bag} vs the others: {deltas}; rotation {n} deg",
        "{bag} vs the other bag: {deltas}; rotation {n} deg",
    }
    stale = []
    for english in [text for texts in TEXTS.values() for text in texts]:
        runs: list[str] = []
        for part in HOLE.split(re.sub(r"</?b>", "", english))[::2]:
            words = part.split()
            runs += [" ".join(words[i : i + 3]) for i in range(max(len(words) - 2, 0))]
        found = sum(run in written for run in runs)
        if found < 0.6 * len(runs) and english not in composed:
            stale.append(f"{found} of {len(runs)}: {english}")
    assert stale == []


def test_the_browser_pages_have_the_same_sentences(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import build_check_reasons_ja as builder

    sys.modules.pop("build_check_reasons_ja", None)
    assert builder.TARGET.read_text(encoding="utf-8") == builder.build(), (
        "run python tools/build_check_reasons_ja.py"
    )
