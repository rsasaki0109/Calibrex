"""The short clips for social media show only simulated scenes, with the verdicts they checked."""

from __future__ import annotations

import re
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(REPO / "tools"))
    import social_video

    return social_video


def test_a_verdict_stands_only_on_frames_drawn_with_a_checked_calibration(tool: ModuleType) -> None:
    errors = [0.0, 0.0, 1.7, 3.97, 4.0, 2.0, 0.04, 0.0]
    assert tool.verdicts(errors) == [None, None, None, "fail", "fail", None, "pass", "pass"]
    off, wrong, right = tool.WORDS["en"]["camera"]
    off = off.format(deg=4)
    said = tool.lines("camera", errors, "en")
    assert said == [off, off, off, wrong, wrong, wrong, right, right]


def test_the_clip_is_short_and_its_scenes_play_forwards(tool: ModuleType) -> None:
    picks = [pick.split(":") for pick in tool.picks()]
    assert 15 <= (len(picks) + tool.END_FRAMES) / tool.FPS <= 20
    for scene in tool.SPANS:
        frames = [int(k) for name, k in picks if name == scene]
        assert frames == sorted(set(frames))


def test_both_languages_say_the_same_and_name_the_simulation(tool: ModuleType) -> None:
    english, japanese = tool.WORDS["en"], tool.WORDS["ja"]
    assert english.keys() == japanese.keys()
    for key in english:
        fields = [re.findall(r"{[^}]*}", str(words[key])) for words in (english, japanese)]
        assert fields[0] == fields[1], key
    assert "Simulated" in english["credit"]
    assert "シミュレーション" in japanese["credit"]


@pytest.mark.parametrize("shape", ["wide", "tall"])
@pytest.mark.parametrize("lang", ["en", "ja"])
@pytest.mark.parametrize("fonts", ["installed", "fallback"])
def test_every_frame_has_the_size_and_the_words_fit(
    tool: ModuleType, shape: str, lang: str, fonts: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    if fonts == "fallback":  # as on a machine without Inter, whose letters are narrower
        import promo_video

        monkeypatch.setattr(promo_video, "FONT_DIRS", ())

    picture = Image.new("RGB", (1920, 1080), tool.BG)
    width, height = tool.SIZES[shape]
    texts = [(s, t.format(deg=10)) for s in tool.SPANS for t in tool.WORDS[lang][s]]
    for scene, said in texts:
        frame = tool.compose(shape, lang, picture, scene, 100, said, 10.0, "fail")
        assert frame.size == (width, height)
        # Nothing is written at the very edge, where it would be cut off.
        for edge in ((0, 0, 30, height), (width - 30, 0, width, height)):
            assert frame.crop(edge).getcolors() == [(30 * height, tool.BG)], (scene, said)
    assert tool.end_card(shape, lang).size == (width, height)
