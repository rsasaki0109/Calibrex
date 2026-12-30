"""The Japanese version of the HTML reports of calibrex check, estimate and drift.

The reports are written in English and the English text itself is the key to its Japanese
(``resources/japanese_reports.json``), so a text nobody has translated is shown as it was
written, and the English report does not depend on this module. The browser pages work the same
way (``docs/app/i18n.js``) and share the ``sentences`` of that file, through
``tools/build_check_reasons_ja.py``.

In the file, ``markup`` holds texts with tags inside them, as they stand in the page, ``texts``
the labels of the reports and ``sentences`` the reasons, notes and next steps an artifact holds.
A ``{placeholder}`` takes any text, ``{n}``, ``{m}`` and ``{k}`` a number, and ``{rest}`` is
translated in turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from functools import lru_cache
from html import escape
from importlib import resources
from typing import Literal

ReportLanguage = Literal["en", "ja"]

_TAG = re.compile(r"(<[^>]*>)")
_NAME = re.compile(r"</?([a-zA-Z0-9]+)")
_HOLE = re.compile(r"\{(\w+)\}")
_NUMBER = r"([-\u2212+]?[\d.,]+(?:e[-+]?\d+)?|—)"
_DOT = re.compile(r"(\s?&middot;\s?)")
_REASON = re.compile(r"(?<!&lt)(?<!&gt)(?<!&amp); ")  # not the end of an escaped character
_SENTENCE_END = re.compile(r"(?<=[.!?]) (?=[A-Z0-9])")
_ATTRIBUTE = re.compile(r'\b(data-label|alt|title|aria-label)="([^"]*)"')
# Japanese breaks between any two characters: keep the words of a table's narrow headers whole.
_STYLE = "th{word-break:keep-all}"
# Tags that can stand inside a sentence, and elements whose text is not prose.
_INLINE = frozenset({"a", "b", "code", "strong"})
_VERBATIM = frozenset({"code", "pre", "script", "style"})

_Rule = tuple[re.Pattern[str], tuple[str, ...], str]


def _escaped(text: str) -> str:
    return escape(text, quote=False)


def _rule(english: str, japanese: str) -> _Rule:
    names = tuple(_HOLE.findall(english))
    parts = [re.escape(part) for part in _HOLE.split(english)[::2]]
    pattern = parts[0]
    for name, part in zip(names, parts[1:], strict=True):
        pattern += (_NUMBER if name in {"n", "m", "k"} else r"(.+?)") + part
    return re.compile(pattern, re.DOTALL), names, japanese


@lru_cache(maxsize=1)
def _texts() -> tuple[dict[str, str], list[_Rule]]:
    """The whole texts and the patterns, as they stand in a page: with &, < and > escaped."""

    source = resources.files("calibrex.resources").joinpath("japanese_reports.json")
    data: dict[str, dict[str, str]] = json.loads(source.read_text(encoding="utf-8"))
    exact: dict[str, str] = {}
    rules: list[_Rule] = []

    def add(texts: Mapping[str, str], form: Callable[[str], str]) -> None:
        for english, japanese in texts.items():
            if _HOLE.search(english):
                rules.append(_rule(form(english), form(japanese)))
            else:
                exact[form(english)] = form(japanese)

    add(data["markup"], str)
    add(data["texts"], _escaped)
    add(data["sentences"], _escaped)
    return exact, rules


@lru_cache(maxsize=4096)
def _translate(text: str) -> str:
    """The Japanese of one text of the page, or ``text`` itself; {rest} is translated in turn."""

    exact, rules = _texts()
    if text in exact:
        return exact[text]
    for pattern, names, japanese in rules:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        values = {
            name: _translate(value) if name == "rest" else value
            for name, value in zip(names, match.groups(), strict=True)
        }
        pieces = _HOLE.split(japanese)
        return "".join(values[piece] if i % 2 else piece for i, piece in enumerate(pieces))
    # Several facts, reasons or sentences in one text: each on its own.
    parts = _DOT.split(text)
    if len(parts) > 1:
        return "".join(part if i % 2 else _translate(part) for i, part in enumerate(parts))
    parts = _REASON.split(text)
    if len(parts) > 1 and (translated := [_translate(part) for part in parts]) != parts:
        return "; ".join(translated)
    parts = _SENTENCE_END.split(text)
    if len(parts) > 1 and (translated := [_translate(part) for part in parts]) != parts:
        joined = translated[0]
        for part in translated[1:]:
            joined += ("" if joined.endswith("。") else " ") + part
        return joined
    return text


def _in_place(text: str) -> str:
    core = " ".join(text.split())
    if not core:
        return text
    core = core.replace("&#x27;", "'").replace("&quot;", '"')
    translated = _translate(core)
    if translated == core:
        return text
    lead, trail = text[: len(text) - len(text.lstrip())], text[len(text.rstrip()) :]
    return lead + translated + trail


def _attributes(tag: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return f'{match[1]}="{_in_place(match[2]).replace(chr(34), "&quot;")}"'

    return _ATTRIBUTE.sub(replace, tag)


def _run(tokens: list[str]) -> str:
    """Text with the tags inside it: one text if it is known as a whole, else piece by piece."""

    whole = "".join(tokens)
    if len(tokens) == 1:
        return _in_place(whole)
    translated = _in_place(whole)
    if translated != whole:
        return translated
    out: list[str] = []
    verbatim = 0
    for token in tokens:
        name = _NAME.match(token)
        if name is not None:
            if name[1] in _VERBATIM:
                verbatim += -1 if token.startswith("</") else 1
            out.append(token)
        else:
            out.append(token if verbatim else _in_place(token))
    return "".join(out)


def japanese_report(page: str) -> str:
    """The Japanese of an HTML report that calibrex wrote in English."""

    out: list[str] = []
    run: list[str] = []
    inside: str | None = None  # the <style>, <script> or <pre> being copied

    def flush() -> None:
        if run:
            out.append(_run(run))
            run.clear()

    for token in _TAG.split(page):
        if not token:
            continue
        tag = _NAME.match(token)
        name = tag[1].lower() if tag else None
        if inside is not None:
            out.append(token)
            if name == inside and token.startswith("</"):
                inside = None
        elif name in _INLINE or (name is None and not token.startswith("<!")):
            run.append(token)
        else:
            flush()
            if name in _VERBATIM and not token.startswith("</"):
                inside = name
            if name == "html" and not token.startswith("</"):
                token = re.sub(r"""lang=(["'])en\1""", r"lang=\1ja\1", token)
            if name == "style" and not token.startswith("</"):
                token += _STYLE
            out.append(_attributes(token))
    flush()
    return "".join(out)
