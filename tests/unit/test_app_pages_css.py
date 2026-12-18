"""The browser pages under docs/app share app.css; keep its header intact and its links fresh."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "docs/app"


def test_the_header_bar_resets_the_progress_bar_rule() -> None:
    # app.css also styles progress bars as .bar (10 px tall, clipped); the header's .bar must undo
    # every property of that rule, or the navigation collapses into a 10 px pale pill.
    css = (APP / "app.css").read_text(encoding="utf-8")
    progress = re.search(r"^\.bar \{([^}]*)\}", css, re.M)
    header = re.search(r"\.site-header \.bar \{([^}]*)\}", css)
    assert progress and header
    progress_props = {p.split(":")[0].strip() for p in progress.group(1).split(";") if p.strip()}
    header_props = {p.split(":")[0].strip() for p in header.group(1).split(";") if p.strip()}
    assert progress_props <= header_props, progress_props - header_props


def test_every_app_page_links_the_current_stylesheet() -> None:
    version = hashlib.sha256((APP / "app.css").read_bytes()).hexdigest()[:12]
    pages = sorted(APP.glob("*.html"))
    assert pages
    for page in pages:
        html = page.read_text(encoding="utf-8")
        links = re.findall(r'href="app\.css[^"]*"', html)
        assert links == [f'href="app.css?v={version}"'], (page.name, links)
