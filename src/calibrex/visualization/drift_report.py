"""Self-contained HTML report of a ``slac.calibration_drift`` artifact.

One card per pair; per axis an error-bar chart of each bag's estimate (value
+- std) with the minimum detectable change drawn as a band around the weighted
mean, so a reader sees at a glance whether the bags agree and how big a change
could have been seen at all.
"""

from __future__ import annotations

import html
from pathlib import Path

from calibrex.check.drift import change_text, estimate_text, unit_scale
from calibrex.core.calibration_drift import (
    CalibrationDriftArtifact,
    DriftAxisRecord,
    DriftPairRecord,
)
from calibrex.visualization.japanese import ReportLanguage, japanese_report
from calibrex.visualization.redaction import PathRedactor, argument_paths

_STYLE = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#5b6570;--card:#f6f8fa;--line:#d0d7de;
--stable:#1a7f37;--drift:#cf222e;--inconclusive:#9a6700;--dot:#0969da;--band:#0969da22}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d1117;--fg:#e6edf3;
--muted:#8b949e;--card:#161b22;--line:#30363d;--stable:#3fb950;--drift:#ff7b72;
--inconclusive:#d29922;--dot:#58a6ff;--band:#58a6ff33}}
:root[data-theme="dark"]{--bg:#0d1117;--fg:#e6edf3;--muted:#8b949e;--card:#161b22;--line:#30363d;
--stable:#3fb950;--drift:#ff7b72;--inconclusive:#d29922;--dot:#58a6ff;--band:#58a6ff33}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;
max-width:960px;padding:24px 16px}
h1{font-size:1.4rem;margin:0 0 4px}.muted{color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;
margin:16px 0}
.badge{font-weight:600}.stable{color:var(--stable)}.drift{color:var(--drift)}
.inconclusive{color:var(--inconclusive)}
table{border-collapse:collapse;width:100%;font-size:.9rem}
td,th{padding:3px 8px;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}
*{box-sizing:border-box}h1,h2,p,li,.bag{overflow-wrap:anywhere}
h2{font-size:1.15rem;margin:0 0 6px}h3{font-size:1rem;margin:16px 0 4px}
.chart .row{display:grid;grid-template-columns:minmax(0,17em) minmax(0,1fr);gap:0 12px;
font-size:.85rem;line-height:1.3}
.bag{padding:4px 0}
.track{position:relative;min-height:22px;overflow:hidden}.track i{position:absolute}
.band{top:0;bottom:0;background:var(--band)}
.std{top:50%;height:2px;margin-top:-1px;background:var(--dot)}
.dot{top:50%;width:8px;height:8px;margin:-4px 0 0 -4px;border-radius:50%;background:var(--dot)}
.scale{display:flex;justify-content:space-between}
/* a phone: the rows of the table become blocks and the charts go under the bag names */
@media (max-width:640px){
table,tbody,tr{display:block}thead{display:none}
tr{border-bottom:1px solid var(--line);padding:6px 0}
td{display:inline-block;border:0;padding:0 12px 0 0;text-align:left}
td:first-child{font-weight:600}
td[data-label]::before{content:attr(data-label) " ";color:var(--muted)}
.chart .row{grid-template-columns:minmax(0,1fr)}
.track{height:22px}}
"""


def _axis_chart(axis: DriftAxisRecord, bag_names: list[str]) -> str:
    used = [o for o in axis.observations if o.used and o.value is not None and o.std is not None]
    if len(used) < 2:
        return ""
    scale, unit = unit_scale(axis.unit)
    lows = [(o.value or 0.0) * scale - (o.std or 0.0) * scale for o in used]
    highs = [(o.value or 0.0) * scale + (o.std or 0.0) * scale for o in used]
    mean = (axis.weighted_mean or 0.0) * scale
    half = (axis.minimum_detectable_change or axis.floor) * scale / 2.0
    lo = min(min(lows), mean - half)
    hi = max(max(highs), mean + half)
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad

    def x(value: float) -> float:
        return (value - lo) / (hi - lo) * 100.0

    left, right = x(mean - half), x(mean + half)
    band = f'<i class="band" style="left:{left:.2f}%;width:{right - left:.2f}%"></i>'
    rows = []
    for name in bag_names:
        obs = next((o for o in used if o.bag == name), None)
        text, mark = "not observed", ""
        if obs is not None and obs.value is not None and obs.std is not None:
            v, s = obs.value * scale, obs.std * scale
            text = f"{estimate_text(obs.value, obs.std, axis.unit)} {unit}"
            mark = (
                f'<i class="std" style="left:{x(v - s):.2f}%;width:{x(v + s) - x(v - s):.2f}%"></i>'
                f'<i class="dot" style="left:{x(v):.2f}%"></i>'
            )
        rows.append(
            f'<div class="row"><span class="bag">{html.escape(name)}'
            f'<br><span class="muted">{text}</span></span>'
            f'<span class="track">{band}{mark}</span></div>'
        )
    return (
        f'<div class="chart"><h3>{html.escape(axis.name)}</h3>{"".join(rows)}'
        f'<div class="row muted"><span></span><span class="scale"><span>{lo:.3g}</span>'
        f"<span>{hi:.3g} {unit}</span></span></div></div>"
    )


def _pair_card(pair: DriftPairRecord, bag_names: list[str], redact: PathRedactor) -> str:
    rows = []
    charts = []
    for axis in [*pair.axes, *([pair.time_offset] if pair.time_offset is not None else [])]:
        scale, unit = unit_scale(axis.unit)
        diff = "-" if axis.max_abs_difference is None else f"{axis.max_abs_difference * scale:.3f}"
        floor = (
            "-"
            if axis.minimum_detectable_change is None
            else f"{axis.minimum_detectable_change * scale:.3f}"
        )
        p = "-" if axis.p_value is None else f"{axis.p_value:.2g}"
        rows.append(
            f'<tr><td>{axis.name} ({unit})</td><td data-label="bags">{axis.bags_observed}</td>'
            f'<td data-label="max |diff|">{diff}</td>'
            f'<td data-label="min detectable">{floor}</td><td data-label="chi2 p">{p}</td>'
            f'<td class="badge {axis.status}">{axis.status}</td></tr>'
        )
        charts.append(_axis_chart(axis, bag_names))
    detail = ""
    if pair.verdict == "drift":
        who = ", ".join(pair.deviating_bags) or "cannot be attributed to one bag"
        detail = f"<p>Deviating: {html.escape(who)}</p>"
        for change in pair.changes:
            detail += f"<p class='muted'>{html.escape(change_text(change))}</p>"
    if pair.reason:
        detail += f"<p>{html.escape(redact(pair.reason))}</p>"
    if pair.time_offset_skipped:
        detail += (
            "<p class='muted'>time offset not compared: "
            f"{html.escape(redact(pair.time_offset_skipped))}</p>"
        )
    if any(charts):
        charts.append(
            "<p class='muted'>Dot and line: estimate and std. Shaded: minimum detectable change "
            "around the weighted mean.</p>"
        )
    frames = (
        f" <span class='muted'>T_{html.escape(pair.parent_frame or '')}_"
        f"{html.escape(pair.child_frame or '')}</span>"
        if pair.parent_frame
        else ""
    )
    return (
        f'<div class="card"><h2>{html.escape(pair.pair)}: '
        f'<span class="badge {pair.verdict}">{pair.verdict}</span>{frames}</h2>{detail}'
        "<table><thead><tr><th>axis</th><th>bags</th><th>max |diff|</th><th>min detectable</th>"
        "<th>chi2 p</th><th>status</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + "".join(charts)
        + "</div>"
    )


def render_drift_html(
    artifact: CalibrationDriftArtifact,
    *,
    redact_paths: bool = False,
    language: ReportLanguage = "en",
) -> str:
    """The report as one HTML string.

    With ``redact_paths`` the paths in it are shortened to their last part; the names of the
    recordings stay. ``language="ja"`` gives the page in Japanese.
    """

    redact = PathRedactor(
        enabled=redact_paths,
        paths=[*(b.path for b in artifact.bags), *argument_paths(artifact.provenance.command)],
    )
    names = [b.name for b in artifact.bags]
    steps = "".join(f"<li>{html.escape(redact(s))}</li>" for s in artifact.next_steps)
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Calibration drift</title><style>{_STYLE}</style></head><body>"
        f"<h1>Calibration drift: <span class='badge {artifact.overall_verdict}'>"
        f"{artifact.overall_verdict}</span></h1>"
        f"<p class='muted'>{len(names)} bags: {html.escape(', '.join(names))}. "
        f"A change is flagged beyond max({artifact.thresholds.sigma_k:g} sigma, floor) with "
        f"chi-square p &lt; {artifact.thresholds.chi2_alpha:g}. "
        f"{html.escape(artifact.schema_version)}, calibrex "
        f"{html.escape(artifact.provenance.generator_version)}.</p>"
        + (
            "".join(_pair_card(p, names, redact) for p in artifact.pairs)
            or "<p>no pair could be estimated in any bag</p>"
        )
        + (f"<h3>Next steps</h3><ul>{steps}</ul>" if steps else "")
        + "<h3>Provenance</h3><ul class='muted'>"
        + "".join(f"<li>{html.escape(redact(n))}</li>" for n in artifact.provenance.notes)
        + "".join(
            f"<li>{html.escape(b.name)}: input sha256 {b.input_sha256[:12]}</li>"
            for b in artifact.bags
        )
        + "</ul></body></html>"
    )
    return japanese_report(page) if language == "ja" else page


def write_drift_html(
    artifact: CalibrationDriftArtifact,
    path: Path,
    *,
    redact_paths: bool = False,
    language: ReportLanguage = "en",
) -> None:
    """Write the report to ``path``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    page = render_drift_html(artifact, redact_paths=redact_paths, language=language)
    path.write_text(page, encoding="utf-8")
