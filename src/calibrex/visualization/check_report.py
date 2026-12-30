"""Self-contained HTML report for ``slac.calibration_check`` artifacts.

One static page, no scripts and no external assets: the overall verdict, a
table of the judged pairs (per-axis error against tolerance, unchecked axes
with their reasons, detectable error, evidence link and digest), the skipped
pairs, the closure loops, the frame the pair errors point to, the candidate
frame tree and the provenance. Overlay images a ``camera-lidar`` pair wrote to the
evidence directory (``calibrex check --html``) are embedded after the pairs table,
each only when its file still matches the digest in the artifact.
Light and dark themes follow ``prefers-color-scheme``.
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
from collections.abc import Sequence
from html import escape
from pathlib import Path

from calibrex.check.runner import shown_notes
from calibrex.core.calibration_check import (
    CalibrationCheckArtifact,
    CheckAxisJudgement,
    CheckClosure,
    CheckFocalComponent,
    CheckFrameEdge,
    CheckPairRecord,
    partial_pass_count,
)
from calibrex.visualization.japanese import ReportLanguage, japanese_report
from calibrex.visualization.redaction import PathRedactor, argument_paths

ARROW = " \u2192 "
_CSS = """
:root {
  --bg: #fbfbfa; --fg: #1b2127; --muted: #5b6770; --line: #d8dde1; --panel: #f1f3f4;
  --pass-bg: #d9f0e3; --pass-fg: #0f5a33; --warn-bg: #fff0c2; --warn-fg: #6a4a00;
  --fail-bg: #ffd9d9; --fail-fg: #7a1616; --inc-bg: #e4e7ea; --inc-fg: #3d474f;
  --bar: #7a8791; --accent: #2b6cb0;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #14181c; --fg: #e4e8eb; --muted: #9aa6af; --line: #333c43; --panel: #1d2329;
    --pass-bg: #163a28; --pass-fg: #8fe0b2; --warn-bg: #43380f; --warn-fg: #f2d37a;
    --fail-bg: #4a1c1c; --fail-fg: #ffb4b4; --inc-bg: #2a3239; --inc-fg: #c1cad1;
    --bar: #8b99a3; --accent: #7db2ee;
  }
}
:root[data-theme="dark"] {
  --bg: #14181c; --fg: #e4e8eb; --muted: #9aa6af; --line: #333c43; --panel: #1d2329;
  --pass-bg: #163a28; --pass-fg: #8fe0b2; --warn-bg: #43380f; --warn-fg: #f2d37a;
  --fail-bg: #4a1c1c; --fail-fg: #ffb4b4; --inc-bg: #2a3239; --inc-fg: #c1cad1;
  --bar: #8b99a3; --accent: #7db2ee;
}
* { box-sizing: border-box; }
.overlays { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 16px; }
.overlay { margin: 0; flex: 1 1 320px; max-width: 540px; }
.overlay img { display: block; width: 100%; height: auto; border-radius: 6px;
  border: 1px solid var(--line); }
.overlay figcaption { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
h3 { font-size: 1rem; margin: 20px 0 4px; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.6rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 32px 0 8px; padding-top: 8px; border-top: 1px solid var(--line); }
p, li { max-width: 80ch; overflow-wrap: anywhere; }
.sub { color: var(--muted); margin: 0 0 16px; overflow-wrap: anywhere; }
code { background: var(--panel); padding: 1px 5px; border-radius: 4px;
  font: 0.88em ui-monospace, SFMono-Regular, Menlo, monospace; overflow-wrap: anywhere; }
a { color: var(--accent); }
.banner { border-radius: 8px; padding: 14px 16px; margin: 12px 0 8px; font-size: 1.05rem; }
.banner strong { font-size: 1.3rem; text-transform: uppercase; letter-spacing: 0.04em; }
.banner ul { margin: 6px 0 0; padding-left: 20px; font-size: 0.92rem; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 10px; font-weight: 700;
  font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.03em; white-space: nowrap; }
.pass { background: var(--pass-bg); color: var(--pass-fg); }
.warn { background: var(--warn-bg); color: var(--warn-fg); }
.fail { background: var(--fail-bg); color: var(--fail-fg); }
.inconclusive, .skipped, .planned { background: var(--inc-bg); color: var(--inc-fg); }
.tablewrap { overflow-x: auto; margin: 8px 0; }
table { border-collapse: collapse; width: 100%; min-width: 640px; }
th, td { border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: left;
  vertical-align: top; }
th { background: var(--panel); font-size: 0.8rem; text-transform: uppercase;
  letter-spacing: 0.03em; color: var(--muted); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.axis { display: grid; grid-template-columns: 4.2em 1fr; gap: 2px 8px; align-items: center;
  margin: 2px 0; min-width: 230px; }
.axis .name { color: var(--muted); }
.meter { position: relative; height: 8px; background: var(--panel); border-radius: 4px;
  border: 1px solid var(--line); overflow: hidden; }
.meter i { position: absolute; left: 0; top: 0; bottom: 0; background: var(--bar); }
.meter i.pass { background: var(--pass-fg); } .meter i.warn { background: var(--warn-fg); }
.meter i.fail { background: var(--fail-fg); }
.meter b { position: absolute; left: 50%; top: -1px; bottom: -1px; width: 1px;
  background: var(--fg); opacity: 0.45; }
.axis .val { grid-column: 2; font-size: 0.82rem; color: var(--muted);
  font-variant-numeric: tabular-nums; }
.note { color: var(--muted); font-size: 0.88rem; }
.unchecked { color: var(--muted); font-size: 0.88rem; margin: 2px 0; }
.caution { background: var(--warn-bg); color: var(--warn-fg); border-radius: 6px;
  padding: 6px 10px; margin: 8px 0; font-size: 0.88rem; overflow-wrap: anywhere; }
.legend { color: var(--muted); font-size: 0.85rem; }
ul.tree, ul.tree ul { list-style: none; margin: 0; padding-left: 20px;
  border-left: 1px solid var(--line); }
ul.tree { border-left: 0; padding-left: 0; }
ul.tree li { margin: 2px 0; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 8px 0; }
dt { color: var(--muted); } dd { margin: 0; overflow-wrap: anywhere; }
details { margin: 8px 0; } summary { cursor: pointer; }
/* a phone: each row becomes a block and each cell names its column */
@media (max-width: 640px) {
  table { min-width: 0; }
  table, tbody, tr, td { display: block; }
  thead { display: none; }
  tr { border-bottom: 1px solid var(--line); padding: 8px 0; }
  td { border-bottom: 0; padding: 3px 0; overflow-wrap: anywhere; }
  td:empty { display: none; }
  td[data-label]:not(:first-child)::before { content: attr(data-label); display: block;
    color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.03em; }
}
"""


def _link(
    label: str, path: str, artifact_dir: Path | None, html_dir: Path | None, redact: PathRedactor
) -> str:
    """``label`` (HTML) as a link to a file of the artifact, relative to the page.

    A redacted page gets no link: the way there names the directories, and whoever receives
    the page does not have the file.
    """

    if artifact_dir is None or html_dir is None or redact.enabled:
        return label
    target = Path(os.path.relpath((artifact_dir / path).resolve(), html_dir.resolve()))
    return f'<a href="{escape(target.as_posix())}">{label}</a>'


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A table of ready HTML cells; on a narrow screen every cell carries its header."""

    head = "".join(f"<th>{escape(name)}</th>" for name in headers)
    labels = [f' data-label="{escape(name)}"' if name else "" for name in headers]
    body = "".join(
        "<tr>"
        + "".join(f"<td{label}>{cell}</td>" for label, cell in zip(labels, row, strict=True))
        + "</tr>"
        for row in rows
    )
    return (
        f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _badge(status: str) -> str:
    return f'<span class="badge {escape(status)}">{escape(status)}</span>'


def _number(value: float, digits: int = 3) -> str:
    if value == 0.0 or not math.isfinite(value):
        return f"{value:g}"
    return f"{value:.{digits}g}"


def _axis_row(axis: CheckAxisJudgement, *, signed: bool = False) -> str:
    fill = min(axis.ratio / 2.0, 1.0) * 100.0
    error = _number(axis.candidate_error) if signed else _number(abs(axis.candidate_error))
    sigma = f", 1&sigma; {_number(axis.estimate_std)}" if axis.estimate_std else ""
    return (
        '<div class="axis">'
        f'<span class="name">{escape(axis.name)}</span>'
        f'<span class="meter" title="{axis.ratio:.2f} x tolerance"><i class="{axis.status}" '
        f'style="width:{fill:.0f}%"></i><b></b></span>'
        f'<span class="val">{error} / {_number(axis.tolerance)} {axis.unit}'
        f"{sigma} ({_number(axis.ratio, 2)}x)"
        f"{'' if axis.status == 'pass' else ' ' + _badge(axis.status)}</span>"
        "</div>"
    )


def _focal_row(item: CheckFocalComponent) -> str:
    fill = min(item.ratio / 2.0, 1.0) * 100.0
    sigma = f", 1&sigma; {_number(item.scale_std * 100.0)} %" if item.scale_std else ""
    return (
        '<div class="axis">'
        f'<span class="name">{escape(item.name)}</span>'
        f'<span class="meter" title="{item.ratio:.2f} x tolerance"><i class="{item.status}" '
        f'style="width:{fill:.0f}%"></i><b></b></span>'
        f'<span class="val">scale {item.scale:.4f}: {_number(abs(item.scale_error) * 100.0)} / '
        f"{_number(item.tolerance * 100.0)} %{sigma} ({_number(item.ratio, 2)}x), "
        f"{_number(item.estimate_px, 4)} px against {_number(item.candidate_px, 4)} px deployed"
        f"{'' if item.status == 'pass' else ' ' + _badge(item.status)}</span>"
        "</div>"
    )


def _evidence_cell(
    pair: CheckPairRecord, artifact_dir: Path | None, html_dir: Path | None, redact: PathRedactor
) -> str:
    if not pair.evidence:
        return '<span class="note">none</span>'
    items = []
    for ref in pair.evidence:
        label = escape(ref.path.rsplit("/", 1)[-1])
        label = _link(label, ref.path, artifact_dir, html_dir, redact)
        cached = " (cache)" if ref.from_cache else ""
        items.append(
            f"<div>{label}{cached}<br><code>sha256 {ref.sha256[:12]}</code> "
            f'<span class="note">{escape(ref.schema_version)}</span></div>'
        )
    return "".join(items)


def _pair_rows(
    artifact: CalibrationCheckArtifact,
    artifact_dir: Path | None,
    html_dir: Path | None,
    redact: PathRedactor,
) -> str:
    rows = []
    for pair in artifact.pairs:
        if pair.status == "skipped":
            continue
        verdict = _badge(pair.status)
        if pair.coverage == "partial" and (
            pair.axes or (pair.focal_scale is not None and pair.focal_scale.components)
        ):
            verdict += '<div class="note">partial coverage</div>'
        axes = "".join(_axis_row(axis) for axis in pair.axes) or '<span class="note">none</span>'
        unchecked = "".join(
            f'<div class="unchecked"><b>{escape(item.name)}</b> unchecked: '
            f"{escape(redact(item.reason))}</div>"
            for item in pair.unchecked_axes
        )
        detect = "<br>".join(
            f"{escape(axis.name)} {_number(axis.detectable_error)} {axis.unit}"
            for axis in pair.axes
        )
        if pair.focal_scale is not None:
            focal = pair.focal_scale
            axes = "".join(_focal_row(item) for item in focal.components) or (
                '<span class="note">none</span>'
            )
            unchecked = "".join(
                f'<div class="unchecked"><b>{escape(item.name)}</b> unchecked: '
                f"{escape(redact(item.reason))}</div>"
                for item in focal.unchecked
            )
            if focal.optical_axis_ratio is not None:
                unchecked += (
                    '<div class="unchecked">optical-axis control ratio '
                    f"{focal.optical_axis_ratio:.4f} (must be 1)</div>"
                )
            detect = "<br>".join(
                f"{escape(item.name)} {_number(item.detectable_error * 100.0)} %"
                for item in focal.components
            )
        reason = f'<div class="note">{escape(redact(pair.reason))}</div>' if pair.reason else ""
        cautions = "".join(
            f'<div class="caution">{escape(redact(note))}</div>'
            for note in shown_notes(pair, artifact)
        )
        rows.append(
            [
                f'<b>{escape(pair.pair)}</b><div class="note">'
                f"{escape(' / '.join(pair.sensors))}</div>",
                verdict,
                f"{axes}{unchecked}{reason}{cautions}",
                detect or "-",
                _evidence_cell(pair, artifact_dir, html_dir, redact),
            ]
        )
    if not rows:
        return ""
    headers = ("pair", "verdict", "|candidate error| / tolerance", "detectable error", "evidence")
    return _html_table(headers, rows)


_OVERLAY_LABELS = {
    "overlay_candidate": "deployed candidate",
    "overlay_estimate": "estimate the candidate was compared with",
}


def _embedded_image(artifact_dir: Path | None, path: str, sha256: str) -> str | None:
    if artifact_dir is None:
        return None
    try:
        data = (artifact_dir / path).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != sha256:
        return None
    return base64.b64encode(data).decode("ascii")


def _overlay_section(
    artifact: CalibrationCheckArtifact, artifact_dir: Path | None, redact: PathRedactor
) -> str:
    figures = []
    for pair in artifact.pairs:
        images = [ref for ref in pair.evidence if ref.schema_version.startswith("image/")]
        if not images:
            continue
        panels = []
        for ref in images:
            label = escape(_OVERLAY_LABELS.get(ref.role, ref.role))
            encoded = _embedded_image(artifact_dir, ref.path, ref.sha256)
            if encoded is None:
                panels.append(
                    f'<figure class="overlay"><figcaption>{label}: '
                    f"<code>{escape(redact(ref.path))}</code> is missing or no longer matches its "
                    "digest</figcaption></figure>"
                )
                continue
            panels.append(
                f'<figure class="overlay"><img alt="LiDAR scan drawn on the camera image, '
                f'{label}" src="data:{escape(ref.schema_version)};base64,{encoded}">'
                f"<figcaption>{label}</figcaption></figure>"
            )
        errors = ", ".join(
            f"{escape(axis.name)} {axis.candidate_error:+.2f} {escape(axis.unit)}"
            for axis in pair.axes
        )
        figures.append(
            f"<h3>{escape(pair.pair)}: {escape(ARROW.join(pair.frames))}</h3>"
            + (
                f'<p class="note">candidate minus estimate on the judged axes: {errors}</p>'
                if errors
                else ""
            )
            + f'<div class="overlays">{"".join(panels)}</div>'
        )
    if not figures:
        return ""
    return (
        "<h2>Camera-LiDAR overlays</h2>"
        '<p class="legend">One synchronized scan drawn on its image, coloured by depth (red '
        "near, blue far). Under a right calibration the points sit on the objects they hit: "
        "car outlines, poles, building edges, the kerb. Compare the two images before trusting "
        "a warn or fail: the edge objective can prefer a wrong rotation that moves edges onto "
        "stronger image edges nearby. When the estimate moves the points off their objects and "
        "the candidate keeps them on, the candidate is the better calibration.</p>"
        + "".join(figures)
    )


def _skipped_rows(artifact: CalibrationCheckArtifact, redact: PathRedactor) -> str:
    rows = [
        [
            f"<b>{escape(pair.pair)}</b>",
            escape(pair.reason_code or ""),
            escape(redact(pair.reason or "")),
        ]
        for pair in artifact.pairs
        if pair.status == "skipped"
    ]
    return _html_table(("pair", "reason", "detail"), rows) if rows else ""


def _closure_cells(loop: CheckClosure) -> list[str]:
    label = " + ".join(
        escape(m.pair) + ("" if m.direction == "forward" else " (inverse)") for m in loop.members
    )
    axes = "".join(_axis_row(axis, signed=True) for axis in loop.axes)
    unchecked = "".join(
        f'<div class="unchecked"><b>{escape(item.name)}</b> unchecked: {escape(item.reason)}</div>'
        for item in loop.unchecked_axes
    )
    notes = "".join(f'<div class="note">{escape(note)}</div>' for note in loop.notes)
    return [
        f'{escape(loop.kind)}<div class="note">{escape(ARROW.join(loop.frames))}</div>',
        label,
        _badge(loop.verdict),
        f"{axes}{unchecked}{notes}",
    ]


def _closure_section(artifact: CalibrationCheckArtifact) -> str:
    report = artifact.closures
    if report is None:
        return ""
    body = [
        "<h2>Closure of the estimates</h2>",
        '<p class="note">Independent estimates judged against each other instead of against '
        "the candidate. A failing loop means the estimators disagree, so their verdicts on the "
        "candidate are less trustworthy; it raises the overall verdict to warn at most.</p>",
    ]
    if report.loops:
        body.append(
            _html_table(
                ("loop", "members", "verdict", "closure error / tolerance (signed)"),
                [_closure_cells(loop) for loop in report.loops],
            )
        )
    else:
        body.append(
            '<p class="note">No loop: no two independent estimates share a frame pair, and '
            "no three form a cycle.</p>"
        )
    excluded = [edge for edge in report.edges if edge.role != "independent"]
    if excluded:
        body.append(
            "<ul>"
            + "".join(
                f"<li><b>{escape(edge.pair)}</b>: {escape(edge.role)}"
                + (f" ({escape(edge.reason)})" if edge.reason else "")
                + "</li>"
                for edge in excluded
            )
            + "</ul>"
        )
    body.append(
        "<details><summary>assumptions</summary><ul>"
        + "".join(f"<li>{escape(item)}</li>" for item in report.assumptions)
        + "</ul></details>"
    )
    return "".join(body)


def _attribution_section(artifact: CalibrationCheckArtifact) -> str:
    report = artifact.rotation_attribution
    if report is None or not report.groups:
        return ""
    rows = []
    for group in report.groups:
        best = group.hypotheses[0] if group.hypotheses else None
        turn = (
            ", ".join(
                f"{name} {_number(value)} &plusmn; {_number(std)}"
                for name, value, std in zip(
                    ("roll", "pitch", "yaw"), best.rotation_deg, best.std_deg, strict=True
                )
                if value is not None and std is not None
            )
            if best is not None
            else ""
        )
        shift = (
            ", ".join(
                f"{name} {_number(value)} &plusmn; {_number(std)}"
                for name, value, std in zip(
                    ("x", "y", "z"), best.translation_m, best.translation_std_m, strict=True
                )
                if value is not None and std is not None
            )
            if best is not None
            and best.translation_m is not None
            and best.translation_std_m is not None
            else ""
        )
        rows.append(
            [
                escape(", ".join(group.frames)),
                _badge(group.status),
                escape(best.frame) if best is not None else "",
                turn,
                shift,
                escape(group.summary),
            ]
        )
    return "".join(
        [
            "<h2>Which frame the errors point to</h2>",
            '<p class="note">Each frame alone is assumed off by a small rotation (about its '
            "own axes, in degrees) and, where pairs estimate translation, a shift (along its "
            "own axes, in metres), fitted to the pair errors; the fits are compared with "
            f"nothing off. Axis std is at least {_number(report.sigma_floor_deg)} deg"
            + (
                f" and {_number(report.sigma_floor_m)} m"
                if report.sigma_floor_m is not None
                else ""
            )
            + ", the verdicts' resolution. Informational: no verdict changes.</p>",
            _html_table(
                (
                    "frames",
                    "status",
                    "best single frame",
                    "its turn (deg)",
                    "its shift (m)",
                    "summary",
                ),
                rows,
            ),
            "<details><summary>assumptions</summary><ul>"
            + "".join(f"<li>{escape(item)}</li>" for item in report.assumptions)
            + "</ul></details>",
        ]
    )


def _frame_tree(artifact: CalibrationCheckArtifact) -> str:
    tree = artifact.frame_tree
    children: dict[str, list[CheckFrameEdge]] = {}
    for edge in tree.edges:
        children.setdefault(edge.transform.parent_frame, []).append(edge)

    def render(frame: str, edge: CheckFrameEdge | None, seen: frozenset[str]) -> str:
        detail = ""
        if edge is not None:
            t = edge.transform.translation_m
            q = edge.transform.rotation_quat_xyzw
            detail = (
                f' <span class="note">t=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m, '
                f"q=({q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}); "
                f"{escape(edge.source)}</span>"
            )
        inner = ""
        if frame not in seen:
            kids = children.get(frame, [])
            if kids:
                inner = (
                    "<ul>"
                    + "".join(
                        render(kid.transform.child_frame, kid, seen | {frame}) for kid in kids
                    )
                    + "</ul>"
                )
        return f"<li><code>{escape(frame)}</code>{detail}{inner}</li>"

    roots = tree.roots or sorted(
        {e.transform.parent_frame for e in tree.edges}
        - {e.transform.child_frame for e in tree.edges}
    )
    if not roots:
        return '<p class="note">No static transforms.</p>'
    return (
        '<ul class="tree">' + "".join(render(root, None, frozenset()) for root in roots) + "</ul>"
    )


def _banner(artifact: CalibrationCheckArtifact) -> str:
    if artifact.plan_only:
        return (
            f'<div class="banner inconclusive">{_badge("planned")} Plan only: no estimator was '
            "run, so nothing was judged.</div>"
        )
    verdict = artifact.overall_verdict or "inconclusive"
    counts = artifact.summary.status_counts
    judged = [
        f"{counts[name]} {name}"
        for name in ("pass", "warn", "fail", "inconclusive")
        if name in counts
    ]
    lines = [f"{artifact.summary.runnable_count} pair(s) ran: {', '.join(judged) or 'none judged'}"]
    skipped = counts.get("skipped", 0)
    if skipped:
        lines.append(f"{skipped} pair(s) skipped (see below)")
    partial_passes = partial_pass_count(artifact)
    if partial_passes:
        lines.append(
            f"{partial_passes} pair(s) passed with partial coverage: unchecked axes "
            "were not judged, so the pass covers only the judged axes"
        )
    report = artifact.closures
    if report is not None and report.loops:
        lines.append(f"closure of the estimates: {report.verdict}")
    worst_axes = [
        axis
        for pair in artifact.pairs
        if pair.status in {"warn", "fail"}
        for axis in (*pair.axes, *(pair.focal_scale.components if pair.focal_scale else ()))
        if axis.status != "pass"
    ]
    if worst_axes:
        lines.append(f"{len(worst_axes)} axis judgement(s) outside the tolerance")
    return (
        f'<div class="banner {escape(verdict)}"><strong>{escape(verdict)}</strong> '
        "overall verdict<ul>"
        + "".join(f"<li>{escape(line)}</li>" for line in lines)
        + "</ul></div>"
    )


def render_check_html(
    artifact: CalibrationCheckArtifact,
    *,
    artifact_dir: Path | None = None,
    html_dir: Path | None = None,
    redact_paths: bool = False,
    language: ReportLanguage = "en",
) -> str:
    """Render a calibration check artifact as one self-contained HTML page.

    ``artifact_dir`` (where the evidence paths are relative to) and
    ``html_dir`` make the evidence file names links. With ``redact_paths``
    the paths in free text and in the provenance are shortened to their final
    component, so a report can be published without local paths; the names of
    the bag and of the files themselves stay. ``language="ja"`` gives the page in Japanese.
    """

    options = artifact.options
    provenance = artifact.provenance
    redact = PathRedactor(
        enabled=redact_paths,
        paths=[
            artifact.bag.path,
            *(source.path or "" for source in artifact.candidate_sources),
            artifact.evidence_dir or "",
            *argument_paths(provenance.command),
        ],
        keep=[name for t in artifact.topics for name in (t.topic, t.header_frame_id or "")],
    )
    command = " ".join(redact(item) for item in provenance.command)
    bag_path = redact(artifact.bag.path)
    legend = (
        '<p class="legend">Bars show |candidate error| as a fraction of twice the tolerance; the '
        "centre line is the tolerance (pass up to it, fail beyond twice it). tolerance = "
        + (
            f"max({_number(options.sigma_k)} &sigma;, floor), floors "
            f"{_number(options.rotation_floor_deg)} deg / "
            f"{_number(options.translation_floor_m)} m. "
            if options
            else "max(k &sigma;, floor). "
        )
        + "Detectable error: a deliberate error larger than this on the axis would be flagged."
        "</p>"
    )
    sources = (
        "".join(
            f"<li><code>{escape(source.kind)}</code> "
            f"{escape(redact(source.path or '-'))}"
            f" ({source.frame_count} frames)"
            + (f" <code>sha256 {source.sha256[:12]}</code>" if source.sha256 else "")
            + "</li>"
            for source in artifact.candidate_sources
        )
        or "<li>none</li>"
    )
    topics = [
        [
            f"<code>{escape(t.topic)}</code>",
            escape(t.role or "-") + (f"/{escape(t.odometry_kind)}" if t.odometry_kind else ""),
            escape(t.header_frame_id or "-"),
            escape(t.mapped_frame or "-")
            + (f" ({escape(t.frame_source)})" if t.frame_source else ""),
        ]
        for t in artifact.topics
    ]
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>calibrex check - {escape(Path(bag_path).name)}</title>",
        f"<style>{_CSS}</style></head><body><main>",
        "<h1>calibrex check</h1>",
        f'<p class="sub">Is the deployed calibration consistent with the data? Bag '
        f"<code>{escape(bag_path)}</code>, {artifact.bag.topic_count} topics"
        + (
            f", vehicle frame <code>{escape(artifact.vehicle_frame)}</code>"
            if artifact.vehicle_frame
            else ""
        )
        + f". Schema <code>{escape(artifact.schema_version)}</code>.</p>",
        _banner(artifact),
        "<h2>Pairs</h2>",
        legend,
        _pair_rows(artifact, artifact_dir, html_dir, redact) or '<p class="note">No pair ran.</p>',
        _overlay_section(artifact, artifact_dir, redact),
    ]
    skipped = _skipped_rows(artifact, redact)
    if skipped:
        parts += ["<h2>Skipped pairs</h2>", skipped]
    parts.append(_closure_section(artifact))
    parts.append(_attribution_section(artifact))
    parts += [
        "<h2>Candidate frame tree</h2>",
        _frame_tree(artifact),
        "<h2>Candidate sources</h2>",
        f"<ul>{sources}</ul>",
        "<details><summary>Topics and frame mapping</summary>"
        + _html_table(("topic", "role", "header frame", "tree frame"), topics)
        + "</details>",
        "<h2>Provenance</h2>",
        "<dl>"
        f"<dt>generator</dt><dd>{escape(provenance.generator)} "
        f"{escape(provenance.generator_version)}"
        + (
            f" (git <code>{escape(provenance.git_commit[:12])}</code>)"
            if provenance.git_commit
            else ""
        )
        + "</dd>"
        f"<dt>created</dt><dd>{escape(provenance.created_at)}</dd>"
        f"<dt>command</dt><dd><code>{escape(command) or '-'}</code></dd>"
        f"<dt>bag digest</dt><dd><code>{provenance.input_sha256}</code><br>"
        f'<span class="note">scope: {escape(provenance.input_digest_scope)}</span></dd>'
        + (
            f"<dt>evidence dir</dt><dd><code>{escape(redact(artifact.evidence_dir))}</code></dd>"
            if artifact.evidence_dir
            else ""
        )
        + "</dl>",
        "<ul>" + "".join(f"<li>{escape(redact(n))}</li>" for n in provenance.notes) + "</ul>",
        "</main></body></html>",
    ]
    page = "\n".join(parts) + "\n"
    return japanese_report(page) if language == "ja" else page


def write_check_html(
    artifact: CalibrationCheckArtifact,
    path: Path,
    *,
    artifact_dir: Path | None = None,
    redact_paths: bool = False,
    language: ReportLanguage = "en",
) -> Path:
    """Write :func:`render_check_html` to ``path`` (parent directories are created)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_check_html(
            artifact,
            artifact_dir=artifact_dir,
            html_dir=path.parent,
            redact_paths=redact_paths,
            language=language,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return path
