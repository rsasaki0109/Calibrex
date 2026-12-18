"""Render the browser calibration simulator's README GIF from real runs in the page.

Three acts, captured from ``docs/app/simulate.html`` running the built wheel under Pyodide
in headless Chromium (``tools/simulator_gif_capture.mjs``):

1. camera + LiDAR with a 4 deg pitch error in the deployed extrinsic: the rig walks the hall,
   and the LiDAR's depth edges, projected with the deployed extrinsic (red), slide off the
   image's outlines while the true extrinsic's (teal) sit on them; the check says FAIL;
2. the same rig up close, orbiting: the camera and the LiDAR models at real size, with the
   camera's true view and where the deployed extrinsic says it looks;
3. a sweep of the camera's pitch error from 0 to 10 deg: pass, then fail, then not judged
   where the edge search no longer reaches.

Every verdict and number in the GIF is what the page's ``calibrex check`` returned; the
data is simulated, and the GIF says so. ``docs/assets/calibrex-simulator.json`` records
the provenance (commit, Calibrex version, what was run, the results shown).

Usage (needs Pillow, Node.js and Playwright with Chromium)::

    python tools/simulator_gif.py            # build the wheel, serve docs/, capture, render
    python tools/simulator_gif.py --skip-build --keep-frames /tmp/frames
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_sweep_gifs import (
    BG,
    BORDER,
    HEIGHT,
    MUTED,
    STATUS_COLOR,
    TEXT,
    WIDTH,
    _pil,
    load_font,
    save_gif,
)

REPO = Path(__file__).resolve().parents[1]
GIF = REPO / "docs/assets/calibrex-simulator.gif"
PROVENANCE = REPO / "docs/assets/calibrex-simulator.json"
PROVENANCE_SCHEMA = "calibrex.simulator_gif/v0"
REGISTRY = REPO / "docs/assets/readme-data-gifs.json"
DATASET_LICENSE = "simulated by Calibrex itself (calibrex.check.camera_rig); no external dataset"
PAGE = "app/simulate.html"
TITLE = "Calibrex calibration simulator: calibrex check in your browser"
CAMERA_FRAME_MS = 650
RIG_FRAME_MS = 330
SWEEP_FRAME_MS = 650
ACT_HOLD_MS = 1600
SWEEP_HOLD_MS = 3200


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Serve ``directory`` on a free local port; returns the server and its base URL."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

    handler = functools.partial(Quiet, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def capture(url: str, frames_dir: Path) -> dict[str, Any]:
    subprocess.run(
        ["node", str(REPO / "tools/simulator_gif_capture.mjs"), url, str(frames_dir)],
        check=True,
    )
    capture_json: dict[str, Any] = json.loads((frames_dir / "capture.json").read_text())
    return capture_json


def _fit(image: Any, width: int, height: int) -> Any:
    """``image`` scaled to fit ``width`` x ``height``, aspect kept."""

    image_mod, _, _ = _pil()
    scale = min(width / image.width, height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.convert("RGB").resize(size, image_mod.Resampling.LANCZOS)


def _verdict_of(result: dict[str, Any]) -> str:
    return str(result.get("verdict") or "inconclusive").lower()


def _badge(draw: Any, x: int, y: int, verdict: str) -> int:
    """A verdict pill at (x, y); returns its right edge."""

    font = load_font(15, bold=True)
    label = verdict.upper()
    width = int(draw.textlength(label, font=font)) + 22
    draw.rounded_rectangle(
        (x, y, x + width, y + 26), radius=13, fill=STATUS_COLOR.get(verdict, MUTED)
    )
    draw.text((x + 11, y + 4), label, fill=(255, 255, 255), font=font)
    return x + width


def frame(content: list[tuple[Any, int, int]], caption: str, verdict: str | None) -> Any:
    """One 960 x 540 frame: title bar, the page clips, and a caption with the verdict."""

    image_mod, image_draw, _ = _pil()
    canvas = image_mod.new("RGB", (WIDTH, HEIGHT), BG)
    draw = image_draw.Draw(canvas)
    draw.text((20, 12), TITLE, fill=TEXT, font=load_font(17, bold=True))
    draw.text(
        (WIDTH - 20, 15),
        "simulated data",
        fill=MUTED,
        font=load_font(13),
        anchor="ra",
    )
    draw.line((0, 44, WIDTH, 44), fill=BORDER)
    for image, x, y in content:
        canvas.paste(image, (x, y))
        draw.rectangle((x - 1, y - 1, x + image.width, y + image.height), outline=BORDER)
    draw.line((0, HEIGHT - 50, WIDTH, HEIGHT - 50), fill=BORDER)
    x = 20
    if verdict:
        x = _badge(draw, 20, HEIGHT - 38, verdict) + 12
    draw.text((x, HEIGHT - 34), caption, fill=TEXT, font=load_font(15))
    return canvas


def _measured(result: dict[str, Any], axis: str) -> str:
    """The page's axis line for ``axis`` (e.g. 'injected +4.00° · measured +4.00 ± 0.03° ...')."""

    for line in result.get("axes", []):
        if line.lower().startswith(axis):
            return line.split("—", 1)[-1].strip()
    return ""


def _part(line: str, index: int) -> str:
    """The ``index``-th '·'-separated part of a page line, or the line itself."""

    parts = [part.strip() for part in line.split("·")]
    return parts[index] if len(parts) > index else line


def build(frames_dir: Path, captured: dict[str, Any]) -> tuple[list[Any], list[int]]:
    image_mod, _, _ = _pil()
    load = lambda name: image_mod.open(frames_dir / name)  # noqa: E731
    frames: list[Any] = []
    durations: list[int] = []
    acts = list(captured["frames"])
    camera = [f for f in acts if f["act"] == "camera"]
    rig = [f for f in acts if f["act"] == "rig"]
    sweep = [f for f in acts if f["act"] == "sweep"]
    top, body = 54, HEIGHT - 54 - 60
    for i, item in enumerate(camera):
        scene = _fit(load(item["scene"]), 452, body)
        overlay = _fit(load(item["overlay"]), 466, body)
        pitch = _measured(item["result"], "pitch")
        frames.append(
            frame(
                [(scene, 20, top), (overlay, WIDTH - 20 - overlay.width, top)],
                f"Camera + LiDAR, pitch error 4°: {_part(pitch, 1)}",
                _verdict_of(item["result"]),
            )
        )
        durations.append(CAMERA_FRAME_MS + (ACT_HOLD_MS if i == len(camera) - 1 else 0))
    for i, item in enumerate(rig):
        scene = _fit(load(item["scene"]), WIDTH - 40, body)
        frames.append(
            frame(
                [(scene, (WIDTH - scene.width) // 2, top)],
                "The rig at real size: camera view true (teal), deployed (dashed red)",
                _verdict_of(item["result"]),
            )
        )
        durations.append(RIG_FRAME_MS + (ACT_HOLD_MS // 2 if i == len(rig) - 1 else 0))
    for i, item in enumerate(sweep):
        plot = _fit(load(item["plot"]), WIDTH - 40, body)
        last = item["rows"][-1]
        injected, verdict = last[0], last[-1].lower()
        frames.append(
            frame(
                [(plot, (WIDTH - plot.width) // 2, top)],
                f"Sweep: camera pitch error {injected} → {verdict}"
                + ("; beyond the edge search, not judged" if verdict == "inconclusive" else ""),
                verdict,
            )
        )
        durations.append(SWEEP_FRAME_MS + (SWEEP_HOLD_MS if i == len(sweep) - 1 else 0))
    return frames, durations


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def provenance(captured: dict[str, Any], frames: int, durations: list[int]) -> dict[str, Any]:
    from calibrex import __version__

    shown = {
        "camera_lidar_pitch_4deg": next(
            f["result"] for f in captured["frames"] if f["act"] == "camera"
        ),
        "camera_lidar_pitch_sweep_0_to_10deg": {
            "rows": [f for f in captured["frames"] if f["act"] == "sweep"][-1]["rows"],
            "summary": [f for f in captured["frames"] if f["act"] == "sweep"][-1]["summary"],
        },
    }
    return {
        "schema": PROVENANCE_SCHEMA,
        "gif": str(GIF.relative_to(REPO)),
        "generator": "tools/simulator_gif.py (capture: tools/simulator_gif_capture.mjs)",
        "git_commit": git_commit(),
        "calibrex_version": __version__,
        "page": f"docs/{PAGE}",
        "generator_sha256": {
            name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
            for name in ("tools/simulator_gif.py", "tools/simulator_gif_capture.mjs")
        },
        "runtime": (
            "the page's own Pyodide worker in headless Chromium, with the wheel built from the "
            "working tree at git_commit"
        ),
        "data": "simulated (calibrex.check.camera_rig); not accuracy evidence",
        "frames": frames,
        "duration_s": round(sum(durations) / 1000, 2),
        "results_shown": shown,
    }


def register(gif: Path) -> None:
    """Record the GIF's digest and size in the README data-GIF registry."""

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    output = gif.relative_to(REPO).as_posix()
    entry = {
        "output": output,
        "generator": "tools/simulator_gif.py",
        "provenance": PROVENANCE.relative_to(REPO).as_posix(),
        "dataset_license": DATASET_LICENSE,
        "sha256": hashlib.sha256(gif.read_bytes()).hexdigest(),
        "size_bytes": gif.stat().st_size,
    }
    assets = [a for a in registry["assets"] if a["output"] != output]
    registry["assets"] = [*assets, entry]
    REGISTRY.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-build", action="store_true", help="use docs/app/wheels as is")
    parser.add_argument("--keep-frames", type=Path, help="keep the captured clips here")
    parser.add_argument("--output", type=Path, default=GIF)
    args = parser.parse_args(argv)
    if not args.skip_build:
        subprocess.run([sys.executable, str(REPO / "tools/build_browser_wheel.py")], check=True)
    server, base = serve(REPO / "docs")
    try:
        with tempfile.TemporaryDirectory(prefix="simulator_gif_") as scratch:
            frames_dir = args.keep_frames or Path(scratch)
            captured = capture(base + PAGE, frames_dir)
            frames, durations = build(frames_dir, captured)
    finally:
        server.shutdown()
    save_gif(frames, durations, args.output)
    PROVENANCE.write_text(
        json.dumps(provenance(captured, len(frames), durations), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    if args.output.resolve() == GIF:
        register(GIF)
    size = args.output.stat().st_size
    print(
        f"wrote {args.output} ({len(frames)} frames, {size} bytes, {sum(durations) / 1000:.1f} s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
