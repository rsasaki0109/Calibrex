"""Record the 3D simulation video (docs/assets/calibrex-simulation{,-ja}.mp4).

    python tools/sim_video.py --lang en
    python tools/sim_video.py --lang ja

:mod:`sim_video_scene` simulates the recordings and runs the real ``calibrex check`` on each;
``tools/sim_video_stage.html`` draws them frame by frame in headless Chromium with the simulator's
night renderer (``docs/app/sim-night.js``); ffmpeg encodes. Writes the video, its poster and a
provenance record with every verdict shown. Needs Playwright (Node), Pillow and ffmpeg.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tools")]

from simulator_gif import git_commit, serve  # noqa: E402

LANGUAGES = ("en", "ja")
ASSETS = {
    lang: tuple(
        REPO / "docs/assets" / f"calibrex-simulation{suffix}{end}"
        for end in (".mp4", ".json", "-poster.jpg")
    )
    for lang, suffix in (("en", ""), ("ja", "-ja"))
}
GENERATORS = (
    "tools/sim_video.py",
    "tools/sim_video_scene.py",
    "tools/sim_video_stage.html",
    "tools/sim_video_capture.mjs",
    "docs/app/sim-night.js",
    "docs/app/sim-scene.js",
)
PROVENANCE_SCHEMA = "calibrex.simulation_video/v0"
WIDTH, HEIGHT, CRF = 1920, 1080, 30
WORKERS = 3


def capture(
    base: str, data: Path, frames_dir: Path, lang: str, bare: list[str] | None = None
) -> dict[str, Any]:
    """Draw every frame, ``WORKERS`` browsers side by side; returns the stage's description.

    ``bare`` draws only these frames (``"scene:frame"``), without words.
    """

    script = str(REPO / "tools/sim_video_capture.mjs")
    extra = [] if bare is None else ["bare", ",".join(bare)]
    workers = [
        subprocess.Popen(
            ["node", script, base, str(data), str(frames_dir), lang, str(k), str(WORKERS), *extra],
            stdin=subprocess.DEVNULL,
        )
        for k in range(WORKERS)
    ]
    codes = [worker.wait() for worker in workers]
    if any(codes):
        raise RuntimeError("a capture worker failed")
    stage: dict[str, Any] = json.loads((frames_dir / "stage.json").read_text("utf-8"))
    return stage


def bare_frames(picks: list[str], folder: Path) -> tuple[list[float], dict[str, Any]]:
    """These frames without words, as ``folder/00000.png`` ...; the calibration error (deg) drawn
    in each, and the real verdicts of the recordings drawn. For ``tools/readme_montage.py``."""

    from sim_video_scene import video_data

    data = video_data()
    path = folder / "data.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    server, base = serve(REPO / "docs")
    try:
        capture(base, path, folder, "en", picks)
    finally:
        server.shutdown()
    drawn: dict[str, float] = {}
    for k in range(WORKERS):
        drawn |= json.loads((folder / f"errors-{k}.json").read_text("utf-8"))
    return [drawn[str(k)] for k in range(len(picks))], data["checks"]


def encode(frames_dir: Path, fps: int, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-framerate", str(fps)]
    command += ["-i", str(frames_dir / "%05d.jpg"), "-c:v", "libx264", "-preset", "slow"]
    command += ["-crf", str(CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    command += ["-metadata", "title=Calibrex: calibration errors in 3D (simulation)", str(output)]
    subprocess.run(command, check=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(
    stage: dict[str, Any], checks: dict[str, Any], fps: int, lang: str
) -> dict[str, Any]:
    from calibrex import __version__

    video, _, poster = ASSETS[lang]
    return {
        "schema": PROVENANCE_SCHEMA,
        "video": video.relative_to(REPO).as_posix(),
        "sha256": _sha256(video),
        "size_bytes": video.stat().st_size,
        "captions": lang,
        "poster": poster.relative_to(REPO).as_posix(),
        "poster_sha256": _sha256(poster),
        "generator": "tools/sim_video.py",
        "generator_sha256": {name: _sha256(REPO / name) for name in GENERATORS},
        "git_commit": git_commit(),
        "calibrex_version": __version__,
        "data": (
            "simulated (calibrex.check.camera_rig, lidar_rig, demo); not accuracy evidence. The "
            "camera's pictures are rendered again from the same scene, larger and at every frame"
        ),
        "video_format": {"codec": "h264", "width": WIDTH, "height": HEIGHT, "fps": fps, "crf": CRF},
        "duration_s": round(stage["frames"] / fps, 2),
        "scenes": [{k: s[k] for k in ("name", "start_s")} for s in stage["scenes"]],
        "checks_shown": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", choices=LANGUAGES, default="en", help="caption language")
    parser.add_argument("--data", type=Path, help="reuse this data file, or write it if missing")
    parser.add_argument("--output", type=Path, help="default: the committed video for --lang")
    args = parser.parse_args(argv)
    video, record, poster = ASSETS[args.lang]
    output = (args.output or video).resolve()
    server, base = serve(REPO / "docs")
    try:
        with tempfile.TemporaryDirectory(prefix="sim_video_") as scratch:
            path = (args.data or Path(scratch) / "data.json").resolve()
            if not path.exists():
                from sim_video_scene import video_data

                path.write_text(json.dumps(video_data()), encoding="utf-8")
            data = json.loads(path.read_text("utf-8"))
            frames = Path(scratch) / "frames"
            frames.mkdir()
            stage = capture(base, path, frames, args.lang)
            encode(frames, data["fps"], output)
            if output == video:
                poster.write_bytes((frames / f"{stage['poster']:05d}.jpg").read_bytes())
    finally:
        server.shutdown()
    if output == video:
        written = provenance(stage, data["checks"], data["fps"], args.lang)
        record.write_text(
            json.dumps(written, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"wrote {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
