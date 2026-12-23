"""Render the Calibrex promo video (MP4) from real runs in the browser simulator.

``tools/promo_video_capture.mjs`` drives ``docs/app/simulate.html`` in headless Chromium,
with the wheel built from the working tree under Pyodide, and screenshots every frame at
1920x1080. The video:

1. a cold open, cut from the shots below with large captions: the rig up close as the
   deployed camera tips 4 deg ("A 4° tilt."), a push in on the verdict ("Caught."), and a
   pull back from the graded heatmap (the page's own tally, e.g. "25 of 25 right.");
2. a title card over a decorative wall of tiles in the verdict colours (no words: not verdicts);
3. the simulator opened from one link: the camera + LiDAR rig in 3D while Python loads;
4. the camera's calibration put 4 deg off in pitch (the camera itself stays put): the
   dashed red ghost, where the calibration file says the camera looks, turns away;
5. the real ``calibrex check`` run in the page: FAIL, graded against the injected truth;
6. the simulated recording replayed in 3D;
7. a 5 x 5 pitch x yaw sweep (0 to 1.6 deg, every step clear of the 0.5 / 1.0 deg verdict
   boundaries), every cell a real check graded against the truth;
8. two LiDARs, the second one solid-state, in 3D;
9. a correct mounting in an empty corridor: the axis along it is left unjudged, not passed;
10. a correct mounting with clocks 100 ms apart: check names the clocks, not the mounting;
11. an end card, over the same wall, with the simulator's link.

Waits for the runs in 5 and 7 are sped up, and the captions say so with the real run times;
those in 9 and 10 are cut. The data
is simulated, and the video says so. ``docs/assets/calibrex-promo.json`` records the
provenance (commit, Calibrex version, generator digests, the results shown), and
``docs/assets/calibrex-promo-poster.jpg`` is the video's poster (the finished heatmap).

``--lang ja`` renders the same video with Japanese captions and cards (the simulator page
stays in English) into ``docs/assets/calibrex-promo-ja.mp4`` with its own provenance and
poster; it needs a Japanese font (Noto Sans CJK JP, else IPA P Gothic).

Usage (needs Node.js, Playwright with Chromium, and ffmpeg with libx264)::

    python tools/promo_video.py               # build the wheel, serve docs/, capture, encode
    python tools/promo_video.py --lang ja     # the Japanese-captioned video
    python tools/promo_video.py --skip-build --keep-frames /tmp/frames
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_sweep_gifs import load_font
from simulator_gif import git_commit, serve

REPO = Path(__file__).resolve().parents[1]
VIDEO = REPO / "docs/assets/calibrex-promo.mp4"
PROVENANCE = REPO / "docs/assets/calibrex-promo.json"
POSTER = REPO / "docs/assets/calibrex-promo-poster.jpg"
LANGUAGES = ("en", "ja")
# The committed video, provenance and poster for each caption language.
ASSETS = {
    "en": (VIDEO, PROVENANCE, POSTER),
    "ja": (
        REPO / "docs/assets/calibrex-promo-ja.mp4",
        REPO / "docs/assets/calibrex-promo-ja.json",
        REPO / "docs/assets/calibrex-promo-ja-poster.jpg",
    ),
}
# Japanese captions: Noto Sans CJK JP (index 0 of the collection is JP), else IPA P Gothic.
CJK_FONTS = {
    True: (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),),
    False: (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),),
}
CJK_FALLBACK = Path("/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf")
PROVENANCE_SCHEMA = "calibrex.promo_video/v0"
FPS = 30
WIDTH, HEIGHT = 1920, 1080
FONT_DIRS = (Path("/usr/share/fonts/opentype/inter"), Path("/usr/share/fonts/truetype/inter"))
CRF = 26


def capture(base: str, frames_dir: Path, lang: str = "en") -> dict[str, Any]:
    """Run the Playwright capture; returns its ``capture.json``."""

    script = REPO / "tools/promo_video_capture.mjs"
    subprocess.run(["node", str(script), base, str(frames_dir), lang], check=True)
    captured: dict[str, Any] = json.loads((frames_dir / "capture.json").read_text("utf-8"))
    return captured


def _font(size: int, bold: bool, lang: str = "en") -> Any:
    """Inter (the site's font) when installed, else DejaVu Sans via ``load_font``; for
    Japanese, Noto Sans CJK JP, else IPA P Gothic."""

    from PIL import ImageFont

    if lang == "ja":
        for path in CJK_FONTS[bold]:
            if path.exists():
                return ImageFont.truetype(str(path), size, index=0)
        if CJK_FALLBACK.exists():
            return ImageFont.truetype(str(CJK_FALLBACK), size)

    for name in ("Inter-SemiBold.otf", "Inter-Bold.otf") if bold else ("Inter-Regular.otf",):
        for folder in FONT_DIRS:
            if (folder / name).exists():
                return ImageFont.truetype(str(folder / name), size)
    return load_font(size, bold)


def _punch(image: Any, text: str, sub: str, k: int, lang: str = "en") -> Any:
    """The cold open's caption: large, bottom left, sliding in over frame ``k`` of its shot,
    over a dark gradient; each shot opens on a short white flash (a hard cut)."""

    from PIL import Image, ImageDraw

    big, small = _font(132, True, lang), _font(38, False, lang)
    t = min(1.0, k / 7)
    e = 1 - (1 - t) ** 3
    shade = Image.new("L", (1, HEIGHT))
    for y in range(HEIGHT):
        shade.putpixel((0, y), int(242 * min(1.0, max(0.0, (y / HEIGHT - 0.36) / 0.44)) ** 1.2))
    layer = Image.new("RGBA", image.size, (15, 23, 42, 0))
    layer.putalpha(shade.resize(image.size))
    draw = ImageDraw.Draw(layer)
    x, alpha = 110 - int(60 * (1 - e)), int(255 * e)
    tb, sb = draw.textbbox((0, 0), text, font=big), draw.textbbox((0, 0), sub, font=small)
    y = HEIGHT - 110 - (sb[3] - sb[1]) - 26 - (tb[3] - tb[1])
    draw.rectangle((x - 34, y + 8, x - 22, HEIGHT - 110), fill=(20, 184, 166, alpha))
    draw.text((x - tb[0], y - tb[1]), text, font=big, fill=(248, 250, 252, alpha))
    draw.text(
        (x - sb[0], HEIGHT - 110 - (sb[3] - sb[1]) - sb[1]),
        sub,
        font=small,
        fill=(153, 246, 228, alpha),
    )
    image = Image.alpha_composite(image.convert("RGBA"), layer)
    if k < 3:
        flash = Image.new("RGBA", image.size, (255, 255, 255, (150, 70, 20)[k]))
        image = Image.alpha_composite(image, flash)
    return image.convert("RGB")


def compose(frames_dir: Path, frames: list[dict[str, Any]], lang: str = "en") -> list[str]:
    """Scale every captured frame to WIDTH x HEIGHT and draw its caption; returns the files."""

    from PIL import Image, ImageDraw

    title, sub = _font(46, True, lang), _font(29, False, lang)
    files = []
    k, previous = 0, None
    for f in frames:
        image = Image.open(frames_dir / f["file"]).convert("RGB")
        if image.size != (WIDTH, HEIGHT):
            image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        k = k + 1 if f.get("caption") == previous else 0
        previous = f.get("caption")
        if f.get("at") == "punch":
            image = _punch(image, f["caption"], f.get("sub", ""), k, lang)
        elif f.get("caption"):
            layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            lines = [(f["caption"], title, (248, 250, 252))]
            if f.get("sub"):
                lines.append((f["sub"], sub, (153, 246, 228)))
            sizes = [draw.textbbox((0, 0), t, font=font) for t, font, _ in lines]
            w = max(b[2] - b[0] for b in sizes) + 72
            h = sum(b[3] - b[1] for b in sizes) + 14 * (len(lines) - 1) + 52
            x, y = (WIDTH - w) // 2, 40 if f.get("at") == "top" else HEIGHT - h - 44
            draw.rounded_rectangle((x, y, x + w, y + h), radius=24, fill=(15, 23, 42, 238))
            cy = y + 26
            for (t, font, color), b in zip(lines, sizes, strict=True):
                draw.text(
                    ((WIDTH - (b[2] - b[0])) // 2 - b[0], cy - b[1]), t, font=font, fill=color
                )
                cy += b[3] - b[1] + 14
            image = Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")
        name = "video-" + f["file"]
        image.save(frames_dir / name)
        files.append(name)
    return files


def encode(frames_dir: Path, frames: list[dict[str, Any]], output: Path, lang: str = "en") -> None:
    """Encode the frames, each shown for its own duration, into an H.264 MP4 at ``FPS``."""

    files = compose(frames_dir, frames, lang)
    video, _, poster = ASSETS[lang]
    if output == video:
        from PIL import Image

        # The poster: the finished heatmap, the last frame with its caption at the top.
        last = max(i for i, f in enumerate(frames) if f.get("at") == "top")
        Image.open(frames_dir / files[last]).save(poster, quality=84, optimize=True)
    lines = ["ffconcat version 1.0"]
    for name, f in zip(files, frames, strict=True):
        lines += [f"file '{name}'", f"duration {f['ms'] / 1000:.4f}"]
    lines.append(f"file '{files[-1]}'")
    playlist = frames_dir / "frames.ffconcat"
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(playlist),
            "-vf",
            f"fps={FPS},format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            str(CRF),
            "-tune",
            "animation",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=Calibrex: check your calibration before you trust it",
            str(output),
        ],
        check=True,
    )


def provenance(captured: dict[str, Any], output: Path, lang: str = "en") -> dict[str, Any]:
    from calibrex import __version__

    poster = ASSETS[lang][2]
    duration = sum(f["ms"] for f in captured["frames"]) / 1000
    return {
        "schema": PROVENANCE_SCHEMA,
        "video": output.relative_to(REPO).as_posix()
        if output.is_relative_to(REPO)
        else str(output),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "size_bytes": output.stat().st_size,
        "captions": lang,
        "poster": poster.relative_to(REPO).as_posix(),
        "poster_sha256": hashlib.sha256(poster.read_bytes()).hexdigest(),
        "generator": "tools/promo_video.py (capture: tools/promo_video_capture.mjs)",
        "git_commit": git_commit(),
        "calibrex_version": __version__,
        "page": "docs/app/simulate.html",
        "generator_sha256": {
            name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
            for name in ("tools/promo_video.py", "tools/promo_video_capture.mjs")
        },
        "runtime": (
            "the page's own Pyodide worker in headless Chromium, with the wheel built from the "
            "working tree at git_commit"
        ),
        "data": "simulated (calibrex.check.camera_rig, lidar_rig); not accuracy evidence",
        "video_format": {"codec": "h264", "width": WIDTH, "height": HEIGHT, "fps": FPS, "crf": CRF},
        "frames_captured": len(captured["frames"]),
        "duration_s": round(duration, 2),
        "results_shown": captured["results_shown"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-build", action="store_true", help="use docs/app/wheels as is")
    parser.add_argument("--keep-frames", type=Path, help="keep the captured frames here")
    parser.add_argument("--lang", choices=LANGUAGES, default="en", help="caption language")
    parser.add_argument("--output", type=Path, help="default: the committed video for --lang")
    args = parser.parse_args(argv)
    video, record, _ = ASSETS[args.lang]
    output = (args.output or video).resolve()
    if not args.skip_build:
        subprocess.run([sys.executable, str(REPO / "tools/build_browser_wheel.py")], check=True)
    server, base = serve(REPO / "docs")
    try:
        with tempfile.TemporaryDirectory(prefix="promo_video_") as scratch:
            frames_dir = args.keep_frames or Path(scratch)
            captured = capture(base, frames_dir, args.lang)
            encode(frames_dir, captured["frames"], output, args.lang)
    finally:
        server.shutdown()
    if output == video:
        record.write_text(
            json.dumps(provenance(captured, output, args.lang), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
    print(f"wrote {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
