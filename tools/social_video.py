"""Cut the 3D simulation into a short, silent clip for social media, wide or tall.

About 19 seconds: a camera, a second LiDAR and a radar each get a wrong calibration, ``calibrex
check`` fails, and passes once it is corrected. Every picture is a frame of ``tools/sim_video.py``'s
stage without its words, and every verdict is a real check of the recording drawn. Only simulated
data is shown, so no dataset's terms apply to a post; the clip says so on screen.

Writes ``calibrex-short-{wide,tall}-{en,ja}.mp4`` (1920x1080 and 1080x1920) with the provenance
beside each. They are for posting and are not committed.

Usage (needs calibrex, numpy, Pillow, Node with Playwright, and ffmpeg with libx264; the Japanese
clips need a Japanese font, see ``tools/promo_video.py``)::

    python tools/social_video.py OUT_DIR
    python tools/social_video.py OUT_DIR --preview
"""

# ruff: noqa: RUF001 - the Japanese captions use full-width punctuation

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pointcloud_gif_common as pc
import sim_video
from PIL import Image, ImageDraw
from promo_video import _font

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "calibrex.social_video/v0"
FPS = 30
SIZES = {"wide": (1920, 1080), "tall": (1080, 1920)}
MARGIN = 32  # px kept free of text at the sides

BG = (10, 14, 22)
WHITE = (248, 250, 252)
MUTED = (160, 174, 192)
TEAL = (45, 212, 191)
RED = (239, 68, 68)
GREEN = (34, 197, 94)

# (from, to, step) at the scene's own frame numbers; the approaches play at double speed.
SPANS = {
    "camera": ((96, 208, 2), (208, 300, 1), (342, 426, 1)),
    "lidars": ((150, 228, 2), (228, 266, 1), (312, 352, 2), (354, 390, 1)),
    "radar": ((150, 228, 2), (228, 266, 1), (312, 352, 2), (354, 390, 1)),
}
HOOK_FRAMES = 56  # the question stands over the first pictures
CLEAR_FRAMES = 66  # by then the camera's picture has left the wide clip's caption column
END_FRAMES = 84
# The part of the picture a tall clip shows: left, top and width in the wide one, and its place.
TALL_CROP = {"camera": (60, 27, 1210), "lidars": (40, 0, 1210), "radar": (270, 150, 960)}
TALL_CROP_START = 440  # the camera scene starts farther right, on the moving rig
TALL_BAND = (0, 500, 1080, 1440)

WORDS = {
    "en": {
        "question": "Is your robot's\ncalibration\nstill right?",
        "camera": (
            "Camera\n{deg:.0f}° off",
            "LiDAR points\nmiss the edges",
            "Corrected:\non the edges",
        ),
        "lidars": (
            "2nd LiDAR\n{deg:.0f}° off",
            "Its walls\nappear twice",
            "Corrected:\none room again",
        ),
        "radar": (
            "Radar\n{deg:.0f}° off",
            "Velocity leaves\nthe path",
            "Corrected:\nalong the path",
        ),
        "error": "now {deg:.1f}° off",
        "credit": "Simulated, sensors enlarged · real calibrex check verdicts",
        "tagline": "Check it from\nthe data you have.",
        "try": "Try it in your browser:",
    },
    "ja": {
        "question": "そのロボットの\n校正、まだ\n合ってますか？",
        "camera": (
            "カメラが\n{deg:.0f}°ずれると",
            "LiDARの点が\n輪郭から外れる",
            "直すと\n輪郭にぴったり",
        ),
        "lidars": (
            "2台目のLiDARが\n{deg:.0f}°ずれると",
            "壁が\n二重に見える",
            "直すと\n1つの部屋に",
        ),
        "radar": (
            "レーダーが\n{deg:.0f}°ずれると",
            "測った速度が\n道すじから外れる",
            "直すと\n道すじどおり",
        ),
        "error": "いまのずれ {deg:.1f}°",
        "credit": "シミュレーション（センサーは拡大）・判定は本物のcalibrex check",
        "tagline": "手元の記録から\n確かめられます。",
        "try": "ブラウザで試せます：",
    },
}


def picks() -> list[str]:
    """The stage's frames shown, as ``scene:frame``."""

    return [
        f"{scene}:{k}" for scene, spans in SPANS.items() for span in spans for k in range(*span)
    ]


def verdicts(errors: list[float]) -> list[str | None]:
    """``fail`` and ``pass`` on the frames drawn with a calibration that was checked, else None."""

    worst, broken, out = max(errors), False, []
    for degrees in errors:
        # As written on the frame, to 0.1 deg.
        failing = degrees > worst - 0.05
        broken = broken or failing
        out.append("fail" if failing else "pass" if broken and degrees < 0.05 else None)
    return out


def lines(scene: str, errors: list[float], lang: str) -> list[str]:
    """What each frame of a scene says: the error, what it does, and what correcting it does."""

    off, wrong, right = WORDS[lang][scene]
    said, out = off.format(deg=max(errors)), []
    for verdict in verdicts(errors):
        if verdict == "fail":
            said = wrong
        elif verdict == "pass":
            said = right
        out.append(said)
    return out


def _text(
    draw: ImageDraw.ImageDraw, at: tuple[float, float], text: str, size: int, lang: str,
    bold: bool = True, fill: Any = WHITE, anchor: str = "la",
) -> None:  # fmt: skip
    """Lines of text, set smaller where they would come within ``MARGIN`` of the frame's side:
    without the fonts the clips are made for, another one can be wider."""

    lines, width = text.split("\n"), draw.im.size[0]
    room = {"l": width - at[0], "r": at[0], "m": 2 * min(at[0], width - at[0])}[anchor[0]]
    room -= MARGIN * (2 if anchor[0] == "m" else 1)
    font = _font(size, bold, lang)
    while size > 12 and max(draw.textlength(line, font=font) for line in lines) > room:
        size -= 2
        font = _font(size, bold, lang)
    for number, line in enumerate(lines):
        draw.text((at[0], at[1] + number * size * 1.24), line, font=font, fill=fill, anchor=anchor)


def _pill(draw: ImageDraw.ImageDraw, at: tuple[float, float], verdict: str, size: int) -> None:
    font = _font(size, True, "en")
    text = verdict.upper()
    wide, high = draw.textlength(text, font=font) + size, size * 1.5
    fill = RED if verdict == "fail" else GREEN
    draw.rounded_rectangle((at[0], at[1], at[0] + wide, at[1] + high), radius=high / 4, fill=fill)
    draw.text((at[0] + wide / 2, at[1] + high / 2), text, font=font, fill=WHITE, anchor="mm")


def compose(shape: str, lang: str, picture: Image.Image, scene: str, k: int, said: str,
            degrees: float, verdict: str | None) -> Image.Image:  # fmt: skip
    """One frame: the picture with what it shows, or with the opening question."""

    words = WORDS[lang]
    hook = scene == "camera" and k < HOOK_FRAMES
    fade = 1.0 - pc.smoothstep((k - HOOK_FRAMES + 10) / 10)
    if shape == "wide":
        image = picture.copy()
        shade = Image.linear_gradient("L").rotate(90).resize((900, 1080)).point(lambda v: v * 0.92)
        if not hook:
            image.paste(BG, (1020, 0, 1920, 1080), shade)
    else:
        image = Image.new("RGB", SIZES[shape], BG)
        left, top, wide = TALL_CROP[scene]
        if scene == "camera":
            back = 1.0 - pc.smoothstep((k - 30) / 40)
            left = round(left + (TALL_CROP_START - left) * back)
        size = (TALL_BAND[2] - TALL_BAND[0], TALL_BAND[3] - TALL_BAND[1])
        box = (left, top, left + wide, top + round(wide * size[1] / size[0]))
        image.paste(picture.crop(box).resize(size, Image.Resampling.LANCZOS), TALL_BAND[:2])
    draw = ImageDraw.Draw(image)
    if hook:
        if shape == "wide":
            image = Image.blend(image, Image.new("RGB", image.size, BG), 0.55 * fade)
        card = image.copy()
        draw = ImageDraw.Draw(card)
        if shape == "wide":
            _text(draw, (120, 300), words["question"], 136, lang)
        else:
            _text(draw, (70, 90), words["question"], 98, lang)
        image = Image.blend(image, card, fade)
        draw = ImageDraw.Draw(image)
    elif shape == "wide" and (scene != "camera" or k >= CLEAR_FRAMES):
        _text(draw, (1320, 270), said, 66, lang)
        _text(draw, (1320, 460), words["error"].format(deg=degrees), 44, lang, False, MUTED)
        if verdict:
            _pill(draw, (1320, 560), verdict, 120)
    elif shape == "tall":
        _text(draw, (70, 200), said, 104, lang)
        if verdict:
            _pill(draw, (70, 1480), verdict, 104)
        _text(draw, (1010, 1535), words["error"].format(deg=degrees), 46, lang, False, MUTED, "ra")
    if shape == "wide":
        _text(draw, (1880, 1050), words["credit"], 30, lang, False, MUTED, "rs")
    else:
        credit = words["credit"].replace(" · ", "\n").replace("）・", "）\n")
        _text(draw, (70, 1690), credit, 36, lang, False, MUTED, "ls")
    return image


def end_card(shape: str, lang: str) -> Image.Image:
    words = WORDS[lang]
    image = Image.new("RGB", SIZES[shape], BG)
    draw = ImageDraw.Draw(image)
    x, y = SIZES[shape][0] // 2, 200 if shape == "wide" else 520
    _text(draw, (x, y), "Calibrex", 180, "en", anchor="mm")
    _text(draw, (x, y + 210), words["tagline"], 76, lang, fill=TEAL, anchor="mm")
    draw.rounded_rectangle(
        (x - 400, y + 420, x + 400, y + 540), radius=24, fill=(24, 34, 52), outline=TEAL, width=3
    )
    _text(draw, (x, y + 480), "pip install calibrex", 58, "en", anchor="mm")
    _text(draw, (x, y + 630), words["try"], 44, lang, False, MUTED, "mm")
    _text(draw, (x, y + 700), "rsasaki0109.github.io/Calibrex", 50, "en", False, WHITE, "mm")
    return image


def write_clip(shape: str, lang: str, folder: Path, errors: list[float], output: Path) -> int:
    """Encode one clip; returns its number of frames. ``output`` .png gives a contact sheet."""

    width, height = SIZES[shape]
    preview = output.suffix == ".png"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264"]
    command += ["-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", str(output)]
    encoder = None if preview else subprocess.Popen(command, stdin=subprocess.PIPE)
    sheet: list[Image.Image] = []
    count = number = 0

    def put(image: Image.Image) -> None:
        nonlocal count
        if encoder is not None and encoder.stdin is not None:
            encoder.stdin.write(image.tobytes())
        elif count % 24 == 12:
            sheet.append(image.resize((width // 4, height // 4), Image.Resampling.LANCZOS))
        count += 1

    for scene, spans in SPANS.items():
        length = sum(len(range(*span)) for span in spans)
        part = errors[number : number + length]
        rows = zip(part, lines(scene, part, lang), verdicts(part), strict=True)
        for k, (degrees, said, verdict) in enumerate(rows):
            picture = Image.open(folder / f"{number + k:05d}.png").convert("RGB")
            put(compose(shape, lang, picture, scene, k, said, degrees, verdict))
        number += length
    card, dark = end_card(shape, lang), Image.new("RGB", (width, height), BG)
    for k in range(END_FRAMES):
        put(Image.blend(dark, card, pc.smoothstep((k + 1) / 10)))
    if encoder is not None and encoder.stdin is not None:
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("ffmpeg failed")
    else:
        columns = 6 if shape == "wide" else 9
        rows_ = (len(sheet) + columns - 1) // columns
        page = Image.new("RGB", (columns * width // 4, rows_ * height // 4))
        for k, small in enumerate(sheet):
            page.paste(small, (k % columns * width // 4, k // columns * height // 4))
        page.save(output)
    return count


def provenance(output: Path, lang: str, frames: int, checks: dict[str, Any]) -> dict[str, Any]:
    from calibrex import __version__

    sources = ["tools/social_video.py", *sim_video.GENERATORS]
    return {
        "schema": SCHEMA,
        "video": output.name,
        "sha256": pc.file_sha256(output),
        "size_bytes": output.stat().st_size,
        "duration_s": round(frames / FPS, 2),
        "captions": lang,
        "generator": "tools/social_video.py",
        "generator_sha256": {name: pc.file_sha256(ROOT / name) for name in sources},
        "git_commit": pc.git_head(ROOT),
        "calibrex_version": __version__,
        "data": "simulated (calibrex.check.camera_rig, lidar_rig, demo); not accuracy evidence",
        "checks_shown": {f"{s}_{state}": checks[f"{s}_{state}"] for s in SPANS
                         for state in ("off", "right")},
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder for the clips")
    parser.add_argument("--preview", action="store_true", help="write contact sheets, not clips")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        errors, checks = sim_video.bare_frames(picks(), folder)
        for scene in SPANS:
            shown = (checks[f"{scene}_off"]["verdict"], checks[f"{scene}_right"]["verdict"])
            assert shown == ("fail", "pass"), scene
        suffix = "png" if args.preview else "mp4"
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs = {}
            for shape in SIZES:
                for lang in WORDS:
                    output = args.output / f"calibrex-short-{shape}-{lang}.{suffix}"
                    job = pool.submit(write_clip, shape, lang, folder, errors, output)
                    jobs[output] = (lang, job)
            for output, (lang, job) in jobs.items():
                frames = job.result()
                if not args.preview:
                    record = provenance(output, lang, frames, checks)
                    pc.write_json(output.with_suffix(".json"), record)
                print(f"wrote {output} ({frames / FPS:.1f} s, {output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
