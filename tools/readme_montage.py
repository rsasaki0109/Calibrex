"""Render the README's opening montage from data and results already shown in the docs.

About 24 seconds, looping, eight shots:

1. KITTI drive 0005 (real): LiDAR points over the moving camera image with the camera's
   calibration turned 3 deg, ``fail``; the points slide back to KITTI's calibration, ``pass``.
   The verdicts and numbers are the two stored ``calibrex check`` runs in
   ``docs/assets/calibrex_check_camera_lidar`` (the slide between them is a projection only);
2. NTU VIRAL tnp_01 (real): a second LiDAR snaps onto the first one's map, with the live
   residual of ``tools/lidar_lidar_snap_gif.py``;
3. RTK-SLAM construction_seq1 (real): one MID360 sweep bent by rotation, straightened by the
   gyro, with the surface thickness of ``tools/mid360_deskew_gif.py``;
4. Hilti 2022 exp21 (real): gyro and camera rates lock together, with the RMSE of
   ``tools/generate_camera_imu_lock_gif.py``;
5. a radar and an IMU (simulated, and labelled so): the velocity the radar measures leaves the
   rig's path when the calibration is 10 deg off, ``fail``, and follows it when it is right,
   ``pass``. Drawn by ``tools/sim_video.py``'s stage, with verdicts of real checks run here;
6. two LiDARs from above (simulated, likewise): 4 deg off, and the walls double;
7. the simulator's 5 x 5 pitch and yaw sweep (simulated, and labelled so): the verdicts
   stored in ``docs/assets/calibrex-promo.json``;
8. shots 1 to 4 side by side, and the end card.

Writes an animated WebP for the README (GitHub plays it in place; a GIF of the same moving
pictures is several times larger) and the provenance JSON; ``--video FILE`` also writes a
1080p MP4 with its provenance beside it, which are not committed. ``--lang ja`` gives the MP4
Japanese captions; it needs a Japanese font (see ``tools/promo_video.py``).

Usage (needs calibrex, numpy, scipy, Pillow, Node with Playwright, and ffmpeg with libx264;
DRIVE is KITTI's ``2011_09_26/2011_09_26_drive_0005_sync`` next to the date's calibration files)::

    python tools/readme_montage.py --drive-dir DRIVE
    python tools/readme_montage.py --drive-dir DRIVE --preview /tmp/sheet.png
    python tools/readme_montage.py --drive-dir DRIVE --lang ja --video montage-ja.mp4
"""

# ruff: noqa: RUF001 - the Japanese captions use full-width punctuation

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import camera_lidar_check_gif as kitti
import check_sweep_gifs as sweep
import generate_camera_imu_lock_gif as lock
import lidar_lidar_snap_gif as snap
import mid360_deskew_gif as deskew
import pointcloud_gif_common as pc
import sim_video
from PIL import Image, ImageDraw
from promo_video import _font as _promo_font

ROOT = Path(__file__).resolve().parents[1]
WEBP = ROOT / "docs/assets/calibrex-montage.webp"
PROVENANCE = ROOT / "docs/assets/calibrex-montage.json"
PROMO = ROOT / "docs/assets/calibrex-promo.json"
SERIES = ROOT / lock.SERIES_PATH
SCHEMA = "calibrex.readme_montage/v0"

WIDTH, HEIGHT = 1920, 1080
FPS = 30
WEBP_SIZE = (960, 540)
WEBP_STEPS = {"camera_lidar": 3}  # KITTI's own 10 Hz; every other shot at 15 fps
WEBP_STEP = 2
WEBP_QUALITY = 20
MAX_WEBP_BYTES = 7_000_000

BG = (10, 14, 22)
WHITE = (248, 250, 252)
MUTED = (160, 174, 192)
TEAL = (45, 212, 191)
RED = (239, 68, 68)
GREEN = (34, 197, 94)
AMBER = (217, 119, 6)
VERDICT = {"pass": GREEN, "warn": AMBER, "fail": RED}

KITTI_FIRST = 28  # drive frames play at their recorded 10 Hz
KITTI_CROP = (470, 0, 1137, 375)
# (shot, frames)
SHOTS = (
    ("camera_lidar", 135),
    ("lidar_lidar", 93),
    ("deskew", 75),
    ("camera_imu", 72),
    ("radar_imu", 90),
    ("lidars_simulated", 94),
    ("sweep", 57),
    ("wall", 96),
)
# The simulation video's frames the two simulated shots show: its scene, (from, to, step) at the
# scene's own frame numbers, and the part of the picture. The approach plays at double speed.
SIMULATED = {
    "radar_imu": ("radar", ((156, 212, 2), (240, 262, 1), (312, 352, 2), (356, 376, 1)), (0, 200)),
    "lidars_simulated": (
        "lidars",
        ((156, 218, 2), (232, 254, 1), (302, 342, 2), (351, 372, 1)),
        (0, 0),
    ),
}
SIMULATED_SIZE = (1440, 810)
Frame = Image.Image

WORDS = {
    "en": {
        "off": "3° off.",
        "off_sub": "camera calibration: {error:.1f}° from what the data says",
        "back": "Put it back…",
        "back_sub": "to KITTI's own calibration",
        "on": "On target.",
        "on_sub": "KITTI's calibration: {error:.1f}° (tolerance {tolerance:.1f}°)",
        "kitti": "real data: KITTI · camera turned on purpose · verdicts from stored check runs",
        "lidars": "LiDAR ↔ LiDAR",
        "lidars_sub": "second LiDAR onto the first one's map · median distance {cm:.1f} cm",
        "ntu": "real data: NTU VIRAL tnp_01 · starts from a wrong mounting on purpose",
        "imu": "LiDAR ↔ IMU",
        "imu_sub": "a sweep taken while turning at 180°/s, straightened by the gyro · "
        "surfaces {cm:.1f} cm thick",
        "rtk": "real data: RTK-SLAM construction_seq1 (Livox MID-360)",
        "camera": "Camera ↔ IMU",
        "camera_sub": "gyro (orange) and camera (blue) turn rates lock together · "
        "{rmse:.1f}°/s apart",
        "hilti": "real data: Hilti 2022 exp21 · starts 16° and 60 ms off on purpose",
        "sweep": "{judged} of {cells} right.",
        "sweep_sub": "errors of 0 to 1.6° in pitch and yaw, each checked against the known truth",
        "simulated": "simulated data, nearly free of noise: not evidence of accuracy",
        "drawn": "simulated data, sensors drawn enlarged · verdicts from real check runs",
        "radar": "Radar ↔ IMU",
        "radar_sub": "arrows: the velocity the radar measures, on the path it took · "
        "{deg:.1f}° off",
        "walls": "Walls double.",
        "walls_sub": "two LiDARs from above, the second one's calibration {deg:.1f}° off",
        "one": "One room again.",
        "question": "Is your robot's calibration still right?",
    },
    "ja": {
        "off": "3°のずれ。",
        "off_sub": "カメラの校正が、データの示す向きから{error:.1f}°ずれている",
        "back": "元に戻すと…",
        "back_sub": "KITTI本来の校正へ",
        "on": "ぴったり。",
        "on_sub": "KITTIの校正：ずれ{error:.1f}°（許容{tolerance:.1f}°）",
        "kitti": "実データ：KITTI・カメラの向きはわざとずらしたもの・判定は保存済みのcheckの結果",
        "lidars": "LiDAR ↔ LiDAR",
        "lidars_sub": "2台目の点群を1台目の地図に合わせる・距離の中央値 {cm:.1f} cm",
        "ntu": "実データ：NTU VIRAL tnp_01・わざとずらした取り付けから開始",
        "imu": "LiDAR ↔ IMU",
        "imu_sub": "180°/sで回転中の点群を、ジャイロでまっすぐに・面の厚み {cm:.1f} cm",
        "rtk": "実データ：RTK-SLAM construction_seq1（Livox MID-360）",
        "camera": "カメラ ↔ IMU",
        "camera_sub": "ジャイロ（橙）とカメラ（青）の回転速度が重なる・差 {rmse:.1f}°/s",
        "hilti": "実データ：Hilti 2022 exp21・わざと16°と60 msずらして開始",
        "sweep": "{cells}通り中、{judged}通り正解。",
        "sweep_sub": "ピッチとヨーを0〜1.6°ずらし、1つずつ真値と照合",
        "simulated": "シミュレーション（雑音はほぼなし）。精度の証拠ではありません",
        "drawn": "シミュレーション・センサーは拡大表示・判定は本物のcheckの結果",
        "radar": "レーダー ↔ IMU",
        "radar_sub": "矢印：レーダーが測った速度。動いた道すじの上に表示・ずれ {deg:.1f}°",
        "walls": "壁が二重に。",
        "walls_sub": "真上から見た2台のLiDAR・2台目の校正のずれ {deg:.1f}°",
        "one": "また1つの部屋に。",
        "question": "そのロボットの校正、まだ合っていますか？",
    },
}
_lang = "en"  # set once per process, before anything is drawn


def _use(lang: str) -> None:
    global _lang
    _lang = lang


def say(key: str, **values: float) -> str:
    return WORDS[_lang][key].format(**values)


def _font(size: int, bold: bool) -> Any:
    return _promo_font(size, bold, _lang)


def ramp(k: int, start: int, stop: int) -> float:
    """0 before ``start``, 1 after ``stop``, smooth in between."""

    return pc.smoothstep((k - start) / (stop - start))


def caption(
    image: Frame, k: int, title: str, sub: str, credit: str, pill: tuple[str, Any] | None = None
) -> Frame:
    """A large title at the bottom left over a dark gradient, and the data's name."""

    shade = np.clip((np.arange(HEIGHT) / HEIGHT - 0.55) / 0.35, 0.0, 1.0) * 0.86
    pixels = np.asarray(image, dtype=np.float32)
    weight = shade[:, None, None].astype(np.float32)
    dark = np.asarray(BG, dtype=np.float32)
    out = Image.fromarray((pixels * (1 - weight) + dark * weight).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    slide = round(70 * (1.0 - min(1.0, (k + 1) / 7)) ** 3)
    x = 96 - slide
    draw.rectangle((x - 30, 842, x - 20, 1002), fill=TEAL)
    title_font = _font(104, True)
    draw.text((x, 886 if _lang == "ja" else 900), title, font=title_font, fill=WHITE, anchor="lm")
    if pill is not None:
        text, colour = pill
        pill_font = _font(68, True)
        left = x + draw.textlength(title, font=title_font) + 44
        wide = draw.textlength(text, font=pill_font) + 72
        draw.rounded_rectangle((left, 850, left + wide, 950), radius=50, fill=colour)
        draw.text((left + wide / 2, 900), text, font=pill_font, fill=WHITE, anchor="mm")
    draw.text((x, 982), sub, font=_font(42, False), fill=(190, 242, 232), anchor="lm")
    draw.text((WIDTH - 40, 1046), credit, font=_font(28, False), fill=MUTED, anchor="rm")
    return out


# ------------------------------------------------------------------------------- shots


def _pitch(name: str) -> dict[str, Any]:
    axis = kitti.load_summary(name)["axes"]["pitch"]
    assert isinstance(axis, dict)
    return axis


def camera_lidar_shot(count: int, drive_dir: Path) -> list[Frame]:
    calib = sweep.KittiCalib(drive_dir.parent)
    wrong, right = _pitch("perturbed"), _pitch("reference")
    assert (wrong["status"], right["status"]) == ("fail", "pass")
    x0, y0, x1, _ = KITTI_CROP
    scale = WIDTH / (x1 - x0)
    frames = []
    for k in range(count):
        inputs = sweep.drive_inputs(drive_dir, KITTI_FIRST + k // 3)
        photo = Image.open(inputs["image"]).convert("RGB").crop(KITTI_CROP)
        photo = photo.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
        canvas = (np.asarray(photo) * 0.62).astype(np.uint8)
        degrees = kitti.PERTURB_DEG * (1.0 - ramp(k, 66, 84))
        points = sweep.read_velodyne(inputs["velodyne"])
        points = points[points[:, 2] > sweep.GROUND_Z_VELO]
        ones = np.ones((len(points), 1))
        cam = (calib.r_rect @ calib.t_cam_velo @ np.hstack([points[:, :3], ones]).T)[:3].T
        cam = cam @ kitti.rotation_about(kitti.PERTURB_AXIS, degrees).T
        cam = cam[(cam[:, 2] > 3.0) & (cam[:, 2] < 40.0)]
        uvw = (calib.p_rect2 @ np.vstack([cam.T, np.ones(len(cam))])).T
        px = np.rint((uvw[:, 0] / uvw[:, 2] - x0) * scale).astype(int)
        py = np.rint((uvw[:, 1] / uvw[:, 2] - y0) * scale).astype(int)
        keep = (px >= 0) & (px < WIDTH - 6) & (py >= 0) & (py < HEIGHT - 6)
        order = np.argsort(-cam[keep, 2])
        px, py, depth = px[keep][order], py[keep][order], cam[keep, 2][order]
        colours = sweep.depth_colors(depth, 5.0, 30.0)
        for dy in range(6):
            for dx in range(6):
                canvas[py + dy, px + dx] = colours
        image = Image.fromarray(canvas)
        credit = say("kitti")
        if k < 66:
            sub = say("off_sub", error=wrong["candidate_error_deg"])
            frames.append(
                caption(image, k, say("off"), sub, credit, ("FAIL", RED) if k >= 24 else None)
            )
        elif k < 84:
            frames.append(caption(image, 9, say("back"), say("back_sub"), credit))
        else:
            error, tolerance = right["candidate_error_deg"], right["tolerance_deg"]
            sub = say("on_sub", error=error, tolerance=tolerance)
            frames.append(caption(image, k - 84, say("on"), sub, credit, ("PASS", GREEN)))
    return frames


def _cloud(clouds: list[tuple[Any, Any, int]], camera: pc.Camera) -> Frame:
    # ``splat`` paints up to a point's size past the view: give it a margin, then cut it off.
    canvas = np.empty((HEIGHT + 8, WIDTH + 8, 3), dtype=np.uint8)
    canvas[:] = BG
    pc.splat(canvas, camera, clouds, fade=(1.0, 0.55))
    return Image.fromarray(canvas[:HEIGHT, :WIDTH])


def lidar_lidar_shot(count: int) -> list[Frame]:
    window = snap.Window(snap.DEFAULT_NPZ)
    estimate = snap.read_transform(snap.DEFAULT_ARTIFACT)
    start = snap.perturbed_start(estimate)
    show_map = ~window.map_ground()
    at_estimate = window.target_world(estimate)
    show = ~window.target_ground(estimate) & (np.linalg.norm(at_estimate[:, :2], axis=1) < 40)
    centre = np.median(at_estimate[show], axis=0) - np.array([0.0, 0.0, 1.2])
    # A still camera: only the second LiDAR moves.
    camera = pc.orbit_camera(centre, 120.0, 20.0, 14.0, 1120.0, WIDTH, HEIGHT)
    frames = []
    for k in range(count):
        transform = snap.interpolate(start, estimate, ramp(k, 24, 56))
        clouds = [
            (window.map_points[show_map], pc.CYAN, 4),
            (window.target_world(transform)[show], pc.ORANGE, 4),
        ]
        residual = window.median_residual_m(transform) * 100.0
        sub = say("lidars_sub", cm=residual)
        frames.append(caption(_cloud(clouds, camera), k, say("lidars"), sub, say("ntu")))
    return frames


def deskew_shot(count: int) -> list[Frame]:
    data = np.load(deskew.DEFAULT_NPZ)
    raw, straight = data["raw"].astype(np.float64), data["deskewed"].astype(np.float64)
    colours = deskew.height_colours(straight)
    centre = np.median(straight[np.linalg.norm(straight, axis=1) < 12.0], axis=0)
    frames = []
    for k in range(count):
        amount = ramp(k, 22, 44)
        points = (1.0 - amount) * raw + amount * straight
        camera = pc.orbit_camera(centre, 166.0 + 26.0 * k / count, 9.0, 9.5, 1500.0, WIDTH, HEIGHT)
        sub = say("imu_sub", cm=deskew.thickness_cm(points))
        image = _cloud([(points, colours, 5)], camera)
        frames.append(caption(image, k, say("imu"), sub, say("rtk")))
    return frames


def camera_imu_shot(count: int) -> list[Frame]:
    series = lock.load_series(SERIES)
    limit = lock._axis_limits(series)[1]
    t0, t1 = lock.VIEW_T0_S, lock.VIEW_T1_S
    middle = 0.5 * (series.cam_start_s + series.cam_end_s)
    seen = (middle >= t0) & (middle <= t1)
    frames = []
    for k in range(count):
        params = lock.interpolate(series, ramp(k, 14, 46))
        times, rates = lock.gyro_curve(series, params)
        inside = (times >= t0 - 0.1) & (times <= t1 + 0.1)
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        for axis in range(3):
            base = 170 + 262 * axis
            draw.line((0, base, WIDTH, base), fill=(38, 50, 72), width=2)
            x = (times[inside] - t0) / (t1 - t0) * WIDTH
            y = base - rates[inside, axis] / limit * 175
            draw.line(
                list(zip(x.tolist(), y.tolist(), strict=True)), fill=pc.ORANGE, width=6,
                joint="curve",
            )  # fmt: skip
            for t, rate in zip(middle[seen], series.cam_rate_dps[seen, axis], strict=True):
                cx, cy = (t - t0) / (t1 - t0) * WIDTH, base - rate / limit * 175
                draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=pc.CYAN)
        rmse = lock.interval_rmse_dps(series, params)
        sub = say("camera_sub", rmse=rmse)
        frames.append(caption(image, k, say("camera"), sub, say("hilti")))
    return frames


def sweep_cells() -> list[tuple[float, float, str, str]]:
    """``(pitch, yaw, verdict, grade)`` of the stored simulator sweep."""

    shown = json.loads(PROMO.read_text(encoding="utf-8"))["results_shown"]
    rows = shown["camera_lidar_pitch_yaw_grid_5x5_0_to_1p6deg"]["rows"]
    return [(float(r[0].split()[0]), float(r[1].split()[0]), r[4], r[5]) for r in rows]


def sweep_shot(count: int) -> list[Frame]:
    cells = sweep_cells()
    assert len(cells) == 25 and all(grade.startswith("✓") for *_, grade in cells)
    levels = sorted({pitch for pitch, *_ in cells})
    frames = []
    for k in range(count):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        judged = 0
        for number, (pitch, yaw, verdict, _) in enumerate(cells):
            grown = pc.smoothstep((k - 1.1 * number) / 7)
            cx = WIDTH / 2 + (levels.index(pitch) - 2) * 262
            cy = 372 - (levels.index(yaw) - 2) * 144
            draw.rounded_rectangle(
                (cx - 122, cy - 63, cx + 122, cy + 63), radius=14, outline=(38, 50, 72), width=2
            )
            if grown > 0.0:
                draw.rounded_rectangle(
                    (cx - 122 * grown, cy - 63 * grown, cx + 122 * grown, cy + 63 * grown),
                    radius=14, fill=VERDICT[verdict],
                )  # fmt: skip
            if grown >= 1.0:
                judged += 1
                draw.text((cx, cy), verdict, font=_font(44, True), fill=WHITE, anchor="mm")
        title = say("sweep", judged=judged, cells=len(cells))
        frames.append(caption(image, k, title, say("sweep_sub"), say("simulated")))
    return frames


def simulated_picks(shot: str) -> list[str]:
    scene, spans, _ = SIMULATED[shot]
    return [f"{scene}:{k}" for span in spans for k in range(*span)]


def simulated_shots(folder: Path) -> tuple[dict[str, list[Frame]], dict[str, Any]]:
    """The two shots of the 3D simulation video's stage, and the checks whose verdicts they show."""

    picks = {shot: simulated_picks(shot) for shot in SIMULATED}
    assert all(len(picks[shot]) == dict(SHOTS)[shot] for shot in picks)
    folder.mkdir()
    errors, checks = sim_video.bare_frames([p for listed in picks.values() for p in listed], folder)
    shots: dict[str, list[Frame]] = {}
    number = 0
    for shot, listed in picks.items():
        scene, _, (left, top) = SIMULATED[shot]
        box = (left, top, left + SIMULATED_SIZE[0], top + SIMULATED_SIZE[1])
        off, right = checks[f"{scene}_off"], checks[f"{scene}_right"]
        assert (off["verdict"], right["verdict"]) == ("fail", "pass")
        frames, title, since = [], "", 0
        # The verdict appears once the picture shows the calibration it was given.
        worst = max(errors[number : number + len(listed)])
        broken = False
        for _ in listed:
            image = Image.open(folder / f"{number:05d}.png").convert("RGB")
            image = image.crop(box).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            degrees = errors[number]
            number += 1
            # As written on the frame: within 0.05 deg of the calibration that was checked.
            failing, fixed = degrees > worst - 0.05, degrees < 0.05
            broken = broken or failing
            pill = ("FAIL", RED) if failing else ("PASS", GREEN) if broken and fixed else None
            words = say("radar")
            if scene == "lidars":
                words = say("lidars") if fixed else say("walls")
                if broken and degrees < 0.5:
                    words = say("one")
            since, title = (since + 1 if words == title else 0), words
            sub = say("radar_sub" if scene == "radar" else "walls_sub", deg=degrees)
            frames.append(caption(image, since, title, sub, say("drawn"), pill))
        shots[shot] = frames
    return shots, checks


def wall_shot(count: int, tiles: list[list[Frame]]) -> list[Frame]:
    """The four real-data shots side by side, then the end card over them."""

    assert len(tiles) == 4
    frames = []
    for k in range(count):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        for number, tile in enumerate(tiles):
            small = tile[min(k * 2, len(tile) - 1)]
            image.paste(small, (number % 2 * (WIDTH // 2), number // 2 * (HEIGHT // 2)))
        veil = 0.9 * ramp(k, 20, 34)
        image = Image.blend(image, Image.new("RGB", image.size, BG), veil)
        shown = ramp(k, 26, 38)
        if shown > 0.0:
            card = image.copy()
            draw = ImageDraw.Draw(card)
            middle = WIDTH // 2
            draw.text((middle, 380), "Calibrex", font=_font(190, True), fill=WHITE, anchor="mm")
            line = say("question")
            draw.text((middle, 556), line, font=_font(62, False), fill=TEAL, anchor="mm")
            box = (middle - 400, 660, middle + 400, 780)
            draw.rounded_rectangle(box, radius=24, fill=(24, 34, 52), outline=TEAL, width=3)
            draw.text(
                (middle, 720), "pip install calibrex", font=_font(58, True), fill=WHITE,
                anchor="mm",
            )  # fmt: skip
            image = Image.blend(image, card, shown)
        frames.append(image)
    return frames


# ------------------------------------------------------------------------------ output


def _write(frames: list[Frame], folder: Path, shot: str) -> None:
    for number, frame in enumerate(frames):
        frame.save(folder / f"{shot}-{number:04d}.png", compress_level=1)


def _shot_job(shot: str, count: int, drive_dir: Path, folder: Path, lang: str) -> None:
    _use(lang)
    if shot == "camera_lidar":
        frames = camera_lidar_shot(count, drive_dir)
    else:
        makers: dict[str, Callable[[int], list[Frame]]] = {
            "lidar_lidar": lidar_lidar_shot,
            "deskew": deskew_shot,
            "camera_imu": camera_imu_shot,
            "sweep": sweep_shot,
        }
        frames = makers[shot](count)
    _write(frames, folder, shot)


def render(drive_dir: Path, folder: Path, lang: str = "en") -> tuple[list[Path], dict[str, Any]]:
    """Every frame at 1920x1080 as a PNG, in order, and the checks the simulated shots show."""

    _use(lang)
    counts = dict(SHOTS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(_shot_job, shot, count, drive_dir, folder, lang)
            for shot, count in SHOTS
            if shot != "wall" and shot not in SIMULATED
        ]
        for job in jobs:
            job.result()
    shots, checks = simulated_shots(folder / "simulated")
    for shot, frames in shots.items():
        _write(frames, folder, shot)
    half = (WIDTH // 2, HEIGHT // 2)
    # The wall repeats the part of each shot in which its picture changes.
    tiles = [
        [
            Image.open(path)
            .convert("RGB")
            .crop((240, 0, 1680, 810))  # above the captions
            .resize(half, Image.Resampling.LANCZOS)
            for path in sorted(folder.glob(f"{shot}-*.png"))[first : first + 60]
        ]
        for shot, first in (("camera_lidar", 60), ("lidar_lidar", 20), ("deskew", 15),
                            ("camera_imu", 10))
    ]  # fmt: skip
    _write(wall_shot(counts["wall"], tiles), folder, "wall")
    paths = [folder / f"{shot}-{k:04d}.png" for shot, count in SHOTS for k in range(count)]
    assert all(path.is_file() for path in paths)
    return paths, checks


def save_video(paths: list[Path], output: Path) -> None:
    listing = paths[0].parent / "frames.txt"
    listing.write_text("".join(f"file '{p}'\nduration {1 / FPS}\n" for p in paths))
    command = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
    command += ["-r", str(FPS), "-c:v", "libx264", "-crf", "25", "-preset", "slow"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    subprocess.run(command, check=True)


def save_webp(paths: list[Path], output: Path) -> None:
    frames, durations, first = [], [], 0
    for shot, count in SHOTS:
        step = WEBP_STEPS.get(shot, WEBP_STEP)
        for k in range(0, count, step):
            image = Image.open(paths[first + k]).convert("RGB")
            frames.append(image.resize(WEBP_SIZE, Image.Resampling.LANCZOS))
            durations.append(round(1000 * min(step, count - k) / FPS))
        first += count
    options = {"quality": WEBP_QUALITY, "method": 4, "duration": durations, "loop": 0}
    frames[0].save(output, save_all=True, append_images=frames[1:], **options)


def provenance(drive_dir: Path, output: Path, checks: dict[str, Any]) -> dict[str, Any]:
    from calibrex import __version__

    summaries = [kitti.OUT_DIR / f"{name}.json" for name in ("perturbed", "reference")]
    inputs = [*summaries, snap.DEFAULT_NPZ, snap.DEFAULT_ARTIFACT, deskew.DEFAULT_NPZ, SERIES]
    inputs.append(PROMO)
    raw = [*sweep.KittiCalib(drive_dir.parent).files]
    for index in range((dict(SHOTS)["camera_lidar"] + 2) // 3):
        raw += sweep.drive_inputs(drive_dir, KITTI_FIRST + index).values()
    seconds = sum(count for _, count in SHOTS) / FPS
    return {
        "schema": SCHEMA,
        "generator": "tools/readme_montage.py",
        "generator_sha256": pc.file_sha256(Path(__file__)),
        "git_commit": pc.git_head(ROOT),
        "calibrex_version": __version__,
        "output": pc.rel_path(output, ROOT) if output.is_relative_to(ROOT) else output.name,
        "sha256": pc.file_sha256(output),
        "size_bytes": output.stat().st_size,
        "duration_s": round(seconds, 2),
        "shots": [{"shot": shot, "frames": count} for shot, count in SHOTS],
        "inputs": {pc.rel_path(path, ROOT): pc.file_sha256(path) for path in inputs},
        "kitti_inputs": {
            str(path.relative_to(drive_dir.parent)): pc.file_sha256(path) for path in raw
        },
        "data": {
            "camera_lidar": "KITTI raw 2011_09_26 drive 0005 (CC BY-NC-SA 3.0, non-commercial)",
            "lidar_lidar": "NTU VIRAL tnp_01 (CC BY-NC-SA 4.0)",
            "deskew": "RTK-SLAM construction_seq1 (CC BY 4.0)",
            "camera_imu": "Hilti SLAM Challenge 2022 exp21 (challenge terms)",
            "radar_imu": "simulated (calibrex.check.demo); not accuracy evidence",
            "lidars_simulated": "simulated (calibrex.check.lidar_rig); not accuracy evidence",
            "sweep": "simulated (calibrex.check.camera_rig); not accuracy evidence",
        },
        "simulated_checks": {
            f"{scene}_{state}": checks[f"{scene}_{state}"]
            for scene, *_ in SIMULATED.values()
            for state in ("off", "right")
        },
        "simulated_generator_sha256": {
            name: pc.file_sha256(ROOT / name) for name in sim_video.GENERATORS
        },
        "notes": [
            "The KITTI verdicts are two stored calibrex check runs over the drive; the frames "
            "between them are projections, not check results.",
            "The KITTI, NTU VIRAL and Hilti shots start from an error put in on purpose; the "
            "RTK-SLAM sweep is bent by the sensor's own rotation.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, help="write a contact sheet here and nothing else")
    parser.add_argument("--video", type=Path, help="also write a 1080p MP4 here")
    parser.add_argument("--lang", choices=sorted(WORDS), default="en", help="caption language")
    args = parser.parse_args(argv)
    if args.lang != "en" and args.video is None and args.preview is None:
        parser.error("only the English montage is committed: give --video for another language")
    drive_dir = args.drive_dir.resolve()
    with tempfile.TemporaryDirectory() as name:
        paths, checks = render(drive_dir, Path(name), args.lang)
        if args.preview is not None:
            picks = paths[8::21]
            sheet = Image.new("RGB", (4 * 480, (len(picks) + 3) // 4 * 270))
            for number, path in enumerate(picks):
                small = Image.open(path).resize((480, 270), Image.Resampling.LANCZOS)
                sheet.paste(small, (number % 4 * 480, number // 4 * 270))
            sheet.save(args.preview)
            return 0
        if args.video is not None:
            save_video(paths, args.video)
            beside = args.video.with_suffix(".json")
            pc.write_json(
                beside, provenance(drive_dir, args.video, checks) | {"captions": args.lang}
            )
        if args.lang != "en":
            return 0
        save_webp(paths, WEBP)
    size = WEBP.stat().st_size
    if size > MAX_WEBP_BYTES:
        raise SystemExit(f"{WEBP.name} is {size} bytes, over {MAX_WEBP_BYTES}")
    pc.write_json(PROVENANCE, provenance(drive_dir, WEBP, checks))
    print(f"wrote {WEBP.name} ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
