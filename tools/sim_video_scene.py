"""Data of the 3D simulation video: the simulator's own rig, images and scans, and real verdicts.

``camera_lidar_scene`` writes what ``tools/sim_video_stage.html`` draws for the camera + LiDAR
shot. The motion, the scans and the hall come from :mod:`calibrex.check.camera_rig` with the
settings of the checked recording, and the verdicts from real ``calibrex check`` runs on it
(:func:`calibrex.check.simulate.simulate`). Only the pictures on the camera's image plane are
rendered again for the video: from the same scene and pose, but larger and at every video frame,
where the recording has one 320 x 240 image a second.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from calibrex.check import camera_rig
from calibrex.check.simulate import SimulationSettings, simulate

FPS = 30
ERROR_DEG = 4.0
DURATION_S = 20.0
WALK_S = (2.0, 11.0)
"""The part of the recording the shot replays; it ends on a scan (one a second)."""
WALK_FRAMES = 170
IMAGE_SCALE = 3
"""The image plane's pictures are this many times larger than the recording's images."""


def verdict(pitch_error_deg: float) -> dict[str, Any]:
    """A real check of the simulated recording with the deployed pitch off by this much."""

    settings = SimulationSettings.from_request(
        {"pair": "camera-lidar", "pitch_error_deg": pitch_error_deg, "duration_s": DURATION_S}
    )
    with tempfile.TemporaryDirectory(prefix="sim_video_") as work:
        reply = simulate(settings, Path(work))
    (pair,) = [p for p in reply["artifact"]["pairs"] if p["pair"] == "camera-lidar"]
    return {
        "error_deg": pitch_error_deg,
        "verdict": pair["verdict"],
        "seconds": reply["seconds"],
        "axes": [
            {
                "name": a["name"],
                "status": a["status"],
                "error": a["candidate_error"],
                "std": a["estimate_std"],
                "tolerance": a["tolerance"],
            }
            for a in pair["axes"]
        ],
    }


def _picture(time_s: float, excitation: float) -> str:
    """The camera's view at ``time_s`` as a base64 JPEG, ``IMAGE_SCALE`` times the recording's."""

    from PIL import Image

    width, height = camera_rig.WIDTH * IMAGE_SCALE, camera_rig.HEIGHT * IMAGE_SCALE
    u, v = np.meshgrid(
        (np.arange(width) + 0.5) / IMAGE_SCALE - 0.5, (np.arange(height) + 0.5) / IMAGE_SCALE - 0.5
    )
    focal = camera_rig.FOCAL_PX
    rays = np.stack(
        [(u - camera_rig.CX) / focal, (v - camera_rig.CY) / focal, np.ones_like(u)], axis=-1
    ).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    attitude, position = camera_rig.rig_pose(np.array([time_s]), excitation)
    camera, origin = camera_rig.camera_pose(attitude[0], position[0])
    _, shade = camera_rig.raycast_shaded(origin, camera.apply(rays))
    buffer = io.BytesIO()
    Image.fromarray(np.clip(shade, 0, 255).astype(np.uint8).reshape(height, width)).save(
        buffer, format="JPEG", quality=88
    )
    return base64.b64encode(buffer.getvalue()).decode()


def camera_lidar_scene() -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    settings = SimulationSettings.from_request({"pair": "camera-lidar", "duration_s": DURATION_S})
    rig = camera_rig.synthetic_camera_rig(
        duration_s=settings.duration_s,
        noise_m=settings.noise_m,
        excitation=settings.excitation,
        seed=settings.seed,
    )
    times = np.linspace(*WALK_S, WALK_FRAMES)
    attitude, position = camera_rig.rig_pose(times, rig.excitation)
    scan_attitude, scan_position = camera_rig.rig_pose(rig.times_s, rig.excitation)
    scans = []
    for index, time_s in enumerate(rig.times_s):
        if not WALK_S[0] - 1e-9 <= time_s <= WALK_S[1] + 1e-9:
            continue
        points = np.asarray(rig.points[index], dtype=float)
        world = scan_attitude[index].apply(points) + scan_position[index]
        scans.append(
            {
                "time_s": float(time_s),
                "origin": scan_position[index].tolist(),
                "world": np.round(world, 3).tolist(),
                "edge": np.flatnonzero(camera_rig.depth_edges(points)).tolist(),
            }
        )
    rotation, translation = camera_rig.true_extrinsic()
    deployed, _ = camera_rig.deployed_extrinsic((0.0, ERROR_DEG, 0.0))
    with ProcessPoolExecutor(4) as pool:
        pictures = list(pool.map(_picture, times.tolist(), [rig.excitation] * len(times)))
        failed, passed = pool.map(verdict, (ERROR_DEG, 0.0))
    return {
        "fps": FPS,
        "times_s": times.tolist(),
        "lidar_quat_xyzw": attitude.as_quat().tolist(),
        "lidar_position_m": position.tolist(),
        "pictures": pictures,
        "scans": scans,
        "truth": {"quat_xyzw": rotation.as_quat().tolist(), "translation_m": translation.tolist()},
        "deployed_quat_xyzw": deployed.as_quat().tolist(),
        "error_deg": ERROR_DEG,
        "camera": {
            "width": camera_rig.WIDTH,
            "height": camera_rig.HEIGHT,
            "f": camera_rig.FOCAL_PX,
            "cx": camera_rig.CX,
            "cy": camera_rig.CY,
        },
        "room": [list(corner) for corner in camera_rig.ROOM],
        "boxes": [[list(low), list(high)] for low, high in camera_rig.OBSTACLES],
        "failed": failed,
        "passed": passed,
    }


def write_scene(path: Path) -> dict[str, Any]:
    scene = camera_lidar_scene()
    path.write_text(json.dumps(scene), encoding="utf-8")
    return scene
