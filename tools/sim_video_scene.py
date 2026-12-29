"""Data of the 3D simulation video: the simulator's own rigs, images and scans, and real verdicts.

``video_data`` returns what ``tools/sim_video_stage.html`` draws. The motion, the scans, the radar
velocities and the rooms come from the simulator's rigs (:mod:`calibrex.check.camera_rig`,
:mod:`calibrex.check.lidar_rig`, :mod:`calibrex.check.demo`) with the settings of the checked
recordings, and the verdicts from real ``calibrex check`` runs on it
(:func:`calibrex.check.simulate.simulate`). Only the pictures on the camera's image plane are
rendered again for the video: from the same scene and pose, but larger and at every video frame,
where the recording has one 320 x 240 image a second.
"""

from __future__ import annotations

import base64
import io
import tempfile
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from calibrex.check import camera_rig, demo, lidar_rig
from calibrex.check.simulate import SimulationSettings, deployed_rotation, simulate

FPS = 30
ERROR_DEG = 4.0
RADAR_ERROR_DEG = 10.0
"""Larger than the others: 4 deg between two short arrows is hard to see in a video."""
CLOCK_OFFSET_S = 0.1
DURATION_S = 20.0
RADAR_REQUEST: dict[str, Any] = {"pair": "radar-imu", "duration_s": 60.0}
_CAMERA = {"pair": "camera-lidar", "duration_s": DURATION_S}
_LIDARS = {"pair": "lidar-lidar", "duration_s": DURATION_S}
CHECKS: dict[str, dict[str, Any]] = {
    "camera_off": {**_CAMERA, "pitch_error_deg": ERROR_DEG},
    "camera_right": _CAMERA,
    "lidars_off": {**_LIDARS, "yaw_error_deg": ERROR_DEG},
    "lidars_right": _LIDARS,
    "radar_off": {**RADAR_REQUEST, "pitch_error_deg": RADAR_ERROR_DEG},
    "radar_right": RADAR_REQUEST,
    "corridor": {**_LIDARS, "place": "corridor"},
    "clock": {**_LIDARS, "offset_s": CLOCK_OFFSET_S},
}
"""The recordings the video shows, each checked with the deployed calibration it draws."""
CLOCK_STEPS = 31
RADAR_WALK_S = (6.0, 14.0)
RADAR_FRAMES = 200
WALK_S = (2.0, 11.0)
"""The part of the recording the shot replays; it ends on a scan (one a second)."""
WALK_FRAMES = 170
IMAGE_SCALE = 3
"""The image plane's pictures are this many times larger than the recording's images."""


def checked(request: dict[str, Any]) -> dict[str, Any]:
    """What a real ``calibrex check`` says about the simulated recording of ``request``."""

    with tempfile.TemporaryDirectory(prefix="sim_video_") as work:
        reply = simulate(SimulationSettings.from_request(request), Path(work))
    (pair,) = [p for p in reply["artifact"]["pairs"] if p["pair"] == request["pair"]]
    offset = pair.get("time_offset") or {}
    return {
        "request": request,
        "verdict": pair["status"],
        "axes": [
            {
                "name": a["name"],
                "unit": a["unit"],
                "status": a["status"],
                "error": a["candidate_error"],
                "std": a["estimate_std"],
                "tolerance": a["tolerance"],
            }
            for a in pair["axes"]
        ],
        "not_judged": [a["name"] for a in pair["unchecked_axes"]],
        "time_offset": {k: offset[k] for k in ("estimate_s", "std_s", "note") if k in offset},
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


def _poses(attitude: Any, position: np.ndarray) -> list[dict[str, Any]]:
    return [
        {"quat_xyzw": q.tolist(), "position_m": p.tolist()}
        for q, p in zip(np.atleast_2d(attitude.as_quat()), np.atleast_2d(position), strict=True)
    ]


def camera_lidar_scene(pool: Executor) -> dict[str, Any]:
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
    pictures = list(pool.map(_picture, times.tolist(), [rig.excitation] * len(times)))
    return {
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
    }


def lidar_scene(
    walk_s: tuple[float, float],
    frames: int,
    *,
    place: str = "room",
    offset_s: float = 0.0,
    corrected_s: float = 0.0,
) -> dict[str, Any]:
    """Two LiDARs on their rig: its pose per video frame and both clouds of every fifth scan.

    ``corrected_s`` adds, per scan, the poses the second LiDAR's cloud passes through while its
    stamp is moved by up to that much (the clock offset the check reports).
    """

    settings = SimulationSettings.from_request(
        {"pair": "lidar-lidar", "duration_s": DURATION_S, "place": place, "offset_s": offset_s}
    )
    rig = lidar_rig.synthetic_lidar_rig(
        duration_s=settings.duration_s,
        noise_m=settings.noise_m,
        excitation=settings.excitation,
        seed=settings.seed,
        place=place,
        offset_s=offset_s,
    )
    times = np.linspace(*walk_s, frames)
    scans = []
    for index in range(0, len(rig.times_s), 5):
        time_s = float(rig.times_s[index])
        if not walk_s[0] - 1.6 <= time_s <= walk_s[1] + 1e-9:
            continue
        moved = time_s + np.linspace(0.0, corrected_s, CLOCK_STEPS if corrected_s else 1)
        scans.append(
            {
                "time_s": time_s,
                "poses": _poses(*lidar_rig.rig_pose(moved, rig.excitation, place)),
                "first": np.round(rig.reference_points[index].astype(float), 3).tolist(),
                "second": np.round(rig.target_points[index].astype(float), 3).tolist(),
            }
        )
    rotation, translation = lidar_rig.true_extrinsic()
    deployed, _ = lidar_rig.deployed_extrinsic((0.0, 0.0, ERROR_DEG), (0.0, 0.0, 0.0))
    room, boxes = lidar_rig.place_boxes(place)
    return {
        "times_s": times.tolist(),
        "poses": _poses(*lidar_rig.rig_pose(times, rig.excitation, place)),
        "scans": scans,
        "truth": {"quat_xyzw": rotation.as_quat().tolist(), "translation_m": translation.tolist()},
        "deployed_quat_xyzw": deployed.as_quat().tolist(),
        "error_deg": ERROR_DEG,
        "room": [list(corner) for corner in room],
        "boxes": [[list(low), list(high)] for low, high in boxes],
    }


def radar_scene() -> dict[str, Any]:
    """The IMU + radar rig: its pose per video frame, and the velocity of every radar scan."""

    settings = SimulationSettings.from_request(RADAR_REQUEST)
    rig = demo.synthetic_rig(
        duration_s=settings.duration_s,
        offset_s=settings.clock_offset_s,
        noise_mps=settings.noise_mps,
        seed=settings.seed,
        excitation=settings.excitation,
    )
    times = np.linspace(*RADAR_WALK_S, RADAR_FRAMES)
    # A radar scan stamped t was taken at t + offset on the IMU's clock: the rig is drawn there.
    keep = (rig.radar_times_s >= RADAR_WALK_S[0]) & (rig.radar_times_s <= RADAR_WALK_S[1] + 1e-6)
    stamps = rig.radar_times_s[keep]
    poses = _poses(*demo.rig_pose(stamps + rig.offset_s, settings.excitation))
    truth = Rotation.from_matrix(rig.radar_to_imu)
    deployed = deployed_rotation(truth, (0.0, RADAR_ERROR_DEG, 0.0))
    return {
        "times_s": times.tolist(),
        "poses": _poses(*demo.rig_pose(times + rig.offset_s, settings.excitation)),
        "scans": [
            {"time_s": float(t), **pose, "velocity_mps": v.tolist()}
            for t, pose, v in zip(stamps, poses, rig.radar_velocities[keep], strict=True)
        ],
        "truth": {
            "quat_xyzw": truth.as_quat().tolist(),
            "translation_m": np.asarray(rig.lever_m).tolist(),
        },
        "deployed_quat_xyzw": deployed.as_quat().tolist(),
        "error_deg": RADAR_ERROR_DEG,
    }


def video_data() -> dict[str, Any]:
    """Everything the stage page draws: the scenes and the verdicts, computed side by side."""

    with ProcessPoolExecutor(4) as pool:
        verdicts = {name: pool.submit(checked, request) for name, request in CHECKS.items()}
        room = pool.submit(lidar_scene, (2.0, 7.0), 130)
        corridor = pool.submit(lidar_scene, (2.0, 7.0), 150, place="corridor")
        radar = pool.submit(radar_scene)
        camera = camera_lidar_scene(pool)
        checks = {name: result.result() for name, result in verdicts.items()}
        clock = lidar_scene(
            (1.6, 4.0),
            80,
            offset_s=CLOCK_OFFSET_S,
            corrected_s=checks["clock"]["time_offset"]["estimate_s"],
        )
        return {
            "fps": FPS,
            "camera": camera,
            "lidars": room.result(),
            "radar": radar.result(),
            "corridor": corridor.result(),
            "clock": clock,
            "checks": checks,
        }
