"""Interactive calibration simulation for the browser: inject an error, run ``calibrex check``.

The browser simulation page (``docs/app/simulate.html``) lets a visitor choose a sensor
pair, a mounting error, a recording length, the sensor noise and how much the rig moves,
and watch ``calibrex check`` judge the result. Each request writes a synthetic rig with
those settings, writes a deployed calibration equal to the true mounting turned (and, for
lidar-lidar, shifted) by the chosen error, and runs the real check on it through
:func:`calibrex.check.browser.run_request_json`. The pairs:

``radar-imu``
    The hand-held IMU + 4D radar rig of :mod:`calibrex.check.demo` (``calibrex demo
    check``). Rotation only: this pair fits the lever arm as a nuisance and does not judge
    it, so a translation error is refused.
``lidar-lidar``
    Two spinning LiDARs on a hand-held rig in a furnished room
    (:mod:`calibrex.check.lidar_rig`): rotation and translation.
``camera-lidar``
    A camera and a LiDAR on a hand-held rig in a hall (:mod:`calibrex.check.camera_rig`),
    judged by edge alignment. Rotation only: the pair does not judge translation, so a
    translation error is refused.

The data is simulated: the page shows how the verdicts respond to error, noise, length and
motion, not how well the check does on a real recording. The reply says so, and records the
truth, the injected error and every setting as provenance.
"""

from __future__ import annotations

import base64
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from scipy.spatial.transform import Rotation

from calibrex import __version__
from calibrex.check import camera_rig, lidar_rig
from calibrex.check.browser import EventSink, run_request_json
from calibrex.check.demo import (
    DEMO_PAIR,
    Rig,
    rig_pose,
    synthetic_rig,
    write_frames,
    write_rig_bag,
)

SIMULATION_SCHEMA = "slac.check_simulation/v0.7"
PAIRS = (DEMO_PAIR, lidar_rig.LIDAR_PAIR, camera_rig.CAMERA_PAIR)
DESKEWS = ("auto", "both")
SCENE_MAX_SAMPLES = 600
"""At most this many scans are sent to the page's 3D view as poses (evenly strided)."""
SCENE_MAX_KEYFRAMES = 12
"""lidar-lidar: at most this many scans are sent with their point clouds."""
SCENE_KEYFRAME_POINTS = 900
"""lidar-lidar: each keyframe cloud is subsampled to at most this many points."""
LIDAR_DURATION_S = (5.0, 60.0)
"""lidar-lidar recordings are shorter: each scan is ray-cast and registered in the browser."""
CAMERA_DURATION_S = (10.0, 60.0)
"""camera-lidar: one frame a second, and the edge alignment needs at least eight."""
CAMERA_MAX_ERROR_DEG = 10.0
"""camera-lidar: the edge search starts at the deployed value and is bounded near 12 deg."""
SCENE_CAMERA_POINTS = 2500
"""camera-lidar: each keyframe scan is subsampled to at most this many points."""
DEFAULT_OFFSET_S = {DEMO_PAIR: 0.012}
"""The clock offset a pair's rig has unless one is asked for (``calibrex demo check``'s; else 0)."""
MAX_OFFSET_S = 0.2
_ROTATION_ONLY = {
    DEMO_PAIR: "radar-imu does not judge translation (it fits the lever arm as a nuisance)",
    camera_rig.CAMERA_PAIR: (
        "camera-lidar does not judge translation (edge alignment sees it too weakly)"
    ),
}
SYNTHETIC_NOTE = (
    "Simulated data: the verdicts show how calibrex check responds to the injected error, "
    "noise, length and motion, not its accuracy on a real recording."
)


@dataclass(frozen=True)
class SimulationSettings:
    """What a visitor can change; the defaults reproduce ``calibrex demo check``'s rig."""

    pair: str = DEMO_PAIR
    roll_error_deg: float = 0.0
    pitch_error_deg: float = 0.0
    yaw_error_deg: float = 0.0
    x_error_m: float = 0.0
    y_error_m: float = 0.0
    z_error_m: float = 0.0
    duration_s: float = 60.0
    noise_mps: float = 0.01  # radar-imu: Doppler noise
    noise_m: float = 0.01  # lidar-lidar, camera-lidar: range noise
    excitation: float = 1.0
    offset_s: float | None = None
    """Clock offset: the second sensor's measurement stamped ``t`` was taken at ``t + offset_s``.
    ``None`` is the pair's own default (``DEFAULT_OFFSET_S``), filled in on creation."""
    seed: int = 0
    scanner2: str = "spinning"  # lidar-lidar: the second LiDAR's model (lidar_rig.SCANNERS)
    place: str = "room"  # lidar-lidar: where the rig is recorded (lidar_rig.PLACES)
    sweep_s: float = 0.0
    """lidar-lidar: how long one scan takes. 0 is a snapshot; else points carry their times."""
    deskew: str = "auto"
    """lidar-lidar with sweeps: ``both`` also places every map and target point at its own
    capture time (``calibrex check --lidar-lidar-deskew both``)."""

    def __post_init__(self) -> None:
        if self.offset_s is None:
            object.__setattr__(self, "offset_s", DEFAULT_OFFSET_S.get(self.pair, 0.0))
        if self.pair not in PAIRS:
            msg = f"pair must be one of {', '.join(PAIRS)}, got {self.pair!r}"
            raise ValueError(msg)
        if self.pair in _ROTATION_ONLY and any(self.error_m):
            raise ValueError(_ROTATION_ONLY[self.pair])
        if self.scanner2 not in lidar_rig.SCANNERS:
            msg = f"scanner2 must be one of {', '.join(lidar_rig.SCANNERS)}, got {self.scanner2!r}"
            raise ValueError(msg)
        if self.scanner2 != "spinning" and self.pair != lidar_rig.LIDAR_PAIR:
            msg = "scanner2 picks the second LiDAR of the lidar-lidar pair only"
            raise ValueError(msg)
        if self.place not in lidar_rig.PLACES:
            msg = f"place must be one of {', '.join(lidar_rig.PLACES)}, got {self.place!r}"
            raise ValueError(msg)
        if self.place != "room" and self.pair != lidar_rig.LIDAR_PAIR:
            msg = "place picks where the lidar-lidar rig is recorded, for that pair only"
            raise ValueError(msg)
        if self.sweep_s and self.pair != lidar_rig.LIDAR_PAIR:
            msg = "sweep_s sets the scan time of the lidar-lidar pair only"
            raise ValueError(msg)
        if self.deskew not in DESKEWS:
            msg = f"deskew must be one of {', '.join(DESKEWS)}, got {self.deskew!r}"
            raise ValueError(msg)
        if self.deskew == "both" and not self.sweep_s:
            msg = "deskew 'both' corrects sweeps, so it needs lidar-lidar with sweep_s above 0"
            raise ValueError(msg)
        low_s, high_s = {
            lidar_rig.LIDAR_PAIR: LIDAR_DURATION_S,
            camera_rig.CAMERA_PAIR: CAMERA_DURATION_S,
        }.get(self.pair, (10.0, 180.0))
        turn = CAMERA_MAX_ERROR_DEG if self.pair == camera_rig.CAMERA_PAIR else 30.0
        bounds = {
            "roll_error_deg": (-turn, turn),
            "pitch_error_deg": (-turn, turn),
            "yaw_error_deg": (-turn, turn),
            "x_error_m": (-0.5, 0.5),
            "y_error_m": (-0.5, 0.5),
            "z_error_m": (-0.5, 0.5),
            "duration_s": (low_s, high_s),
            "noise_mps": (0.0, 1.0),
            "noise_m": (0.0, 0.2),
            "excitation": (0.0, 2.0),
            "offset_s": (-MAX_OFFSET_S, MAX_OFFSET_S),
            "sweep_s": (0.0, 1.0 / lidar_rig.SCAN_RATE_HZ),
            "seed": (0, 2**31 - 1),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if not np.isfinite(value) or not low <= value <= high:
                msg = f"{name} must be within [{low:g}, {high:g}], got {value!r}"
                raise ValueError(msg)

    @classmethod
    def from_request(cls, request: dict[str, Any]) -> SimulationSettings:
        known = {name: request[name] for name in cls.__dataclass_fields__ if name in request}
        unknown = sorted(set(request) - set(cls.__dataclass_fields__))
        if unknown:
            msg = f"unknown simulation setting(s): {', '.join(unknown)}"
            raise ValueError(msg)
        typed: dict[str, Any] = {
            name: str(value)
            if name in ("pair", "scanner2", "place", "deskew")
            else int(value)
            if name == "seed"
            else float(value)
            for name, value in known.items()
        }
        return cls(**typed)

    @property
    def clock_offset_s(self) -> float:
        """``offset_s``, which is always a number once the settings exist."""

        return 0.0 if self.offset_s is None else self.offset_s

    @property
    def error_deg(self) -> tuple[float, float, float]:
        return (self.roll_error_deg, self.pitch_error_deg, self.yaw_error_deg)

    @property
    def error_m(self) -> tuple[float, float, float]:
        return (self.x_error_m, self.y_error_m, self.z_error_m)


_RigT = TypeVar("_RigT")
_RIG_CACHE: dict[str, tuple[tuple[Any, ...], Any]] = {}


def cached_rig(name: str, key: tuple[Any, ...], build: Callable[[], _RigT]) -> _RigT:
    """The last rig built for ``name`` if ``key`` (its settings) is unchanged, else a new one.

    A sweep varies only the deployed error, so its runs share one simulated recording: the
    rig (images, scans, IMU samples) is built once and only the deployed calibration and the
    check change. Rigs are read, never modified, by the code that writes their bags.
    """

    hit = _RIG_CACHE.get(name)
    if hit is not None and hit[0] == key:
        rig: _RigT = hit[1]
        return rig
    built = build()
    _RIG_CACHE[name] = (key, built)
    return built


def deployed_rotation(truth: Rotation, error_deg: tuple[float, float, float]) -> Rotation:
    """``T_imu_radar``'s rotation turned by ``error_deg`` (xyz Euler, about the radar's axes).

    With a pure pitch error this is :func:`calibrex.check.demo.rig_candidates`' turned value.
    """

    return truth * Rotation.from_euler("xyz", error_deg, degrees=True).inv()


def scene(rig: Rig, settings: SimulationSettings) -> dict[str, Any]:
    """What the page's 3D view draws, one entry per (strided) radar scan.

    ``imu_position_m`` and ``imu_quat_xyzw`` are the IMU's pose in the world at the instant
    the scan was taken; ``radar_velocity_mps`` is the ego velocity the radar measured, in the
    radar frame (with the simulated noise). The page turns it into the world with the true
    and with the deployed mounting: the angle between the two is what the check detects.
    """

    count = len(rig.radar_times_s)
    stride = max(1, -(-count // SCENE_MAX_SAMPLES))
    index = np.arange(0, count, stride)
    when = rig.radar_times_s[index] + rig.offset_s  # IMU time of each scan
    attitude, position = rig_pose(when, settings.excitation)
    return {
        "kind": "radar_velocity",
        "times_s": np.round(rig.radar_times_s[index], 4).tolist(),
        "imu_position_m": np.round(position, 5).tolist(),
        "imu_quat_xyzw": np.round(attitude.as_quat(), 6).tolist(),
        "radar_velocity_mps": np.round(rig.radar_velocities[index], 5).tolist(),
    }


def lidar_scene(rig: lidar_rig.LidarRig, seed: int) -> dict[str, Any]:
    """What the page's 3D view draws for lidar-lidar.

    ``reference_position_m`` / ``reference_quat_xyzw`` are the reference LiDAR's pose in the
    world per (strided) scan. ``keyframes`` are a few scans with both clouds, each in its own
    sensor's frame (subsampled): the page places the second cloud with the true and with the
    deployed extrinsic, so a wrong calibration shows as doubled walls. ``room`` and
    ``obstacles`` are the boxes the scans were ray-cast against (the room's, or the
    corridor's). ``target_scanner`` is the
    second LiDAR's model (and, for a solid-state one, its field of view), so the page draws
    the right sensor.
    """

    count = len(rig.times_s)
    stride = max(1, -(-count // SCENE_MAX_SAMPLES))
    index = np.arange(0, count, stride)
    attitude, position = lidar_rig.rig_pose(rig.times_s[index], rig.excitation, rig.place)
    interior, obstacles = lidar_rig.place_boxes(rig.place)
    rng = np.random.default_rng(seed)
    keyframes = []
    for scan in np.unique(np.linspace(0, count - 1, min(count, SCENE_MAX_KEYFRAMES)).astype(int)):
        clouds = {}
        for name, points in (
            ("reference_points_m", rig.reference_points[scan]),
            ("target_points_m", rig.target_points[scan]),
        ):
            keep = rng.choice(len(points), min(len(points), SCENE_KEYFRAME_POINTS), replace=False)
            clouds[name] = np.round(points[np.sort(keep)].astype(float), 2).tolist()
        keyframes.append({"time_s": round(float(rig.times_s[scan]), 4), **clouds})
    return {
        "kind": "lidar_clouds",
        "times_s": np.round(rig.times_s[index], 4).tolist(),
        "reference_position_m": np.round(position, 5).tolist(),
        "reference_quat_xyzw": np.round(attitude.as_quat(), 6).tolist(),
        "keyframes": keyframes,
        "room": [list(corner) for corner in interior],
        "obstacles": [[list(low), list(high)] for low, high in obstacles],
        "target_scanner": {"model": rig.scanner2}
        | ({"fov_deg": lidar_rig.SOLID_STATE_FOV_DEG} if rig.scanner2 == "solid-state" else {}),
    }


def camera_scene(rig: camera_rig.CameraRig, seed: int) -> dict[str, Any]:
    """What the page's 3D view and image overlay draw for camera-lidar.

    ``lidar_position_m`` / ``lidar_quat_xyzw`` are the LiDAR's pose in the world per frame.
    ``keyframes`` are a few frames with the image (mono8, row-major, base64), the scan in the
    LiDAR frame (subsampled) and its depth-edge points (all of them): the page projects the
    edge points into the image with the true and with the deployed extrinsic, so a wrong
    rotation shows as outlines slid off the image's edges.
    ``camera`` is the pinhole model the bag's ``CameraInfo`` carries.
    """

    count = len(rig.times_s)
    attitude, position = camera_rig.rig_pose(rig.times_s, rig.excitation)
    rng = np.random.default_rng(seed)
    keyframes = []
    for frame in np.unique(np.linspace(0, count - 1, min(count, SCENE_MAX_KEYFRAMES)).astype(int)):
        points = rig.points[frame]
        keep = rng.choice(len(points), min(len(points), SCENE_CAMERA_POINTS), replace=False)
        edges = points[camera_rig.depth_edges(points)]
        keyframes.append(
            {
                "time_s": round(float(rig.times_s[frame]), 4),
                "image_mono8_base64": base64.b64encode(rig.images[frame].tobytes()).decode(),
                "lidar_points_m": np.round(points[np.sort(keep)].astype(float), 2).tolist(),
                "lidar_edge_points_m": np.round(edges.astype(float), 3).tolist(),
            }
        )
    return {
        "kind": "camera_lidar",
        "times_s": np.round(rig.times_s, 4).tolist(),
        "lidar_position_m": np.round(position, 5).tolist(),
        "lidar_quat_xyzw": np.round(attitude.as_quat(), 6).tolist(),
        "camera": {
            "width": camera_rig.WIDTH,
            "height": camera_rig.HEIGHT,
            "fx": camera_rig.FOCAL_PX,
            "fy": camera_rig.FOCAL_PX,
            "cx": camera_rig.CX,
            "cy": camera_rig.CY,
        },
        "keyframes": keyframes,
        "room": [list(corner) for corner in camera_rig.ROOM],
        "obstacles": [[list(low), list(high)] for low, high in camera_rig.OBSTACLES],
    }


def _check(
    bag: Path,
    frames: Path,
    label: str,
    pair: str,
    emit: EventSink | None,
    **options: str,
) -> dict[str, Any]:
    request = {
        "mode": "check",
        "bag_dir": str(bag),
        "bag_label": label,
        "tf_files": [str(frames)],
        "tf_labels": ["deployed.yaml"],
        "pairs": [pair],
        **options,
    }
    reply: dict[str, Any] = json.loads(run_request_json(json.dumps(request), emit))
    return reply


def _transform(
    parent: str, child: str, rotation: Rotation, translation: np.ndarray
) -> dict[str, Any]:
    return {
        "parent_frame": parent,
        "child_frame": child,
        "rotation_quat_xyzw": rotation.as_quat().tolist(),
        "translation_m": [float(v) for v in translation],
    }


def _provenance(**rates: float) -> dict[str, Any]:
    return {"generator": "calibrex.check.simulate", "calibrex_version": __version__, **rates}


def simulate_lidar(
    settings: SimulationSettings, work_dir: Path, emit: EventSink | None = None
) -> dict[str, Any]:
    """lidar-lidar: ray-cast the dual-LiDAR rig, check the deployed extrinsic."""

    rig = cached_rig(
        lidar_rig.LIDAR_PAIR,
        (
            settings.duration_s,
            settings.noise_m,
            settings.excitation,
            settings.seed,
            settings.scanner2,
            settings.place,
            settings.clock_offset_s,
            settings.sweep_s,
        ),
        lambda: lidar_rig.synthetic_lidar_rig(
            duration_s=settings.duration_s,
            noise_m=settings.noise_m,
            excitation=settings.excitation,
            seed=settings.seed,
            scanner2=settings.scanner2,
            place=settings.place,
            offset_s=settings.clock_offset_s,
            sweep_s=settings.sweep_s,
        ),
    )
    bag = lidar_rig.write_lidar_bag(rig, work_dir)
    rotation, translation = lidar_rig.true_extrinsic()
    deployed_r, deployed_t = lidar_rig.deployed_extrinsic(settings.error_deg, settings.error_m)
    frames = lidar_rig.write_lidar_frames(deployed_r, deployed_t, work_dir / "deployed.yaml")
    options = {"lidar_lidar_deskew": settings.deskew} if settings.deskew != "auto" else {}
    reply = _check(bag, frames, "simulated_lidar_rig", lidar_rig.LIDAR_PAIR, emit, **options)
    parent, child = lidar_rig.REFERENCE_FRAME, lidar_rig.TARGET_FRAME
    reply["simulation"] = {
        "schema_version": SIMULATION_SCHEMA,
        "note": SYNTHETIC_NOTE,
        "pair": lidar_rig.LIDAR_PAIR,
        "settings": asdict(settings),
        "truth": {
            **_transform(parent, child, rotation, translation),
            "time_offset_s": settings.clock_offset_s,
        },
        "deployed": _transform(parent, child, deployed_r, deployed_t),
        "injected_error_angle_deg": float(np.degrees((rotation.inv() * deployed_r).magnitude())),
        "injected_error_m": float(np.linalg.norm(deployed_t - translation)),
        "deployed_frames_yaml": frames.read_text(encoding="utf-8"),
        "scene": lidar_scene(rig, settings.seed),
        "provenance": _provenance(lidar_rate_hz=lidar_rig.SCAN_RATE_HZ),
    }
    return reply


def simulate_camera(
    settings: SimulationSettings, work_dir: Path, emit: EventSink | None = None
) -> dict[str, Any]:
    """camera-lidar: render and ray-cast the camera + LiDAR rig, check the deployed rotation."""

    rig = cached_rig(
        camera_rig.CAMERA_PAIR,
        (
            settings.duration_s,
            settings.noise_m,
            settings.excitation,
            settings.seed,
            settings.clock_offset_s,
        ),
        lambda: camera_rig.synthetic_camera_rig(
            duration_s=settings.duration_s,
            noise_m=settings.noise_m,
            excitation=settings.excitation,
            seed=settings.seed,
            offset_s=settings.clock_offset_s,
        ),
    )
    bag = camera_rig.write_camera_bag(rig, work_dir)
    rotation, translation = camera_rig.true_extrinsic()
    deployed_r, deployed_t = camera_rig.deployed_extrinsic(settings.error_deg)
    frames = camera_rig.write_camera_frames(deployed_r, deployed_t, work_dir / "deployed.yaml")
    reply = _check(bag, frames, "simulated_camera_rig", camera_rig.CAMERA_PAIR, emit)
    parent, child = camera_rig.CAMERA_FRAME, camera_rig.LIDAR_FRAME
    reply["simulation"] = {
        "schema_version": SIMULATION_SCHEMA,
        "note": SYNTHETIC_NOTE,
        "pair": camera_rig.CAMERA_PAIR,
        "settings": asdict(settings),
        "truth": {
            **_transform(parent, child, rotation, translation),
            "time_offset_s": settings.clock_offset_s,
        },
        "deployed": _transform(parent, child, deployed_r, deployed_t),
        "injected_error_angle_deg": float(np.degrees((rotation.inv() * deployed_r).magnitude())),
        "injected_error_m": 0.0,
        "deployed_frames_yaml": frames.read_text(encoding="utf-8"),
        "scene": camera_scene(rig, settings.seed),
        "provenance": _provenance(
            camera_rate_hz=camera_rig.FRAME_RATE_HZ, lidar_rate_hz=camera_rig.FRAME_RATE_HZ
        ),
    }
    return reply


def simulate(
    settings: SimulationSettings, work_dir: Path, emit: EventSink | None = None
) -> dict[str, Any]:
    """Write the rig with ``settings``, check the deployed calibration and return the reply."""

    if settings.pair == lidar_rig.LIDAR_PAIR:
        return simulate_lidar(settings, work_dir, emit)
    if settings.pair == camera_rig.CAMERA_PAIR:
        return simulate_camera(settings, work_dir, emit)
    rig = cached_rig(
        DEMO_PAIR,
        (
            settings.duration_s,
            settings.clock_offset_s,
            settings.noise_mps,
            settings.seed,
            settings.excitation,
        ),
        lambda: synthetic_rig(
            duration_s=settings.duration_s,
            offset_s=settings.clock_offset_s,
            noise_mps=settings.noise_mps,
            seed=settings.seed,
            excitation=settings.excitation,
        ),
    )
    bag = write_rig_bag(rig, work_dir)
    truth = Rotation.from_matrix(rig.radar_to_imu)
    deployed = deployed_rotation(truth, settings.error_deg)
    frames = write_frames(rig, deployed, work_dir / "deployed.yaml")
    reply = _check(bag, frames, "simulated_rig", DEMO_PAIR, emit)
    angle = float(np.degrees((truth.inv() * deployed).magnitude()))
    reply["simulation"] = {
        "schema_version": SIMULATION_SCHEMA,
        "note": SYNTHETIC_NOTE,
        "pair": DEMO_PAIR,
        "settings": asdict(settings),
        "truth": {
            **_transform("imu", "radar", truth, rig.lever_m),
            "time_offset_s": rig.offset_s,
        },
        "deployed": _transform("imu", "radar", deployed, rig.lever_m),
        "injected_error_angle_deg": angle,
        "injected_error_m": 0.0,
        "deployed_frames_yaml": frames.read_text(encoding="utf-8"),
        "scene": scene(rig, settings),
        "provenance": _provenance(imu_rate_hz=200.0, radar_rate_hz=10.0),
    }
    return reply


def simulate_request_json(request_json: str, emit: EventSink | None = None) -> str:
    """The browser entry point: a JSON object of :class:`SimulationSettings` in, a reply out.

    The reply is :func:`calibrex.check.browser.run_request_json`'s, plus ``simulation``
    (truth, deployed value, injected error, settings, provenance), or
    ``{"ok": false, "error"}`` for settings out of range.
    """

    try:
        settings = SimulationSettings.from_request(json.loads(request_json))
    except (ValueError, TypeError) as error:
        return json.dumps({"ok": False, "error": str(error)})
    with tempfile.TemporaryDirectory(prefix="calibrex_simulate_") as work:
        return json.dumps(simulate(settings, Path(work), emit))
