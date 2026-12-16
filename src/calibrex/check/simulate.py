"""Interactive calibration simulation for the browser: inject an error, run ``calibrex check``.

The browser simulation page (``docs/app/simulate.html``) lets a visitor choose a mounting
error, a recording length, the radar noise and how much the rig moves, and watch
``calibrex check`` judge the result. Each request writes the synthetic IMU + 4D radar rig
of :mod:`calibrex.check.demo` with those settings, writes a deployed calibration equal to
the true mounting turned by the chosen error, and runs the real check on it through
:func:`calibrex.check.browser.run_request_json`.

The data is simulated: the page shows how the verdicts respond to error, noise, length and
motion, not how well the check does on a real recording. The reply says so, and records the
truth, the injected error and every setting as provenance.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from calibrex import __version__
from calibrex.check.browser import EventSink, run_request_json
from calibrex.check.demo import (
    DEMO_PAIR,
    Rig,
    rig_pose,
    synthetic_rig,
    write_frames,
    write_rig_bag,
)

SIMULATION_SCHEMA = "slac.check_simulation/v0.1"
SCENE_MAX_SAMPLES = 600
"""At most this many radar scans are sent to the page's 3D view (evenly strided)."""
SYNTHETIC_NOTE = (
    "Simulated data: the verdicts show how calibrex check responds to the injected error, "
    "noise, length and motion, not its accuracy on a real recording."
)


@dataclass(frozen=True)
class SimulationSettings:
    """What a visitor can change; the defaults reproduce ``calibrex demo check``'s rig."""

    roll_error_deg: float = 0.0
    pitch_error_deg: float = 0.0
    yaw_error_deg: float = 0.0
    duration_s: float = 60.0
    noise_mps: float = 0.01
    excitation: float = 1.0
    offset_s: float = 0.012
    seed: int = 0

    def __post_init__(self) -> None:
        bounds = {
            "roll_error_deg": (-30.0, 30.0),
            "pitch_error_deg": (-30.0, 30.0),
            "yaw_error_deg": (-30.0, 30.0),
            "duration_s": (10.0, 180.0),
            "noise_mps": (0.0, 1.0),
            "excitation": (0.0, 2.0),
            "offset_s": (-0.2, 0.2),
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
            name: int(value) if name == "seed" else float(value) for name, value in known.items()
        }
        return cls(**typed)

    @property
    def error_deg(self) -> tuple[float, float, float]:
        return (self.roll_error_deg, self.pitch_error_deg, self.yaw_error_deg)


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
        "times_s": np.round(rig.radar_times_s[index], 4).tolist(),
        "imu_position_m": np.round(position, 5).tolist(),
        "imu_quat_xyzw": np.round(attitude.as_quat(), 6).tolist(),
        "radar_velocity_mps": np.round(rig.radar_velocities[index], 5).tolist(),
    }


def simulate(
    settings: SimulationSettings, work_dir: Path, emit: EventSink | None = None
) -> dict[str, Any]:
    """Write the rig with ``settings``, check the deployed calibration and return the reply."""

    rig = synthetic_rig(
        duration_s=settings.duration_s,
        offset_s=settings.offset_s,
        noise_mps=settings.noise_mps,
        seed=settings.seed,
        excitation=settings.excitation,
    )
    bag = write_rig_bag(rig, work_dir)
    truth = Rotation.from_matrix(rig.radar_to_imu)
    deployed = deployed_rotation(truth, settings.error_deg)
    frames = write_frames(rig, deployed, work_dir / "deployed.yaml")
    request = {
        "mode": "check",
        "bag_dir": str(bag),
        "bag_label": "simulated_rig",
        "tf_files": [str(frames)],
        "tf_labels": ["deployed.yaml"],
        "pairs": [DEMO_PAIR],
    }
    reply: dict[str, Any] = json.loads(run_request_json(json.dumps(request), emit))
    angle = float(np.degrees((truth.inv() * deployed).magnitude()))
    reply["simulation"] = {
        "schema_version": SIMULATION_SCHEMA,
        "note": SYNTHETIC_NOTE,
        "pair": DEMO_PAIR,
        "settings": asdict(settings),
        "truth": {
            "parent_frame": "imu",
            "child_frame": "radar",
            "rotation_quat_xyzw": truth.as_quat().tolist(),
            "translation_m": rig.lever_m.tolist(),
            "time_offset_s": rig.offset_s,
        },
        "deployed": {
            "parent_frame": "imu",
            "child_frame": "radar",
            "rotation_quat_xyzw": deployed.as_quat().tolist(),
            "translation_m": rig.lever_m.tolist(),
        },
        "injected_error_angle_deg": angle,
        "deployed_frames_yaml": frames.read_text(encoding="utf-8"),
        "scene": scene(rig, settings),
        "provenance": {
            "generator": "calibrex.check.simulate",
            "calibrex_version": __version__,
            "imu_rate_hz": 200.0,
            "radar_rate_hz": 10.0,
        },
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
