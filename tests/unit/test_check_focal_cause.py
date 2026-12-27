"""Next steps of a ``camera-focal`` warning: the lens, or a gyro whose scale is off."""

from __future__ import annotations

from pathlib import Path

import pytest
from scipy.spatial.transform import Rotation

from calibrex.check.hints import collect_next_steps, focal_cause_steps
from calibrex.core.calibration_check import (
    CalibrationCheckArtifact,
    CheckFocalComponent,
    CheckFocalScale,
    CheckPairRecord,
)
from calibrex.core.io import read_mapping

ROOT = Path(__file__).resolve().parents[2]
HILTI = ROOT / "docs/assets/camera_focal_gyro_cause/exp21_five_cameras.json"
# rows: the camera's x, y, z axes in the IMU frame
FORWARD = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
LEFT = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def _component(name: str, error: float, status: str) -> CheckFocalComponent:
    return CheckFocalComponent(
        name=name,  # type: ignore[arg-type]
        candidate_px=350.0,
        estimate_px=350.0 * (1 + error),
        estimate_std_px=0.7,
        scale=1 + error,
        scale_std=0.002,
        scale_error=error,
        tolerance=0.006,
        tolerance_source="sigma",
        ratio=abs(error) / 0.006,
        status=status,  # type: ignore[arg-type]
        detectable_error=0.006 + abs(error),
        detection_probe=0.01,
        detects_perturbation=False,
    )


def _camera(
    frame: str, axes: list[list[float]], *, fy: float = 0.0, optical: float = 0.0
) -> CheckPairRecord:
    flagged = abs(fy) > 0.006
    return CheckPairRecord(
        pair="camera-focal",
        sensors=[frame, "imu"],
        topics=[f"/{frame}", "/imu"],
        frames=[frame, "imu"],
        status="warn" if flagged else "pass",
        verdict="warn" if flagged else "pass",
        candidate_transform={  # type: ignore[arg-type]
            "parent_frame": frame,
            "child_frame": "imu",
            "translation_m": [0.0, 0.0, 0.0],
            "rotation_quat_xyzw": Rotation.from_matrix(axes).as_quat().tolist(),
        },
        focal_scale=CheckFocalScale(
            components=[
                _component("fx", 0.0, "pass"),
                _component("fy", fy, "warn" if flagged else "pass"),
            ],
            optical_axis_ratio=1 + optical,
            optical_axis_ratio_std=0.002,
            floor=0.005,
        ),
    )


def _steps(*pairs: CheckPairRecord) -> list[str]:
    artifact = CalibrationCheckArtifact.model_validate(read_mapping(HILTI))
    return focal_cause_steps(artifact.model_copy(update={"pairs": list(pairs)}))


def test_a_single_camera_cannot_tell() -> None:
    (step,) = _steps(_camera("front", FORWARD, fy=-0.009))
    assert "fy of front (-0.9 %)" in step
    assert "about the y axis of imu" in step
    assert "no camera of this run faces along that axis" in step


@pytest.mark.parametrize(
    ("fy", "optical", "said"),
    [
        (-0.009, -0.008, "points to the gyro"),
        (0.03, 0.0, "points to the focal length"),
        (-0.009, 0.008, "does not settle it"),  # the other way round
        (-0.009, -0.003, "does not settle it"),  # within its own noise
    ],
)
def test_a_camera_along_the_axis_tells(fy: float, optical: float, said: str) -> None:
    (step,) = _steps(_camera("front", FORWARD, fy=fy), _camera("left", LEFT, optical=optical))
    assert "left faces along that axis" in step
    assert said in step


def test_two_cameras_on_one_gyro_axis_share_a_step() -> None:
    (step,) = _steps(_camera("front", FORWARD, fy=-0.009), _camera("front2", FORWARD, fy=-0.01))
    assert "fy of front (-0.9 %), fy of front2 (-1.0 %)" in step


def test_an_oblique_camera_names_no_axis() -> None:
    turned = Rotation.from_euler("xyz", [0.0, 0.0, 45.0], degrees=True).as_matrix().tolist()
    (step,) = _steps(_camera("front", turned, fy=-0.009))
    assert "Check the gyro's scale before changing the intrinsics" in step


def test_no_step_without_a_warning() -> None:
    assert _steps(_camera("front", FORWARD), _camera("left", LEFT, optical=-0.008)) == []


def test_hilti_points_to_the_gyro_and_names_working_commands() -> None:
    artifact = CalibrationCheckArtifact.model_validate(read_mapping(HILTI))
    steps = collect_next_steps(artifact)
    (cause,) = [step for step in steps if "may be the gyro's scale" in step]
    assert "points to the gyro, not the focal length" in cause
    focal = [step for step in steps if step.startswith("camera-focal (")]
    assert len(focal) == 2
    assert all("warns on fy" in step for step in focal)
    assert all("--pairs camera-imu,camera-focal" in step for step in focal)
    # estimate has nothing to export for this pair
    assert not any("calibrex estimate" in s and "--pairs camera-focal" in s for s in steps)
