from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrex.cli.main import main
from calibrex.core.imu_lidar_rotation import ImuLidarRotationArtifact
from calibrex.data.ros2_camera_imu import to_gray
from calibrex.evaluation.visual_rotation import (
    CameraModel,
    VisualRotationOptions,
    _unrolled_rotation,
    pure_rotation_ransac,
    relative_rotation,
    track_camera_rotations,
)


def _bearings(count: int, rng: np.random.Generator) -> np.ndarray:
    rays = np.column_stack([rng.uniform(-0.6, 0.6, (count, 2)), np.ones(count)])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def test_to_gray_handles_mono_color_and_row_padding() -> None:
    mono = to_gray(bytes([1, 2, 0, 3, 4, 0]), height=2, width=2, step=3, encoding="mono8")
    color = to_gray(bytes([255, 0, 0] * 2), height=1, width=2, step=6, encoding="rgb8")
    mono16 = to_gray(
        np.array([0x1234, 0xFF00], "<u2").tobytes(), height=1, width=2, step=4, encoding="mono16"
    )

    assert mono.tolist() == [[1, 2], [3, 4]]
    assert color.tolist() == [[76, 76]]
    assert mono16.tolist() == [[0x12, 0xFF]]


def test_pure_rotation_ransac_rejects_outliers() -> None:
    rng = np.random.default_rng(0)
    truth = Rotation.from_euler("xyz", [1.0, -2.0, 0.5], degrees=True).as_matrix()
    previous = _bearings(200, rng)
    current = previous @ truth.T
    current[:40] = _bearings(40, rng)  # 20 % outliers

    fit = pure_rotation_ransac(previous, current, 0.002, 200, rng)

    assert fit is not None
    rotation, inliers = fit
    assert Rotation.from_matrix(rotation.T @ truth).magnitude() < 1e-6
    assert inliers[40:].all() and inliers[:40].sum() < 5


def _loop_ransac(
    previous: np.ndarray,
    current: np.ndarray,
    threshold_rad: float,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The one-hypothesis-at-a-time RANSAC that ``pure_rotation_ransac`` replaced."""

    def kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
        left, _, right = np.linalg.svd(target.T @ source)
        return left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right

    best = None
    for _ in range(iterations):
        sample = rng.choice(len(previous), 2, replace=False)
        rotation = kabsch(previous[sample], current[sample])
        inliers = np.linalg.norm(np.cross(current, previous @ rotation.T), axis=1) < threshold_rad
        if best is None or inliers.sum() > best.sum():
            best = inliers
    assert best is not None
    if best.sum() < 3:
        return None
    rotation = kabsch(previous[best], current[best])
    inliers = np.linalg.norm(np.cross(current, previous @ rotation.T), axis=1) < threshold_rad
    return kabsch(previous[inliers], current[inliers]), inliers


@pytest.mark.parametrize(
    ("count", "outliers", "noise"), [(200, 40, 0.0), (60, 30, 1e-3), (5, 2, 0.0)]
)
def test_the_batched_ransac_gives_the_loop_s_fit(count: int, outliers: int, noise: float) -> None:
    rng = np.random.default_rng(3)
    truth = Rotation.from_euler("xyz", [0.4, 1.5, -0.7], degrees=True).as_matrix()
    previous = _bearings(count, rng)
    current = previous @ truth.T + rng.normal(0.0, noise, (count, 3))
    current /= np.linalg.norm(current, axis=1, keepdims=True)
    current[:outliers] = _bearings(outliers, rng)

    fit = pure_rotation_ransac(previous, current, 0.002, 200, np.random.default_rng(7))
    reference = _loop_ransac(previous, current, 0.002, 200, np.random.default_rng(7))

    assert (fit is None) == (reference is None)
    if fit is not None and reference is not None:
        assert (fit[1] == reference[1]).all()
        assert fit[0] == pytest.approx(reference[0], abs=1e-12)


def test_kalibr_camera_models_parse() -> None:
    camera = CameraModel.from_kalibr(
        {
            "camera_model": "pinhole",
            "intrinsics": [350.0, 351.0, 360.0, 250.0],
            "distortion_model": "equidistant",
            "distortion_coeffs": [-0.03, -0.009, 0.009, -0.004],
        }
    )
    assert camera.distortion_model == "equidistant"
    with pytest.raises(ValueError, match="unsupported camera model"):
        CameraModel.from_kalibr({"camera_model": "omni", "intrinsics": [1, 1, 0, 0]})


def test_the_rolling_shutter_readout_is_read_from_the_camchain() -> None:
    base = {"camera_model": "pinhole", "intrinsics": [500.0, 500.0, 320.0, 240.0]}

    assert CameraModel.from_kalibr(base).readout_s == 0.0
    assert CameraModel.from_kalibr({**base, "readout_s": 0.0317}).readout_s == 0.0317
    per_row = {**base, "line_delay": 2.0e-5, "resolution": [640, 480]}
    assert CameraModel.from_kalibr(per_row).readout_s == pytest.approx(0.0096)
    with pytest.raises(ValueError, match="resolution"):
        CameraModel.from_kalibr({**base, "line_delay": 2.0e-5})
    with pytest.raises(ValueError, match="readout"):
        CameraModel.from_kalibr({**base, "readout_s": -0.01})


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_unrolling_the_rows_removes_the_rolling_shutter_bias(axis: int) -> None:
    pytest.importorskip("cv2")
    focal, width, rows, readout, interval = 500.0, 640, 480, 0.03, 1.0 / 30.0
    omega = 2.0 * np.eye(3)[axis]  # rad/s in the camera frame
    centre = np.array([width / 2, rows / 2])
    seed = np.random.default_rng(1).uniform([0, 0], [width, rows], (400, 2))
    world = np.column_stack([(seed - centre) / focal, np.ones(len(seed))])

    def shoot(start: float) -> np.ndarray:
        """Pixels of a rolling-shutter frame whose first row is exposed at ``start``."""

        row = np.full(len(world), rows / 2)
        for _ in range(30):  # each point lands on the row exposed when it is seen
            seen = start + row / rows * readout
            camera = Rotation.from_rotvec(omega[None, :] * seen[:, None]).inv().apply(world)
            pixels = focal * camera[:, :2] / camera[:, 2:] + centre
            row = pixels[:, 1]
        return pixels

    before, after = shoot(0.0), shoot(interval)
    inside = np.all(
        (before > 0) & (before < [width, rows]) & (after > 0) & (after < [width, rows]), 1
    )
    before, after = before[inside], after[inside]
    previous, current = (before - centre) / focal, (after - centre) / focal
    truth = Rotation.from_rotvec(omega * interval).inv()
    options = VisualRotationOptions()

    def error_deg(fit: Any) -> float:
        return float(np.degrees((Rotation.from_matrix(fit[0]) * truth.inv()).magnitude()))

    raw = relative_rotation(previous, current, focal, options, np.random.default_rng(0))
    assert raw is not None
    unrolled = _unrolled_rotation(
        raw, before, after, previous, current, rows, readout, interval, focal, options,
        np.random.default_rng(0),
    )  # fmt: skip

    assert error_deg(unrolled) < 0.01
    if axis == 0:  # turning about x moves features across rows: the readout biases the fit
        assert error_deg(raw) > 0.1


def test_essential_matrix_recovers_rotation_with_parallax() -> None:
    pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    truth = Rotation.from_euler("xyz", [0.8, 1.5, -1.0], degrees=True).as_matrix()
    points = np.column_stack([rng.uniform(-2, 2, (300, 2)), rng.uniform(1.5, 4.0, 300)])
    translation = np.array([0.08, 0.0, 0.02])
    moved = points @ truth.T + translation
    previous = points[:, :2] / points[:, 2:]
    current = moved[:, :2] / moved[:, 2:]

    fit = relative_rotation(previous, current, 350.0, VisualRotationOptions(), rng)

    assert fit is not None
    rotation, model, _ = fit
    assert model == "essential"
    assert np.degrees(Rotation.from_matrix(rotation.T @ truth).magnitude()) < 0.05


def test_tracking_a_rotating_camera_recovers_the_orientation() -> None:
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (1200, 1600), dtype=np.uint8), (0, 0), 3)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)
    camera = CameraModel(400.0, 400.0, 320.0, 240.0)
    matrix = np.array([[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1.0]])
    # A texture at infinity seen by a camera rotating about every axis: no
    # parallax, the degenerate case for the essential matrix.
    base = np.array([[1, 0, -480.0], [0, 1, -360.0], [0, 0, 1]])
    frames, truth = [], []
    for index in range(30):
        angles = np.radians(
            [2.0 * np.sin(0.3 * index), 1.5 * np.sin(0.25 * index + 1), 0.1 * index]
        )
        rotation = Rotation.from_rotvec(angles).as_matrix()  # R_world_camera
        warp = matrix @ rotation.T @ np.linalg.inv(matrix) @ base
        image = cv2.warpPerspective(
            texture, np.linalg.inv(warp), (640, 480), flags=cv2.WARP_INVERSE_MAP
        )
        frames.append((0.1 * index, image))
        truth.append(rotation)

    track = track_camera_rotations(frames, camera)

    assert track.stats.failed == 0
    # Per-pair rotations are what the calibration uses (as mean rates).
    errors = [
        np.degrees(
            Rotation.from_matrix(
                (track.orientations[k].T @ track.orientations[k + 1]).T
                @ (truth[k].T @ truth[k + 1])
            ).magnitude()
        )
        for k in range(len(truth) - 1)
    ]
    assert np.median(errors) < 0.1
    # A degenerate essential fit is replaced by the pure-rotation fit only when
    # they disagree by more than degenerate_disagreement_deg (2 deg), so a pair
    # can still be off by up to that; the robust (Huber) rate alignment
    # downweights such pairs.
    assert max(errors) < VisualRotationOptions().degenerate_disagreement_deg


def test_cli_passes_the_camchain_reference_and_topic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camchain = tmp_path / "camchain.yaml"
    camchain.write_text(
        "cam0:\n"
        "  camera_model: pinhole\n"
        "  intrinsics: [350, 350, 360, 250]\n"
        "  distortion_model: equidistant\n"
        "  distortion_coeffs: [0, 0, 0, 0]\n"
        "  rostopic: /cam0/image_raw\n"
        "  timeshift_cam_imu: 0.002\n"
        "  T_cam_imu: [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_run(bags: Any, **kwargs: Any) -> ImuLidarRotationArtifact:
        captured.update(kwargs, bags=bags)
        raise ValueError("stop here")

    monkeypatch.setattr(
        "calibrex.evaluation.camera_imu_rotation.run_ros2_camera_imu_rotation", fake_run
    )
    exit_code = main(
        [
            "camera-imu",
            "rotation",
            "bag_a",
            "--camchain",
            str(camchain),
            "--imu-topic",
            "/imu",
            "--dataset-family",
            "hilti2022",
            "--dataset-license",
            "custom",
            "--output",
            str(tmp_path / "out.yaml"),
        ]
    )

    assert exit_code != 0
    assert captured["image_topic"] == "/cam0/image_raw"
    assert np.allclose(captured["reference_rotation"], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert "timeshift_cam_imu 0.002" in captured["reference"]


def test_radtan_normalization_converges_in_the_corners_of_a_strong_barrel_lens() -> None:
    """KITTI's cameras (k1 = -0.37): five fixed-point iterations left 4 px in the corners."""

    cv2 = pytest.importorskip("cv2")
    camera = CameraModel(
        984.2, 980.8, 690.0, 233.2, "radtan", (-0.3728, 0.2037, 0.00222, 0.00138, -0.0723)
    )
    corners = np.array([[0.0, 0.0], [1391.0, 0.0], [0.0, 511.0], [1391.0, 511.0], [696.0, 256.0]])

    normalized = camera.normalize(corners)

    matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    projected, _ = cv2.projectPoints(
        np.column_stack([normalized, np.ones(len(normalized))]),
        np.zeros(3),
        np.zeros(3),
        matrix,
        np.asarray(camera.distortion),
    )
    np.testing.assert_allclose(projected.reshape(-1, 2), corners, atol=1e-3)


def test_near_scene_keeps_its_essential_rotation() -> None:
    """Fast motion past a near scene: part of it fits a turned pure rotation, the scene does not."""

    pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    focal = 190.0
    points = np.column_stack([rng.uniform(-1.2, 1.2, (400, 2)), np.ones(400)])
    points *= rng.uniform(1.0, 2.5, (400, 1))
    # a small wall at one depth: its shift looks like a turn, within a pixel
    points[:100] = np.column_stack([rng.uniform(-0.15, 0.15, (100, 2)), np.ones(100)])
    truth = Rotation.from_rotvec(np.radians([2.0, -1.0, 1.5])).as_matrix()
    moved = points @ truth.T + np.array([0.12, 0.02, 0.0])
    before, after = (
        p[:, :2] / p[:, 2:] + rng.normal(0.0, 0.2 / focal, (400, 2)) for p in (points, moved)
    )
    result = relative_rotation(before, after, focal, VisualRotationOptions(), rng)
    assert result is not None
    rotation, model, inliers = result
    error = np.degrees(np.linalg.norm(Rotation.from_matrix(rotation @ truth.T).as_rotvec()))
    assert model == "essential"
    assert inliers.sum() > 300
    assert error < 0.5


def test_essential_rotation_is_refit_on_every_feature() -> None:
    """The five-point sample alone is about 0.2 deg off here; a third of the tracks are wrong."""

    pytest.importorskip("cv2")
    rng = np.random.default_rng(5)
    focal = 190.0
    errors = []
    for _ in range(15):
        points = np.column_stack([rng.uniform(-1.2, 1.2, (300, 2)), np.ones(300)])
        points *= rng.uniform(1.0, 4.0, (300, 1))
        truth = Rotation.from_rotvec(np.radians(rng.normal(0.0, 3.0, 3))).as_matrix()
        moved = points @ truth.T + np.array([0.08, -0.03, 0.04])
        before, after = (
            p[:, :2] / p[:, 2:] + rng.normal(0.0, 0.3 / focal, (300, 2)) for p in (points, moved)
        )
        after[:100] += rng.normal(0.0, 20.0 / focal, (100, 2))
        result = relative_rotation(before, after, focal, VisualRotationOptions(), rng)
        assert result is not None and result[1] == "essential"
        turn = Rotation.from_matrix(result[0] @ truth.T).as_rotvec()
        errors.append(np.degrees(np.linalg.norm(turn)))
    assert np.median(errors) < 0.08
