from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.grand_tour_same_time_alignment import artifact_transform, tf_to_root
from tools.grand_tour_zarr_to_rosbag2 import (
    FIELDS,
    POINT_DTYPE,
    pack_scan,
    transform_matrix,
)

from calibrex.data.livox_ros2 import LivoxStreamProfile, iter_livox_points
from calibrex.data.ros_cdr_writer import encode_pointcloud2
from calibrex.data.rosbag2_writer import Rosbag2Writer

ASSETS = Path(__file__).resolve().parents[2] / "docs/assets/grand_tour_lidar_lidar"


def _entry(base: str, quat_xyzw: list[float], xyz: list[float]) -> dict[str, Any]:
    return {
        "base_frame_id": base,
        "rotation": dict(zip("xyzw", quat_xyzw, strict=True)),
        "translation": dict(zip("xyz", xyz, strict=True)),
    }


# The dataset's metadata/tf.yaml (the same in every mission), rounded.
TF = {
    "box_base": _entry("base", [-1.0, 0.0, 0.0, 4e-05], [-0.0764, -0.03612, 0.28028]),
    "hesai_lidar": _entry(
        "box_base", [-0.70933, 0.704852, 0.003921, -0.00442], [-0.04461, 0.30224, -0.01254]
    ),
    "livox_lidar": _entry(
        "box_base", [-0.006935, 0.001562, -0.000923, 0.999974], [-0.30263, 0.04876, 0.10984]
    ),
    "velodyne_lidar": _entry("base", [0.0, 0.0, -1.0, 0.0], [-0.31, -0.0, -0.1585]),
}


def test_transform_matrix_is_the_inverse_of_the_stored_entry() -> None:
    entry = TF["hesai_lidar"]
    stored = np.eye(4)
    stored[:3, :3] = Rotation.from_quat(list(entry["rotation"].values())).as_matrix()
    stored[:3, 3] = list(entry["translation"].values())
    assert np.allclose(transform_matrix(entry) @ stored, np.eye(4), atol=1e-9)


@pytest.mark.parametrize(
    ("target", "artifact", "rotation_deg"),
    [
        ("livox_lidar", "hesai_livox_reference_trajectory.yaml", 0.3),
        # The Velodyne sits on the robot, not the box: 1.7 deg of yaw stay unexplained.
        ("velodyne_lidar", "hesai_velodyne_reference_trajectory.yaml", 2.0),
    ],
)
def test_dataset_tf_agrees_with_the_registered_clouds(
    target: str, artifact: str, rotation_deg: float
) -> None:
    """Read in the stored direction, the two are 40 cm (Livox) and 70 cm apart."""

    tf = np.linalg.inv(tf_to_root(TF, "hesai_lidar")) @ tf_to_root(TF, target)
    registered = artifact_transform(ASSETS / artifact)
    assert np.linalg.norm(tf[:3, 3] - registered[:3, 3]) < 0.03
    angle = Rotation.from_matrix(tf[:3, :3].T @ registered[:3, :3]).magnitude()
    assert np.degrees(angle) < rotation_deg


def test_pack_scan_drops_origin_and_nonfinite_points() -> None:
    points = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [np.nan, 1.0, 1.0], [4.0, 5.0, 6.0]])
    times = np.array([10.0, 10.1, 10.2, np.nan])
    packed = np.frombuffer(pack_scan(points, times), dtype=POINT_DTYPE)
    assert len(packed) == 1
    assert packed["time"][0] == 10.0 and packed["x"][0] == pytest.approx(1.0)


@pytest.mark.parametrize(("encoding", "scale"), [("absolute_s", 1.0), ("absolute_ns", 1.0e9)])
def test_converted_scans_decode_with_absolute_point_times(
    tmp_path: Path, encoding: str, scale: float
) -> None:
    stamp = 1730565871.0
    points = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    times = (stamp + np.array([0.0, 0.05, 0.099])) * scale
    with Rosbag2Writer(tmp_path / "bag") as writer:
        writer.add_topic("/livox_points", "sensor_msgs/msg/PointCloud2")
        stamp_ns = round(stamp * 1e9)
        writer.write(
            "/livox_points", stamp_ns,
            encode_pointcloud2(frame_id="livox_lidar", timestamp_ns=stamp_ns, fields=FIELDS,
                               point_step=POINT_DTYPE.itemsize, data=pack_scan(points, times)),
        )  # fmt: skip
    profile = LivoxStreamProfile("lidar", "/livox_points", "", "time", encoding, "mps2")  # type: ignore[arg-type]
    ((time_s, xyz, offsets),) = list(iter_livox_points(tmp_path / "bag", profile))
    assert time_s == pytest.approx(stamp)
    assert np.allclose(xyz, points)
    assert offsets is not None and np.allclose(offsets, [0.0, 0.05, 0.099], atol=1e-6)
    assert json.dumps(FIELDS)  # plain data, recorded in conversion.json


def test_thin_scan_crops_range_and_keeps_capture_order() -> None:
    from tools.grand_tour_zarr_to_rosbag2 import thin_scan

    rng = np.random.default_rng(0)
    points = np.column_stack([np.linspace(1.0, 40.0, 1000), np.zeros(1000), np.zeros(1000)])
    times = np.arange(1000, dtype=np.float64)
    kept, kept_times = thin_scan(points, times, 100, 20.0, rng)
    assert len(kept) == 100
    assert np.all(np.linalg.norm(kept, axis=1) <= 20.0)
    assert np.all(np.diff(kept_times) > 0)
    few, _ = thin_scan(points[:50], times[:50], 100, None, rng)
    assert len(few) == 50
