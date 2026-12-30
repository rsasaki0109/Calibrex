"""An analysis of the first seconds reads the IMU a little further, with the same result."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from calibrex.check.demo import synthetic_rig, write_rig_bag
from calibrex.data.imu_read_end import IMU_READ_MARGIN_S, ImuReadEnd, imu_read_end_s
from calibrex.data.livox_ros2 import ImuSamples, LivoxStreamProfile, ScanStore, load_livox_imu
from calibrex.data.ros2_camera_imu import load_ros2_imu
from calibrex.data.ros_cdr_writer import encode_imu
from calibrex.data.rosbag2_writer import Rosbag2Writer

PROFILE = LivoxStreamProfile(
    name="test",
    point_topic="/lidar",
    imu_topic="/imu",
    point_time_field=None,
    point_time_encoding="offset_s",
    acceleration_unit="mps2",
)
READERS: dict[str, Callable[..., ImuSamples]] = {
    "ros2": lambda bag, **options: load_ros2_imu(bag, "/imu", **options),
    "livox": lambda bag, **options: load_livox_imu(bag, PROFILE, **options),
    "store": lambda bag, **options: ScanStore().imu(bag, PROFILE, **options),
}


def _bag(path: Path, *, imu_clock_s: float = 0.0, stray: int | None = None) -> Path:
    """100 s of a 50 Hz IMU, and a LiDAR and a camera that start 3 and 4 s after it."""

    with Rosbag2Writer(path) as writer:
        for topic in ("/imu", "/lidar", "/camera"):
            writer.add_topic(topic, "sensor_msgs/msg/Imu")  # only the header matters here
        for topic, first_s in (("/lidar", 1003.0), ("/camera", 1004.0)):
            ns = round(first_s * 1e9)
            writer.write(topic, ns, _imu(ns))
        for index in range(5_000):
            ns = 1_000_000_000_000 + index * 20_000_000
            late = 1_000_000_000_000 if index == stray else 0
            writer.write("/imu", ns, _imu(ns + round(imu_clock_s * 1e9) + late))
    return path


def _imu(ns: int) -> bytes:
    return encode_imu(
        frame_id="imu",
        timestamp_ns=ns,
        angular_velocity=(0.0, 0.0, ns * 1e-12),
        linear_acceleration=(0.0, 0.0, 9.81),
    )


def test_the_end_leaves_the_margin_and_is_shared_by_sensors_that_start_together(
    tmp_path: Path,
) -> None:
    bag = _bag(tmp_path / "bag")
    end = imu_read_end_s(bag, "/lidar", 20.0)
    assert end is not None and 1023.0 + IMU_READ_MARGIN_S <= end < 1033.0 + IMU_READ_MARGIN_S
    assert imu_read_end_s(bag, "/camera", 20.0) == end
    assert imu_read_end_s(bag, "/lidar", None) is None
    assert imu_read_end_s(bag, "/missing", 20.0) is None


def test_the_margin_covers_the_widest_clock_offset_searched() -> None:
    from calibrex.evaluation.clock_offset_scan import FAR_SCAN_BOUND_S
    from calibrex.evaluation.imu_lidar_rotation import ImuLidarRunOptions

    assert FAR_SCAN_BOUND_S + ImuLidarRunOptions().coverage_margin_s < IMU_READ_MARGIN_S


@pytest.mark.parametrize("reader", READERS)
def test_the_imu_is_read_up_to_the_end(tmp_path: Path, reader: str) -> None:
    read = READERS[reader]
    bag = _bag(tmp_path / "bag")
    whole = read(bag)
    assert len(whole.times_s) == 5_000
    end = imu_read_end_s(bag, "/lidar", 20.0)
    assert end is not None
    start = read(bag, read_end_s=end)
    count = len(start.times_s)
    assert end <= start.times_s[-1] < end + 3.0
    assert np.array_equal(start.times_s, whole.times_s[:count])
    assert np.array_equal(start.gyro_rps, whole.gyro_rps[:count])


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("clock_s", [-5_000.0, 5_000.0])
def test_an_imu_on_another_clock_is_read_whole(tmp_path: Path, reader: str, clock_s: float) -> None:
    bag = _bag(tmp_path / "bag", imu_clock_s=clock_s)
    samples = READERS[reader](bag, read_end_s=imu_read_end_s(bag, "/lidar", 20.0))
    assert len(samples.times_s) == 5_000


@pytest.mark.parametrize("reader", READERS)
def test_a_stray_late_stamp_does_not_end_the_reading(tmp_path: Path, reader: str) -> None:
    bag = _bag(tmp_path / "bag", stray=10)
    end = imu_read_end_s(bag, "/lidar", 20.0)
    assert end is not None
    times = READERS[reader](bag, read_end_s=end).times_s
    assert times[-1] > 1_900.0 and end <= times[-2] < end + 3.0


def test_without_an_end_nothing_is_past_it() -> None:
    end = ImuReadEnd(None)
    assert not any(end.passed(time_s) for time_s in np.linspace(0.0, 1e9, 1_000))


@pytest.mark.parametrize("clock_s", [0.0, 0.05])
def test_a_check_of_the_first_seconds_gives_the_same_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock_s: float
) -> None:
    from calibrex.data import imu_read_end
    from calibrex.evaluation.radar_imu_rotation import run_radar_imu_rotation

    bag = write_rig_bag(synthetic_rig(offset_s=clock_s), tmp_path)

    def run() -> tuple[dict[str, Any], int]:
        artifact = run_radar_imu_rotation(
            bag,
            radar_topic="/radar/scan",
            imu_topic="/imu",
            dataset_family="test",
            dataset_license="test",
            max_seconds=40.0,
        )
        fields = artifact.model_dump(mode="json", exclude={"provenance"})
        return fields, fields["windows"].pop("imu_samples")

    start, read = run()
    monkeypatch.setattr(imu_read_end, "imu_read_end_s", lambda *_args: None)
    whole, all_samples = run()
    assert start == whole and start["rotation_quat_xyzw"] is not None
    assert all_samples == 24_000 and read < 0.6 * all_samples
