"""ROS 1 ``.bag`` input through the common bag reader, plus format auto-detection."""

from __future__ import annotations

import importlib.util
import itertools
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.unit.check_fixtures import default_tf, write_check_bag
from tests.unit.ros1_bag_fixtures import Ros1BagWriter, serialize

from calibrex.check.runner import build_calibration_check
from calibrex.cli.main import main
from calibrex.core.exceptions import DatasetError
from calibrex.data import ros1_cdr
from calibrex.data.bag_formats import detect_bag_format, is_ros1_bag
from calibrex.data.ros1_cdr import Ros1ToCdrTranscoder, ros2_message_type
from calibrex.data.ros_cdr import decode_ros2_imu, decode_ros2_livox_custommsg
from calibrex.data.ros_cdr_writer import (
    encode_camera_info,
    encode_image,
    encode_imu,
    encode_navsatfix,
    encode_odometry,
    encode_pointcloud2,
    encode_tf_message,
    encode_twist_stamped,
)
from calibrex.data.rosbag2 import (
    iter_messages,
    iter_topic_messages,
    list_rosbag2_connections,
    recording_duration_s,
    resolve_storage,
)

HAS_LZ4 = importlib.util.find_spec("lz4") is not None
SEC, NSEC = 12, 345
STAMP_NS = SEC * 1_000_000_000 + NSEC


def _header(frame_id: str) -> dict[str, Any]:
    return {"seq": 99, "stamp": (SEC, NSEC), "frame_id": frame_id}


def _transcode(ros1_type: str, values: dict[str, Any]) -> bytes:
    from tests.unit.ros1_bag_fixtures import message_definition

    return Ros1ToCdrTranscoder(ros1_type, message_definition(ros1_type)).transcode(
        serialize(ros1_type, values)
    )


# -- decoder round trips: ROS 1 -> CDR is byte-identical to the CDR encoders ------------


def test_imu_roundtrip() -> None:
    cdr = _transcode(
        "sensor_msgs/Imu",
        {
            "header": _header("imu_link"),
            "orientation": {"w": 1.0},
            "orientation_covariance": [-1.0] + [0.0] * 8,
            "angular_velocity": {"x": 0.1, "y": 0.2, "z": 0.3},
            "linear_acceleration": {"x": 1.0, "y": 2.0, "z": 9.8},
        },
    )
    assert cdr == encode_imu(
        frame_id="imu_link",
        timestamp_ns=STAMP_NS,
        angular_velocity=(0.1, 0.2, 0.3),
        linear_acceleration=(1.0, 2.0, 9.8),
    )
    message = decode_ros2_imu("/imu", 0, cdr)
    assert message.frame_id == "imu_link"


def test_tf_message_roundtrip() -> None:
    transforms = [
        ("base_link", "lidar", (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)),
        ("base_link", "imu", (0.0, 0.5, 0.0), (0.0, 0.0, 1.0, 0.0)),
    ]
    values = {
        "transforms": [
            {
                "header": {**_header(parent), "stamp": (5, 7)},
                "child_frame_id": child,
                "transform": {
                    "translation": dict(zip("xyz", t, strict=True)),
                    "rotation": dict(zip("xyzw", q, strict=True)),
                },
            }
            for parent, child, t, q in transforms
        ]
    }
    assert _transcode("tf2_msgs/TFMessage", values) == encode_tf_message(transforms)


def test_navsatfix_roundtrip() -> None:
    cdr = _transcode(
        "sensor_msgs/NavSatFix",
        {
            "header": {**_header("gps"), "stamp": (9, 3)},
            "status": {"status": 0, "service": 1},
            "latitude": 35.5,
            "longitude": 139.25,
            "altitude": 42.0,
            "position_covariance": [1.0, 0, 0, 0, 2.0, 0, 0, 0, 3.0],
            "position_covariance_type": 2,
        },
    )
    assert cdr == encode_navsatfix()


def test_odometry_and_twist_roundtrip() -> None:
    cdr = _transcode(
        "nav_msgs/Odometry",
        {
            "header": _header("odom"),
            "child_frame_id": "base",
            "pose": {"pose": {"position": {"x": 1.0}, "orientation": {"w": 1.0}}},
            "twist": {"twist": {"linear": {"x": 0.5}, "angular": {"z": 0.25}}},
        },
    )
    assert cdr == encode_odometry(
        frame_id="odom",
        child_frame_id="base",
        timestamp_ns=STAMP_NS,
        position=(1.0, 0.0, 0.0),
        orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
        linear_velocity=(0.5, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.25),
    )
    twist = _transcode(
        "geometry_msgs/TwistStamped",
        {"header": _header("v"), "twist": {"linear": {"x": 3.0}, "angular": {"y": 1.0}}},
    )
    assert twist == encode_twist_stamped(
        frame_id="v", timestamp_ns=STAMP_NS, linear=(3.0, 0.0, 0.0), angular=(0.0, 1.0, 0.0)
    )


def test_pointcloud2_roundtrip() -> None:
    data = np.arange(3, dtype="<f4").tobytes()
    fields = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1)]
    cdr4 = _transcode(
        "sensor_msgs/PointCloud2",
        {
            "header": _header("lidar"),
            "height": 1,
            "width": 1,
            "fields": [
                {"name": n, "offset": o, "datatype": d, "count": c} for n, o, d, c in fields
            ],
            "point_step": 12,
            "row_step": 12,
            "data": data,
            "is_dense": 1,
        },
    )
    assert cdr4 == encode_pointcloud2(
        frame_id="lidar", timestamp_ns=STAMP_NS, fields=fields, point_step=12, data=data
    )


def test_camera_info_roundtrip() -> None:
    k = [500.0, 0, 320, 0, 500.0, 240, 0, 0, 1.0]
    info = _transcode(
        "sensor_msgs/CameraInfo",
        {
            "header": _header("cam"),
            "height": 480,
            "width": 640,
            "distortion_model": "plumb_bob",
            "D": [0.1, 0.01],
            "K": k,
            "R": [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0],
            "P": [500.0, 0, 320, 0, 0, 500.0, 240, 0, 0, 0, 1.0, 0],
        },
    )
    assert info == encode_camera_info(
        frame_id="cam", timestamp_ns=STAMP_NS, height=480, width=640, k=k, d=[0.1, 0.01]
    )


def test_image_roundtrip_exact() -> None:
    pixels = bytes(range(24))
    cdr = _transcode(
        "sensor_msgs/Image",
        {
            "header": _header("cam"),
            "height": 2,
            "width": 4,
            "encoding": "mono8",
            "step": 12,
            "data": pixels,
        },
    )
    assert cdr == encode_image(
        frame_id="cam",
        timestamp_ns=STAMP_NS,
        height=2,
        width=4,
        encoding="mono8",
        step=12,
        data=pixels,
    )


def _livox_values(count: int) -> dict[str, Any]:
    return {
        "header": _header("livox"),
        "timebase": 1_000_000,
        "point_num": count,
        "lidar_id": 3,
        "points": [
            {
                "offset_time": 100 * index,
                "x": float(index),
                "y": 0.5 * index,
                "z": -float(index),
                "reflectivity": index % 256,
                "tag": 1,
                "line": index % 4,
            }
            for index in range(count)
        ],
    }


@pytest.mark.parametrize("count", [0, 1, 5, 16, 257])
def test_livox_custommsg_roundtrip_and_vectorized_path_matches_scalar(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast = _transcode("livox_ros_driver/CustomMsg", _livox_values(count))
    monkeypatch.setattr(ros1_cdr, "_VECTORIZE_MIN_ELEMENTS", 10**9)
    scalar = _transcode("livox_ros_driver/CustomMsg", _livox_values(count))
    assert fast == scalar
    message = decode_ros2_livox_custommsg("/livox", 0, fast)
    assert len(message.xyz) == count
    if count:
        assert message.xyz[count - 1].tolist() == [count - 1.0, 0.5 * (count - 1), -(count - 1.0)]
        assert message.lidar_id == 3


def test_truncated_and_trailing_payloads_are_rejected() -> None:
    from tests.unit.ros1_bag_fixtures import message_definition

    transcoder = Ros1ToCdrTranscoder("sensor_msgs/Imu", message_definition("sensor_msgs/Imu"))
    good = serialize("sensor_msgs/Imu", {"header": _header("x")})
    transcoder.transcode(good)
    with pytest.raises(DatasetError):
        transcoder.transcode(good[:-3])
    with pytest.raises(DatasetError):
        transcoder.transcode(good + b"\x00")


def test_type_names() -> None:
    assert ros2_message_type("sensor_msgs/Imu") == "sensor_msgs/msg/Imu"
    assert ros2_message_type("tf/tfMessage") == "tf2_msgs/msg/TFMessage"
    assert ros2_message_type("sensor_msgs/msg/Imu") == "sensor_msgs/msg/Imu"


# -- the ROS 1 backend --------------------------------------------------------------


def _imu(frame: str, stamp_ns: int, ax: float) -> bytes:
    return serialize(
        "sensor_msgs/Imu",
        {
            "header": {
                "stamp": (stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000),
                "frame_id": frame,
            },
            "linear_acceleration": {"x": ax},
        },
    )


def _write_imu_bag(path: Path, **options: Any) -> list[tuple[str, int, float]]:
    expected: list[tuple[str, int, float]] = []
    with Ros1BagWriter(path, **options) as writer:
        writer.add_connection("/imu", "sensor_msgs/Imu")
        writer.add_connection("/other", "sensor_msgs/Imu")
        for index in range(40):
            stamp = 1_000_000_000 + index * 10_000_000
            topic = "/imu" if index % 4 else "/other"
            writer.write(topic, stamp, _imu(topic[1:], stamp, float(index)))
            expected.append((topic, stamp, float(index)))
    return expected


def _read_back(path: Path, **kwargs: Any) -> list[tuple[str, int, float]]:
    result = []
    for connection, stamp, payload in iter_messages(path, **kwargs):
        assert connection.message_type == "sensor_msgs/msg/Imu"
        message = decode_ros2_imu(connection.topic, stamp, payload)
        result.append((connection.topic, stamp, message.linear_acceleration[0]))
    return result


@pytest.mark.parametrize(
    "compression",
    ["none", "bz2", pytest.param("lz4", marks=pytest.mark.skipif(not HAS_LZ4, reason="no lz4"))],
)
def test_ros1_backend_reads_every_chunk_compression(tmp_path: Path, compression: str) -> None:
    bag = tmp_path / f"{compression}.bag"
    expected = _write_imu_bag(bag, compression=compression, chunk_messages=7)
    assert _read_back(bag) == expected
    only = _read_back(bag, topics={"/imu"})
    assert only == [item for item in expected if item[0] == "/imu"]
    connections = {c.topic: (c.message_type, n) for c, n in list_rosbag2_connections(bag)}
    assert connections == {
        "/imu": ("sensor_msgs/msg/Imu", 30),
        "/other": ("sensor_msgs/msg/Imu", 10),
    }


def test_ros1_unindexed_bag_falls_back_to_a_scan(tmp_path: Path) -> None:
    bag = tmp_path / "unindexed.bag"
    expected = _write_imu_bag(bag, indexed=False, chunk_messages=9)
    assert _read_back(bag) == expected
    assert {c.topic: n for c, n in list_rosbag2_connections(bag)} == {"/imu": 30, "/other": 10}


def test_ros1_topic_query_skips_chunks_without_the_topic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag = tmp_path / "skip.bag"
    with Ros1BagWriter(bag, chunk_messages=5) as writer:
        writer.add_connection("/a", "sensor_msgs/Imu")
        writer.add_connection("/b", "sensor_msgs/Imu")
        for index in range(10):
            writer.write("/a", index * 1000, _imu("a", index * 1000, 0.0))
        for index in range(10, 15):
            writer.write("/b", index * 1000, _imu("b", index * 1000, 0.0))
    from calibrex.data import rosbag1

    calls: list[str] = []
    original = rosbag1._decompress_chunk

    def counting(compression: str, size: int, data: bytes) -> bytes:
        calls.append(compression)
        return original(compression, size, data)

    monkeypatch.setattr(rosbag1, "_decompress_chunk", counting)
    messages = list(iter_topic_messages(bag, "/b"))
    assert len(messages) == 5 and len(calls) == 1
    first = list(iter_topic_messages(bag, "/a", limit=2))
    assert [stamp for _c, stamp, _p in first] == [0, 1000]


def test_ros1_messages_come_out_in_time_order_within_a_chunk(tmp_path: Path) -> None:
    bag = tmp_path / "order.bag"
    with Ros1BagWriter(bag) as writer:
        writer.add_connection("/imu", "sensor_msgs/Imu")
        for stamp in (3_000, 1_000, 2_000):
            writer.write("/imu", stamp, _imu("i", stamp, 0.0))
    assert [s for _c, s, _p in iter_messages(bag)] == [1_000, 2_000, 3_000]


def test_ros1_unreadable_definition_is_skipped_unless_requested(tmp_path: Path) -> None:
    bag = tmp_path / "stub.bag"
    with Ros1BagWriter(bag) as writer:
        writer.add_connection("/imu", "sensor_msgs/Imu")
        writer.add_connection("/weird", "vendor/Thing", definition="# no definition")
        writer.write("/imu", 1, _imu("i", 1, 0.0))
        writer.write("/weird", 2, b"\x01\x02")
    assert [c.topic for c, _s, _p in iter_messages(bag)] == ["/imu"]
    with pytest.raises(DatasetError, match="/weird"):
        list(iter_messages(bag, topics={"/weird"}))


# -- detection ---------------------------------------------------------------------


def test_format_detection(tmp_path: Path) -> None:
    from tests.unit.test_rosbag2 import _write_mcap_fixture, _write_sqlite_bag

    ros1 = tmp_path / "recording.bag"
    _write_imu_bag(ros1)
    odd = tmp_path / "recording.dat"
    odd.write_bytes(ros1.read_bytes())
    mcap = _write_mcap_fixture(tmp_path / "x.mcap")
    db3 = tmp_path / "x.db3"
    _write_sqlite_bag(db3, topics=[("/a", "std_msgs/msg/String")], messages=[])
    assert resolve_storage(ros1)[1] == "rosbag1"
    assert resolve_storage(odd)[1] == "rosbag1"
    assert detect_bag_format(ros1) == "rosbag1"
    assert detect_bag_format(odd) == "rosbag1"
    assert detect_bag_format(mcap) == "mcap"
    assert detect_bag_format(db3) == "sqlite3"
    assert is_ros1_bag(ros1) and not is_ros1_bag(mcap)
    (tmp_path / "junk.bin").write_bytes(b"not a bag")
    with pytest.raises(DatasetError):
        resolve_storage(tmp_path / "junk.bin")


# -- calibrex check on each format ------------------------------------------------------


def _write_ros1_check_bag(path: Path, **options: Any) -> Path:
    sensors = {
        "/imu": ("sensor_msgs/Imu", "imu_link"),
        "/lidar_front/points": ("sensor_msgs/PointCloud2", "lidar_front"),
        "/lidar_rear/points": ("sensor_msgs/PointCloud2", "lidar_rear"),
        "/camera/image_raw": ("sensor_msgs/Image", "camera_optical"),
        "/gnss/fix": ("sensor_msgs/NavSatFix", "gnss_link"),
    }
    with Ros1BagWriter(path, **options) as writer:
        writer.add_connection("/tf_static", "tf2_msgs/TFMessage")
        writer.write(
            "/tf_static",
            1_000,
            serialize(
                "tf2_msgs/TFMessage",
                {
                    "transforms": [
                        {
                            "header": {"frame_id": parent},
                            "child_frame_id": child,
                            "transform": {
                                "translation": dict(zip("xyz", t, strict=True)),
                                "rotation": dict(zip("xyzw", q, strict=True)),
                            },
                        }
                        for parent, child, t, q in default_tf()
                    ]
                },
            ),
        )
        for index, (topic, (ros1_type, frame)) in enumerate(sensors.items()):
            writer.add_connection(topic, ros1_type)
            writer.write(
                topic, 2_000 + index, serialize(ros1_type, {"header": {"frame_id": frame}})
            )
    return path


def _plan_view(bag: Path) -> dict[str, Any]:
    artifact = build_calibration_check(bag).model_dump(mode="json", exclude_none=True)
    for topic in artifact["topics"]:
        topic.pop("message_count", None)  # a ROS 1 index knows counts; a bare db3 does not
    return {key: artifact[key] for key in ("topics", "pairs", "frame_tree", "summary")} | {
        "storage": artifact["bag"]["storage_identifier"]
    }


def test_check_plan_of_a_ros1_bag_matches_the_rosbag2_plan(tmp_path: Path) -> None:
    sqlite_dir = tmp_path / "db3"
    sqlite_dir.mkdir()
    # The ROS 1 bag holds whole messages: the plan reads its fix, so give the db3 the same one.
    fix = encode_navsatfix(
        frame_id="gnss_link",
        secs=0,
        nsecs=0,
        service=0,
        latitude=0.0,
        longitude=0.0,
        altitude=0.0,
        covariance=(0.0,) * 9,
        covariance_type=0,
    )
    reference = _plan_view(
        write_check_bag(sqlite_dir / "ref.db3", tf_messages=[default_tf()], navsatfix=fix)
    )
    (gnss, *_) = [pair for pair in reference["pairs"] if pair["pair"] == "gnss-lidar"]
    assert "unknown covariance 1" in gnss["reason"]
    ros1 = _plan_view(_write_ros1_check_bag(tmp_path / "rig.bag", compression="bz2"))
    assert ros1.pop("storage") == "rosbag1"
    assert reference.pop("storage") == "sqlite3"
    assert ros1 == reference
    assert ros1["summary"]["runnable_count"] > 0


def test_check_plan_of_an_lz4_mcap_matches_the_rosbag2_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This MCAP file has no statistics that say how long it is, so its plan has no note on that.
    monkeypatch.setattr("calibrex.check.plan_skips.recording_duration_s", lambda bag: 0.0)
    pytest.importorskip("lz4.block")
    from tests.unit.test_rosbag2 import _write_mcap_bag

    sqlite_dir = tmp_path / "db3"
    sqlite_dir.mkdir()
    db3 = write_check_bag(sqlite_dir / "ref.db3", tf_messages=[default_tf()])
    messages = [
        (c.topic_id, c.topic_id, c.topic, c.message_type, stamp, bytes(data))
        for c, stamp, data in iter_messages(db3)
    ]
    mcap = tmp_path / "rig.mcap"
    _write_mcap_bag(mcap, messages=messages, chunked=True, compression="lz4")
    reference = _plan_view(db3)
    plan = _plan_view(mcap)
    assert plan.pop("storage") == "mcap"
    reference.pop("storage")
    assert plan == reference


def test_cli_check_plan_accepts_a_bag_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = _write_ros1_check_bag(tmp_path / "rig.bag")
    out = tmp_path / "plan.json"
    assert main(["check", str(bag), "--plan", "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "imu" in text and out.is_file()


def test_header_stamps_survive_the_transcoding(tmp_path: Path) -> None:
    bag = tmp_path / "stamp.bag"
    with Ros1BagWriter(bag) as writer:
        writer.add_connection("/imu", "sensor_msgs/Imu")
        writer.write("/imu", 5, _imu("frame", 12_000_000_345, 1.0))
    ((connection, stamp, payload),) = itertools.islice(iter_messages(bag), 1)
    message = decode_ros2_imu(connection.topic, stamp, payload)
    assert message.frame_id == "frame" and message.timestamp_ns == 12_000_000_345


# -- MCAP chunk compression as real writers emit it ----------------------------------------


def _write_library_mcap(path: Path, compression: str) -> list[tuple[int, bytes]]:
    writer_module = pytest.importorskip("mcap.writer")
    pytest.importorskip("lz4.frame")
    pytest.importorskip("zstandard")
    kind = {
        "lz4": writer_module.CompressionType.LZ4,
        "zstd": writer_module.CompressionType.ZSTD,
        "none": writer_module.CompressionType.NONE,
    }[compression]
    expected = []
    with path.open("wb") as stream:
        writer = writer_module.Writer(stream, compression=kind, chunk_size=2048)
        writer.start()
        schema = writer.register_schema("sensor_msgs/msg/Imu", "ros2msg", b"")
        channel = writer.register_channel("/imu", "cdr", schema)
        for index in range(60):
            payload = encode_imu(
                frame_id="imu",
                timestamp_ns=index,
                angular_velocity=(0.0, 0.0, 0.0),
                linear_acceleration=(float(index), 0.0, 0.0),
            )
            writer.add_message(channel, 1_000 + index, payload, 1_000 + index)
            expected.append((1_000 + index, payload))
        writer.finish()
    return expected


@pytest.mark.parametrize("compression", ["none", "lz4", "zstd"])
def test_mcap_chunks_written_by_the_mcap_library_are_read(tmp_path: Path, compression: str) -> None:
    path = tmp_path / f"{compression}.mcap"
    expected = _write_library_mcap(path, compression)
    got = [(stamp, bytes(payload)) for _c, stamp, payload in iter_messages(path)]
    assert got == expected
    assert detect_bag_format(path) == "mcap"


def test_file_compressed_mcap_directory_is_streamed(tmp_path: Path) -> None:
    zstandard = pytest.importorskip("zstandard")
    expected = _write_library_mcap(tmp_path / "plain.mcap", "none")
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "bag.mcap.zstd").write_bytes(
        zstandard.ZstdCompressor().compress((tmp_path / "plain.mcap").read_bytes())
    )
    (bag / "metadata.yaml").write_text(
        "rosbag2_bagfile_information:\n  version: 9\n  storage_identifier: mcap\n"
        "  compression_format: zstd\n  compression_mode: file\n"
        "  relative_file_paths:\n  - bag.mcap.zstd\n  topics_with_message_count: []\n",
        encoding="utf-8",
    )
    got = [(stamp, bytes(payload)) for _c, stamp, payload in iter_messages(bag)]
    assert got == expected
    assert [c.topic for c, _n in list_rosbag2_connections(bag)] == ["/imu"]


def test_estimator_input_digests_accept_a_bare_bag_file(tmp_path: Path) -> None:
    from calibrex.data.livox_ros2 import bag_input_digest
    from calibrex.data.rtk_slam import rtk_slam_input_digest

    bag = tmp_path / "recording.bag"
    _write_imu_bag(bag)
    digest, scope = bag_input_digest([bag])
    assert len(digest) == 64 and "metadata.yaml" in scope
    rtk = tmp_path / "rtk.txt"
    calib = tmp_path / "calib.yaml"
    rtk.write_text("0 0 0\n", encoding="utf-8")
    calib.write_text("a: 1\n", encoding="utf-8")
    rtk_digest, _scope = rtk_slam_input_digest(bag, rtk, calib)
    assert len(rtk_digest) == 64
    bag.write_bytes(bag.read_bytes()[:-1])  # a different file digests differently
    assert bag_input_digest([bag])[0] != digest


def test_estimator_input_digests_accept_a_directory_without_metadata(tmp_path: Path) -> None:
    """``check`` reads such a directory, so the estimators must not fail on it afterwards."""

    from calibrex.data.livox_ros2 import bag_input_digest
    from calibrex.data.rtk_slam import rtk_slam_input_digest

    folder = tmp_path / "recording"
    folder.mkdir()
    (folder / "recording.mcap").write_bytes(b"storage")  # the digests read bytes only
    digest, _scope = bag_input_digest([folder])
    assert len(digest) == 64
    (tmp_path / "rtk.txt").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "calib.yaml").write_text("a: 1\n", encoding="utf-8")
    rtk_digest, _ = rtk_slam_input_digest(folder, tmp_path / "rtk.txt", tmp_path / "calib.yaml")
    assert len(rtk_digest) == 64
    (folder / "metadata.yaml").write_text("a: 1\n", encoding="utf-8")
    assert bag_input_digest([folder])[0] != digest  # the metadata still counts when present


def test_a_repeat_imu_read_of_an_unchanged_bag_is_not_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from calibrex.data import ros2_camera_imu

    bag = tmp_path / "recording.bag"
    _write_imu_bag(bag)
    reads: list[str] = []
    original = ros2_camera_imu._read_ros2_imu

    def counting(*args: Any) -> Any:
        reads.append(args[1])
        return original(*args)

    monkeypatch.setattr(ros2_camera_imu, "_read_ros2_imu", counting)
    monkeypatch.setattr(ros2_camera_imu, "_IMU_READS", {})
    first = ros2_camera_imu.load_ros2_imu(bag, "/imu")
    assert ros2_camera_imu.load_ros2_imu(bag, "/imu") is first
    assert len(first.times_s) == 30 and reads == ["/imu"]
    with pytest.raises(ValueError, match="read-only"):
        first.gyro_rps[0, 0] = 1.0  # a caller cannot change what the next one gets
    in_g = ros2_camera_imu.load_ros2_imu(bag, "/imu", acceleration_unit="g")
    assert in_g.accel_mps2[1, 0] == pytest.approx(first.accel_mps2[1, 0] * 9.80665)
    assert ros2_camera_imu.load_ros2_imu(bag, "/imu") is first  # both reads are kept
    stat = bag.stat()
    os.utime(bag, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))  # rewritten
    assert ros2_camera_imu.load_ros2_imu(bag, "/imu") is not first
    assert reads == ["/imu", "/imu", "/imu"]


# -- global time order across overlapping chunks ---------------------------------------------


def test_ros1_chunks_with_overlapping_time_ranges_merge_in_global_order(tmp_path: Path) -> None:
    bag = tmp_path / "overlap.bag"
    stamps = [1, 5, 9, 3, 7, 11, 4, 8, 12, 2, 6, 10]
    with Ros1BagWriter(bag, chunk_messages=3) as writer:
        writer.add_connection("/imu", "sensor_msgs/Imu")
        for stamp in stamps:
            writer.write("/imu", stamp * 1000, _imu("i", stamp * 1000, float(stamp)))
    got = [s for _c, s, _p in iter_messages(bag)]
    assert got == sorted(s * 1000 for s in stamps)
    only = [s for _c, s, _p in iter_messages(bag, topics={"/imu"})]
    assert only == got


def test_mcap_chunks_with_overlapping_time_ranges_merge_in_global_order(tmp_path: Path) -> None:
    import struct

    from tests.unit.test_rosbag2 import (
        MCAP_MAGIC,
        _mcap_channel,
        _mcap_chunk,
        _mcap_message,
        _mcap_record,
        _mcap_schema,
        _mcap_string,
    )

    preamble = _mcap_schema(1, "sensor_msgs/msg/Imu") + _mcap_channel(1, 1, "/imu")
    groups = [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]]  # chunk starts rise, ranges overlap
    body = b""
    for number, group in enumerate(groups):
        records = (preamble if number == 0 else b"") + b"".join(
            _mcap_message(1, stamp * 1000, b"\x00\x01\x00\x00") for stamp in group
        )
        body += _mcap_chunk(records, start_time=group[0] * 1000, end_time=group[-1] * 1000)
    header = _mcap_record(0x01, _mcap_string("rosbag2") + _mcap_string("slac-test"))
    footer = _mcap_record(0x02, struct.pack("<QQI", 0, 0, 0))
    path = tmp_path / "overlap.mcap"
    path.write_bytes(
        MCAP_MAGIC + header + body + _mcap_record(0x0F, struct.pack("<I", 0)) + footer + MCAP_MAGIC
    )
    got = [s for _c, s, _p in iter_messages(path)]
    assert got == [stamp * 1000 for stamp in range(1, 13)]


def test_recording_duration_reads_each_format(tmp_path: Path) -> None:
    ros1 = _write_ros1_check_bag(tmp_path / "rig.bag")
    assert recording_duration_s(ros1) == pytest.approx((2_004 - 1_000) / 1e9)
    sqlite = write_check_bag(tmp_path / "rig.db3", tf_messages=[default_tf()])
    assert recording_duration_s(sqlite) == pytest.approx((3_000 - 1_000) / 1e9)
    assert recording_duration_s(tmp_path / "missing.db3") is None


@pytest.mark.parametrize("compression", ["none", "zstd", "lz4"])
def test_a_bare_mcap_of_the_mcap_library_says_how_long_it_is(
    tmp_path: Path, compression: str
) -> None:
    path = tmp_path / "rig.mcap"
    _write_library_mcap(path, compression)
    assert recording_duration_s(path) == pytest.approx(59 / 1e9)


def _mcap_with_statistics(
    path: Path, first: int, last: int, *, messages: int = 2, before: bytes = b""
) -> Path:
    from tests.unit.test_rosbag2 import _mcap_message, _mcap_record

    magic = b"\x89MCAP0\r\n"
    data = magic + _mcap_message(1, first, b"") + _mcap_message(1, last, b"")
    data += _mcap_record(0x0F, struct.pack("<I", 0))
    summary = before + _mcap_record(
        0x0B, struct.pack("<QHIIIIQQI", messages, 1, 1, 0, 0, 0, first, last, 0)
    )
    footer = _mcap_record(0x02, struct.pack("<QQI", len(data), 0, 0))
    path.write_bytes(data + summary + footer + magic)
    return path


def test_a_bare_mcap_states_its_length_without_its_messages_being_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_rosbag2 import _mcap_schema

    monkeypatch.setattr("calibrex.data.rosbag2._iter_mcap_records", None)
    start = 1_700_000_000_000_000_000
    path = _mcap_with_statistics(
        tmp_path / "rig.mcap", start, start + 42_500_000_000, before=_mcap_schema(1, "std_msgs/X")
    )
    assert recording_duration_s(path) == pytest.approx(42.5)


def test_an_mcap_without_usable_statistics_has_no_known_length(tmp_path: Path) -> None:
    from tests.unit.test_rosbag2 import _mcap_record, _write_mcap_fixture

    assert recording_duration_s(_write_mcap_fixture(tmp_path / "no-summary.mcap")) is None
    whole = _mcap_with_statistics(tmp_path / "whole.mcap", 1_000, 2_000).read_bytes()
    broken = {
        "cut-off": whole[:-12],
        "empty": b"",
        # The summary said to start past the footer, and a record said to be longer than the file.
        "far": whole[:-28] + struct.pack("<Q", 2**63) + whole[-20:],
        "long": whole.replace(b"\x0b" + struct.pack("<Q", 46), b"\x0b" + struct.pack("<Q", 2**62)),
    }
    assert broken["long"] != whole
    for name, data in broken.items():
        (tmp_path / f"{name}.mcap").write_bytes(data)
        assert recording_duration_s(tmp_path / f"{name}.mcap") is None, name
    no_messages = _mcap_with_statistics(tmp_path / "none.mcap", 0, 0, messages=0)
    assert recording_duration_s(no_messages) is None
    backwards = _mcap_with_statistics(tmp_path / "backwards.mcap", 2_000, 1_000)
    assert recording_duration_s(backwards) is None
    long_schema = _mcap_record(0x03, b"")[:1] + struct.pack("<Q", 2**62)
    skipped = _mcap_with_statistics(tmp_path / "skipped.mcap", 1_000, 2_000, before=long_schema)
    assert recording_duration_s(skipped) is None


def test_the_plan_of_a_short_bare_mcap_says_it_is_short(tmp_path: Path) -> None:
    from tests.unit.test_rosbag2 import _mcap_record, _write_mcap_bag

    db3 = write_check_bag(tmp_path / "ref.db3", tf_messages=[default_tf()])
    messages = [
        (c.topic_id, c.topic_id, c.topic, c.message_type, stamp, bytes(data))
        for c, stamp, data in iter_messages(db3)
    ]
    mcap = tmp_path / "rig.mcap"
    _write_mcap_bag(mcap, messages=messages)
    data = mcap.read_bytes()
    end = data.rindex(b"\x02" + struct.pack("<Q", 20))  # the footer: put the summary before it
    stamps = [message[4] for message in messages]
    summary = _mcap_record(
        0x0B,
        struct.pack("<QHIIIIQQI", len(stamps), 1, 1, 0, 0, 0, min(stamps), max(stamps), 0),
    )
    footer = _mcap_record(0x02, struct.pack("<QQI", end, 0, 0))
    mcap.write_bytes(data[:end] + summary + footer + data[:8])
    assert recording_duration_s(mcap) == recording_duration_s(db3)
    plan, reference = _plan_view(mcap), _plan_view(db3)
    assert (plan.pop("storage"), reference.pop("storage")) == ("mcap", "sqlite3")
    assert plan == reference
    assert "the recording is 0 s long, and camera-imu needs" in json.dumps(plan)


# -- MCAP: the summary's index in place of reading the whole file ---------------------------

MCAP_TOPICS = ("/imu", "/points", "/camera", "/gnss")


def _indexed_mcap(
    path: Path,
    groups: list[list[tuple[int, int]]],
    *,
    loose: dict[int, bytes] | None = None,
    index: dict[int, set[int]] | None = None,
    leave_out: tuple[int, ...] = (),
    shift: int = 0,
    crc: int | None = None,
) -> Path:
    """A chunk for each group of ``(channel, time)``, message indexes, and a summary.

    Channel ``n`` is ``MCAP_TOPICS[n - 1]``; its record stands in the first chunk only.
    ``loose`` puts records before a chunk, ``index`` replaces the channels named for one,
    ``leave_out`` drops summary records and ``shift`` moves the offsets of all chunks but
    the first and the last.
    """

    from tests.unit.test_rosbag2 import (
        _mcap_channel,
        _mcap_chunk,
        _mcap_message,
        _mcap_record,
        _mcap_schema,
        _mcap_string,
    )

    magic = b"\x89MCAP0\r\n"
    schemas = b"".join(_mcap_schema(n, f"test/msg/T{n}") for n in range(1, 5))
    channels = b"".join(_mcap_channel(n, n, t) for n, t in enumerate(MCAP_TOPICS, start=1))
    data = magic + _mcap_record(0x01, _mcap_string("") + _mcap_string("test"))
    entries = []
    for number, group in enumerate(groups):
        data += (loose or {}).get(number, b"")
        times = [time for _channel, time in group]
        records = (schemas + channels if number == 0 else b"") + b"".join(
            _mcap_message(channel, time, f"{channel}:{time}".encode()) for channel, time in group
        )
        chunk = _mcap_chunk(records, start_time=min(times), end_time=max(times))
        named = (index or {}).get(number, {channel for channel, _time in group})
        after = b"".join(_mcap_record(0x07, struct.pack("<HI", n, 0)) for n in sorted(named))
        middle = 0 < number < len(groups) - 1
        content = struct.pack(
            "<QQQQ", min(times), max(times), len(data) + (shift if middle else 0), len(chunk)
        )
        content += struct.pack("<I", 10 * len(named))
        content += b"".join(struct.pack("<HQ", n, 0) for n in sorted(named))
        content += struct.pack("<Q", len(after)) + _mcap_string("") + struct.pack("<QQ", 1, 1)
        entries.append(_mcap_record(0x08, content))
        data += chunk + after
    data += _mcap_record(0x0F, struct.pack("<I", 0))
    times = [time for group in groups for _channel, time in group]
    statistics = struct.pack(
        "<QHIIIIQQI", len(times), 4, 4, 0, 0, len(groups), min(times), max(times), 0
    )
    parts = {
        0x03: schemas,
        0x04: channels,
        0x08: b"".join(entries),
        0x0B: _mcap_record(0x0B, statistics),
    }
    summary = b"".join(part for opcode, part in parts.items() if opcode not in leave_out)
    footer = _mcap_record(0x02, struct.pack("<QQI", len(data), 0, crc or 0))
    path.write_bytes(data + summary + footer + magic)
    return path


def _read_both_ways(
    path: Path, topics: set[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Any], list[Any], int]:
    """The messages through the index and from reading everything, and the chunks opened."""

    from calibrex.data import rosbag2

    opened = []
    parse = rosbag2._parse_mcap_chunk
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_parse_mcap_chunk", lambda c: opened.append(1) or parse(c))
        indexed = list(iter_messages(path, topics=topics))
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_mcap_index", lambda _path: None)
        return indexed, list(iter_messages(path, topics=topics)), len(opened)


GROUPS = [
    [(1, 10), (3, 11)],
    [(3, 14), (3, 15)],
    [(2, 12), (3, 30)],  # overlaps the chunks around it
    [(1, 20), (1, 13)],  # not in order inside, and starts before the previous one ends
    [(4, 25)],
    [(3, 31), (3, 32)],
]


def test_an_indexed_mcap_opens_only_the_chunks_of_the_topics_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _indexed_mcap(tmp_path / "rig.mcap", GROUPS)
    opened = {}
    for count in range(5):
        for topics in itertools.combinations(MCAP_TOPICS, count):
            indexed, whole, opened[topics] = _read_both_ways(path, set(topics), monkeypatch)
            assert indexed == whole, topics
            assert {c.topic for c, _t, _p in indexed} == set(topics)
    assert opened[()] == 0
    assert opened["/gnss",] == 1  # the first chunk, which has its channel record, is not needed
    assert opened["/imu",] == 2
    assert opened[MCAP_TOPICS] == len(GROUPS)


def test_an_indexed_mcap_lists_its_topics_without_reading_its_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from calibrex.data import rosbag2

    path = _indexed_mcap(tmp_path / "rig.mcap", GROUPS)
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_mcap_index", lambda _path: None)
        whole = list_rosbag2_connections(path)
    assert list_rosbag2_connections(path) == whole
    monkeypatch.setattr(rosbag2, "_iter_mcap_records", None)
    assert list_rosbag2_connections(path, check_data=False) == whole
    assert [c.message_type for c, _n in whole] == [
        "test/msg/T3",  # by topic: /camera, /gnss, /imu, /points
        "test/msg/T4",
        "test/msg/T1",
        "test/msg/T2",
    ]


@pytest.mark.parametrize("missing", [0x03, 0x04, 0x08, 0x0B])
def test_an_mcap_whose_summary_leaves_records_out_is_read_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: int
) -> None:
    path = _indexed_mcap(tmp_path / "rig.mcap", GROUPS, leave_out=(missing,))
    indexed, whole, opened = _read_both_ways(path, {"/gnss"}, monkeypatch)
    assert indexed == whole and len(whole) == 1
    assert opened == len(GROUPS)
    for check_data in (True, False):
        listed = list_rosbag2_connections(path, check_data=check_data)
        assert [c.topic for c, _n in listed] == sorted(MCAP_TOPICS)


def test_listing_topics_checks_the_chunks_of_an_indexed_mcap_unless_told_not_to(
    tmp_path: Path,
) -> None:
    path = _indexed_mcap(tmp_path / "rig.mcap", GROUPS)
    whole = list_rosbag2_connections(path)
    content = bytearray(path.read_bytes())
    chunk = content.rindex(struct.pack("<QQ", 31, 32), 0, content.index(b"3:31"))  # /camera only
    struct.pack_into("<I", content, chunk + 24, 1)  # not the CRC of its records
    path.write_bytes(content)
    with pytest.raises(DatasetError, match="MCAP chunk CRC mismatch"):
        list_rosbag2_connections(path)
    assert list_rosbag2_connections(path, check_data=False) == whole
    assert len(list(iter_messages(path, topics={"/gnss"}))) == 1
    with pytest.raises(DatasetError, match="MCAP chunk CRC mismatch"):
        list(iter_messages(path, topics={"/camera"}))


def test_an_mcap_index_that_does_not_fit_the_file_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a wrong checksum, and offsets that overlap: the summary is not used
    for name, wrong in {"crc": {"crc": 1}, "overlap": {"shift": -40}}.items():
        path = _indexed_mcap(tmp_path / f"{name}.mcap", GROUPS, **wrong)  # type: ignore[arg-type]
        indexed, whole, opened = _read_both_ways(path, {"/gnss"}, monkeypatch)
        assert (indexed, len(whole), opened) == (whole, 1, len(GROUPS)), name
    # an offset that points between two chunks is never met: the chunk itself is read
    from tests.unit.test_rosbag2 import _mcap_record

    gap = _mcap_record(0x09, b"x" * 100)
    path = _indexed_mcap(tmp_path / "gap.mcap", GROUPS[3:], loose={1: gap}, shift=-20)
    indexed, whole, opened = _read_both_ways(path, {"/gnss"}, monkeypatch)
    assert (indexed, len(whole), opened) == (whole, 1, 1)


def test_an_mcap_that_was_cut_off_reads_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _indexed_mcap(tmp_path / "rig.mcap", GROUPS).read_bytes()
    in_summary = tmp_path / "in-summary.mcap"
    in_summary.write_bytes(data[:-60])  # the data are complete
    indexed, whole, opened = _read_both_ways(in_summary, {"/gnss"}, monkeypatch)
    assert (indexed, len(whole), opened) == (whole, 1, len(GROUPS))
    in_data = tmp_path / "in-data.mcap"
    in_data.write_bytes(data[:600])
    with pytest.raises(DatasetError, match="truncated"):
        list(iter_messages(in_data, topics={"/gnss"}))


def test_a_chunk_that_does_not_say_what_it_holds_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a writer that keeps no message index names no channels; 9 is a channel nobody declares
    path = _indexed_mcap(tmp_path / "rig.mcap", GROUPS, index={1: set(), 5: {3, 9}})
    indexed, whole, opened = _read_both_ways(path, {"/gnss"}, monkeypatch)
    assert indexed == whole and len(whole) == 1
    assert opened == 3


def test_messages_between_the_chunks_of_an_indexed_mcap_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_rosbag2 import _mcap_message, _mcap_record

    attachment = _mcap_record(0x09, b"x" * 100)
    path = _indexed_mcap(
        tmp_path / "rig.mcap", GROUPS, loose={2: attachment + _mcap_message(4, 16, b"loose")}
    )
    indexed, whole, opened = _read_both_ways(path, {"/gnss"}, monkeypatch)
    assert indexed == whole
    assert [time for _c, time, _p in indexed] == [16, 25]
    assert opened == 1


@pytest.mark.parametrize("compression", ["NONE", "ZSTD", "LZ4"])
@pytest.mark.parametrize("message_index", [True, False])
def test_an_mcap_of_the_mcap_library_reads_the_same_through_its_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: str, message_index: bool
) -> None:
    writer_module = pytest.importorskip("mcap.writer")
    pytest.importorskip("lz4.frame")
    pytest.importorskip("zstandard")
    kinds = writer_module.IndexType
    path = tmp_path / "rig.mcap"
    rng = np.random.default_rng(0)
    with path.open("wb") as stream:
        writer = writer_module.Writer(
            stream,
            compression=getattr(writer_module.CompressionType, compression),
            chunk_size=4096,
            index_types=kinds.ALL if message_index else kinds.ALL & ~kinds.MESSAGE,
        )
        writer.start()
        channels = [
            writer.register_channel(
                topic, "cdr", writer.register_schema(f"test/msg/T{n}", "ros2msg", b"")
            )
            for n, topic in enumerate(MCAP_TOPICS)
        ]
        channels.append(writer.register_channel("/log", "json", 0))  # a channel without a schema
        for number in range(400):
            # the camera fills its chunks, the GNSS is rare, and stamps jitter past each other
            kind = 3 if number % 50 == 49 else int(rng.integers(0, 3))
            kind = 4 if number == 7 else kind
            stamp = 1_000 * number + int(rng.integers(0, 5_000))
            size = 3_000 if kind == 2 else 40
            writer.add_message(channels[kind], stamp, rng.bytes(size), stamp)
        writer.finish()
    opened = {}
    for topic in (*MCAP_TOPICS, "/log"):
        indexed, whole, opened[topic] = _read_both_ways(path, {topic}, monkeypatch)
        assert indexed == whole and whole
    if message_index:
        assert opened["/log"] == 1 and opened["/gnss"] <= 8 < opened["/camera"]
    else:
        assert len(set(opened.values())) == 1
    for check_data in (True, False):
        listed = list_rosbag2_connections(path, check_data=check_data)
        assert [c.topic for c, _n in listed] == sorted([*MCAP_TOPICS, "/log"])


# -- MCAP: the message indexes in place of reading whole chunks ------------------------------

BIG = 40_000


def _rosbag2_mcap(path: Path, *, crc: bool = False, wrong: str = "") -> list[int]:
    """Chunks as ``ros2 bag record`` writes them: uncompressed, no CRC, topics mixed.

    ``wrong`` spoils one thing of the second chunk's index of ``/imu``. Returns where the big
    messages' payloads start.
    """

    from tests.unit.test_rosbag2 import (
        _mcap_channel,
        _mcap_message,
        _mcap_record,
        _mcap_schema,
        _mcap_string,
    )

    magic = b"\x89MCAP0\r\n"
    names = b"".join(
        _mcap_schema(n, f"test/msg/T{n}") + _mcap_channel(n, n, topic)
        for n, topic in enumerate(MCAP_TOPICS, start=1)
    )
    rng = np.random.default_rng(3)
    data = magic + _mcap_record(0x01, _mcap_string("") + _mcap_string("test")) + names
    entries, big, stamps = b"", [], []
    for number in range(4):
        records, index = b"", {}
        start = len(data) + 9 + 40
        for step in range(12):
            channel = 3 if step % 4 == 3 else 4 if (number, step) == (2, 5) else 1 + step % 2
            stamp = 100 * number + 10 * (step // 2) + int(rng.integers(0, 60))
            payload = rng.bytes(BIG if channel == 3 else 24)
            index.setdefault(channel, []).append((stamp, len(records)))
            stamps.append(stamp)
            message = _mcap_message(channel, stamp, payload)
            if channel == 3:
                big.append(start + len(records) + len(message) - BIG)
            records += message
        head = struct.pack("<QQQI", min(stamps[-12:]), max(stamps[-12:]), len(records), 0)
        if crc:
            head = head[:-4] + struct.pack("<I", zlib.crc32(records))
        chunk = _mcap_record(0x06, head + _mcap_string("") + struct.pack("<Q", len(records)))
        chunk = chunk[:1] + struct.pack("<Q", 40 + len(records)) + chunk[9:] + records
        after, offsets = b"", b""
        for channel, rows in index.items():
            named, spoil = channel, wrong if (number, channel) == (1, 1) else ""
            if spoil == "time":
                rows[0] = (rows[0][0] + 1, rows[0][1])
            elif spoil == "offset":
                rows[1] = (rows[1][0], rows[1][1] + 7)
            elif spoil == "outside":
                rows[-1] = (rows[-1][0], len(records) + 5)
            elif spoil == "twice":
                rows.append(rows[0])
            elif spoil == "channel":
                named = 2
            place = len(data) + len(chunk) + len(after) + (3 if spoil == "place" else 0)
            offsets += struct.pack("<HQ", channel, 1 if spoil == "far" else place)
            pairs = b"".join(struct.pack("<QQ", *row) for row in rows)
            if spoil == "uneven":
                pairs = pairs[:-1]
            after += _mcap_record(0x07, struct.pack("<HI", named, len(pairs)) + pairs)
        content = struct.pack("<QQQQ", *struct.unpack("<QQ", head[:16]), len(data), len(chunk))
        content += struct.pack("<I", len(offsets)) + offsets + struct.pack("<Q", len(after))
        content += _mcap_string("") + struct.pack("<QQ", len(records), len(records))
        entries += _mcap_record(0x08, content)
        data += chunk + after
    data += _mcap_record(0x0F, struct.pack("<I", 0))
    statistics = struct.pack("<QHIIIIQQI", 48, 4, 4, 0, 0, 4, min(stamps), max(stamps), 0)
    summary = names + entries + _mcap_record(0x0B, statistics)
    path.write_bytes(
        data + summary + _mcap_record(0x02, struct.pack("<QQI", len(data), 0, 0)) + magic
    )
    return big


def _bytes_of_chunks(
    path: Path, topics: set[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Any], list[Any], int]:
    """The messages through the index and from reading everything, and the chunk bytes parsed."""

    from calibrex.data import rosbag2

    sizes = []
    parse = rosbag2._parse_mcap_chunk
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_parse_mcap_chunk", lambda c: sizes.append(len(c)) or parse(c))
        indexed = list(iter_messages(path, topics=topics))
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_mcap_index", lambda _path: None)
        return indexed, list(iter_messages(path, topics=topics)), sum(sizes)


def test_only_the_messages_asked_for_are_read_from_a_mixed_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rig.mcap"
    _rosbag2_mcap(path)
    parsed = {}
    for count in range(1, 5):
        for topics in itertools.combinations(MCAP_TOPICS, count):
            indexed, whole, parsed[topics] = _bytes_of_chunks(path, set(topics), monkeypatch)
            assert indexed == whole and whole, topics
            assert {c.topic for c, _t, _p in indexed} == set(topics)
    assert parsed["/gnss",] < 200
    assert parsed["/imu",] < 2_000 < 12 * BIG < parsed["/camera",]
    assert parsed["/camera",] < parsed[MCAP_TOPICS]


@pytest.mark.parametrize(
    "wrong", ["time", "offset", "outside", "twice", "channel", "place", "far", "uneven"]
)
def test_a_message_index_that_does_not_fit_its_chunk_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    path = tmp_path / "rig.mcap"
    _rosbag2_mcap(path, wrong=wrong)
    indexed, whole, parsed = _bytes_of_chunks(path, {"/imu"}, monkeypatch)
    assert indexed == whole and whole
    assert 3 * BIG < parsed < 4 * BIG  # that chunk is read whole, the other three are not


def test_a_chunk_with_a_crc_is_read_whole_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rig.mcap"
    big = _rosbag2_mcap(path, crc=True)
    indexed, whole, parsed = _bytes_of_chunks(path, {"/imu"}, monkeypatch)
    assert indexed == whole and parsed > 12 * BIG
    data = bytearray(path.read_bytes())
    data[big[4] + 100] ^= 0xFF  # damage in a topic nobody asked for
    path.write_bytes(data)
    with pytest.raises(DatasetError, match="CRC"):
        list(iter_messages(path, topics={"/imu"}))


# -- MCAP: the small messages of a chunk that had to be read whole are kept ------------------


def test_the_small_messages_of_a_chunk_read_whole_are_not_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rig.mcap"
    big = _rosbag2_mcap(path, crc=True)
    parsed = {}
    for number, topics in enumerate(
        [{"/camera"}, {"/imu"}, {"/gnss", "/imu"}, {"/camera", "/imu"}]
    ):
        indexed, whole, parsed[number] = _bytes_of_chunks(path, topics, monkeypatch)
        assert indexed == whole and whole
    assert parsed[0] > 12 * BIG and parsed[3] > 12 * BIG  # images are never kept
    assert parsed[1] == 0 and parsed[2] < BIG
    # another file under the same name is read anew, and its CRC checked
    data = bytearray(path.read_bytes())
    data[big[4] + 100] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(DatasetError, match="CRC"):
        list(iter_messages(path, topics={"/imu"}))


@pytest.mark.parametrize("compression", ["ZSTD", "LZ4", "NONE"])
def test_an_mcap_of_the_mcap_library_reads_the_same_the_second_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: str
) -> None:
    from calibrex.data import rosbag2

    writer_module = pytest.importorskip("mcap.writer")
    pytest.importorskip("lz4.frame")
    pytest.importorskip("zstandard")
    path = tmp_path / "rig.mcap"
    rng = np.random.default_rng(1)
    with path.open("wb") as stream:
        kind = getattr(writer_module.CompressionType, compression)
        writer = writer_module.Writer(stream, compression=kind, chunk_size=200_000)
        writer.start()
        schema = writer.register_schema("test/msg/T", "ros2msg", b"")
        channels = [writer.register_channel(topic, "cdr", schema) for topic in MCAP_TOPICS]
        for number in range(900):
            # /gnss is small in most chunks and large in some; stamps jitter past each other
            which = 2 if number % 9 == 0 else 3 if number % 40 == 1 else number % 2
            size = 30_000 if which == 2 else 6_000 if which == 3 and number > 600 else 60
            stamp = 1_000 * number + int(rng.integers(0, 5_000))
            writer.add_message(channels[which], stamp, rng.bytes(size), stamp)
        writer.finish()
    with monkeypatch.context() as patch:
        patch.setattr(rosbag2, "_mcap_index", lambda _path: None)
        whole = list(iter_messages(path))
    for _round in range(2):
        for count in range(1, 5):
            for topics in itertools.combinations(MCAP_TOPICS, count):
                expected = [m for m in whole if m[0].topic in topics]
                assert expected and list(iter_messages(path, topics=set(topics))) == expected
    _again, _whole, parsed = _bytes_of_chunks(path, {MCAP_TOPICS[0], MCAP_TOPICS[1]}, monkeypatch)
    assert parsed == 0
    assert _bytes_of_chunks(path, {MCAP_TOPICS[3]}, monkeypatch)[2] > 0


def test_only_so_many_small_messages_of_a_file_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from calibrex.data import rosbag2

    path = tmp_path / "rig.mcap"
    _rosbag2_mcap(path, crc=True)
    first, _whole, all_chunks = _bytes_of_chunks(path, {"/imu"}, monkeypatch)
    index = rosbag2._mcap_index(path)
    assert index is not None
    kept = index.small_messages._total_bytes
    assert 0 < kept < BIG
    rosbag2._read_mcap_index.cache_clear()
    monkeypatch.setattr(rosbag2._SmallMessages, "MAX_TOTAL_BYTES", kept // 2)
    for expected in (all_chunks, all_chunks // 2):
        again, _whole, parsed = _bytes_of_chunks(path, {"/imu"}, monkeypatch)
        assert again == first
        assert expected * 0.7 < parsed < expected * 1.6
