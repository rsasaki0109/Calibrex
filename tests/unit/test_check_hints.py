"""Next-step hints and the frames template of ``calibrex check``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.unit.check_fixtures import write_check_bag

from calibrex.check import build_calibration_check, format_check_table, load_tf_file
from calibrex.check.hints import (
    ALL_REASON_CODES,
    REASON_HINTS,
    collect_next_steps,
    frames_template,
    pair_hint,
    topic_hint,
)
from calibrex.check.runner import CheckRunOptions
from calibrex.cli.main import main
from calibrex.core.calibration_check import CheckPairRecord, CheckTopicRecord
from calibrex.core.exceptions import DatasetError


def _skipped(code: str, reason: str = "x") -> CheckPairRecord:
    return CheckPairRecord(
        pair="ins-lidar",
        status="skipped",
        reason_code=code,  # type: ignore[arg-type]
        reason=reason,
    )


def test_every_reason_code_has_a_hint() -> None:
    assert set(REASON_HINTS) == set(ALL_REASON_CODES)
    assert all(hint.strip() for hint in REASON_HINTS.values())
    for code in ALL_REASON_CODES:
        assert pair_hint(_skipped(code))


def test_pair_hint_specifics() -> None:
    assert "--tf FILE" in (pair_hint(_skipped("no_candidate_calibration")) or "")
    assert "--vehicle-frame base_link" in (pair_hint(_skipped("no_vehicle_frame")) or "")
    missing = pair_hint(_skipped("missing_topic", "no topic for: gnss"))
    assert missing is not None and "sensor_msgs/msg/NavSatFix" in missing
    unknown = CheckTopicRecord(
        topic="/odom", message_type="x", role="odometry", odometry_kind="unknown"
    )
    classify = pair_hint(_skipped("missing_topic", "no topic for: ins"), [unknown])
    assert classify is not None and "--topic-kind /odom=wheel|ins" in classify
    slow = pair_hint(_skipped("unsupported_sensor", "/imu runs at about 10.0 Hz"))
    assert slow == "ins-lidar: skipped, /imu runs at about 10.0 Hz"
    needs = pair_hint(_skipped("missing_dependency", "camera-imu gave no result"))
    assert needs == "ins-lidar: skipped, camera-imu gave no result"
    assert pair_hint(_skipped("estimator_failed").model_copy(update={"status": "fail"})) is None


def test_topic_hint_suggests_frame_map() -> None:
    topic = CheckTopicRecord(topic="/imu", message_type="x", role="imu", header_frame_id="imu_link")
    hint = topic_hint(topic, tree_frames=["base_link", "imu"])
    assert hint is not None and "imu_link" in hint and "(base_link, imu)" in hint
    # The hint names no frame to map onto: the first tree frame may be another sensor.
    assert "--frame-map /imu=FRAME" in hint and "add this sensor's transform to --tf" in hint
    mapped = topic.model_copy(update={"mapped_frame": "imu"})
    assert topic_hint(mapped, tree_frames=["imu"]) is None


def test_plan_text_ends_with_deduplicated_next_steps(tmp_path: Path) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    artifact = build_calibration_check(bag)

    steps = collect_next_steps(artifact)
    assert len(steps) == len(set(steps))
    assert sum("--tf FILE" in step for step in steps) == 1
    table = format_check_table(artifact)
    assert table.index("next steps:") > table.index("summary:")
    assert "--write-frames-template" in table
    assert "imu_link" in table


def test_nothing_checked_is_not_explained_as_a_pair_that_could_not_judge(tmp_path: Path) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    artifact = build_calibration_check(bag, run=CheckRunOptions())
    assert str(artifact.overall_verdict) == "inconclusive"
    table = format_check_table(artifact)
    assert "no pair could be checked" in table
    assert "could not judge any axis" not in table


def test_template_round_trip_and_refusal(tmp_path: Path) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    template = tmp_path / "frames.yaml"
    assert main(["check", str(bag), "--plan", "--write-frames-template", str(template)]) == 0
    text = template.read_text(encoding="utf-8")
    assert "TODO" in text and "NOT a calibration" in text
    assert yaml.safe_load(text)["schema_version"] == "slac.check_frames_template/v0.1"

    with pytest.raises(DatasetError, match="TODO placeholder values"):
        load_tf_file(template)

    # editing only the version line is not enough: TODO values are refused
    version_only = tmp_path / "version_only.yaml"
    version_only.write_text(
        text.replace("slac.check_frames_template/v0.1", "slac.check_frames/v0.1"),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"TODO placeholder values for frame.*imu_link"):
        load_tf_file(version_only)
    # and so is a filled-in file that kept the template version marker
    payload = yaml.safe_load(text)
    for entry in payload["frames"]:
        entry["translation_m"] = [0.1, 0.0, 0.2]
        entry["rotation_quat_xyzw"] = [0.0, 0.0, 0.0, 1.0]
    marked = tmp_path / "marked.yaml"
    marked.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="template, not a calibration"):
        load_tf_file(marked)

    payload["schema_version"] = "slac.check_frames/v0.1"
    edited = tmp_path / "edited.yaml"
    edited.write_text(yaml.safe_dump(payload), encoding="utf-8")
    source = load_tf_file(edited)
    assert source.kind == "frames_yaml"
    assert {edge.child for edge in source.edges} >= {"imu_link", "lidar_front", "camera_optical"}
    assert source.hints.topic_frames["/imu"] == "imu_link"
    assert build_calibration_check(bag, tf_files=[edited]).candidate_sources


def test_template_without_header_frames_names_a_placeholder() -> None:
    assert "sensor_frame" in frames_template([])


def test_an_unreadable_topic_comes_before_the_pairs_it_leaves_without_a_topic(
    tmp_path: Path,
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    artifact = build_calibration_check(bag)
    reason = (
        "lz4-compressed chunks need calibrex[rosbag1-lz4] (pip install 'calibrex[rosbag1-lz4]')"
    )
    topics = [
        topic.model_copy(update={"ignored_reason": reason}) if topic.role == "lidar" else topic
        for topic in artifact.topics
    ]
    pairs = [
        pair.model_copy(
            update={
                "status": "skipped",
                "reason_code": "missing_topic",
                "reason": "no topic for: lidar",
            }
        )
        if "lidar" in pair.pair
        else pair
        for pair in artifact.pairs
    ]
    steps = collect_next_steps(artifact.model_copy(update={"topics": topics, "pairs": pairs}))

    assert any("cannot be used" in step and "rosbag1-lz4" in step for step in steps)
    assert not any(step.startswith("imu-lidar: the bag lacks a topic") for step in steps)


def test_check_warns_when_the_tf_file_was_estimated_from_the_same_bag(tmp_path: Path) -> None:
    from tests.unit.check_fixtures import default_tf

    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    digest = build_calibration_check(bag).bag.input_sha256
    frames = tmp_path / "frames.yaml"
    for sha, warned in ((digest, True), ("0" * 64, False)):
        frames.write_text(
            f"# calibrex estimate: frames estimated from bag bag.db3 (sha256 {sha[:16]}).\n"
            "schema_version: slac.check_frames/v0.1\nframes:\n"
            "  - {name: imu_link, parent: base_link, translation_m: [0, 0, 0.1],"
            " rotation_quat_xyzw: [0, 0, 0, 1]}\n",
            encoding="utf-8",
        )
        artifact = build_calibration_check(bag, tf_files=[frames])
        # The warning belongs to a run's verdict; the plan's pairs stand in for one here.
        table = format_check_table(artifact.model_copy(update={"plan_only": False}))
        assert ("estimated from this same recording" in table) is warned
