"""Rough first-run times in ``calibrex check --plan``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.unit.check_fixtures import default_tf, write_check_bag

from calibrex.check import build_calibration_check
from calibrex.check.run_estimates import analysed_seconds, format_run_estimates
from calibrex.cli.main import main
from calibrex.core.calibration_check import CalibrationCheckArtifact
from calibrex.data.rosbag2 import recording_duration_s


def _plan(tmp_path: Path):  # type: ignore[no-untyped-def]
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    return build_calibration_check(bag)


def test_plan_shows_rough_times_and_how_to_finish_sooner(tmp_path: Path) -> None:
    artifact = _plan(tmp_path)
    assert next(p for p in artifact.pairs if p.pair == "imu-lidar").status == "planned"
    lines = "\n".join(format_run_estimates(artifact, recording_s=105.0))
    assert "first run, roughly" in lines
    assert "analyses the whole 105 s recording" in lines
    assert "imu-lidar" in lines and "9 min - 23 min" in lines
    assert "--pairs " in lines and "leaves out imu-lidar" in lines
    assert "--max-duration-s 60" in lines
    assert "reuses the cache" in lines


def test_max_duration_caps_the_analysed_seconds(tmp_path: Path) -> None:
    artifact = _plan(tmp_path)
    lines = "\n".join(format_run_estimates(artifact, recording_s=105.0, max_duration_s=30.0))
    assert "analyses 30 s (--max-duration-s)" in lines
    assert "--max-duration-s 60" not in lines
    # A cap longer than the recording changes nothing.
    assert analysed_seconds(artifact, 20.0, 60.0) == (20.0, "recording")


def test_unknown_length_is_guessed_from_the_lidar_count(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    topics = [
        topic.model_copy(update={"message_count": 900 if topic.role == "lidar" else 5})
        for topic in plan.topics
    ]
    artifact = plan.model_copy(update={"topics": topics})
    seconds, source = analysed_seconds(artifact, None, None)
    assert seconds == pytest.approx(90.0) and "LiDAR message count" in source
    # Neither the length nor a LiDAR count: only the capped pairs get a figure.
    assert analysed_seconds(plan, None, None)[0] is None
    lines = "\n".join(format_run_estimates(plan, recording_s=None))
    assert "camera-lidar" in lines and "no figure for: imu-lidar" in lines


def test_a_run_shows_no_estimates(tmp_path: Path) -> None:
    artifact = _plan(tmp_path).model_copy(update={"plan_only": False})
    assert format_run_estimates(artifact, recording_s=105.0) == []


def test_metadata_duration_is_read(tmp_path: Path) -> None:
    bag = tmp_path / "bag"
    bag.mkdir()
    write_check_bag(bag / "bag_0.db3", tf_messages=[default_tf()])
    info = {
        "storage_identifier": "sqlite3",
        "relative_file_paths": ["bag_0.db3"],
        "duration": {"nanoseconds": 42_500_000_000},
        "topics_with_message_count": [],
    }
    (bag / "metadata.yaml").write_text(
        yaml.safe_dump({"rosbag2_bagfile_information": info}), encoding="utf-8"
    )
    assert recording_duration_s(bag) == pytest.approx(42.5)


def test_cli_plan_prints_the_estimates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    assert main(["check", str(bag), "--plan"]) == 0
    out = capsys.readouterr().out
    assert out.index("summary:") < out.index("first run, roughly") < out.index("next steps:")


def test_estimate_plan_runs_nothing_and_needs_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    assert main(["estimate", str(bag), "--plan", "--pairs", "imu-lidar"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("calibrex estimate (plan)")
    assert "first run, roughly" in out and "estimate would run: imu-lidar" in out
    assert "camera-imu" not in out.split("pairs (")[1].split("summary:")[0]
    assert not any(tmp_path.glob("**/bag_estimate.json"))
    assert main(["estimate", str(bag)]) != 0
    assert "--output" in capsys.readouterr().err


def test_estimate_plan_of_a_bag_without_a_calibration_plans_what_estimate_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    assert main(["estimate", str(bag), "--plan"]) == 0
    out = capsys.readouterr().out
    assert "estimate would run: imu-lidar, camera-imu, gnss-lidar, gnss-imu" in out
    # a missing calibration is the normal case here; only the registration pairs need a prior
    assert "no calibration found" not in out
    assert "start from a rough extrinsic" in out

    assert main(["estimate", str(bag), "--plan", "--json"]) == 0
    plan = CalibrationCheckArtifact.model_validate_json(capsys.readouterr().out)
    planned = [pair for pair in plan.pairs if pair.status == "planned"]
    assert plan.summary.pair_count == len(plan.pairs)
    assert plan.summary.runnable_count == len(planned) > 0
    # the placeholder that joins the frames is not reported as a calibration
    assert all("identity placeholder" in pair.notes[-1] for pair in planned)


def test_check_plan_without_a_calibration_says_so_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", include_tf_topic=False)
    assert main(["check", str(bag), "--plan"]) == 0
    steps = capsys.readouterr().out.split("next steps:\n")[1]
    assert steps.startswith("  - no calibration found")
    assert steps.count("pass the calibration with --tf FILE") == 1


def test_plan_lists_runnable_pairs_first_and_absent_sensors_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bag = write_check_bag(tmp_path / "bag.db3", tf_messages=[default_tf()])
    assert main(["check", str(bag), "--plan"]) == 0
    out = capsys.readouterr().out
    pairs = out.split("pairs (")[1].split("summary:")[0]
    statuses = [
        "planned" if " planned" in line else "skipped"
        for line in pairs.splitlines()
        if " planned" in line or " skipped" in line
    ][1:]  # the heading says that vehicle pairs are skipped
    assert statuses == sorted(statuses) and {"planned", "skipped"} == set(statuses)
    absent = next(line for line in pairs.splitlines() if "no topic in the bag:" in line)
    assert "radar-imu" in absent and pairs.count("radar-imu") == 1
    steps = out.split("next steps:\n")[1]
    assert steps.count("the bag has no topic for") == 1
    assert "radar: sensor_msgs/msg/PointCloud2 with a float Doppler field" in steps
