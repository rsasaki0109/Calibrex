"""The v6 split, evaluation harness, scorer, gates and audit builder (no sensor data)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_t6_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"_t6_{name}"] = module
    spec.loader.exec_module(module)
    return module


split = _load("av2_camera_lidar_v6_split")
evaluate = _load("av2_camera_lidar_v6_evaluate")
score = _load("score_av2_camera_lidar_v6")
builder = _load("build_av2_camera_lidar_v6_audit")
gates = _load("kitti360_camera_lidar_v3_gates")
V4_SPLIT = json.loads((ROOT / "docs/assets/camera_lidar_v4/av2_split.json").read_text())
V5_SPLIT = json.loads((ROOT / "docs/assets/camera_lidar_v5/av2_split_v5.json").read_text())
SCREEN = ROOT / "docs/assets/camera_lidar_v6/rule_screen.json"


def test_the_evaluation_logs_are_unread_train_logs() -> None:
    logs = evaluate.evaluation_logs()
    assert len(logs) == 120
    assert all(item["split"] == "train" and item["complete"] for item in logs.values())
    assert not set(logs) & split.spent(V4_SPLIT, V5_SPLIT)
    assert list(logs) == score.evaluation_logs() == sorted(logs)
    payload = json.loads(evaluate.SPLIT.read_text())
    assert payload["sensor_payload_bytes_read"] == 0
    assert payload["train_logs"] == 700 and payload["reserve_train_logs"] == 580
    assert payload["v4_split_sha256"] == evaluate._sha(evaluate.V4_SPLIT)
    assert payload["v5_split_sha256"] == evaluate._sha(evaluate.V5_SPLIT)
    # The development data are the 150 spent logs the rule screen replays.
    assert payload["development"] == json.loads(SCREEN.read_text())["logs"]


def test_the_split_rule_takes_the_first_train_logs_and_refuses_a_spent_one() -> None:
    train = [f"{i:04d}" for i in range(200, 0, -1)]
    out = split.rule(train, V4_SPLIT, V5_SPLIT)
    assert out["evaluation"] == sorted(train)[:120] and out["reserve_train"] == 80
    with pytest.raises(ValueError, match="spent"):
        split.rule([*train, V5_SPLIT["evaluation"][0]["log"]], V4_SPLIT, V5_SPLIT)


def test_shards_partition_the_logs() -> None:
    order = list(evaluate.evaluation_logs())
    parts = [evaluate.shard(order, f"{k}/4") for k in range(4)]
    assert sorted(log for part in parts for log in part) == sorted(order)


def test_the_check_command_is_the_preregistered_one(tmp_path: Path) -> None:
    command = evaluate.check_command(tmp_path / "bag", tmp_path, "baseline", None)
    assert command[1:5] == ["check", str(tmp_path / "bag"), "--pairs", "camera-lidar"]
    for flag in ("--camera-lidar-edge-agreement-deg", "--camera-lidar-lidar-agreement-deg"):
        assert command[command.index(flag) + 1] == "0.5"
    assert "--no-cache" in command and "--tf" not in command
    assert (evaluate.LIDAR, evaluate.EXTRA_LIDAR) == ("up_lidar", "down_lidar")
    assert "src/calibrex/check/runner.py" in evaluate.FROZEN


def test_development_runs_take_v4_development_logs_only() -> None:
    assert evaluate.development_logs() == [item["log"] for item in V4_SPLIT["development"]]
    with pytest.raises(ValueError, match="development"):
        evaluate.development_pin(next(iter(evaluate.evaluation_logs())))


def test_the_gates_are_the_rule_derived_from_the_screen() -> None:
    result = json.loads(SCREEN.read_text())["rules"]["magnitude_confirmation"]
    derived = gates.primary(result["scores"], evaluation_units=120)
    metrics, rule = derived["metrics"], derived["gates"]
    assert metrics["drives"] == 150 and metrics["scored_drives"] == 132
    assert score.AXIS_ERROR_MAX_DEG == rule["judged-axis-accuracy"]["threshold_deg"] == 2.25
    assert (
        score.TURNED_AXIS_ERROR_MAX_DEG
        == rule["turned-judged-axis-accuracy"]["threshold_deg"]
        == 2.5
    )
    assert score.JUDGED_FRACTION_MIN == rule["judged-axis-coverage"]["threshold"] == 0.5
    assert score.SCORED_LOGS_MIN == rule["scored-segments-coverage"]["threshold_segments"] == 70
    assert score.MISSED_3DEG_MAX == rule["turn-3deg-flagged"]["allowance"] == 0.25
    assert score.MISSED_1DEG_MAX == rule["turn-1deg-flagged"]["allowance"] == 0.25
    assert rule["turn-3deg-never-judged-right"]["development"] == 0
    vendor = gates.allowance(len(metrics["flagged_baselines"]), metrics["scored_drives"])
    assert score.VENDOR_FLAGGED_MAX == vendor["allowance"] == 0.1


def test_scorer_recipe_is_v5s() -> None:
    v5 = _load("score_av2_camera_lidar_v5")
    assert score.RECIPE == v5.RECIPE
    assert score.REQUIREMENTS == v5.REQUIREMENTS


def test_the_up_record_is_scored_and_the_down_record_is_required(tmp_path: Path) -> None:
    def write(pairs: list[dict]) -> object:
        (tmp_path / "baseline.json").write_text(json.dumps({"pairs": pairs}))
        return score.load_run(tmp_path, "baseline", {"runs": {"baseline": {"exit_code": 0}}})

    up = {"pair": "camera-lidar", "frames": ["cam", "velo_link"], "status": "pass"}
    down = {"pair": "camera-lidar", "frames": ["cam", "down_lidar"], "status": "pass"}
    assert write([down]).error == "no up-LiDAR camera-lidar pair record"
    assert write([up]).error == "no down-LiDAR camera-lidar pair record"
    lonely = up | {"notes": [f"... {score.NO_SECOND_LIDAR}, so ..."]}
    assert write([lonely, down]).error == "the second-LiDAR rule did not apply"


def test_a_log_never_attempted_is_failed(tmp_path: Path) -> None:
    drive, record = score.load_log(tmp_path, "nothing", "0" * 64, "train")
    assert drive.error == "never attempted" and record == {"attempts": []}


def test_the_builder_mirrors_the_scorer() -> None:
    assert builder.AXIS_ERROR_MAX_DEG == score.AXIS_ERROR_MAX_DEG
    assert builder.TURNED_AXIS_ERROR_MAX_DEG == score.TURNED_AXIS_ERROR_MAX_DEG
    assert builder.VENDOR_FLAGGED_MAX == score.VENDOR_FLAGGED_MAX
    assert builder.MISSED_3DEG_MAX == score.MISSED_3DEG_MAX
    assert builder.MISSED_1DEG_MAX == score.MISSED_1DEG_MAX
    assert builder.SCORED_DRIVES_MIN == score.SCORED_LOGS_MIN
    assert pytest.approx(3 * (1 - score.JUDGED_FRACTION_MIN)) == builder.UNJUDGED_AXES_MEAN_MAX
    assert set(builder.GATES) == set(score.REQUIREMENTS)
    assert len(evaluate.evaluation_logs()) == builder.EVALUATION_LOGS
    assert builder.PROTOCOL_ID == "av2-camera-lidar-check-v6"


def _scores_120(flag_extra: int = 0) -> dict:
    screen = json.loads(SCREEN.read_text())["rules"]["magnitude_confirmation"]["scores"]
    items = list(screen.values())
    scores = {f"log-{i:03d}": json.loads(json.dumps(items[i])) for i in range(120)}
    for name in sorted(scores)[:flag_extra]:
        if scores[name]["state"] == "scored":
            scores[name]["verdict"] = "fail"
    return {"scores": scores, **score.score(scores, sorted(scores))}


@pytest.mark.parametrize(("extra", "expected"), [(0, "supported"), (30, "refuted")])
def test_the_audit_verdict_equals_the_scorer_verdict(
    tmp_path: Path, extra: int, expected: str
) -> None:
    result = _scores_120(extra)
    assert result["verdict"] == expected
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(result))
    prereg = tmp_path / "prereg.yaml"
    prereg.write_text("claim: test\n")
    audit = builder.build(result, scores_path, prereg, tmp_path / "out")
    assert audit.verdict == expected
