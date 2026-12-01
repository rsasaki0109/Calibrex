"""The v5 split, evaluation harness, scorer and audit builder (no network, no sensor data)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_t5_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"_t5_{name}"] = module
    spec.loader.exec_module(module)
    return module


split = _load("av2_camera_lidar_v5_split")
evaluate = _load("av2_camera_lidar_v5_evaluate")
score = _load("score_av2_camera_lidar_v5")
builder = _load("build_av2_camera_lidar_v5_audit")
V4_SPLIT = json.loads((ROOT / "docs/assets/camera_lidar_v4/av2_split.json").read_text())
DEVELOPMENT = ROOT / "docs/assets/camera_lidar_v5/development/scores.json"


def test_the_evaluation_logs_are_the_v4_reserve_and_nothing_spent() -> None:
    logs = evaluate.evaluation_logs()
    spent = {item["log"] for item in V4_SPLIT["development"] + V4_SPLIT["evaluation"]}
    assert len(logs) == 120 and not set(logs) & spent
    assert sorted(logs) == sorted(V4_SPLIT["reserve_validation"])
    assert all(item["split"] == "val" and item["complete"] for item in logs.values())
    assert list(logs) == score.evaluation_logs()
    payload = json.loads(evaluate.SPLIT.read_text())
    assert payload["sensor_payload_bytes_read"] == 0
    assert payload["v4_split_sha256"] == evaluate._sha(evaluate.V4_SPLIT)


def test_the_split_rule_refuses_a_spent_log() -> None:
    v4 = json.loads(json.dumps(V4_SPLIT))
    v4["reserve_validation"].append(v4["evaluation"][0]["log"])
    with pytest.raises(ValueError, match="spent"):
        split.rule(v4)


def test_shards_partition_the_logs() -> None:
    order = list(evaluate.evaluation_logs())
    parts = [evaluate.shard(order, f"{k}/3") for k in range(3)]
    assert sorted(log for part in parts for log in part) == sorted(order)


def test_the_check_command_is_the_preregistered_one(tmp_path: Path) -> None:
    command = evaluate.check_command(tmp_path / "bag", tmp_path, "baseline", None)
    assert command[1:5] == ["check", str(tmp_path / "bag"), "--pairs", "camera-lidar"]
    for flag in ("--camera-lidar-edge-agreement-deg", "--camera-lidar-lidar-agreement-deg"):
        assert command[command.index(flag) + 1] == "0.5"
    assert "--no-cache" in command and "--tf" not in command
    assert (evaluate.LIDAR, evaluate.EXTRA_LIDAR) == ("up_lidar", "down_lidar")


def test_development_runs_take_development_logs_only() -> None:
    assert evaluate.development_logs() == [item["log"] for item in V4_SPLIT["development"]]
    with pytest.raises(ValueError, match="development"):
        evaluate.development_pin(next(iter(evaluate.evaluation_logs())))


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
    assert write([up, down]).error == "evidence missing"


def test_a_log_never_attempted_is_failed(tmp_path: Path) -> None:
    drive, record = score.load_log(tmp_path, "nothing", "0" * 64)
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


def test_scorer_thresholds_are_the_derived_gates() -> None:
    assert score.AXIS_ERROR_MAX_DEG == 0.75 and score.TURNED_AXIS_ERROR_MAX_DEG == 2.0
    assert score.VENDOR_FLAGGED_MAX == 0.15
    assert score.MISSED_3DEG_MAX == 0.25 and score.MISSED_1DEG_MAX == 0.25
    assert score.JUDGED_FRACTION_MIN == 0.5 and score.SCORED_LOGS_MIN == 74
    assert score.RECIPE["edge_agreement_deg"] == evaluate.EDGE_AGREEMENT_DEG
    assert score.RECIPE["cross_beam_edges"] is True


def test_the_development_values_the_gates_derive_from() -> None:
    result = json.loads(DEVELOPMENT.read_text())
    req = result["requirements"]
    assert result["development"] is True and len(result["scored_logs"]) == 28
    assert req["vendor-calibration-flagged"]["observed"] == 0.0
    assert req["judged-axis-accuracy"]["observed"] == pytest.approx(0.40)
    assert req["turned-judged-axis-accuracy"]["observed"] == pytest.approx(1.304, abs=1e-3)
    assert req["turn-3deg-flagged"]["observed"] == pytest.approx(8 / 64)
    assert req["turn-1deg-flagged"]["observed"] == pytest.approx(2 / 64)
    assert result["judged_fraction"] == pytest.approx(64 / 84)
    assert {k for k, v in req.items() if v["status"] != "pass"} == {"scored-logs-coverage"}
    # Re-scoring the published development runs gives the committed scores.
    again = score.score(result["scores"], list(result["scores"]))
    assert again["requirements"] == req
    parity = json.loads((DEVELOPMENT.parent / "parity.json").read_text())
    assert (parity["runs"], parity["mismatches"]) == (210, 0)


def _scores_120(flag_extra: int = 0) -> dict:
    dev = json.loads(DEVELOPMENT.read_text())["scores"]
    items = list(dev.values())
    scores = {f"log-{i:03d}": json.loads(json.dumps(items[i % len(items)])) for i in range(120)}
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
