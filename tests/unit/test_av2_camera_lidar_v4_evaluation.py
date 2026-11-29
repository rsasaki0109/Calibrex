"""The v4 evaluation harness and scorer (no network, no sensor data)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_t_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"_t_{name}"] = module
    spec.loader.exec_module(module)
    return module


evaluate = _load("av2_camera_lidar_v4_evaluate")
score = _load("score_av2_camera_lidar_v4")
DEV = ROOT / "docs/assets/camera_lidar_v4/av2_dev_r3_20261128"
SCREEN = DEV / "cross_beam_alone_agreement_screen.json"


def test_only_the_150_test_logs_are_evaluated() -> None:
    logs = evaluate.evaluation_logs()
    split = json.loads(evaluate.SPLIT.read_text())
    assert len(logs) == 150 and all(item["split"] == "test" for item in logs.values())
    assert not set(logs) & {item["log"] for item in split["development"]}
    assert list(logs) == score.evaluation_logs()


def test_shards_partition_the_logs() -> None:
    order = list(evaluate.evaluation_logs())
    parts = [evaluate.shard(order, f"{k}/3") for k in range(3)]
    assert sorted(log for part in parts for log in part) == sorted(order)
    assert sum(len(part) for part in parts) == 150
    with pytest.raises(ValueError):
        evaluate.shard(order, "3/3")


def test_the_check_command_is_the_preregistered_one(tmp_path: Path) -> None:
    names = evaluate.run_names()
    assert list(names) == ["baseline"] + [
        f"inject_{a}+{d}" for d in (3, 1) for a in "xyz"
    ]
    command = evaluate.check_command(tmp_path / "bag", tmp_path, "baseline", None)
    assert command[1:5] == ["check", str(tmp_path / "bag"), "--pairs", "camera-lidar"]
    assert "--camera-lidar-edge-agreement-deg" in command
    assert command[command.index("--camera-lidar-edge-agreement-deg") + 1] == "0.5"
    assert "--no-cache" in command and "--tf" not in command
    turned = evaluate.check_command(tmp_path / "bag", tmp_path, "inject_x+3", tmp_path / "f.yaml")
    assert turned[turned.index("--tf") + 1] == str(tmp_path / "f.yaml")


def test_the_dry_run_takes_development_logs_only() -> None:
    with pytest.raises(ValueError, match="development"):
        evaluate.development_pin(next(iter(evaluate.evaluation_logs())))


def test_scorer_gates_on_the_development_screen() -> None:
    scores = json.loads(SCREEN.read_text())["scores"]["agreement"]
    result = score.score(scores, sorted(scores))
    req = result["requirements"]
    assert len(result["scored_logs"]) == 28 and result["failed_logs"] == []
    assert req["vendor-calibration-flagged"]["observed"] == pytest.approx(2 / 28)
    assert req["judged-axis-accuracy"]["observed"] == pytest.approx(0.75)
    assert req["turned-judged-axis-accuracy"]["observed"] == pytest.approx(2.9619, abs=1e-3)
    assert req["turn-3deg-flagged"]["observed"] == pytest.approx(7 / 66)
    assert req["turn-1deg-flagged"]["observed"] == pytest.approx(3 / 66)
    assert req["turn-3deg-never-judged-right"]["observed"] == 0.0
    # Every non-coverage gate holds on development; 28 logs fall short of 93 (coverage).
    assert {k for k, v in req.items() if v["status"] != "pass"} == {"scored-logs-coverage"}
    assert result["verdict"] == "inconclusive"


def test_scorer_thresholds_are_the_derived_gates() -> None:
    assert score.AXIS_ERROR_MAX_DEG == 1.25
    assert score.TURNED_AXIS_ERROR_MAX_DEG == 4.5
    assert score.VENDOR_FLAGGED_MAX == 0.25
    assert score.MISSED_3DEG_MAX == 0.2 and score.MISSED_1DEG_MAX == 0.25
    assert score.JUDGED_FRACTION_MIN == 0.5 and score.SCORED_LOGS_MIN == 93
    assert score.RECIPE["edge_agreement_deg"] == evaluate.EDGE_AGREEMENT_DEG
    assert score.RECIPE["cross_beam_edges"] is True


def test_a_failed_log_refutes(tmp_path: Path) -> None:
    scores = json.loads(SCREEN.read_text())["scores"]["agreement"]
    one = next(iter(scores))
    broken = dict(scores) | {one: {"state": "failed", "reason": "x", "axes": {}, "trials": {}}}
    assert score.score(broken, sorted(broken))["verdict"] == "refuted"


def test_a_log_never_attempted_is_failed(tmp_path: Path) -> None:
    drive, record = score.load_log(tmp_path, "nothing", "0" * 64)
    assert drive.error == "never attempted" and record == {"attempts": []}


builder = _load("build_av2_camera_lidar_v4_audit")


def _scores_150(flag_extra: int = 0) -> dict:
    """The 30 development scores repeated to 150 logs (named ``log-NNN``)."""

    dev = json.loads(SCREEN.read_text())["scores"]["agreement"]
    items = list(dev.values())
    scores = {f"log-{i:03d}": json.loads(json.dumps(items[i % len(items)])) for i in range(150)}
    for name in sorted(scores)[:flag_extra]:
        if scores[name]["state"] == "scored":
            scores[name]["verdict"] = "fail"
    return {"scores": scores, **score.score(scores, sorted(scores))}


@pytest.mark.parametrize(("extra", "expected"), [(0, "supported"), (60, "refuted")])
def test_the_audit_verdict_equals_the_scorer_verdict(
    tmp_path: Path, extra: int, expected: str
) -> None:
    result = _scores_150(extra)
    assert result["verdict"] == expected
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(result))
    prereg = tmp_path / "prereg.yaml"
    prereg.write_text("claim: test\n")
    audit = builder.build(result, scores_path, prereg, tmp_path / "out")
    assert audit.verdict == {"supported": "supported", "refuted": "refuted"}[expected]
    assert builder.AXIS_ERROR_MAX_DEG == score.AXIS_ERROR_MAX_DEG
    assert builder.VENDOR_FLAGGED_MAX == score.VENDOR_FLAGGED_MAX
    assert builder.SCORED_DRIVES_MIN == score.SCORED_LOGS_MIN
    assert set(builder.GATES) == set(score.REQUIREMENTS)
