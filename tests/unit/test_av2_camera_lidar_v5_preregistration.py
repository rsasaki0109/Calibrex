"""The v5 pre-registration agrees with the frozen driver, scorer, builder and split."""

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import yaml

ROOT = Path(__file__).resolve().parents[2]
PLAN = yaml.safe_load(
    (ROOT / "docs/benchmarks/av2_camera_lidar_v5_preregistration.yaml").read_text("utf-8")
)
CLAIM = PLAN["claims"]["av2-camera-lidar-check-v5"]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_p5_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"_p5_{name}"] = module
    spec.loader.exec_module(module)
    return module


driver = _load("av2_camera_lidar_v5_evaluate")
scorer = _load("score_av2_camera_lidar_v5")
builder = _load("build_av2_camera_lidar_v5_audit")


def test_the_claim_is_the_builders() -> None:
    assert CLAIM["text"] == builder.CLAIM.format(drives=120)
    assert CLAIM["protocol_id"] == builder.PROTOCOL_ID


def test_the_splits_are_pinned_and_hold_120_unread_logs() -> None:
    recordings = PLAN["recordings"]
    for key in ("split", "v4_split"):
        path = ROOT / recordings[key]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == recordings[f"{key}_sha256"]
    assert ROOT / recordings["split"] == driver.SPLIT == scorer.SPLIT
    assert ROOT / recordings["v4_split"] == driver.V4_SPLIT == scorer.V4_SPLIT
    assert len(driver.evaluation_logs()) == 120


def test_the_recipe_and_thresholds_are_the_frozen_tools() -> None:
    recipe = PLAN["run_recipe"]
    assert recipe["injections"] == list(driver.INJECTIONS) == list(scorer.INJECTIONS)
    assert recipe["edge_agreement_deg"] == driver.EDGE_AGREEMENT_DEG
    assert recipe["lidar_agreement_deg"] == driver.LIDAR_AGREEMENT_DEG
    assert recipe["camera"] == driver.CAMERA and recipe["lidar"] == driver.LIDAR
    assert recipe["extra_lidar"] == driver.EXTRA_LIDAR
    assert "at most 3 attempts" in recipe["rerun_policy"] and driver.RERUN_LIMIT == 3
    rules = {item["id"]: item["rule"] for item in PLAN["scoring"]["requirements"]}
    assert list(rules) == list(scorer.REQUIREMENTS)
    assert f"<= {scorer.AXIS_ERROR_MAX_DEG:g} deg" in rules["judged-axis-accuracy"]
    assert f"<= {scorer.TURNED_AXIS_ERROR_MAX_DEG:g} deg" in rules["turned-judged-axis-accuracy"]
    assert f"at most {scorer.VENDOR_FLAGGED_MAX:g} " in rules["vendor-calibration-flagged"]
    assert f"at most {scorer.MISSED_3DEG_MAX:g} " in rules["turn-3deg-flagged"]
    assert f"at most {scorer.MISSED_1DEG_MAX:g} " in rules["turn-1deg-flagged"]
    assert f"at least {scorer.SCORED_LOGS_MIN} of the 120" in rules["scored-logs-coverage"]
    assert scorer.JUDGED_FRACTION_MIN == 0.5 and "half" in rules["judged-axis-coverage"]
    assert re.fullmatch(r"[0-9a-f]{40}", PLAN["frozen_code_commit"])
