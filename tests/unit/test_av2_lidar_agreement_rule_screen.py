"""The second-LiDAR rule screen on spent v5 records (no sensor data)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from calibrex.check import estimators
from calibrex.check.estimators import EstimatorRun
from calibrex.check.runner import apply_lidar_agreement
from calibrex.check.verdict import AxisEstimate, VerdictOptions
from calibrex.core.calibration_check import CheckPairRecord, CheckTransform

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "docs/assets/camera_lidar_v6/rule_screen.json"


def _screen() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_t_rule_screen", ROOT / "tools/av2_lidar_agreement_rule_screen.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_t_rule_screen"] = module
    spec.loader.exec_module(module)
    return module


screen = _screen()


def _estimates(errors: tuple[float, float, float]) -> tuple[AxisEstimate, ...]:
    return tuple(
        AxisEstimate(name, "deg", error, 0.05, True)  # type: ignore[arg-type]
        for name, error in zip(("roll", "pitch", "yaw"), errors, strict=True)
    )


def _runner_withheld(up: tuple[float, float, float], down: tuple[float, float, float]) -> set[str]:
    from calibrex.check import runner

    records, memo = [], {}
    for lidar, errors in (("up", up), ("down", down)):
        outcome = EstimatorRun(
            estimator="stub/v0",
            artifacts=(),
            solved=True,
            policy_status="pass",
            policy_reasons=("ok",),
            estimates=_estimates(errors),
            compared=np.eye(4),
        )
        planned = CheckPairRecord(
            pair="camera-lidar",
            sensors=["cam", lidar],
            topics=["/cam", f"/{lidar}"],
            frames=["cam", lidar],
            status="planned",
            candidate_transform=CheckTransform(
                parent_frame="cam",
                child_frame=lidar,
                translation_m=[0.0, 0.0, 0.0],
                rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
            ),
        )
        judged = runner._judge(planned, outcome, VerdictOptions(), 1.0)
        records.append(CheckPairRecord.model_validate({**planned.model_dump(), **judged}))
        memo[(estimators.PAIR_RUN_KEY, "camera-lidar", ("cam", lidar))] = outcome
    out = apply_lidar_agreement(records, memo, VerdictOptions(), screen.LIMIT_DEG)
    return {item.name for item in out[0].unchecked_axes if item.reason_code == "lidar_disagreement"}


VALUES = (-3.0, -2.0, -1.6, -1.0, -0.3, 0.2, 0.9, 1.4, 2.5)


@pytest.mark.parametrize(("up", "down"), list(itertools.product(VALUES, VALUES)))
def test_the_check_rule_is_the_screened_magnitude_rule(up: float, down: float) -> None:
    replayed = screen.apply_rule(
        screen.RULES["magnitude_confirmation"],
        _estimates((up, 0.0, 0.0)),
        _estimates((down, 0.0, 0.0)),
    )
    expected = {item.name for item in replayed if item.unchecked_code == "lidar_disagreement"}
    assert _runner_withheld((up, 0.0, 0.0), (down, 0.0, 0.0)) == expected


def test_the_published_screen() -> None:
    result = json.loads(RESULT.read_text())
    assert result["parity"] == {"runs": 1050, "mismatches": []}
    assert len(result["logs"]) == 150
    assert set(result["rules"]) == set(screen.RULES)
    rules = result["rules"]
    observed = {
        rule: {k: v["observed"] for k, v in item["requirements"].items()}
        for rule, item in rules.items()
    }
    # The v5 rule replayed: the v5 failures on all 150 logs.
    assert observed["flag_confirmation"]["turned-judged-axis-accuracy"] == pytest.approx(
        3.85, abs=0.01
    )
    # The magnitude condition removes them at a small cost in detection.
    magnitude = observed["magnitude_confirmation"]
    assert magnitude["turned-judged-axis-accuracy"] == pytest.approx(1.5, abs=0.01)
    assert magnitude["turn-3deg-flagged"] == pytest.approx(0.187, abs=1e-3)
    assert magnitude["turn-1deg-flagged"] == pytest.approx(0.080, abs=1e-3)
    assert magnitude["turn-3deg-never-judged-right"] == 0.0
    # No rule changes the worst baseline axis: both LiDARs agree on e1d68dde's roll.
    assert all(o["judged-axis-accuracy"] == pytest.approx(1.5) for o in observed.values())
