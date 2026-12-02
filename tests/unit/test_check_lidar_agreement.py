"""The opt-in second-LiDAR rule for camera-lidar (``--camera-lidar-lidar-agreement-deg``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from calibrex.check import estimators, runner
from calibrex.check.estimators import EstimatorRun
from calibrex.check.runner import CheckRunOptions, apply_lidar_agreement, disputed_axes
from calibrex.check.verdict import AxisEstimate, VerdictOptions
from calibrex.core.calibration_check import CheckPairRecord, CheckTransform

OPTIONS = VerdictOptions()


def _run(errors: tuple[float, float, float], *, solved: bool = True) -> EstimatorRun:
    return EstimatorRun(
        estimator="stub/v0",
        artifacts=(),
        solved=solved,
        policy_status="pass",
        policy_reasons=("ok",),
        estimates=tuple(
            AxisEstimate(name, "deg", error, 0.05, True)  # type: ignore[arg-type]
            for name, error in zip(("roll", "pitch", "yaw"), errors, strict=True)
        ),
        compared=np.eye(4),
    )


def _record(lidar: str, outcome: EstimatorRun, camera: str = "cam") -> CheckPairRecord:
    planned = CheckPairRecord(
        pair="camera-lidar",
        sensors=[camera, lidar],
        topics=[f"/{camera}", f"/{lidar}"],
        frames=[camera, lidar],
        status="planned",
        candidate_transform=CheckTransform(
            parent_frame=camera,
            child_frame=lidar,
            translation_m=[0.0, 0.0, 0.0],
            rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        ),
    )
    judged = runner._judge(planned, outcome, OPTIONS, 1.0)
    return CheckPairRecord.model_validate({**planned.model_dump(), **judged})


def _apply(*fits: tuple[str, EstimatorRun]) -> tuple[list[CheckPairRecord], dict[Any, Any]]:
    records = [_record(lidar, outcome) for lidar, outcome in fits]
    memo: dict[Any, Any] = {
        (estimators.PAIR_RUN_KEY, "camera-lidar", (record.frames[0], record.frames[1])): outcome
        for record, (_lidar, outcome) in zip(records, fits, strict=True)
    }
    return apply_lidar_agreement(records, memo, OPTIONS, 0.5), memo


def _codes(record: CheckPairRecord) -> dict[str, str | None]:
    return {item.name: item.reason_code for item in record.unchecked_axes}


def test_a_flag_the_other_lidar_does_not_see_is_withheld() -> None:
    (up, down), memo = _apply(("up", _run((-2.0, 0.0, 0.0))), ("down", _run((-0.1, 0.0, 0.0))))

    assert up.status == "pass" and _codes(up) == {"roll": "lidar_disagreement"}
    assert disputed_axes(up) == ["roll"]
    assert "reads -0.1 deg" in up.unchecked_axes[0].reason
    assert [axis.name for axis in up.axes] == ["pitch", "yaw"]
    # The other fit is unchanged: it passes on every axis.
    assert down.status == "pass" and not down.unchecked_axes
    # The memo holds the outcome the record was judged from.
    key = (estimators.PAIR_RUN_KEY, "camera-lidar", ("cam", "up"))
    assert not memo[key].estimates[0].estimated


def test_a_flag_both_lidars_see_in_the_same_direction_stands() -> None:
    (up, down), _ = _apply(("up", _run((-2.0, 0.0, 0.0))), ("down", _run((-1.6, 0.0, 0.0))))

    assert up.status == "fail" and down.status == "fail"
    assert not up.unchecked_axes and not down.unchecked_axes


@pytest.mark.parametrize("other", [-1.0, -3.0])
def test_a_same_direction_reading_of_another_size_does_not_confirm(other: float) -> None:
    # A real camera error moves the camera against both LiDARs by the same amount.
    (up, _down), _ = _apply(("up", _run((-2.0, 0.0, 0.0))), ("down", _run((other, 0.0, 0.0))))

    assert _codes(up) == {"roll": "lidar_disagreement"}
    assert "within 0.5 deg of this fit" in str(up.unchecked_axes[0].reason)


def test_an_opposite_deviation_does_not_confirm() -> None:
    (up, _down), _ = _apply(("up", _run((-2.0, 0.0, 0.0))), ("down", _run((1.5, 0.0, 0.0))))

    assert _codes(up) == {"roll": "lidar_disagreement"}


def test_a_passing_axis_is_kept_whatever_the_other_lidar_reads() -> None:
    (up, _down), _ = _apply(("up", _run((0.1, 0.0, 0.0))), ("down", _run((3.0, 0.0, 0.0))))

    assert up.status == "pass" and not up.unchecked_axes


def test_an_unsolved_other_fit_confirms_nothing() -> None:
    (up, _down), _ = _apply(
        ("up", _run((-2.0, 0.0, 0.0))), ("down", _run((-2.0, 0.0, 0.0), solved=False))
    )

    assert _codes(up) == {"roll": "lidar_disagreement"} and "no estimate" in str(
        up.unchecked_axes[0].reason
    )


def test_a_single_lidar_is_left_as_judged_with_a_note() -> None:
    (up,), _ = _apply(("up", _run((-2.0, 0.0, 0.0))))

    assert up.status == "fail" and not up.unchecked_axes
    assert runner.LIDAR_AGREEMENT_NOTE_NONE in up.notes


def test_different_cameras_do_not_confirm_each_other() -> None:
    a = _record("up", _run((-2.0, 0.0, 0.0)), camera="front")
    b = _record("up", _run((-2.0, 0.0, 0.0)), camera="rear")
    memo: dict[Any, Any] = {
        (estimators.PAIR_RUN_KEY, "camera-lidar", (r.frames[0], r.frames[1])): _run(
            (-2.0, 0.0, 0.0)
        )
        for r in (a, b)
    }

    out = apply_lidar_agreement([a, b], memo, OPTIONS, 0.5)

    assert all(runner.LIDAR_AGREEMENT_NOTE_NONE in r.notes for r in out)


def test_the_option_must_be_positive() -> None:
    with pytest.raises(ValueError, match="lidar_agreement"):
        CheckRunOptions(camera_lidar_lidar_agreement_deg=0.0)
