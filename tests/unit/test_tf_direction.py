"""``check`` says when a tf source would agree with the recording if it were inverted."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tests.unit.check_fixtures import write_check_bag

from calibrex.check import build_calibration_check
from calibrex.check.hints import collect_next_steps, lidar_pair_step
from calibrex.check.tf_direction import tf_direction_finding
from calibrex.core.calibration_check import (
    CalibrationCheckArtifact,
    CheckAxisJudgement,
    CheckCandidateSource,
    CheckFrameEdge,
    CheckFrameTree,
    CheckPairRecord,
    CheckTransform,
)
from calibrex.core.geometry import SE3

AXES = ("roll", "pitch", "yaw", "x", "y", "z")
# Two LiDARs mounted close to multiples of 90 degrees, as on GrandTour.
TRUTH = {
    "a": SE3.from_lists(
        [0.30, -0.05, 0.11], Rotation.from_euler("xyz", [0.8, -0.2, 90.4], degrees=True).as_quat()
    ),
    "b": SE3.from_lists(
        [0.02, 0.21, -0.07], Rotation.from_euler("xyz", [0.1, 0.9, -0.3], degrees=True).as_quat()
    ),
}


def _transform(parent: str, child: str, value: SE3) -> CheckTransform:
    return CheckTransform(
        parent_frame=parent,
        child_frame=child,
        translation_m=list(value.translation_m),
        rotation_quat_xyzw=list(value.rotation_quat_xyzw),
    )


def _pair(given: dict[str, SE3], axes: tuple[str, ...], swap: bool = False) -> CheckPairRecord:
    """The judged pair of a recording whose estimate is the truth."""

    first, second = ("b", "a") if swap else ("a", "b")
    truth = TRUTH[first].inverse().compose(TRUTH[second])
    candidate = given[first].inverse().compose(given[second])
    turn = Rotation.from_quat(candidate.rotation_quat_xyzw) * (
        Rotation.from_quat(truth.rotation_quat_xyzw).inv()
    )
    shift = np.subtract(candidate.translation_m, truth.translation_m)
    errors = [*np.degrees(turn.as_rotvec()), *shift]
    judged = []
    for name, error in zip(AXES, errors, strict=True):
        if name not in axes:
            continue
        tolerance = 0.5 if name in AXES[:3] else 0.02
        ratio = abs(float(error)) / tolerance
        judged.append(
            CheckAxisJudgement(
                name=name,  # type: ignore[arg-type]
                unit="deg" if name in AXES[:3] else "m",
                candidate_error=float(error),
                estimate_std=0.01,
                tolerance=tolerance,
                tolerance_source="floor",
                detectable_error=tolerance + abs(float(error)),
                ratio=ratio,
                status="pass" if ratio <= 1 else "warn" if ratio <= 2 else "fail",
            )
        )
    worst = max(axis.ratio for axis in judged)
    return CheckPairRecord(
        pair="lidar-lidar",
        status="pass" if worst <= 1 else "warn" if worst <= 2 else "fail",
        axes=judged,
        compared_transform=_transform(first, second, candidate),
    )


@pytest.fixture
def plan(tmp_path: Path) -> CalibrationCheckArtifact:
    return build_calibration_check(write_check_bag(tmp_path / "bag.db3", include_tf_topic=False))


def _artifact(
    plan: CalibrationCheckArtifact, given: dict[str, SE3], *pairs: CheckPairRecord, **kinds: Any
) -> CalibrationCheckArtifact:
    edges = [
        CheckFrameEdge(
            transform=_transform("base", name, value), source=kinds.get(name, "frames_yaml")
        )
        for name, value in given.items()
    ]
    tree = CheckFrameTree(roots=["base"], frames=["a", "b", "base"], edges=edges)
    source = CheckCandidateSource(kind="frames_yaml", path="rig.yaml", frame_count=2)
    return plan.model_copy(
        update={
            "plan_only": False,
            "pairs": list(pairs),
            "frame_tree": tree,
            "candidate_sources": [source],
        }
    )


INVERTED = {name: value.inverse() for name, value in TRUTH.items()}


@pytest.mark.parametrize("swap", [False, True])
def test_an_inverted_file_is_named_first_and_the_verdict_stays(
    plan: CalibrationCheckArtifact, swap: bool
) -> None:
    pair = _pair(INVERTED, AXES, swap)
    assert pair.status == "fail"
    artifact = _artifact(plan, INVERTED, pair)
    before = artifact.model_dump()
    step = collect_next_steps(artifact)[0]
    assert "rig.yaml may be written in the other direction" in step
    assert "p_parent = T p_child" in step
    assert artifact.model_dump() == before


def test_a_warning_from_rotation_alone_is_enough(plan: CalibrationCheckArtifact) -> None:
    artifact = _artifact(plan, INVERTED, _pair(INVERTED, AXES[:3]))
    assert tf_direction_finding(artifact) is not None


def test_only_the_inverted_source_is_named(plan: CalibrationCheckArtifact) -> None:
    given = {"a": TRUTH["a"], "b": INVERTED["b"]}
    artifact = _artifact(plan, given, _pair(given, AXES), a="bag_tf_static")
    finding = tf_direction_finding(artifact)
    assert finding is not None and finding.source == "frames_yaml"


def test_no_hint_for_a_real_error_or_a_right_tf(plan: CalibrationCheckArtifact) -> None:
    turned = Rotation.from_euler("y", 3, degrees=True) * Rotation.from_quat(
        TRUTH["b"].rotation_quat_xyzw
    )
    wrong = {**TRUTH, "b": SE3.from_lists(list(TRUTH["b"].translation_m), turned.as_quat())}
    assert _pair(wrong, AXES).status == "fail"
    assert tf_direction_finding(_artifact(plan, wrong, _pair(wrong, AXES))) is None
    assert tf_direction_finding(_artifact(plan, TRUTH, _pair(TRUTH, AXES))) is None


def test_no_hint_unless_every_rotation_axis_is_judged(plan: CalibrationCheckArtifact) -> None:
    pair = _pair(INVERTED, ("roll", "pitch", "x", "y", "z"))
    assert pair.status == "fail"
    assert tf_direction_finding(_artifact(plan, INVERTED, pair)) is None


def test_no_hint_when_inverting_breaks_a_pair_that_passes(plan: CalibrationCheckArtifact) -> None:
    other = _pair(INVERTED, AXES)
    passing = other.model_copy(
        update={
            "status": "pass",
            "axes": [a.model_copy(update={"candidate_error": 0.0}) for a in other.axes],
        }
    )
    assert tf_direction_finding(_artifact(plan, INVERTED, other, passing)) is None


def _imu_lidar(given: dict[str, SE3], axes: tuple[str, ...]) -> CheckPairRecord:
    return _pair(given, axes).model_copy(update={"pair": "imu-lidar"})


def _left_out(code: str = "not_selected", frames: tuple[str, ...] = ("a", "b")) -> CheckPairRecord:
    return CheckPairRecord(
        pair="lidar-lidar",
        frames=list(frames),
        status="skipped",
        reason_code=code,  # type: ignore[arg-type]
        reason="lidar-lidar was not selected by --pairs",
    )


def test_a_partly_judged_imu_lidar_error_advises_the_lidar_pair(
    plan: CalibrationCheckArtifact,
) -> None:
    unclear = _imu_lidar(INVERTED, ("roll", "pitch"))
    assert unclear.status in ("warn", "fail")
    artifact = _artifact(plan, INVERTED, unclear, _left_out())
    before = artifact.model_dump()
    step = collect_next_steps(artifact)[0]
    assert f"check {artifact.bag.path} --tf rig.yaml --pairs imu-lidar,lidar-lidar" in step
    assert artifact.model_dump() == before
    # following it: the pair of LiDARs shows the direction, and the advice is gone
    followed = _artifact(plan, INVERTED, unclear, _pair(INVERTED, AXES))
    assert lidar_pair_step(followed) is None
    assert "in the other direction: inverted" in collect_next_steps(followed)[0]


def test_an_imu_lidar_that_judged_nothing_advises_the_lidar_pair(
    plan: CalibrationCheckArtifact,
) -> None:
    nothing = CheckPairRecord(
        pair="imu-lidar", status="inconclusive", reason_code="no_judgeable_axes", reason="none"
    )
    artifact = _artifact(plan, TRUTH, nothing, nothing, _left_out())
    step = lidar_pair_step(artifact)
    assert step is not None and step in collect_next_steps(artifact)
    assert "no axis could be judged" in step
    assert "--pairs imu-lidar,lidar-lidar" in step
    # one of two LiDARs was judged and passed, there is one LiDAR, or the pair already ran
    passing = _imu_lidar(TRUTH, ("roll", "pitch"))
    one_lidar = _left_out("missing_topic", ("a",))
    for others in ((passing, _left_out()), (one_lidar,), (_pair(TRUTH, AXES),)):
        assert lidar_pair_step(_artifact(plan, TRUTH, nothing, *others)) is None
    assert lidar_pair_step(_artifact(plan, TRUTH, _left_out())) is None  # imu-lidar did not run


def test_the_lidar_pair_is_not_advised_when_it_cannot_help(
    plan: CalibrationCheckArtifact,
) -> None:
    unclear = _imu_lidar(INVERTED, ("roll", "pitch"))
    for others in (
        (),
        (_left_out("missing_topic", ("a",)),),
        (_left_out("frame_not_in_tree", ("a",)),),
        (_left_out(frames=("a",)),),
    ):
        assert lidar_pair_step(_artifact(plan, INVERTED, unclear, *others)) is None
    passing = _imu_lidar(TRUTH, ("roll", "pitch"))
    assert lidar_pair_step(_artifact(plan, TRUTH, passing, _left_out())) is None
    judged = _imu_lidar(INVERTED, AXES)  # the direction is already tested on this pair
    assert lidar_pair_step(_artifact(plan, INVERTED, judged, _left_out())) is None
    planned = _artifact(plan, INVERTED, unclear, _left_out()).model_copy(update={"plan_only": True})
    assert lidar_pair_step(planned) is None
