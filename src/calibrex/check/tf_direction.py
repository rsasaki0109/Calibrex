"""Would the candidate tf agree with the recording if it were read in the other direction?

A static transform is easily written the wrong way round: ``p_child = T p_parent`` instead of
``p_parent = T p_child``.  With mountings close to multiples of 90 degrees the mistake moves a
rotation by a degree or so, and looks like a bad calibration.  This module only reads a check
artifact: the errors of a pair with all three rotation axes judged give the estimate, which is
held against the candidate with the edges of one source inverted.  It never changes a verdict.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from calibrex.check.estimators import transform_matrix
from calibrex.check.frame_tree import StaticEdge, StaticFrameTree
from calibrex.core.calibration_check import (
    CalibrationCheckArtifact,
    CandidateSourceKind,
    CheckPairRecord,
)
from calibrex.core.geometry import SE3

FloatArray: TypeAlias = NDArray[np.float64]

MIN_IMPROVEMENT = 9.0
"""The sum of squared error/tolerance must fall at least this many times."""


@dataclass(frozen=True)
class TfDirectionFinding:
    """A tf source that would agree with the recording if its transforms were inverted."""

    source: CandidateSourceKind | None
    """The source whose edges are inverted; ``None`` when every edge of the tree is."""
    pairs: tuple[str, ...]
    """The warning or failing pairs that would then pass."""


def _rotvec_deg(rotation: FloatArray) -> FloatArray:
    from scipy.spatial.transform import Rotation

    return np.asarray(np.degrees(Rotation.from_matrix(rotation).as_rotvec()), dtype=np.float64)


def ratios_with(pair: CheckPairRecord, other: FloatArray) -> tuple[FloatArray, FloatArray] | None:
    """``|error| / tolerance`` of the judged axes now and with ``other`` as the candidate.

    ``other`` is in the convention of the pair's ``compared_transform``. ``None`` unless roll,
    pitch and yaw are all judged: the estimate's rotation is not known otherwise.
    """

    from scipy.spatial.transform import Rotation

    if pair.compared_transform is None or not pair.axes:
        return None
    now = transform_matrix(
        pair.compared_transform.translation_m, pair.compared_transform.rotation_quat_xyzw
    )
    errors: dict[str, float] = {axis.name: axis.candidate_error for axis in pair.axes}
    judged = [name for name in ("roll", "pitch", "yaw") if name in errors]
    if len(judged) < 3:
        return None
    error = np.array([errors[name] for name in judged])
    estimate = Rotation.from_rotvec(np.radians(error)).as_matrix().T @ now[:3, :3]
    after = dict(zip(judged, _rotvec_deg(other[:3, :3] @ estimate.T), strict=True))
    shift = other[:3, 3] - now[:3, 3]
    for index, name in enumerate(("x", "y", "z")):
        after[name] = errors.get(name, 0.0) + float(shift[index])
    return (
        np.array([abs(axis.candidate_error) / axis.tolerance for axis in pair.axes]),
        np.array([abs(after[axis.name]) / axis.tolerance for axis in pair.axes]),
    )


def _inverted_tree(
    artifact: CalibrationCheckArtifact, source: CandidateSourceKind | None
) -> StaticFrameTree:
    edges = []
    for edge in artifact.frame_tree.edges:
        item = edge.transform
        transform = SE3.from_lists(item.translation_m, item.rotation_quat_xyzw)
        if source is None or edge.source == source:
            transform = transform.inverse()
        edges.append(StaticEdge(item.parent_frame, item.child_frame, transform, edge.source))
    return StaticFrameTree(edges)


def _explains(pairs: Sequence[CheckPairRecord], tree: StaticFrameTree) -> tuple[str, ...]:
    """The disagreeing pairs that ``tree`` makes pass, or none when it does not explain all."""

    explained: list[str] = []
    before = after = 0.0
    for pair in pairs:
        compared = pair.compared_transform
        if compared is None or pair.status not in ("pass", "warn", "fail"):
            continue
        other = tree.lookup(compared.parent_frame, compared.child_frame)
        if other is None:
            continue
        ratios = ratios_with(pair, transform_matrix(other.translation_m, other.rotation_quat_xyzw))
        if ratios is None:
            continue
        now, then = ratios
        if np.allclose(now, then, atol=1e-6):
            continue  # the inversion does not touch this pair
        if float(then.max()) > 1.0:
            return ()
        before += float(now @ now)
        after += float(then @ then)
        if pair.status != "pass" and pair.pair not in explained:
            explained.append(pair.pair)
    return tuple(explained) if before >= MIN_IMPROVEMENT * after else ()


def tf_direction_finding(artifact: CalibrationCheckArtifact) -> TfDirectionFinding | None:
    """The tf source that explains the disagreeing pairs when inverted, if there is one."""

    if artifact.plan_only or not any(p.status in ("warn", "fail") for p in artifact.pairs):
        return None
    kinds = list(dict.fromkeys(edge.source for edge in artifact.frame_tree.edges))
    hypotheses: list[CandidateSourceKind | None] = list(kinds)
    if len(kinds) > 1:
        hypotheses.append(None)
    for source in hypotheses:
        pairs = _explains(artifact.pairs, _inverted_tree(artifact, source))
        if pairs:
            return TfDirectionFinding(source, pairs)
    return None
