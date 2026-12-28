"""``calibrex drift``: did a rig's calibration change between recordings of it?

Every bag is estimated with :func:`calibrex.check.estimate.build_bag_estimate`
(its per-bag ``slac.bag_estimate`` artifact is written to ``DIR/<bag-name>/``;
the estimator cache makes a re-run cheap) and the axes that the data observed in
at least two bags are tested for consistency. The statistics are pure functions
(:func:`assess_axis`, :func:`compare_pair`) over ``(bag, value, std)``.

Rule, per axis with observations ``x_i`` and standard deviations ``s_i`` in
``n >= 2`` bags (``k = sigma_k``, ``floor`` the minimum detectable change of the
axis type: the rotation / rigid-scan rotation / translation floors of
``calibrex check``):

* pairwise: ``d_ij = x_i - x_j``, ``sd_ij = sqrt(s_i^2 + s_j^2)``,
  ``tol_ij = max(k * sd_ij, floor)``; the pair *exceeds* when ``|d_ij| > tol_ij``;
* homogeneity: ``Q = sum((x_i - m)^2 / s_i^2)`` with ``m`` the inverse-variance
  weighted mean, compared with chi-square on ``n - 1`` degrees of freedom;
* the axis is ``drift`` when a pair exceeds its tolerance **and** ``p(Q) <
  alpha``; ``stable`` otherwise; ``inconclusive`` with fewer than two bags that
  observed it;
* with ``n >= 3`` the deviating bags are found by removing, one at a time, the bag
  whose removal leaves the most homogeneous rest, until the rest passes the
  criterion above; fewer than half the bags may be removed, otherwise the bags
  split and nobody is blamed. Each bag's ``delta`` is against the weighted mean
  of the bags that were not removed. With ``n = 2`` a difference cannot be
  attributed to a bag.

Pair verdict: ``drift`` if any axis drifts, else ``stable`` if any axis was
tested, else ``inconclusive``; overall: the worst of the pairs
(``stable < inconclusive < drift``, as ``check`` ranks ``pass < inconclusive``).
Axes are compared as the estimators report them: rotation vector components in
degrees about the parent frame's axes, so the small-angle difference is used.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import shlex
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2 as chi2_distribution

from calibrex import __version__
from calibrex.check.estimate import ARTIFACT_FILENAME, build_bag_estimate
from calibrex.check.progress import CheckProgress, as_progress
from calibrex.check.runner import CheckRunOptions
from calibrex.check.verdict import RIGID_SCAN_ROTATION_FLOOR_DEG
from calibrex.core.bag_estimate import BagEstimateArtifact, EstimateAxis, EstimatePairRecord
from calibrex.core.calibration_check import CheckAxisName, CheckProvenance, OdometryKind
from calibrex.core.calibration_drift import (
    CalibrationDriftArtifact,
    DriftAxisRecord,
    DriftBagChange,
    DriftBagRef,
    DriftLeaveOneOut,
    DriftObservation,
    DriftPairRecord,
    DriftPairwise,
    DriftSummary,
    DriftThresholds,
    DriftTimeOffsetRecord,
    DriftVerdict,
    FloorSource,
)
from calibrex.core.io import write_mapping
from calibrex.core.provenance import git_commit, sha256_path

DRIFT_VERDICT_ORDER: tuple[str, ...] = ("stable", "inconclusive", "drift")
ARTIFACT_NAME = "calibration_drift.json"
ROTATION_AXES: tuple[str, ...] = ("roll", "pitch", "yaw")
TIME_OFFSET = "time_offset"
#: Minimum detectable clock-offset change per pair type (seconds); see the module docstring.
DEFAULT_TIME_OFFSET_FLOORS_S: dict[str, float] = {
    "default": 0.002,
    "camera-imu": 0.001,
}
#: Pair types whose estimated clock offset is not a measurement of a sensor clock offset.
TIME_OFFSET_SKIPPED: dict[str, str] = {
    "lidar-wheel_odometry": "the wheel-odometry time offset is quantised to the odometry "
    "sample lattice (and is a proxy on INS-derived twists); it is not a clock-offset measurement",
}
#: Pairs whose parent is the vehicle frame that each recording defines by its ground plane and
#: direction of travel, not a sensor: their roll and pitch can change with the chassis attitude.
VEHICLE_FRAME_PAIRS: frozenset[str] = frozenset(
    {"lidar-vehicle", "lidar-wheel_odometry", "imu-vehicle"}
)
_MIN_STD = 1e-9


@dataclass(frozen=True)
class DriftOptions:
    """Thresholds of the consistency rule."""

    sigma_k: float = 3.0
    rotation_floor_deg: float = 0.5
    rigid_scan_rotation_floor_deg: float = RIGID_SCAN_ROTATION_FLOOR_DEG
    translation_floor_m: float = 0.02
    chi2_alpha: float = 0.01
    time_offset_floors_s: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: dict(DEFAULT_TIME_OFFSET_FLOORS_S)
    )

    def time_offset_floor_s(self, pair: str) -> float:
        """The minimum detectable clock-offset change of a pair type, in seconds."""

        return float(self.time_offset_floors_s.get(pair, self.time_offset_floors_s["default"]))

    def __post_init__(self) -> None:
        positive = (
            self.sigma_k,
            self.rotation_floor_deg,
            self.rigid_scan_rotation_floor_deg,
            self.translation_floor_m,
        )
        floors = self.time_offset_floors_s
        if "default" not in floors or min(floors.values()) <= 0.0:
            raise ValueError("time_offset_floors_s needs a positive 'default' and positive floors")
        if min(positive) <= 0.0 or not 0.0 < self.chi2_alpha < 1.0:
            raise ValueError(
                "sigma_k and the floors must be positive and chi2_alpha must be in (0, 1)"
            )

    def thresholds(self) -> DriftThresholds:
        return DriftThresholds(
            sigma_k=self.sigma_k,
            rotation_floor_deg=self.rotation_floor_deg,
            rigid_scan_rotation_floor_deg=self.rigid_scan_rotation_floor_deg,
            translation_floor_m=self.translation_floor_m,
            chi2_alpha=self.chi2_alpha,
            time_offset_floors_s=dict(self.time_offset_floors_s),
        )


@dataclass(frozen=True)
class Observation:
    """One bag's estimate of one axis (input of :func:`assess_axis`)."""

    bag: str
    value: float | None
    std: float | None
    status: str
    """The estimate's axis status, or ``pair_not_estimated``."""

    @property
    def used(self) -> bool:
        return (
            self.status == "observed"
            and self.value is not None
            and self.std is not None
            and math.isfinite(self.value)
            and math.isfinite(self.std)
        )


def _weighted_mean(values: Sequence[float], stds: Sequence[float]) -> tuple[float, float]:
    weights = [1.0 / max(s, _MIN_STD) ** 2 for s in stds]
    total = sum(weights)
    mean = sum(w * v for w, v in zip(weights, values, strict=True)) / total
    return mean, math.sqrt(1.0 / total)


def _chi_square(values: Sequence[float], stds: Sequence[float]) -> float:
    mean, _ = _weighted_mean(values, stds)
    return sum(((v - mean) / s) ** 2 for v, s in zip(values, stds, strict=True))


def _inconsistent(
    values: Sequence[float], stds: Sequence[float], options: DriftOptions, floor: float
) -> bool:
    """The drift criterion: a pair beyond its tolerance and chi-square rejecting homogeneity."""

    if len(values) < 2:
        return False
    exceeding = any(
        abs(values[i] - values[j]) > max(options.sigma_k * math.hypot(stds[i], stds[j]), floor)
        for i, j in itertools.combinations(range(len(values)), 2)
    )
    p_value = float(chi2_distribution.sf(_chi_square(values, stds), len(values) - 1))
    return exceeding and p_value < options.chi2_alpha


def _record(model: Any, **fields: Any) -> DriftAxisRecord:
    record: DriftAxisRecord = model(**fields)
    return record


def assess_axis(
    name: CheckAxisName | Literal["time_offset"],
    unit: Literal["deg", "m", "s"],
    observations: Sequence[Observation],
    options: DriftOptions,
    *,
    rigid_scan: bool = False,
    deviating: Sequence[str] | None = None,
    floor_override: float | None = None,
) -> DriftAxisRecord:
    """Test one axis for consistency across the bags that observed it.

    ``deviating`` names the bags to treat as the odd ones out (the pair-level attribution of
    :func:`compare_pair`); by default they are found on this axis alone. The clock offset of a
    pair is tested as the axis ``time_offset`` in seconds (``unit="s"``) with ``floor_override``
    set to its per-pair-type floor.
    """

    source: FloorSource
    if unit == "s":
        source, floor = "time_offset", floor_override if floor_override else 0.002
    elif unit == "m":
        source, floor = "translation", options.translation_floor_m
    elif rigid_scan:
        source, floor = "rigid_scan_rotation", options.rigid_scan_rotation_floor_deg
    else:
        source, floor = "rotation", options.rotation_floor_deg
    records = [
        DriftObservation.model_validate(
            {
                "bag": o.bag,
                "value": o.value,
                "std": o.std,
                "status": o.status,
                "used": o.used,
            }
        )
        for o in observations
    ]
    used = [o for o in observations if o.used]
    model: Any = DriftTimeOffsetRecord if unit == "s" else DriftAxisRecord
    if len(used) < 2:
        return _record(
            model,
            name=name,
            unit=unit,
            observations=records,
            bags_observed=len(used),
            floor=floor,
            floor_source=source,
            status="inconclusive",
            reason=f"observed in {len(used)} bag(s); at least 2 are needed to compare",
        )
    values = [float(o.value) for o in used if o.value is not None]
    stds = [max(float(o.std), _MIN_STD) for o in used if o.std is not None]
    k = options.sigma_k
    mean, mean_std = _weighted_mean(values, stds)
    q = sum(((v - mean) / s) ** 2 for v, s in zip(values, stds, strict=True))
    dof = len(used) - 1
    p_value = float(chi2_distribution.sf(q, dof))
    pairwise: list[DriftPairwise] = []
    for (ia, a), (ib, b) in itertools.combinations(enumerate(used), 2):
        sd = math.hypot(stds[ia], stds[ib])
        tolerance = max(k * sd, floor)
        difference = values[ia] - values[ib]
        pairwise.append(
            DriftPairwise(
                bag_a=a.bag,
                bag_b=b.bag,
                difference=difference,
                std=sd,
                z=difference / sd,
                tolerance=tolerance,
                ratio=abs(difference) / tolerance,
                exceeds=abs(difference) > tolerance,
            )
        )
    # Which bags disagree with the rest: remove, one at a time, the bag whose removal leaves
    # the most homogeneous set, while the rest is still inconsistent and fewer than half the
    # bags are removed. If that does not restore consistency the bags split and nobody is blamed.
    leave_one_out: list[DriftLeaveOneOut] = []
    removed: list[int] = []
    if deviating is not None:
        removed = [i for i, o in enumerate(used) if o.bag in deviating]
    elif len(used) >= 3 and _inconsistent(values, stds, options, floor):
        keep = list(range(len(used)))
        while len(removed) < (len(used) - 1) // 2 and _inconsistent(
            [values[j] for j in keep], [stds[j] for j in keep], options, floor
        ):
            best = min(
                keep,
                key=lambda i: _chi_square(
                    [values[j] for j in keep if j != i], [stds[j] for j in keep if j != i]
                ),
            )
            keep.remove(best)
            removed.append(best)
        if _inconsistent([values[j] for j in keep], [stds[j] for j in keep], options, floor):
            removed = []
    if len(used) >= 3:
        consensus = [j for j in range(len(used)) if j not in removed]
        for i, o in enumerate(used):
            rest = [j for j in consensus if j != i]
            m_rest, sd_rest = _weighted_mean([values[j] for j in rest], [stds[j] for j in rest])
            sd = math.hypot(stds[i], sd_rest)
            delta = values[i] - m_rest
            leave_one_out.append(
                DriftLeaveOneOut(
                    bag=o.bag,
                    delta=delta,
                    std=sd,
                    z=delta / sd,
                    tolerance=max(k * sd, floor),
                    deviates=i in removed,
                )
            )
    exceeding = any(p.exceeds for p in pairwise)
    drifting = exceeding and p_value < options.chi2_alpha
    reason = None
    if exceeding and not drifting:
        reason = (
            "a pair exceeds its tolerance but the chi-square test does not reject homogeneity "
            f"(p = {p_value:.3g} >= {options.chi2_alpha:g})"
        )
    return _record(
        model,
        name=name,
        unit=unit,
        observations=records,
        bags_observed=len(used),
        floor=floor,
        floor_source=source,
        status="drift" if drifting else "stable",
        reason=reason,
        weighted_mean=mean,
        weighted_mean_std=mean_std,
        chi2=q,
        dof=dof,
        p_value=p_value,
        minimum_detectable_change=min(p.tolerance for p in pairwise),
        max_abs_difference=max(abs(p.difference) for p in pairwise),
        pairwise=pairwise,
        leave_one_out=leave_one_out,
    )


def _rotation_delta_deg(bag_deg: Sequence[float], reference_deg: Sequence[float]) -> float:
    """Angle (deg) of the rotation taking the reference rotation to the bag's."""

    rotation = Rotation.from_rotvec(np.deg2rad(np.asarray(bag_deg, dtype=float)))
    reference = Rotation.from_rotvec(np.deg2rad(np.asarray(reference_deg, dtype=float)))
    return float(np.rad2deg((rotation * reference.inv()).magnitude()))


def _changes(
    axes: Sequence[DriftAxisRecord],
    deviating: Sequence[str],
    bags: Sequence[str],
    time_offset: DriftAxisRecord | None = None,
) -> list[DriftBagChange]:
    """Per deviating bag: its offset from the rest, and the angle on the rotation when complete."""

    ambiguous = not deviating
    targets = list(deviating)
    if ambiguous:
        # two bags differ and neither can be blamed: report the later one against the earlier
        every = [*axes, *([time_offset] if time_offset is not None else [])]
        seen = [
            b for b in bags if any(o.bag == b and o.used for a in every for o in a.observations)
        ]
        targets = seen[1:2]
    result: list[DriftBagChange] = []
    for bag in targets:
        axes_delta: dict[str, float] = {}
        absolute: dict[str, tuple[float, float]] = {}
        time_delta: float | None = None
        for axis in [*axes, *([time_offset] if time_offset is not None else [])]:
            used = [o for o in axis.observations if o.used and o.value is not None]
            if axis.bags_observed < 2 or bag not in {o.bag for o in used}:
                continue
            value = next(float(o.value or 0.0) for o in used if o.bag == bag)
            others = [o for o in used if o.bag != bag and o.bag not in deviating] or [
                o for o in used if o.bag != bag
            ]
            if ambiguous:
                others = others[:1]
            mean, _ = _weighted_mean(
                [float(o.value or 0.0) for o in others],
                [float(o.std or _MIN_STD) for o in others],
            )
            if axis.name == TIME_OFFSET:
                time_delta = value - mean
                continue
            axes_delta[axis.name] = value - mean
            absolute[axis.name] = (value, mean)
        rotation = None
        if all(n in absolute for n in ROTATION_AXES):
            rotation = _rotation_delta_deg(
                [absolute[n][0] for n in ROTATION_AXES], [absolute[n][1] for n in ROTATION_AXES]
            )
        result.append(
            DriftBagChange(
                bag=bag,
                reference="other_bag" if ambiguous else "mean_of_others",
                rotation_delta_deg=rotation,
                axes_delta=axes_delta,
                time_offset_delta_s=time_delta,
            )
        )
    return result


def _pair_deviating(records: Sequence[DriftAxisRecord], options: DriftOptions) -> list[str]:
    """The bags whose removal makes every tested axis of the pair consistent, or ``[]``.

    Greedy: remove the bag whose removal leaves the smallest total chi-square over the axes,
    while some axis is still inconsistent and fewer than half the bags are removed. If the
    rest is still inconsistent the bags split and nobody is blamed.
    """

    tested = [a for a in records if a.status != "inconclusive"]
    bags = list(dict.fromkeys(o.bag for a in tested for o in a.observations if o.used))

    def series(axis: DriftAxisRecord, keep: Sequence[str]) -> tuple[list[float], list[float]]:
        used = [o for o in axis.observations if o.used and o.bag in keep]
        return (
            [float(o.value or 0.0) for o in used],
            [max(float(o.std or 0.0), _MIN_STD) for o in used],
        )

    def inconsistent(keep: Sequence[str]) -> bool:
        return any(_inconsistent(*series(a, keep), options, a.floor) for a in tested)

    def score(keep: Sequence[str]) -> float:
        total = 0.0
        for axis in tested:
            values, stds = series(axis, keep)
            if len(values) >= 2:
                total += _chi_square(values, stds)
        return total

    if len(bags) < 3 or not inconsistent(bags):
        return []
    keep = list(bags)
    removed: list[str] = []
    while len(removed) < (len(bags) - 1) // 2 and inconsistent(keep):
        best = min(keep, key=lambda b: score([x for x in keep if x != b]))
        keep.remove(best)
        removed.append(best)
    return [] if inconsistent(keep) else removed


def compare_pair(
    pair: str,
    parent_frame: str | None,
    child_frame: str | None,
    axes: Sequence[tuple[CheckAxisName, Literal["deg", "m"], Sequence[Observation]]],
    bags: Sequence[str],
    options: DriftOptions,
    *,
    rigid_scan: bool = False,
    time_offset: Sequence[Observation] | None = None,
    time_offset_skipped: str | None = None,
) -> DriftPairRecord:
    """Test every axis (and the clock offset) of one pair; derive the verdict and deviating bags.

    ``time_offset`` holds the per-bag clock-offset observations in seconds (``None`` when the pair
    type has none to compare; ``time_offset_skipped`` then says why).
    """

    floor = options.time_offset_floor_s(pair)

    def assess_all(deviating: Sequence[str] | None) -> list[DriftAxisRecord]:
        records = [
            assess_axis(
                name, unit, observations, options, rigid_scan=rigid_scan, deviating=deviating
            )
            for name, unit, observations in axes
        ]
        if time_offset is not None:
            records.append(
                assess_axis(
                    "time_offset",
                    "s",
                    time_offset,
                    options,
                    deviating=deviating,
                    floor_override=floor,
                )
            )
        return records

    all_records = assess_all(None)
    drifting = [a for a in all_records if a.status == "drift"]
    tested = [a for a in all_records if a.status != "inconclusive"]
    verdict: DriftVerdict = "drift" if drifting else "stable" if tested else "inconclusive"
    deviating: list[str] = []
    if drifting:
        # attribute on all the pair's axes together: one bag moved, not one axis' worth of bags
        deviating = _pair_deviating(all_records, options)
        all_records = assess_all(deviating)
    time_record = next((a for a in all_records if a.name == TIME_OFFSET), None)
    records = [a for a in all_records if a.name != TIME_OFFSET]
    changes: list[DriftBagChange] = []
    attribution: Literal["bag", "ambiguous"] | None = None
    if verdict == "drift":
        attribution = "bag" if deviating else "ambiguous"
        changes = _changes(records, deviating, bags, time_record)
    return DriftPairRecord.model_validate(
        {
            "pair": pair,
            "parent_frame": parent_frame,
            "child_frame": child_frame,
            "verdict": verdict,
            "reason": "no axis or clock offset was observed in at least two bags"
            if verdict == "inconclusive"
            else None,
            "bags_compared": [
                b
                for b in bags
                if any(o.bag == b and o.used for a in all_records for o in a.observations)
            ],
            "axes": records,
            "time_offset": time_record,
            "time_offset_skipped": time_offset_skipped,
            "deviating_bags": deviating,
            "attribution": attribution,
            "changes": changes,
        }
    )


def worst_drift_verdict(verdicts: Sequence[str]) -> DriftVerdict:
    """The worst of ``drift > inconclusive > stable``; ``inconclusive`` for an empty list."""

    ranked = [v for v in verdicts if v in DRIFT_VERDICT_ORDER]
    if not ranked:
        return "inconclusive"
    worst = max(ranked, key=DRIFT_VERDICT_ORDER.index)
    return "drift" if worst == "drift" else "inconclusive" if worst == "inconclusive" else "stable"


# ------------------------------------------------------------------- pair grouping


def _group_key(record: EstimatePairRecord) -> tuple[str, tuple[str, ...]]:
    """A pair is the same pair across bags when its name and its two frames agree."""

    return (record.pair, tuple(record.frames))


_AXIS_ORDER = {n: i for i, n in enumerate(("roll", "pitch", "yaw", "x", "y", "z"))}


def _unwrapped_rotvecs(
    per_bag: Mapping[str, EstimatePairRecord],
) -> dict[str, tuple[float, float, float]]:
    """Per bag, the rotation vector (deg) of its estimate in the chart nearest the first bag's.

    A rotation vector near a half turn has two equivalent forms (``r`` and
    ``r (1 - 360 / |r|)``) that differ in every component, and an estimate on either side of
    the cut would read as a huge change. An optical frame to a LiDAR frame is such a
    rotation. Only bags whose other form is nearer to the first bag's are returned.
    """

    vectors: dict[str, np.ndarray[Any, Any]] = {}
    for name, record in per_bag.items():
        if record.transform is not None:
            quat = record.transform.rotation_quat_xyzw
            vectors[name] = np.degrees(Rotation.from_quat(quat).as_rotvec())
    if len(vectors) < 2:
        return {}
    reference = next(iter(vectors.values()))
    result: dict[str, tuple[float, float, float]] = {}
    for name, vector in vectors.items():
        norm = float(np.linalg.norm(vector))
        if norm < 90.0:
            continue
        other = vector * (1.0 - 360.0 / norm)
        if np.linalg.norm(other - reference) < np.linalg.norm(vector - reference) - 1e-9:
            result[name] = (float(other[0]), float(other[1]), float(other[2]))
    return result


def compare_estimates(
    estimates: Sequence[tuple[str, BagEstimateArtifact]], options: DriftOptions
) -> list[DriftPairRecord]:
    """Compare the pairs of per-bag estimates (``(bag name, estimate)``, in recording order)."""

    names = [name for name, _ in estimates]
    groups: dict[tuple[str, tuple[str, ...]], dict[str, EstimatePairRecord]] = {}
    for name, estimate in estimates:
        for record in estimate.pairs:
            if record.axes:
                groups.setdefault(_group_key(record), {}).setdefault(name, record)
    pairs: list[DriftPairRecord] = []
    for (pair, _frames), per_bag in sorted(groups.items(), key=lambda item: item[0]):
        transforms = [r.transform for r in per_bag.values() if r.transform is not None]
        parent = transforms[0].parent_frame if transforms else None
        child = transforms[0].child_frame if transforms else None
        axis_names: list[tuple[CheckAxisName, Literal["deg", "m"]]] = []
        for record in per_bag.values():
            for axis in record.axes:
                if axis.status != "not_estimated" and (axis.name, axis.unit) not in axis_names:
                    axis_names.append((axis.name, axis.unit))
        axis_names.sort(key=lambda item: _AXIS_ORDER.get(item[0], 99))
        unwrapped = _unwrapped_rotvecs(per_bag)
        axes: list[tuple[CheckAxisName, Literal["deg", "m"], list[Observation]]] = []
        for axis_name, unit in axis_names:
            observations: list[Observation] = []
            for name in names:
                bag_record = per_bag.get(name)
                found: EstimateAxis | None = None
                if bag_record is not None:
                    found = next((a for a in bag_record.axes if a.name == axis_name), None)
                if found is None:
                    observations.append(Observation(name, None, None, "pair_not_estimated"))
                else:
                    value = found.value
                    if value is not None and axis_name in ROTATION_AXES and name in unwrapped:
                        value = unwrapped[name][ROTATION_AXES.index(axis_name)]
                    observations.append(Observation(name, value, found.std, found.status))
            axes.append((axis_name, unit, observations))
        rigid = any(r.deskew == "none" for r in per_bag.values())
        skipped = TIME_OFFSET_SKIPPED.get(pair)
        offsets: list[Observation] | None = None
        if skipped is None and any(r.time_offset is not None for r in per_bag.values()):
            offsets = []
            for name in names:
                bag_record = per_bag.get(name)
                found_offset = bag_record.time_offset if bag_record is not None else None
                if found_offset is None:
                    offsets.append(Observation(name, None, None, "pair_not_estimated"))
                else:
                    offsets.append(
                        Observation(
                            name,
                            found_offset.estimate_s,
                            found_offset.std_s,
                            "observed" if found_offset.status == "estimated" else "unobservable",
                        )
                    )
        pairs.append(
            compare_pair(
                pair,
                parent,
                child,
                axes,
                names,
                options,
                rigid_scan=rigid,
                time_offset=offsets,
                time_offset_skipped=skipped,
            )
        )
    return pairs


# ------------------------------------------------------------------------- next steps


MARGINAL_RATIO = 1.5
"""Rotation changes up to this many tolerances may be scatter (0.75 deg at the 0.5 deg floor).

``imu-lidar`` yaw scattered by 0.18 deg on Snail-Radar's e-bike, about 3 times its reported std;
three sigma of the difference of two such estimates is 0.76 deg. ``camera-imu`` fits its std on
Hilti's hand-held rig, but its recordings still differ by up to 0.69 deg, and 1 of 685 pairs of
recordings (TUM-VI included) was called a change, at 0.52 deg.
"""

_MARGINAL_CAUSE = {
    "imu-lidar": "If the rig walks or rides a bike, the reported std can be too small and this may "
    "be scatter, not a moved sensor",
    "camera-imu": "Recordings of hand-held rigs assumed not to have changed differed by up to "
    "about 0.7 deg, so this may be scatter, not a moved sensor",
}


def _marginal_rotation_step(pair: DriftPairRecord, label: str) -> str | None:
    """Says that a small rotation drift of a measured pair type may be scatter, or ``None``.

    Silent when anything else of the pair drifts, when an axis is well beyond its tolerance and
    on rigid scans, whose floor is higher.
    """

    cause = _MARGINAL_CAUSE.get(pair.pair)
    if cause is None:
        return None
    if pair.time_offset is not None and pair.time_offset.status == "drift":
        return None
    drifting = [a for a in pair.axes if a.status == "drift"]
    if not drifting or any(
        a.floor_source != "rotation" or max(p.ratio for p in a.pairwise) > MARGINAL_RATIO
        for a in drifting
    ):
        return None
    axes = " and ".join(
        f"{a.name} ({max(abs(p.difference) for p in a.pairwise):.2f} deg)" for a in drifting
    )
    return (
        f"{label}: {axes} is only just beyond the tolerance. {cause}; add more recordings of "
        "the rig before re-mounting or recalibrating"
    )


SMALL_MOVE_PAIRS: frozenset[str] = frozenset({"camera-imu"})
"""Pairs whose rotation std fits the scatter between recordings of an unmoved mounting."""
SMALL_MOVE_P = 0.001
SMALL_MOVE_WITHIN_P = 0.01
SMALL_MOVE_MIN_DEG = 0.2


@dataclass(frozen=True)
class SmallMove:
    """Two groups of recordings that differ by less than the drift rule can call a change."""

    lower: tuple[str, ...]
    upper: tuple[str, ...]
    difference_deg: float


def small_move(axis: DriftAxisRecord) -> SmallMove | None:
    """Two consistent groups of recordings on a ``stable`` rotation axis, or ``None``.

    The recordings as a whole must be inconsistent with one value, those within the groups
    consistent, and each group needs two of them: one odd recording is no sign of a move.
    """

    if axis.status != "stable" or axis.unit != "deg" or axis.floor_source != "rotation":
        return None
    if axis.p_value is None or axis.p_value >= SMALL_MOVE_P:
        return None
    used = sorted(
        (o.value, max(o.std, _MIN_STD), o.bag)
        for o in axis.observations
        if o.used and o.value is not None and o.std is not None
    )
    if len(used) < 4:
        return None
    values = [value for value, _, _ in used]
    stds = [std for _, std, _ in used]

    def within(cut: int) -> float:
        return _chi_square(values[:cut], stds[:cut]) + _chi_square(values[cut:], stds[cut:])

    cut = min(range(2, len(used) - 1), key=within)
    if float(chi2_distribution.sf(within(cut), len(used) - 2)) < SMALL_MOVE_WITHIN_P:
        return None
    low, _ = _weighted_mean(values[:cut], stds[:cut])
    high, _ = _weighted_mean(values[cut:], stds[cut:])
    if high - low < SMALL_MOVE_MIN_DEG:
        return None
    names = [bag for _, _, bag in used]
    order = [o.bag for o in axis.observations]
    return SmallMove(
        tuple(sorted(names[:cut], key=order.index)),
        tuple(sorted(names[cut:], key=order.index)),
        high - low,
    )


def _small_move_steps(pair: DriftPairRecord, label: str) -> list[str]:
    if pair.pair not in SMALL_MOVE_PAIRS:
        return []
    steps = []
    for axis in pair.axes:
        move = small_move(axis)
        if move is None:
            continue
        first, second = move.lower, move.upper
        if axis.observations[0].bag in second:
            first, second = second, first
        steps.append(
            f"{label}: {axis.name} is stable by the rule, but the recordings form two groups "
            f"{move.difference_deg:.2f} deg apart: {', '.join(first)} and {', '.join(second)}. "
            f"That is below the {axis.floor:g} deg that can be called a change and more than "
            "their stds explain. If something happened to the rig between them, the sensor may "
            "have moved a little"
        )
    return steps


def next_steps(
    pairs: Sequence[DriftPairRecord], bag_paths: Mapping[str, str] | None = None
) -> list[str]:
    """Actionable text for the drifting and the inconclusive pairs.

    A pair type compared more than once (two LiDARs) is named with its frames, as the report's
    headings are. ``bag_paths`` maps the bag names to the paths the commands need.
    """

    paths = bag_paths or {}
    kinds = Counter(pair.pair for pair in pairs)
    steps: list[str] = []
    for pair in pairs:
        label: str = pair.pair
        if kinds[pair.pair] > 1 and pair.parent_frame:
            label = f"{pair.pair} (T_{pair.parent_frame}_{pair.child_frame})"
        clock = (
            pair.time_offset is not None
            and pair.time_offset.status == "drift"
            and all(a.status != "drift" for a in pair.axes)
        )
        if pair.verdict == "drift" and clock:
            who = ", ".join(pair.deviating_bags) or "the recordings"
            steps.append(
                f"{label}: only the clock offset differs ({who}); the extrinsic is "
                "consistent. Check the sensor time synchronisation (PTP / driver timestamping "
                "settings, hardware vs software stamps) of that recording, or re-estimate and "
                "apply the offset for it"
            )
        elif pair.verdict == "drift" and pair.attribution == "bag":
            for bag in pair.deviating_bags:
                path = shlex.quote(paths.get(bag, bag))
                steps.append(
                    f"{label}: {bag} disagrees with the other recording(s); recalibrate it "
                    f"(calibrex estimate {path} --output DIR) or check the mounting, and "
                    f"confirm with calibrex check {path} --tf <the calibration in use>"
                )
        elif pair.verdict == "drift":
            steps.append(
                f"{label}: the recordings disagree but with two bags the one that moved "
                "cannot be told; add a third recording of the rig (calibrex drift A B C ...) "
                "or run calibrex check on each with the calibration in use"
            )
        elif pair.verdict == "inconclusive":
            steps.append(
                f"{label}: no axis was observed in two bags; use longer or more exciting "
                "recordings (raise --max-duration-s, rotate and translate the rig) or leave it "
                "out with --pairs"
            )
        marginal = _marginal_rotation_step(pair, label)
        if marginal is not None:
            steps.append(marginal)
        steps += _small_move_steps(pair, label)
        tilted = [a.name for a in pair.axes if a.status == "drift" and a.name in ("roll", "pitch")]
        if pair.verdict == "drift" and pair.pair in VEHICLE_FRAME_PAIRS and tilted:
            steps.append(
                f"{label}: the vehicle frame is set by each recording's ground plane and "
                f"direction of travel, so a {' and '.join(tilted)} change can be the chassis "
                "attitude (tyre pressure, load, suspension or balancing), not the sensor mount; "
                "before re-mounting, compare a sensor-to-sensor pair of the same sensor "
                "(e.g. imu-lidar), which does not see the chassis"
            )
    if not steps and pairs:
        floors = [
            a.minimum_detectable_change
            for p in pairs
            for a in p.axes
            if a.minimum_detectable_change is not None and a.unit == "deg"
        ]
        extra = (
            f" (rotation changes below {min(floors):.2g} deg cannot be flagged)" if floors else ""
        )
        steps.append(
            "stable means no change larger than each axis' minimum detectable change was "
            f"found{extra}; axes (and clock offsets) the data did not observe in two bags are "
            "not covered"
        )
    return steps


# ------------------------------------------------------------------------------ main


def _unique_names(paths: Sequence[Path]) -> list[str]:
    names: list[str] = []
    for path in paths:
        base = path.name or path.resolve().name
        name, n = base, 2
        while name in names:
            name, n = f"{base}_{n}", n + 1
        names.append(name)
    return names


def build_calibration_drift(
    bags: Sequence[str | Path],
    *,
    output_dir: Path,
    run: CheckRunOptions,
    options: DriftOptions | None = None,
    tf_files: Sequence[str | Path] = (),
    vehicle_frame: str | None = None,
    frame_overrides: Mapping[str, str] | None = None,
    topic_kinds: Mapping[str, OdometryKind] | None = None,
    command: Sequence[str] | None = None,
    progress: Callable[[str], None] | CheckProgress | None = None,
) -> CalibrationDriftArtifact:
    """Estimate every bag (cached) and test the pairs' axes for consistency across them."""

    if len(bags) < 2:
        raise ValueError("calibrex drift needs at least two bags")
    options = options or DriftOptions()
    report = as_progress(progress)
    paths = [Path(b) for b in bags]
    names = _unique_names(paths)
    output_dir.mkdir(parents=True, exist_ok=True)
    estimates: list[tuple[str, BagEstimateArtifact]] = []
    refs: list[DriftBagRef] = []
    for index, (path, name) in enumerate(zip(paths, names, strict=True), start=1):
        report(f"drift: bag {index}/{len(paths)}: {name}")
        bag_dir = output_dir / name
        started = time.monotonic()
        bag_run = dataclasses.replace(run, evidence_dir=bag_dir / "evidence", base_dir=bag_dir)
        estimate = build_bag_estimate(
            path,
            output_dir=bag_dir,
            run=bag_run,
            tf_files=tf_files,
            vehicle_frame=vehicle_frame,
            frame_overrides=frame_overrides,
            topic_kinds=topic_kinds,
            command=command,
            progress=report,
        )
        runtime = time.monotonic() - started
        estimate_path = bag_dir / ARTIFACT_FILENAME
        write_mapping(estimate_path, estimate.model_dump(mode="json", exclude_none=True))
        sha = sha256_path(estimate_path)
        if sha is None:
            raise OSError(f"could not read back {estimate_path}")
        estimates.append((name, estimate))
        ran = [p for p in estimate.pairs if p.evidence_from_cache is not None]
        refs.append(
            DriftBagRef(
                name=name,
                path=str(path),
                input_sha256=estimate.bag.input_sha256,
                input_digest_scope=estimate.bag.input_digest_scope,
                estimate_path=estimate_path.relative_to(output_dir).as_posix(),
                estimate_sha256=sha,
                pair_statuses={p.pair: p.status for p in estimate.pairs if p.status != "skipped"},
                runtime_s=runtime,
                estimator_cache_hits=sum(1 for p in ran if p.evidence_from_cache),
                estimator_runs=sum(1 for p in ran if not p.evidence_from_cache),
            )
        )
    pairs = compare_estimates(estimates, options)
    counts: dict[str, int] = {}
    for pair in pairs:
        counts[pair.verdict] = counts.get(pair.verdict, 0) + 1
    tested = [a for p in pairs for a in p.axes if a.status != "inconclusive"]
    offsets = [
        p.time_offset
        for p in pairs
        if p.time_offset is not None and p.time_offset.status != "inconclusive"
    ]
    digest = hashlib.sha256(
        "\n".join(sorted(ref.input_sha256 for ref in refs)).encode("utf-8")
    ).hexdigest()
    notes = [
        "each bag is estimated independently (calibrex estimate); the per-bag artifacts are "
        "under the bag-named directories and are referenced by digest",
        "bag order is the order given; with two bags a difference cannot be attributed to one",
        "the standard deviations are the estimators' own and are not guaranteed calibrated; "
        "the floors set the smallest change that can be flagged",
    ]
    if run.max_duration_s is not None:
        notes.append(f"only the first {run.max_duration_s:g} s of each bag's sensor streams")
    return CalibrationDriftArtifact(
        bags=refs,
        vehicle_frame=estimates[0][1].vehicle_frame,
        pairs=pairs,
        overall_verdict=worst_drift_verdict([p.verdict for p in pairs]),
        summary=DriftSummary(
            bag_count=len(refs),
            pair_count=len(pairs),
            verdict_counts=dict(sorted(counts.items())),
            axes_tested=len(tested),
            axes_drifting=sum(1 for a in tested if a.status == "drift"),
            time_offsets_tested=len(offsets),
            time_offsets_drifting=sum(1 for a in offsets if a.status == "drift"),
        ),
        thresholds=options.thresholds(),
        options=estimates[0][1].options,
        next_steps=next_steps(pairs, {ref.name: ref.path for ref in refs}),
        provenance=CheckProvenance(
            generator="calibrex drift",
            generator_version=__version__,
            git_commit=git_commit(),
            command=list(command or []),
            input_sha256=digest,
            input_digest_scope="sha256 of the sorted input digests of every bag "
            "(each bag's digest scope is in bags[].input_digest_scope)",
            created_at=datetime.now(timezone.utc).isoformat(),
            notes=notes,
        ),
    )


# ------------------------------------------------------------------------------ text


def unit_scale(unit: str) -> tuple[float, str]:
    """Display scale and label of an axis unit: deg, m shown as cm, s shown as ms."""

    return {"deg": (1.0, "deg"), "m": (100.0, "cm"), "s": (1000.0, "ms")}[unit]


def change_text(change: DriftBagChange) -> str:
    """How far a deviating bag sits from the reference, as one line."""

    angle = (
        f"; rotation {change.rotation_delta_deg:.2f} deg"
        if change.rotation_delta_deg is not None
        else ""
    )
    ref = "the other bag" if change.reference == "other_bag" else "the others"
    deltas = [
        f"{k} {v:+.3f} deg" if k in ROTATION_AXES else f"{k} {v * 100:+.2f} cm"
        # a saved artifact has its keys sorted by name
        for k, v in sorted(change.axes_delta.items(), key=lambda item: _AXIS_ORDER[item[0]])
    ]
    if change.time_offset_delta_s is not None:
        deltas.append(f"time offset {change.time_offset_delta_s * 1e3:+.3f} ms")
    return f"{change.bag} vs {ref}: {', '.join(deltas)}{angle}"


def estimate_text(value: float, std: float, unit: str) -> str:
    """An estimate and its std in the display unit of :func:`unit_scale`."""

    if unit == "deg":
        return f"{value:+.3f} +- {std:.3f}"
    if unit == "s":
        return f"{value * 1e3:+.3f} +- {std * 1e3:.3f}"
    return f"{value * 100:+.2f} +- {std * 100:.2f}"


def format_drift_text(artifact: CalibrationDriftArtifact, output_dir: Path) -> str:
    """Per pair a table of the axes across bags, the verdict and the next steps."""

    bag_names = [b.name for b in artifact.bags]
    width = max(16, *(len(n) for n in bag_names))
    lines = [
        "calibrex drift",
        f"bags ({len(artifact.bags)}): "
        + ", ".join(f"{b.name} [{b.runtime_s:.0f}s]" for b in artifact.bags),
        f"overall: {artifact.overall_verdict}  (a change is flagged beyond "
        f"max({artifact.thresholds.sigma_k:g} sigma, floor) with chi-square "
        f"p < {artifact.thresholds.chi2_alpha:g}; rotation in deg, translation in cm, "
        "time offset in ms)",
    ]
    for pair in artifact.pairs:
        frames = f"  T_{pair.parent_frame}_{pair.child_frame}" if pair.parent_frame else ""
        lines += ["", f"{pair.pair}: {pair.verdict}{frames}"]
        if pair.reason:
            lines.append(f"  {pair.reason}")
        header = "  axis  " + "  ".join(n.rjust(width) for n in bag_names)
        lines.append(header + "   max|diff|  min detectable  status")
        rows: list[DriftAxisRecord] = [*pair.axes]
        if pair.time_offset is not None:
            rows.append(pair.time_offset)
        for axis in rows:
            scale = unit_scale(axis.unit)[0]
            cells = []
            for name in bag_names:
                obs = next((o for o in axis.observations if o.bag == name), None)
                if obs is not None and obs.used and obs.value is not None and obs.std is not None:
                    cells.append(estimate_text(obs.value, obs.std, axis.unit).rjust(width))
                else:
                    cells.append("-".rjust(width))
            diff = (
                "-" if axis.max_abs_difference is None else f"{axis.max_abs_difference * scale:.3f}"
            )
            floor = (
                "-"
                if axis.minimum_detectable_change is None
                else f"{axis.minimum_detectable_change * scale:.3f}"
            )
            label = "dt" if axis.name == TIME_OFFSET else axis.name
            lines.append(f"  {label:<5} {'  '.join(cells)}   {diff:>8}  {floor:>14}  {axis.status}")
        if pair.time_offset_skipped:
            lines.append(f"  time offset not compared: {pair.time_offset_skipped}")
        if pair.verdict == "drift":
            for change in pair.changes:
                lines.append(f"  {change_text(change)}")
            if pair.attribution == "ambiguous":
                lines.append("  deviating bag: cannot be told (two bags, or the bags split)")
            else:
                lines.append(f"  deviating bag(s): {', '.join(pair.deviating_bags)}")
    if not artifact.pairs:
        lines += ["", "no pair could be estimated in any bag"]
    if artifact.next_steps:
        lines += ["", "next steps:", *(f"  - {s}" for s in artifact.next_steps)]
    lines.append(f"per-bag estimates: {output_dir}/<bag>/{ARTIFACT_FILENAME}")
    return "\n".join(lines)
