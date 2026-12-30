"""Adapters from the native pair estimators to the verdict rule of ``calibrex check``.

Each adapter runs one existing estimator on a bag, with the *candidate*
(deployed) transform as its reference, and returns an :class:`EstimatorRun`:
the estimator's artifact(s), per-axis :class:`~calibrex.check.verdict.AxisEstimate`
values and the clock offset. The adapters are looked up in :data:`ESTIMATORS`
so tests can replace them.

Conventions
-----------
Every estimator reports ``T_parent_child`` of its own convention: ``imu-lidar``
reports ``T_lidar_imu``, ``camera-imu`` ``T_cam_imu`` and ``lidar-lidar``
``T_reference_target``. The planner's ``T_first_second`` is converted to that
convention (``imu-lidar`` is inverted) before comparing. Rotation errors are
``rotvec(R_candidate R_estimate^T)`` in degrees, a small rotation about the
parent frame's axes, which is the convention of the estimators' standard
deviations; translation errors are component differences in metres.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

from calibrex.check.cache import EstimatorCache, cached_artifact
from calibrex.check.frame_tree import StaticFrameTree
from calibrex.check.intrinsics_override import IntrinsicsOverride, match_intrinsics
from calibrex.check.roles import image_transport_base
from calibrex.check.tf_sources import LoadedSource, camchain_entries
from calibrex.check.verdict import (
    RIGID_SCAN_ROTATION_FLOOR_DEG,
    AxisEstimate,
    FocalEstimate,
    FocalRecord,
)
from calibrex.core.calibration_check import (
    CheckAxisName,
    CheckPairRecord,
    CheckReasonCode,
    CheckTimeOffset,
    CheckTopicRecord,
)
from calibrex.core.progress import emit_stage, following_passes
from calibrex.data.acceleration_unit import (
    AccelerationUnitOption,
    acceleration_unit_problem,
    assumed_acceleration_unit,
    detected_acceleration_unit,
)
from calibrex.data.external_camera import (
    ExternalCameraSource,
    iter_external_gray,
)
from calibrex.data.external_camera import frame_interval_s as external_frame_interval_s
from calibrex.data.ros_cdr import AUTOWARE_VELOCITY_REPORT_TYPES
from calibrex.data.rosbag2 import require_cdr_connection
from calibrex.evaluation.clock_offset_scan import (
    scan_explains_little,
    scan_is_sure,
    scan_out_of_reach,
)
from calibrex.evaluation.edge_preparation_cache import EdgePreparationCache
from calibrex.solvers.rate_offset_scan import RATE_SCAN_BOUND_S

if TYPE_CHECKING:
    from calibrex.core.camera_lidar_edge import CameraLidarEdgeArtifact
    from calibrex.core.clock_offset_scan import ClockOffsetScanRecord
    from calibrex.core.lidar_lidar_extrinsic import LidarLidarClockOffsetProbe
    from calibrex.data.livox_ros2 import ImuSamples, ScanStore
    from calibrex.evaluation.imu_lidar_rotation import ImuLidarRunOptions
    from calibrex.evaluation.visual_rotation import CameraModel
    from calibrex.visualization.camera_lidar_check_overlay import OverlayImage

FloatArray: TypeAlias = NDArray[np.float64]
PointTimeEncoding = Literal["offset_s", "absolute_ns", "absolute_s"]
POINT_TIME_FIELD_CANDIDATES: tuple[str, ...] = (
    "offset_time",
    "t",
    "time",
    "timestamp",
    "time_stamp",
    "timestamps",
    "point_time",
    "time_offset",
    "relative_time",
)
_XYZ: tuple[CheckAxisName, ...] = ("x", "y", "z")
POINTCLOUD2_TYPE = "sensor_msgs/msg/PointCloud2"
IMAGE_TYPE = "sensor_msgs/msg/Image"
COMPRESSED_IMAGE_TYPE = "sensor_msgs/msg/CompressedImage"
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"
DATASET_FAMILY = "calibrex-check"
DATASET_LICENSE = "user-provided"


class CheckSkipError(Exception):
    """The pair cannot be run: a machine-readable reason and a message."""

    def __init__(self, code: CheckReasonCode, reason: str) -> None:
        super().__init__(reason)
        self.code: CheckReasonCode = code
        self.reason = reason


class CheckInconclusiveError(Exception):
    """The pair ran but gives no estimate it can stand behind: ``inconclusive``, not skipped.

    A skipped pair does not count towards the overall verdict; this one does.
    """

    def __init__(self, code: CheckReasonCode, reason: str) -> None:
        super().__init__(reason)
        self.code: CheckReasonCode = code
        self.reason = reason


class SavableArtifact(Protocol):
    """A schema artifact that can be written to YAML or JSON."""

    @property
    def schema_version(self) -> str: ...

    def save(self, path: str | Path) -> None: ...


@dataclass(frozen=True)
class EvidenceArtifact:
    """One estimator artifact to be written to the evidence directory."""

    role: str
    artifact: SavableArtifact
    policy_status: str | None = None
    from_cache: bool | None = None


@dataclass(frozen=True)
class EstimatorRun:
    """What an adapter returns for one pair."""

    estimator: str
    artifacts: tuple[EvidenceArtifact, ...]
    solved: bool
    policy_status: str
    policy_reasons: tuple[str, ...]
    estimates: tuple[AxisEstimate, ...]
    compared: FloatArray
    time_offset: CheckTimeOffset | None = None
    notes: tuple[str, ...] = ()
    deskew: Literal["gyro", "constant_velocity", "none"] | None = None
    """LiDAR pairs: how the scans were deskewed (``none`` = rigid scans)."""
    focal: FocalRecord | None = None
    """camera-focal: the focal-length estimates (the pair is judged on these, not on axes)."""
    images: tuple[OverlayImage, ...] = ()
    """camera-lidar with ``RunControls.camera_lidar_overlay``: the scan drawn on its image."""

    @property
    def evidence_from_cache(self) -> bool | None:
        """Whether every estimator artifact came from the cache; ``None`` when none is cacheable."""

        flags = [item.from_cache for item in self.artifacts if item.from_cache is not None]
        return all(flags) if flags else None


@dataclass(frozen=True)
class RunControls:
    """Runtime controls shared by the adapters."""

    max_duration_s: float | None = None
    gnss_max_duration_s: float | None = None
    """Seconds analysed by the GNSS pairs (more than imu-lidar needs); ``None``: max_duration_s."""
    camera: str | None = None
    imu_lidar_translation: bool = True
    acceleration_unit: AccelerationUnitOption = "auto"
    """auto = told from the gravity in each IMU's samples, m/s^2 where it shows in neither unit."""
    imu_lidar_deskew: Literal["auto", "gyro", "none"] = "auto"
    rigid_scan_rotation_floor_deg: float = RIGID_SCAN_ROTATION_FLOOR_DEG
    lidar_lidar_deskew: Literal["auto", "constant_velocity", "none", "both"] = "auto"
    gnss_lidar_deskew: Literal["auto", "constant_velocity", "none"] = "auto"
    camera_lidar_motion: Literal["auto", "none"] = "auto"
    frame_tree: StaticFrameTree | None = None
    """The candidate tree (static transforms between sensor frames), when known."""
    progress: Callable[[str], None] = field(default=lambda message: None)
    cache: EstimatorCache | None = None
    bag_sha256: str = ""
    scan_store: ScanStore | None = None
    memo: dict[tuple[object, ...], Any] = field(default_factory=dict)
    """Per-run results shared by pairs (the LiDAR odometry of the vehicle pairs)."""
    camera_lidar_start_scan_min_control_t: float | None = None
    camera_lidar_start_agreement_deg: float | None = None
    camera_lidar_edge_agreement_deg: float | None = None
    camera_lidar_overlay: bool = False
    """Draw one scan on its image under the candidate and the estimate (``check --html``)."""
    board: str | None = None
    """camera-lidar from a checkerboard (``COLUMNSxROWSxSQUARE_M``) instead of edge alignment."""
    external_cameras: Mapping[str, ExternalCameraSource] = field(default_factory=dict)
    """Cameras outside the bag (``--camera-source``), keyed by their stand-in topic."""
    intrinsics: tuple[IntrinsicsOverride, ...] = ()
    """Camera intrinsics by image topic (``--intrinsics``); they come before any other source."""
    edge_preparation_cache: EdgePreparationCache | None = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class PairContext:
    """Everything an adapter needs for one planned pair."""

    bag: Path
    pair: CheckPairRecord
    topic_types: Mapping[str, str]
    sensor_topics: Mapping[str, tuple[str, ...]]
    candidate: FloatArray
    sources: Sequence[LoadedSource]
    controls: RunControls
    topics: Sequence[CheckTopicRecord] = ()


Adapter = Callable[[PairContext], EstimatorRun]


# ------------------------------------------------------------------ conversions


def transform_matrix(
    translation_m: Sequence[float], quaternion_xyzw: Sequence[float]
) -> FloatArray:
    """Build a 4x4 transform from a translation and an xyzw quaternion."""

    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    matrix[:3, 3] = np.asarray(translation_m, dtype=np.float64)
    return matrix


def invert_transform(matrix: FloatArray) -> FloatArray:
    """Invert a rigid transform."""

    inverse = np.eye(4)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return inverse


def rotation_errors_deg(candidate: FloatArray, estimate: FloatArray) -> tuple[float, float, float]:
    """Return ``rotvec(R_candidate R_estimate^T)`` in degrees (about parent-frame axes)."""

    from scipy.spatial.transform import Rotation

    local = Rotation.from_matrix(candidate @ estimate.T).as_rotvec()
    return (
        math.degrees(float(local[0])),
        math.degrees(float(local[1])),
        math.degrees(float(local[2])),
    )


def _estimate(
    name: CheckAxisName,
    unit: Literal["deg", "m"],
    error: float,
    record: Any,
) -> AxisEstimate:
    observable = record is not None and record.status == "estimated"
    excitation = getattr(record, "excitation", None)
    control = getattr(record, "known_bad_control", None)
    undetected = observable and control is not None and not control.detected
    if undetected and control is not None:
        amount = getattr(control, "amount", None)
        control_unit = getattr(control, "unit", None)
        if amount is None:
            amount, control_unit = control.amount_deg, "deg"
        return AxisEstimate(
            name=name,
            unit=unit,
            candidate_error=error,
            std=float(record.std_reported),
            estimated=False,
            unchecked_reason=(
                f"the estimator's known-bad control on this axis ({amount:g} "
                f"{control_unit}) was not detected on held-out data "
                f"(delta chi-square {control.holdout_delta_chi2:.1f}), so the estimate "
                "is not trusted as a yardstick"
            ),
            unchecked_code="control_not_detected",
            excitation=excitation,
        )
    return AxisEstimate(
        name=name,
        unit=unit,
        candidate_error=error,
        std=float(record.std_reported) if record is not None else 0.0,
        estimated=observable,
        unchecked_code=None
        if observable
        else ("unobservable" if record is not None else "no_estimate"),
        unchecked_reason=None
        if observable
        else (
            (
                "constrained only by a declared prior, not by the data"
                if getattr(record, "status", None) == "prior"
                else f"not constrained by the data (reported std {record.std_reported:.4g} {unit})"
            )
            if record is not None
            else "the estimator reported no value"
        ),
        excitation=excitation,
    )


def rotation_axis_estimates(
    records: Sequence[Any],
    candidate_rotation: FloatArray,
    estimate_rotation: FloatArray,
) -> list[AxisEstimate]:
    """Roll/pitch/yaw estimates from DoF records and the two rotations."""

    errors = rotation_errors_deg(candidate_rotation, estimate_rotation)
    by_name = {record.name: record for record in records}
    names: tuple[CheckAxisName, ...] = ("roll", "pitch", "yaw")
    return [
        _estimate(name, "deg", errors[index], by_name.get(name)) for index, name in enumerate(names)
    ]


def translation_axis_estimates(
    records: Sequence[Any],
    candidate_translation: Sequence[float],
    estimate_translation: Sequence[float],
) -> list[AxisEstimate]:
    """x/y/z estimates from axis records and the two translations."""

    by_name = {record.name: record for record in records}
    names: tuple[CheckAxisName, ...] = ("x", "y", "z")
    return [
        _estimate(
            name,
            "m",
            float(candidate_translation[index]) - float(estimate_translation[index]),
            by_name.get(name),
        )
        for index, name in enumerate(names)
    ]


IMU_LIDAR_TIME_OFFSET_NOTE = (
    "reported only; not judged. Its std is data-only: fitted jointly with the rotation "
    "and the gyro bias, the offset also takes up scan-to-scan odometry errors that follow "
    "the motion, the same way in every window. On simulated recordings with a true offset "
    "of 0 that moved it by -1.1 to -3.6 ms (several stds), so read one recording's offset "
    "as accurate to a few ms; recordings of one rig and scene share the error."
)
"""Note on the gyro-deskewed imu-lidar clock offset (docs/tutorials/simulated_rig_rne.md).

Calibrex's ``synthetic_lidar_imu_bag`` (noise-free, 5-20 Hz LiDAR, with and without
translation) gives -1.1 to -1.7 ms and Robot Native Engine's simulated rig -1.7 to
-3.6 ms depending on its room, with data-only stds of 0.2-0.6 ms; on true poses the
estimator recovers the offset to the microsecond.
"""


def time_offset_at_bound(estimate_s: float, bound_s: float) -> bool:
    """Whether a clock-offset fit stopped at the edge of its ``+/- bound_s`` search.

    Such a value is where the search ended, not an optimum: the true offset may lie beyond.
    """

    return abs(estimate_s) >= bound_s - 1e-6


RIVAL_ROTATION_LIMIT_DEG = 1.0
"""Mounting rotations further apart than this make the axes depend on the clock offset."""


def scan_is_unclear(scan: ClockOffsetScanRecord | None) -> bool:
    """Whether the scan cannot tell its best offset from another, or from one out of reach."""

    return scan is not None and not scan_is_sure(scan)


def offset_scan_problem(scan: ClockOffsetScanRecord | None) -> str | None:
    """Why a pair built on this estimate cannot use it, or ``None`` when it can."""

    if scan_is_unclear(scan):
        return "the motions do not tell its clock offset"
    return None


def with_offset_scan(
    estimates: Sequence[AxisEstimate], scan: ClockOffsetScanRecord | None
) -> list[AxisEstimate]:
    """Leave unjudged the axes that another clock offset the motions allow would move.

    Translations follow the offset (speed x time). Rotations are kept when the mounting is
    the same at the scan's two best offsets: a wrong offset does not always turn the estimate.
    """

    if scan is None or scan_is_sure(scan):
        return list(estimates)
    angle = max(scan.rival_rotation_deg, scan.estimate_rotation_deg or 0.0)
    units = {"m", "deg"} if angle > RIVAL_ROTATION_LIMIT_DEG else {"m"}
    reason = (
        "the clock offset may lie beyond what check scans, and that would move this axis"
        if scan_out_of_reach(scan)
        else "the motions do not tell the clock offset, and another one they allow would move "
        "this axis"
    )
    return [
        replace(item, estimated=False, unchecked_reason=reason, unchecked_code="unobservable")
        if item.unit in units and item.estimated
        else item
        for item in estimates
    ]


def _without_edge_translations(
    estimates: Sequence[AxisEstimate], offset_s: float, bound_s: float
) -> list[AxisEstimate]:
    """Leave translations unjudged when the clock offset stopped at the edge of its search.

    On a moving vehicle the offset the search could not reach goes into the translation
    (speed x time), and its std need not cover that.
    """

    if not time_offset_at_bound(offset_s, bound_s):
        return list(estimates)
    return [
        replace(
            item,
            estimated=False,
            unchecked_reason="the clock offset stopped at the edge of its "
            f"+/-{bound_s * 1e3:g} ms search; an offset beyond it shifts this axis",
            unchecked_code="unobservable",
        )
        if item.unit == "m" and item.estimated
        else item
        for item in estimates
    ]


def time_offset_of(
    records: Sequence[Any],
    estimate_s: float,
    bound_s: float,
    note: str | None = None,
    *,
    beyond_s: float | None = None,
    unclear: bool = False,
    scan: ClockOffsetScanRecord | None = None,
) -> CheckTimeOffset | None:
    """The clock-offset record of a rotation artifact (``note`` replaces the default note).

    An offset at the edge of the estimator's ``+/- bound_s`` search is ``unobservable``
    whatever its std: the std is the spread around the edge, not around the true offset.
    So is any offset when a wider scan found a better one outside the search (``beyond_s``),
    or could not tell whether the best one lies inside (``unclear``). With ``scan`` the
    estimator searched around the offset the scan found, so an offset beyond ``bound_s`` is
    an estimate like any other, with a note that the clocks are far apart.
    """

    centre_s = 0.0 if scan is None else scan.search_centre_s or 0.0
    for record in records:
        if record.name == "time_offset":
            if scan is not None and not scan_is_sure(scan):
                told = (
                    f"The motions agree best at {scan.time_offset_s * 1e3:+.0f} ms, "
                    f"further than the +/-{RATE_SCAN_BOUND_S * 1e3:g} ms that check can use: check "
                    "the sensors' time synchronization"
                    if scan_out_of_reach(scan)
                    else f"Even the best offset, about {scan.time_offset_s * 1e3:+.0f} ms, leaves "
                    "most of the motion unexplained, so the true one may lie elsewhere: check "
                    "the sensors' time synchronization, and that both record the same motion"
                    if scan_explains_little(scan)
                    else f"The motions do not tell an offset of about "
                    f"{scan.time_offset_s * 1e3:+.0f} ms from one of about "
                    f"{scan.rival_offset_s * 1e3:+.0f} ms: record longer, with more turns"
                )
                return CheckTimeOffset(
                    estimate_s=float(estimate_s),
                    std_s=float(record.std_reported),
                    status="unobservable",
                    note=f"reported only; not judged. {told}",
                )
            if unclear:
                return CheckTimeOffset(
                    estimate_s=float(estimate_s),
                    std_s=float(record.std_reported),
                    status="unobservable",
                    note="reported only; not judged. The motions do not tell this offset from one "
                    f"outside the +/-{bound_s * 1e3:g} ms search: record longer, with more turns",
                )
            if beyond_s is not None:
                return CheckTimeOffset(
                    estimate_s=float(estimate_s),
                    std_s=float(record.std_reported),
                    status="unobservable",
                    note="reported only; not judged. The motions agree best at an offset of "
                    f"about {beyond_s * 1e3:+.0f} ms, outside the +/-{bound_s * 1e3:g} ms search, "
                    "so the estimate is not the true offset: check the sensors' time "
                    "synchronization",
                )
            if time_offset_at_bound(estimate_s - centre_s, bound_s):
                return CheckTimeOffset(
                    estimate_s=float(estimate_s),
                    std_s=float(record.std_reported),
                    status="unobservable",
                    note="reported only; not judged. The fit stopped at the edge of its "
                    f"+/-{bound_s * 1e3:g} ms search"
                    + (f" around {centre_s * 1e3:+.0f} ms" if centre_s else "")
                    + ", so the true offset may be larger: "
                    "check the sensors' time synchronization",
                )
            return CheckTimeOffset(
                estimate_s=float(estimate_s),
                std_s=float(record.std_reported),
                status="estimated" if record.status == "estimated" else "unobservable",
                **(
                    {
                        "note": "reported only; not judged. It is beyond the usual "
                        f"+/-{bound_s * 1e3:g} ms, and the mounting is estimated at this offset: "
                        "check the sensors' time synchronization"
                    }
                    if abs(estimate_s) > bound_s
                    else {"note": note}
                    if note is not None
                    else {}
                ),
            )
    return None


def _pose_rotation(artifact: Any) -> FloatArray:
    from scipy.spatial.transform import Rotation

    return np.asarray(Rotation.from_quat(artifact.rotation_quat_xyzw).as_matrix(), dtype=np.float64)


# ------------------------------------------------------------ point-time field


def detect_point_time(bag: Path, topic: str) -> tuple[str, PointTimeEncoding] | None:
    """Find a per-point time field of a LiDAR topic and how to read it.

    Looks at the first message. A Livox ``CustomMsg`` always has one: its
    ``offset_time``, read as seconds after the header stamp. For a PointCloud2
    the first of the usual field names is classified against the header stamp
    as an offset in seconds, an absolute time in seconds or an absolute time in
    nanoseconds. Returns ``None`` when there is no usable field.
    """

    from calibrex.data import ros_cdr
    from calibrex.data.livox_ros2 import LIVOX_POINT_TIME_FIELD
    from calibrex.data.rosbag2 import LIVOX_CUSTOMMSG_TYPES, iter_topic_messages

    for _conn, timestamp_ns, payload in iter_topic_messages(bag, topic, limit=1):
        require_cdr_connection(_conn)
        if _conn.message_type in LIVOX_CUSTOMMSG_TYPES:
            return LIVOX_POINT_TIME_FIELD, "offset_s"
        cloud = ros_cdr.decode_ros2_pointcloud2(topic, timestamp_ns, payload)
        names = {point_field.name for point_field in cloud.fields}
        for candidate in POINT_TIME_FIELD_CANDIDATES:
            if candidate not in names:
                continue
            decoded = ros_cdr.decode_ros2_pointcloud2(
                topic, timestamp_ns, payload, point_time_field=candidate
            )
            encoding = classify_point_time(decoded.point_time_offsets_s, decoded.timestamp_ns)
            if encoding is not None:
                return candidate, encoding
        return None
    return None


ABSOLUTE_POINT_TIME_WINDOW_S = 5.0
"""Largest distance from the header stamp at which point times count as absolute."""


def classify_point_time(values: Any, header_ns: int) -> PointTimeEncoding | None:
    """Classify decoded per-point time values against the header stamp (ns)."""

    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    median = float(np.median(array))
    header_s = header_ns * 1.0e-9
    # An absolute point time lies within a sweep (and some latency) of its
    # header.  A wider window misreads offsets as absolute times when the
    # header runs on a sensor's since-boot clock (an Ouster OS1 ~750 s after
    # boot stamps headers near 750 s while its offsets stay below 0.1 s).
    if header_s > 1.0 and abs(median - header_s) < ABSOLUTE_POINT_TIME_WINDOW_S:
        return "absolute_s"
    if header_ns > 0 and abs(median - header_ns) < ABSOLUTE_POINT_TIME_WINDOW_S * 1.0e9:
        return "absolute_ns"
    if float(np.max(np.abs(array))) < 10.0:
        return "offset_s"
    return None


RIGID_SCAN_OBSERVABLE_ROTATION_STD_DEG = 0.3
"""Largest reported rotation std of a rigid-scan axis still called estimated.

The gyro-mode default is 0.1 deg (a fifth of the 0.5 deg floor); the same ratio
to the 1.5 deg rigid-scan floor gives 0.3 deg. Fixed (not tied to the floor
option) so changing the floor does not invalidate the cached estimate.
"""
RIGID_SCAN_CONTROL_DEG = 1.5
"""Size of the estimator's own known-bad rotation control on rigid scans.

The control must detect a shift as large as the tolerance floor, because that is
the smallest error the verdict can resolve there (1 deg in gyro mode, whose floor
is 0.5 deg, but not resolvable on rigid scans).
"""


def imu_lidar_run_options(deskew: Literal["gyro", "none"]) -> ImuLidarRunOptions:
    """Estimator options of the imu-lidar adapter for a deskew mode."""

    from calibrex.evaluation.imu_lidar_rotation import ImuLidarRunOptions
    from calibrex.solvers.imu_lidar_rotation_solver import RotationOptions

    if deskew == "gyro":
        return ImuLidarRunOptions(scan_clock_offset=True)
    return ImuLidarRunOptions(
        scan_clock_offset=True,
        deskew="none",
        rotation_control_deg=RIGID_SCAN_CONTROL_DEG,
        solver=RotationOptions(observable_rotation_std_deg=RIGID_SCAN_OBSERVABLE_ROTATION_STD_DEG),
    )


def select_imu_lidar_deskew(
    bag: Path, topic: str, mode: Literal["auto", "gyro", "none"]
) -> tuple[Literal["gyro", "none"], tuple[str, PointTimeEncoding] | None]:
    """Choose how imu-lidar deskews ``topic``: per-point time (gyro) or rigid scans (none).

    ``auto`` uses the per-point time field whenever the cloud has one and falls
    back to rigid scans only when it has none; ``none`` forces rigid scans;
    ``gyro`` requires the field and skips the pair without it.
    """

    if mode == "none":
        return "none", None
    spec = detect_point_time(bag, topic)
    if spec is not None:
        return "gyro", spec
    if mode == "gyro":
        raise CheckSkipError(
            "unsupported_sensor",
            f"{topic} has no usable per-point time field, so its scans cannot be deskewed "
            "(--imu-lidar-deskew none treats them as rigid scans)",
        )
    return "none", None


def select_odometry_deskew(
    bag: Path,
    topic: str,
    mode: Literal["auto", "constant_velocity", "none"],
    flag: str,
) -> tuple[Literal["constant_velocity", "none"], tuple[str, PointTimeEncoding] | None]:
    """Choose how a LiDAR-odometry pair treats ``topic``: per-point-time deskew or rigid scans.

    ``auto`` uses the per-point time field whenever the cloud has one and falls
    back to rigid scans only when it has none; ``none`` forces rigid scans;
    ``constant_velocity`` requires the field and skips the pair without it.
    """

    if mode == "none":
        return "none", None
    spec = detect_point_time(bag, topic)
    if spec is not None:
        return "constant_velocity", spec
    if mode == "constant_velocity":
        raise CheckSkipError(
            "unsupported_sensor",
            f"{topic} has no usable per-point time field, so its scans cannot be deskewed "
            f"({flag} none treats them as rigid scans)",
        )
    return "none", None


def _require_lidar_topic(ctx: PairContext, topics: Sequence[str]) -> str:
    """The LiDAR topic a pair reads: a PointCloud2 first, else a Livox ``CustomMsg``."""

    from calibrex.data.rosbag2 import LIVOX_CUSTOMMSG_TYPES

    for wanted in ({POINTCLOUD2_TYPE}, LIVOX_CUSTOMMSG_TYPES):
        for topic in topics:
            if ctx.topic_types.get(topic) in wanted:
                return topic
    raise CheckSkipError(
        "unsupported_sensor",
        f"LiDAR topic(s) {', '.join(topics)} are neither sensor_msgs/PointCloud2 nor a "
        "Livox CustomMsg",
    )


# ----------------------------------------------------------------- imu-lidar


def _require_gyro_rate(ctx: PairContext, lidar_topic: str, imu_topic: str) -> ImuSamples:
    """The IMU samples; skips imu-lidar when they are too slow for the gyro coverage rule."""

    from calibrex.data.imu_read_end import imu_read_end_s
    from calibrex.data.livox_ros2 import LivoxStreamProfile, load_livox_imu
    from calibrex.solvers.imu_lidar_rotation_solver import MAX_GYRO_GAP_S

    profile = LivoxStreamProfile(
        name=f"imu-rate:{imu_topic}",
        point_topic="",
        imu_topic=imu_topic,
        point_time_field=None,
        point_time_encoding="offset_s",
        acceleration_unit=assumed_acceleration_unit(ctx.controls.acceleration_unit),
    )
    store = ctx.controls.scan_store
    read_end_s = imu_read_end_s(ctx.bag, lidar_topic, ctx.controls.max_duration_s)
    read = load_livox_imu if store is None else store.imu
    samples = read(ctx.bag, profile, read_end_s=read_end_s)
    if len(samples.times_s) < 2:
        return samples
    interval = float(np.median(np.diff(samples.times_s)))
    if interval > MAX_GYRO_GAP_S:
        raise CheckSkipError(
            "unsupported_sensor",
            f"{imu_topic} runs at about {1.0 / interval:.1f} Hz (median interval "
            f"{interval * 1e3:.0f} ms); imu-lidar compares LiDAR rotation with the gyro over "
            f"each scan interval and needs gyro samples at least every {MAX_GYRO_GAP_S * 1e3:.0f} "
            f"ms (>= {1.0 / MAX_GYRO_GAP_S:.0f} Hz), so a slower IMU covers no interval "
            "(KITTI's OXTS unit is 10 Hz)",
        )
    return samples


def run_imu_lidar(ctx: PairContext) -> EstimatorRun:
    """Rotation (and optionally lever arm) of ``T_lidar_imu`` from angular rates."""

    from calibrex.core.imu_lidar_rotation import load_imu_lidar_rotation
    from calibrex.core.imu_lidar_translation import load_imu_lidar_translation
    from calibrex.data.livox_ros2 import LivoxStreamProfile
    from calibrex.evaluation.imu_lidar_rotation import (
        rebase_rotation_reference,
        run_livox_imu_lidar_rotation,
    )
    from calibrex.evaluation.imu_lidar_translation import (
        ImuLidarTranslationOptions,
        rebase_translation_reference,
        run_livox_imu_lidar_translation,
    )

    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    imu_topics = ctx.sensor_topics.get("imu", ())
    if not imu_topics:
        raise CheckSkipError("missing_topic", "no IMU topic for the pair")
    imu_topic = imu_topics[0]
    imu_samples = _require_gyro_rate(ctx, lidar_topic, imu_topic)
    unit_problem: str | None = None
    unit_note: str | None = None
    if ctx.controls.acceleration_unit == "auto":
        unit, unit_note = detected_acceleration_unit(imu_samples, imu_topic)
    else:
        unit = ctx.controls.acceleration_unit
        unit_problem = acceleration_unit_problem(imu_samples, unit, imu_topic)
    lever_arm = ctx.controls.imu_lidar_translation and unit_problem is None
    deskew, point_time = select_imu_lidar_deskew(
        ctx.bag, lidar_topic, ctx.controls.imu_lidar_deskew
    )
    field_name: str | None = None
    encoding: PointTimeEncoding = "offset_s"
    if point_time is not None:
        field_name, encoding = point_time
    profile = LivoxStreamProfile(
        name=f"ros2-pointcloud2:{lidar_topic}+imu:{imu_topic}",
        point_topic=lidar_topic,
        imu_topic=imu_topic,
        point_time_field=field_name,
        point_time_encoding=encoding,
        acceleration_unit=unit,
    )
    rigid = deskew == "none"
    candidate = invert_transform(ctx.candidate)  # T_lidar_imu
    command = ["calibrex", "check", str(ctx.bag), "imu-lidar", lidar_topic, imu_topic]
    reference = "deployed candidate calibration (T_lidar_imu)"
    ctx.controls.progress(f"imu-lidar: rotation on {lidar_topic} + {imu_topic}")
    # The estimate does not depend on the candidate (it is only compared with it
    # afterwards), so it is cached and the reference fields are rebased on a hit.
    rotation_options = {
        "profile": profile,
        "max_seconds": ctx.controls.max_duration_s,
        "options": imu_lidar_run_options(deskew),
    }
    # the lever-arm pass follows the rotation passes (display only)
    with following_passes(1 if lever_arm else 0):
        rotation, rotation_cached = cached_artifact(
            ctx.controls.cache,
            ctx.controls.bag_sha256,
            "imu_lidar_rotation",
            rotation_options,
            loader=load_imu_lidar_rotation,
            compute=lambda: run_livox_imu_lidar_rotation(
                [ctx.bag],
                profile,
                imu_lidar_run_options(deskew),
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                reference_rotation=candidate[:3, :3],
                max_seconds=ctx.controls.max_duration_s,
                reference=reference,
                command=command,
                scan_store=ctx.controls.scan_store,
            ),
            rebase=lambda hit: rebase_rotation_reference(hit, candidate[:3, :3]),
        )
    if rigid:
        notes = [
            "deskew none: the cloud has no per-point time field"
            if ctx.controls.imu_lidar_deskew == "auto"
            else "deskew none: forced by --imu-lidar-deskew none",
            "scans are treated as rigid snapshots (no motion correction); rotation axes use a "
            f"floor of {ctx.controls.rigid_scan_rotation_floor_deg:g} deg and the time offset "
            "includes the driver's scan-stamp convention (about half a sweep)",
        ]
    else:
        notes = [f"per-point time: field '{field_name}' read as {encoding}"]
    if ctx.controls.imu_lidar_translation and unit_note is not None:
        notes.append(unit_note)
    cache_flag = rotation_cached if ctx.controls.cache is not None else None
    artifacts = [
        EvidenceArtifact("rotation", rotation, rotation.policy_status, cache_flag),
    ]
    estimates: list[AxisEstimate] = []
    solved = rotation.rotation_quat_xyzw is not None and rotation.solver_status == "converged"
    if rotation.rotation_quat_xyzw is not None:
        estimates += rotation_axis_estimates(
            rotation.dofs, candidate[:3, :3], _pose_rotation(rotation)
        )
        if rigid:
            estimates = [
                replace(item, floor=ctx.controls.rigid_scan_rotation_floor_deg)
                for item in estimates
            ]
    else:
        estimates += rotation_axis_estimates(rotation.dofs, candidate[:3, :3], candidate[:3, :3])
        estimates = [_unestimated(item) for item in estimates]
    policy = rotation.policy_status
    reasons = list(rotation.policy_reasons)
    if lever_arm and solved:
        ctx.controls.progress("imu-lidar: lever arm (translation) pass")
        # The lever arm is solved from the rotation estimate (not the candidate),
        # so its key is the rotation's key plus the translation options.
        translation_options = {
            **rotation_options,
            "rotation_estimator": "imu_lidar_rotation",
            "translation_options": ImuLidarTranslationOptions(deskew=deskew),
        }
        translation, translation_cached = cached_artifact(
            ctx.controls.cache,
            ctx.controls.bag_sha256,
            "imu_lidar_translation",
            translation_options,
            loader=load_imu_lidar_translation,
            compute=lambda: run_livox_imu_lidar_translation(
                [ctx.bag],
                profile,
                rotation,
                ImuLidarTranslationOptions(deskew=deskew),
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                reference_translation=candidate[:3, 3],
                max_seconds=ctx.controls.max_duration_s,
                reference=reference,
                command=[*command, "translation"],
                scan_store=ctx.controls.scan_store,
            ),
            rebase=lambda hit: rebase_translation_reference(hit, candidate[:3, 3]),
        )
        artifacts.append(
            EvidenceArtifact(
                "translation",
                translation,
                translation.policy_status,
                translation_cached if ctx.controls.cache is not None else None,
            )
        )
        notes.append(f"translation estimator policy: {translation.policy_status}")
        if translation.translation_m is not None:
            translation_estimates = translation_axis_estimates(
                translation.axes, candidate[:3, 3], translation.translation_m
            )
            if translation.policy_status == "fail":
                reason = "the lever-arm estimate failed its held-out check: " + "; ".join(
                    translation.policy_reasons
                )
                translation_estimates = [
                    _unestimated(item, reason) for item in translation_estimates
                ]
            estimates += translation_estimates
    elif ctx.controls.imu_lidar_translation and unit_problem is not None:
        # the rotation and the clock offset come from the gyro alone, so they stand
        notes.append(f"translation not estimated: {unit_problem}")
        estimates += [
            AxisEstimate(name, "m", 0.0, 0.0, False, unit_problem, "no_estimate") for name in _XYZ
        ]
    elif ctx.controls.imu_lidar_translation:
        notes.append("translation not estimated: the rotation was not solved")
    return EstimatorRun(
        estimator=rotation.method,
        artifacts=tuple(artifacts),
        solved=solved,
        policy_status=policy,
        policy_reasons=tuple(reasons),
        estimates=tuple(with_offset_scan(estimates, rotation.offset_scan)),
        compared=candidate,
        time_offset=time_offset_of(
            rotation.dofs,
            rotation.time_offset_s,
            imu_lidar_run_options(deskew).solver.time_offset_bound_s,
            IMU_LIDAR_TIME_OFFSET_NOTE if deskew == "gyro" else None,
            scan=rotation.offset_scan,
        ),
        notes=tuple(notes),
        deskew=deskew,
    )


def _unestimated(
    item: AxisEstimate, reason: str = "the estimator produced no rotation"
) -> AxisEstimate:
    return AxisEstimate(
        item.name, item.unit, item.candidate_error, item.std, False, reason, "no_estimate"
    )


# --------------------------------------------------------------- lidar-lidar


LIDAR_LIDAR_RIGID_ROTATION_FLOOR_DEG = 0.5
"""Rotation floor of lidar-lidar on rigid reference scans.

Measured rigid-minus-deskewed bias on NTU VIRAL tnp_01 was at most 0.07 deg and the
reported stds did not grow, so the observability threshold (0.1 deg) and the
known-bad controls keep their default values. Largest bias + 3 x the largest
rigid std (0.106 deg) = 0.39 deg, rounded up to 0.5 deg, which is the default floor.
"""
LIDAR_LIDAR_RIGID_TRANSLATION_FLOOR_M = 0.03
"""Translation floor of lidar-lidar on rigid reference scans.

Largest measured bias 4.9 mm + 3 x the largest rigid std (8.4 mm) = 0.030 m.
"""


LIDAR_LIDAR_SENSITIVITY_HALF_WINDOW_SCANS = 0
"""Map half window of lidar-lidar's refit, whose shift each DoF's reported std must cover.

The estimate uses a +/-5-scan map built by the reference odometry. Refitting the same train
blocks against the single nearest reference scan (half window 0, where the odometry
cancels) and counting each DoF's shift as ``std_systematic`` keeps the reported std
honest where the map window biases the fit, which the block jackknife cannot see (it
shifts every block alike).

- GrandTour v1 and development (five spent missions, post hoc): the windows differ by up
  to 2 cm in translation (one mission, a biased estimate; its tolerances grow to 5-6 cm);
  with the shift counted, the worst cross-mission deviation fell from 9.3 to 2.3 standard
  errors in z.
- GrandTour v2 (four spent missions, post hoc, rerun at these settings): every axis stays
  estimated and no axis status changes; one tolerance of 24 grows, from 2.0 to 2.3 cm.
- A long featureless corridor (simulated): the along-corridor x was reported at 1.3 mm
  std with a 2.7 cm bias; with the shift counted it is unobservable (std 0.17 m), so the
  check leaves it unchecked instead of judging it.
"""


LIDAR_LIDAR_CLOCK_SEARCH_S = 0.2
LIDAR_LIDAR_CLOCK_STD_S = 0.015
"""A probed lidar-lidar clock offset with a larger std is unobservable, unless it is still
over three stds from zero."""
LIDAR_LIDAR_CLOCK_MIN_S = 0.02
"""Smallest offset worth a warning; it must also be over three stds from zero.

On 19 simulated dual-LiDAR recordings with matching clocks (5-40 s) the offsets reported as
estimated reached 18 ms, within two stds of zero, so none raised the warning.
"""


def _unseen_clock_offset(std_s: float | None, probe: LidarLidarClockOffsetProbe) -> str:
    """What a clock offset too uncertain to report leaves open, and how to settle it."""

    advice = "record while the rig turns to check the clocks"
    limit = math.inf if std_s is None else max(LIDAR_LIDAR_CLOCK_MIN_S, 3.0 * std_s)
    searched = probe.search_half_width_s
    if limit >= searched:
        return (
            f"This recording cannot show even a {searched * 1e3:g} ms clock offset, so the clocks "
            f"are unchecked: {advice}"
        )
    # rounded up to 10 ms: the std is itself only an estimate
    shown = math.ceil(limit * 1e2 - 1e-9) * 10
    return f"A clock offset under about {shown} ms would not show in this recording: {advice}"


def lidar_lidar_time_offset(
    probe: LidarLidarClockOffsetProbe, candidate: FloatArray, estimate: FloatArray
) -> CheckTimeOffset:
    """The clock offset that fits a lidar-lidar pair best, and what it does to the axes.

    The pair's estimate trusts the stamps, so an offset between them passes for a mounting
    error while the rig turns. The note says so and gives the most affected axis both ways.
    """

    value, std = probe.value_s, probe.std_jackknife_s
    base = "reported only; not judged. "
    status: Literal["estimated", "unobservable"]
    # with a flat cost (a rig standing still) the edge is as good as any other value
    seen = std is not None and 3.0 * std < probe.search_half_width_s
    if probe.at_search_edge and seen:
        status = "unobservable"
        note = (
            f"{base}The fit stopped at the edge of its +/-{probe.search_half_width_s * 1e3:g} ms "
            "search, so the true offset may be larger: check the sensors' time synchronization"
        )
    elif std is None or not seen or (std > LIDAR_LIDAR_CLOCK_STD_S and abs(value) < 3.0 * std):
        status, note = "unobservable", f"{base}{_unseen_clock_offset(std, probe)}"
    else:
        status, note = "estimated", "reported only; not judged"
        if abs(value) >= max(LIDAR_LIDAR_CLOCK_MIN_S, 3.0 * std):
            refit = transform_matrix(
                probe.transform.translation_m, probe.transform.rotation_quat_xyzw
            )
            before, after = (
                np.r_[
                    rotation_errors_deg(candidate[:3, :3], found[:3, :3]),
                    (candidate[:3, 3] - found[:3, 3]) * 100.0,
                ]
                for found in (estimate, refit)
            )
            # the axis that moves most, counted in the pair's floors
            floors = np.repeat(
                [LIDAR_LIDAR_RIGID_ROTATION_FLOOR_DEG, LIDAR_LIDAR_RIGID_TRANSLATION_FLOOR_M * 1e2],
                3,
            )
            axis = int(np.argmax(np.abs(after - before) / floors))
            name = ("roll", "pitch", "yaw", "x", "y", "z")[axis]
            cause = (
                "the clocks"
                if probe.sweep_corrected
                else "the clocks and the stamping (a sweep read as one rigid scan can look up to "
                "half a sweep early)"
            )
            note = (
                f"{base}The target's stamps look {abs(value) * 1e3:.0f} ms "
                f"{'early' if value > 0 else 'late'}, and the axes trust them: with that "
                f"corrected, the {name} error reads {after[axis]:+.2f} "
                f"{'deg' if axis < 3 else 'cm'} instead of {before[axis]:+.2f}. Check "
                f"{cause} before changing the mounting"
            )
    return CheckTimeOffset(estimate_s=value, std_s=std, status=status, note=note)


def lidar_lidar_run_options(deskew: Literal["constant_velocity", "none"]) -> Any:
    """Estimator options of the lidar-lidar adapter for a deskew mode."""

    from calibrex.evaluation.lidar_lidar_map import LidarLidarMapOptions

    return LidarLidarMapOptions(
        deskew=deskew,
        sensitivity_half_window_scans=LIDAR_LIDAR_SENSITIVITY_HALF_WINDOW_SCANS,
        clock_offset_probe_s=LIDAR_LIDAR_CLOCK_SEARCH_S,
    )


def _rigid_note(mode: str, flag: str, topic: str) -> str:
    why = (
        f"the cloud {topic} has no per-point time field"
        if mode == "auto"
        else f"forced by {flag} none"
    )
    return (
        f"deskew none: {why}; scans are treated as rigid snapshots (no motion correction) "
        "and the axes use the rigid-scan floors"
    )


def run_lidar_lidar(ctx: PairContext) -> EstimatorRun:
    """``T_reference_target`` by map registration, started from the candidate."""

    from calibrex.evaluation.lidar_lidar_map import run_ros2_lidar_lidar_map

    reference_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("first", ()))
    target_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("second", ()))
    # Unless asked for "both", only the reference odometry deskews (the target scans are
    # registered as given), so only the reference cloud needs a per-point time field.
    mode = ctx.controls.lidar_lidar_deskew
    deskew, ref_time = select_odometry_deskew(
        ctx.bag,
        reference_topic,
        "constant_velocity" if mode == "both" else mode,
        "--lidar-lidar-deskew",
    )
    rigid = deskew == "none"
    ref_field: str | None = None
    ref_encoding: PointTimeEncoding = "offset_s"
    if ref_time is not None:
        ref_field, ref_encoding = ref_time
    options = lidar_lidar_run_options(deskew)
    # Only the clock offset probe and "both" read the target's times.
    target_time = None if rigid else detect_point_time(ctx.bag, target_topic)
    if mode == "both":
        if target_time is None:
            raise CheckSkipError(
                "unsupported_sensor",
                f"{target_topic} has no usable per-point time field, so its sweeps cannot be "
                "corrected (--lidar-lidar-deskew auto registers its scans as given)",
            )
        options = replace(options, sweep_correction=True)
    ctx.controls.progress(f"lidar-lidar: {reference_topic} -> {target_topic}")
    artifact = run_ros2_lidar_lidar_map(
        ctx.bag,
        reference_topic=reference_topic,
        target_topic=target_topic,
        initial=ctx.candidate,
        point_time_field=ref_field,
        point_time_encoding=ref_encoding,
        # the target's own time field goes in ``target_time``, for the uses named above
        target_point_time_field=None,
        target_point_time_encoding=ref_encoding,
        target_time=target_time,
        options=options,
        dataset_family=DATASET_FAMILY,
        dataset_license=DATASET_LICENSE,
        reference_transform=ctx.candidate,
        reference="deployed candidate calibration (T_reference_target)",
        max_seconds=ctx.controls.max_duration_s,
        command=["calibrex", "check", str(ctx.bag), "lidar-lidar", reference_topic, target_topic],
    )
    notes = [
        _rigid_note(mode, "--lidar-lidar-deskew", reference_topic)
        if rigid
        else f"per-point time: {reference_topic} field '{ref_field}' ({ref_encoding}) deskews "
        "the reference odometry; "
        + (
            "every map and target point is placed at its own capture time"
            if mode == "both"
            else "the target scans are registered as given"
        ),
        "the solver starts at the candidate; a candidate far outside the capture range "
        "of the registration is reported through the held-out residual, not a large delta",
    ]
    estimates: list[AxisEstimate] = []
    time_offset: CheckTimeOffset | None = None
    solved = artifact.transform is not None and artifact.solver_status != "insufficient_samples"
    if artifact.transform is not None:
        estimate = transform_matrix(
            artifact.transform.translation_m, artifact.transform.rotation_quat_xyzw
        )
        if artifact.clock_offset_probe is not None:
            time_offset = lidar_lidar_time_offset(
                artifact.clock_offset_probe, ctx.candidate, estimate
            )
        estimates += rotation_axis_estimates(artifact.dofs, ctx.candidate[:3, :3], estimate[:3, :3])
        estimates += translation_axis_estimates(
            [r for r in artifact.dofs if r.name in {"x", "y", "z"}],
            ctx.candidate[:3, 3],
            estimate[:3, 3],
        )
        if rigid:
            estimates = [
                replace(
                    item,
                    floor=LIDAR_LIDAR_RIGID_ROTATION_FLOOR_DEG
                    if item.unit == "deg"
                    else LIDAR_LIDAR_RIGID_TRANSLATION_FLOOR_M,
                )
                for item in estimates
            ]
    if artifact.reference_holdout_delta_chi2 is not None:
        notes.append(
            "held-out chi-square increase when the candidate replaces the estimate: "
            f"{artifact.reference_holdout_delta_chi2:.1f}"
        )
    return EstimatorRun(
        estimator=artifact.method,
        artifacts=(EvidenceArtifact("map_registration", artifact, artifact.policy_status),),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=ctx.candidate,
        time_offset=time_offset,
        notes=tuple(notes),
        deskew=deskew,
    )


# ---------------------------------------------------------------- camera-imu


def camera_model_from_camera_info(bag: Path, topic: str, *, rectified: bool = False) -> CameraModel:
    """Pinhole intrinsics and distortion from the first message of a CameraInfo topic.

    With ``rectified`` (the image topic is an ``image_rect*`` stream), the image has
    already been undistorted: its camera is the projection ``P`` without distortion, the
    ROS image_pipeline convention, not ``K`` and ``D``, which describe the raw image.
    """

    from calibrex.data import ros_cdr
    from calibrex.data.rosbag2 import iter_topic_messages
    from calibrex.evaluation.visual_rotation import CameraModel

    for _conn, timestamp_ns, payload in iter_topic_messages(bag, topic, limit=1):
        require_cdr_connection(_conn)
        info = ros_cdr.decode_ros2_camera_info(topic, timestamp_ns, payload)
        k = info.k
        if len(k) != 9 or not k[0] > 0.0 or not k[4] > 0.0:
            raise CheckSkipError(
                "missing_intrinsics", f"CameraInfo {topic} is uncalibrated (K is zero)"
            )
        if rectified:
            p = info.p
            if len(p) != 12 or not p[0] > 0.0 or not p[5] > 0.0:
                raise CheckSkipError(
                    "missing_intrinsics", f"CameraInfo {topic} has no projection P for {topic}"
                )
            return CameraModel(p[0], p[5], p[2], p[6], "none", ())
        coeffs = tuple(float(value) for value in info.d)
        model = info.distortion_model.lower()
        distortion: Literal["equidistant", "radtan", "none"]
        if not coeffs or not any(coeffs):
            distortion = "none"
        elif model in {"equidistant", "fisheye"}:
            distortion = "equidistant"
            coeffs = coeffs[:4]
        elif model in {"plumb_bob", "rational_polynomial", ""}:
            distortion = "radtan"
        else:
            raise CheckSkipError(
                "missing_intrinsics",
                f"CameraInfo {topic}: unsupported model {info.distortion_model!r}",
            )
        return CameraModel(k[0], k[4], k[2], k[5], distortion, coeffs)
    raise CheckSkipError("missing_intrinsics", f"CameraInfo topic {topic} has no messages")


def select_image_topic(topics: Sequence[str], topic_types: Mapping[str, str]) -> str | None:
    """The topic a camera pair reads: a raw ``Image`` first, else a ``CompressedImage``.

    image_transport's ``compressedDepth`` topics carry depth maps and are never chosen.
    """

    for wanted in (IMAGE_TYPE, COMPRESSED_IMAGE_TYPE):
        for topic in topics:
            if topic_types.get(topic) == wanted and not topic.rstrip("/").endswith(
                "/compressedDepth"
            ):
                return topic
    return None


def require_image_topic(ctx: PairContext, topics: Sequence[str]) -> str:
    """:func:`select_image_topic`, or a skip naming why no topic can be read."""

    topic = select_image_topic(topics, ctx.topic_types)
    if topic is None:
        raise CheckSkipError(
            "unsupported_sensor",
            f"camera topic(s) {', '.join(topics)} are neither sensor_msgs/Image nor "
            "sensor_msgs/CompressedImage camera images",
        )
    if topic in ctx.controls.external_cameras and ctx.pair.pair not in EXTERNAL_CAMERA_PAIRS:
        raise CheckSkipError(
            "unsupported_sensor",
            f"{topic} is a camera outside the bag (--camera-source); only "
            f"{' and '.join(sorted(EXTERNAL_CAMERA_PAIRS))} read external cameras, because "
            "only they can place its clock on the IMU's",
        )
    if ctx.topic_types.get(topic) == COMPRESSED_IMAGE_TYPE:
        from calibrex.data.compressed_image import INSTALL_HINT, compressed_image_decoder

        if compressed_image_decoder() is None:
            raise CheckSkipError("unsupported_sensor", f"{topic}: {INSTALL_HINT}")
    return topic


def camera_tracking_stride(ctx: PairContext, image_topic: str) -> tuple[int, str]:
    """Every how many images camera-imu tracks, from the topic's frame rate, and a note.

    Tracked images are compared with the gyro over intervals of at most the rotation
    solver's ``max_step_s``; a camera slower than that cannot give one, and is skipped.
    """

    from calibrex.evaluation.camera_imu_rotation import (
        TRACKING_RATE_HZ,
        camera_frame_interval_s,
        tracking_stride,
    )
    from calibrex.solvers.imu_lidar_rotation_solver import RotationOptions

    external = ctx.controls.external_cameras.get(image_topic)
    interval = (
        external_frame_interval_s(external)
        if external is not None
        else camera_frame_interval_s(ctx.bag, image_topic)
    )
    limit = RotationOptions().max_step_s
    if interval is not None and interval > limit:
        raise CheckSkipError(
            "unsupported_sensor",
            f"{image_topic} runs at about {1.0 / interval:.1f} Hz; camera-imu compares image "
            f"rotations with the gyro over at most {limit:g} s, so it needs at least "
            f"{1.0 / limit:g} Hz",
        )
    stride = tracking_stride(interval)
    rate = "unknown rate" if interval is None else f"{1.0 / interval:.1f} Hz"
    return stride, (
        f"tracking every {stride}. image ({rate}), about {TRACKING_RATE_HZ:g} Hz"
        if stride > 1
        else f"tracking every image ({rate})"
    )


def image_decoder_key(ctx: PairContext, topic: str) -> dict[str, str]:
    """Cache-key entry for a compressed topic: a different JPEG decoder may give other pixels."""

    if ctx.topic_types.get(topic) != COMPRESSED_IMAGE_TYPE:
        return {}
    from calibrex.data.compressed_image import require_compressed_image_decoder

    return {f"image_decoder:{topic}": require_compressed_image_decoder()}


def is_rectified_image_topic(topic: str) -> bool:
    """Whether an image topic carries rectified images (image_pipeline's ``image_rect*``)."""

    return image_transport_base(topic).rsplit("/", 1)[-1].startswith("image_rect")


def _camera_info_topic(ctx: PairContext, image_topic: str) -> str | None:
    folder = image_transport_base(image_topic).rsplit("/", 1)[0]
    candidates = sorted(
        topic for topic, message_type in ctx.topic_types.items() if message_type == CAMERA_INFO_TYPE
    )
    for topic in candidates:
        if topic.rsplit("/", 1)[0] == folder:
            return topic
    return None


def _fast_livo_camera_intrinsics(
    ctx: PairContext, image_topic: str, camera_frame: str
) -> tuple[CameraModel, str, str] | None:
    """Intrinsics of a FAST-LIVO camera file for the camera of a FAST-LIVO config.

    The vikit file names no topic or frame, so it applies only when the ``--tf``
    sources hold one FAST-LIVO camera (a ``fast_lio_config`` LiDAR-camera edge) and
    one camera file. The intrinsics are scaled to the first image's size.
    """

    from calibrex.check.tf_sources import (
        FAST_LIO_LIDAR_FRAME,
        scale_camera_entry,
        vikit_camera_entry,
    )
    from calibrex.evaluation.visual_rotation import CameraModel

    files = [s for s in ctx.sources if s.kind == "vikit_camera" and s.path is not None]
    frames = {
        edge.child
        for source in ctx.sources
        if source.kind == "fast_lio_config"
        for edge in source.edges
        if edge.parent == FAST_LIO_LIDAR_FRAME
    }
    if not files or camera_frame not in frames:
        return None
    if len(files) > 1 or len(frames) > 1:
        raise CheckSkipError(
            "missing_intrinsics",
            f"{len(files)} FAST-LIVO camera file(s) for {len(frames)} FAST-LIVO camera(s): "
            "give one camera file with one FAST-LIVO config, or a Kalibr camchain per camera",
        )
    path = files[0].path
    assert path is not None
    width, height = _first_image_size(ctx, image_topic)
    try:
        entry, scale = scale_camera_entry(vikit_camera_entry(path), width, height)
    except ValueError as exc:
        raise CheckSkipError("missing_intrinsics", f"{path.name}: {exc}") from exc
    note = "" if scale == 1.0 else f" (scaled x{scale:g} to {width}x{height})"
    return CameraModel.from_kalibr(entry), f"{path.name}{note}", ""


def _first_image_size(ctx: PairContext, image_topic: str) -> tuple[int, int]:
    """``(width, height)`` of the first image on a topic."""

    from calibrex.data.ros2_camera_imu import decode_gray_message
    from calibrex.data.rosbag2 import iter_topic_messages

    for connection, timestamp_ns, payload in iter_topic_messages(ctx.bag, image_topic, limit=1):
        _stamp, _frame, gray = decode_gray_message(
            connection.message_type, image_topic, timestamp_ns, payload
        )
        return int(gray.shape[1]), int(gray.shape[0])
    raise CheckSkipError("missing_topic", f"{image_topic} has no images")


ATAN_CAMERA_PAIRS = frozenset({"camera-imu", "camera-focal"})
"""Pairs that only unproject pixels, so they can use the atan model's :meth:`normalize`."""


def resolve_camera_intrinsics(
    ctx: PairContext, image_topic: str, camera_frame: str
) -> tuple[CameraModel, str, str]:
    """Return ``(model, source description, camera key or '')`` or raise a skip."""

    from calibrex.evaluation.visual_rotation import CameraModel

    overrides = getattr(getattr(ctx, "controls", None), "intrinsics", ())
    if overrides:
        try:
            matched = match_intrinsics(
                overrides, image_topic, tuple(ctx.sensor_topics.get("camera", ()))
            )
        except (OSError, ValueError) as exc:
            raise CheckSkipError("missing_intrinsics", f"--intrinsics: {exc}") from exc
        if matched is not None:
            override, key, entry = matched
            try:
                model = CameraModel.from_kalibr(entry)
            except ValueError as exc:
                raise CheckSkipError(
                    "missing_intrinsics", f"{override.describe(key)}: {exc}"
                ) from exc
            if model.distortion_model == "atan" and ctx.pair.pair not in ATAN_CAMERA_PAIRS:
                raise CheckSkipError(
                    "unsupported_sensor",
                    f"{override.describe(key)}: {ctx.pair.pair} cannot use the atan model",
                )
            return model, override.describe(key), key
    for source in ctx.sources:
        if source.path is None or source.kind not in {"kalibr_camchain", "rtk_slam_calib"}:
            continue
        entries = camchain_entries(source.path)
        for key, frame, entry in entries:
            if frame == camera_frame and "intrinsics" in entry:
                try:
                    model = CameraModel.from_kalibr(entry)
                except ValueError as exc:
                    raise CheckSkipError(
                        "missing_intrinsics", f"{source.path.name} {key}: {exc}"
                    ) from exc
                if model.distortion_model == "atan" and ctx.pair.pair not in ATAN_CAMERA_PAIRS:
                    raise CheckSkipError(
                        "unsupported_sensor",
                        f"{source.path.name} {key}: the atan (FOV) camera model is read by "
                        f"{' and '.join(sorted(ATAN_CAMERA_PAIRS))} only; {ctx.pair.pair} "
                        "needs equidistant, radtan or no distortion",
                    )
                return model, f"{source.path.name} {key}", key
    fast_livo = _fast_livo_camera_intrinsics(ctx, image_topic, camera_frame)
    if fast_livo is not None:
        return fast_livo
    info_topic = _camera_info_topic(ctx, image_topic)
    if info_topic is not None:
        rectified = is_rectified_image_topic(image_topic)
        return (
            camera_model_from_camera_info(ctx.bag, info_topic, rectified=rectified),
            f"CameraInfo {info_topic}" + (" (P: the image is rectified)" if rectified else ""),
            "",
        )
    raise CheckSkipError(
        "missing_intrinsics",
        f"no intrinsics for {image_topic}: give a camchain with --intrinsics "
        f"{image_topic}=FILE (calibrex intrinsics guide or rotate writes one) or record a "
        "CameraInfo topic next to the image topic",
    )


def run_camera_imu(ctx: PairContext) -> EstimatorRun:
    """``T_cam_imu`` rotation from tracked image features against the gyro."""

    if importlib.util.find_spec("cv2") is None:
        raise CheckSkipError(
            "missing_dependency", "camera-imu needs OpenCV: pip install 'calibrex[opencv]'"
        )
    from calibrex.core.imu_lidar_rotation import load_imu_lidar_rotation
    from calibrex.evaluation.camera_imu_rotation import (
        CameraImuRunOptions,
        run_external_camera_imu_rotation,
        run_ros2_camera_imu_rotation,
    )
    from calibrex.evaluation.imu_lidar_rotation import rebase_rotation_reference

    image_topic = require_image_topic(ctx, ctx.sensor_topics.get("camera", ()))
    imu_topics = ctx.sensor_topics.get("imu", ())
    if not imu_topics:
        raise CheckSkipError("missing_topic", "no IMU topic for the pair")
    camera_frame = ctx.pair.frames[0]
    model, intrinsics_source, _key = resolve_camera_intrinsics(ctx, image_topic, camera_frame)
    stride, stride_note = camera_tracking_stride(ctx, image_topic)
    ctx.controls.progress(
        f"camera-imu: {image_topic} + {imu_topics[0]} (intrinsics: {intrinsics_source})"
    )
    candidate = ctx.candidate  # T_cam_imu
    run_options = CameraImuRunOptions(frame_stride=stride, max_seconds=ctx.controls.max_duration_s)
    run_options = replace(
        run_options, evaluation=replace(run_options.evaluation, scan_clock_offset=True)
    )
    external = ctx.controls.external_cameras.get(image_topic)
    command = ["calibrex", "check", str(ctx.bag), "camera-imu", image_topic, imu_topics[0]]

    def compute() -> Any:
        try:
            return track_and_fit()
        except ValueError as exc:
            if "IMU clock" in str(exc) or "camera tracking produced" in str(exc):
                raise CheckInconclusiveError("estimator_failed", str(exc)) from exc
            raise

    def track_and_fit() -> Any:
        if external is None:
            return run_ros2_camera_imu_rotation(
                [ctx.bag],
                image_topic=image_topic,
                imu_topic=imu_topics[0],
                camera=model,
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                acceleration_unit=assumed_acceleration_unit(ctx.controls.acceleration_unit),
                reference_rotation=candidate[:3, :3],
                reference="deployed candidate calibration (T_cam_imu)",
                options=run_options,
                command=command,
            )
        artifact, _alignment = run_external_camera_imu_rotation(
            ctx.bag,
            source=external,
            imu_topic=imu_topics[0],
            camera=model,
            dataset_family=DATASET_FAMILY,
            dataset_license=DATASET_LICENSE,
            acceleration_unit=assumed_acceleration_unit(ctx.controls.acceleration_unit),
            reference_rotation=candidate[:3, :3],
            reference="deployed candidate calibration (T_cam_imu)",
            options=run_options,
            command=command,
        )
        return artifact

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "camera_imu_rotation",
        {
            "image_topic": image_topic,
            "imu_topic": imu_topics[0],
            "camera": model,
            "acceleration_unit": assumed_acceleration_unit(ctx.controls.acceleration_unit),
            "options": run_options,
            **image_decoder_key(ctx, image_topic),
            **external_camera_key(external),
        },
        loader=load_imu_lidar_rotation,
        compute=compute,
        rebase=lambda hit: rebase_rotation_reference(hit, candidate[:3, :3]),
    )
    solved = artifact.rotation_quat_xyzw is not None and artifact.solver_status == "converged"
    if artifact.rotation_quat_xyzw is not None:
        estimates = rotation_axis_estimates(
            artifact.dofs, candidate[:3, :3], _pose_rotation(artifact)
        )
    else:
        estimates = [
            _unestimated(item)
            for item in rotation_axis_estimates(artifact.dofs, candidate[:3, :3], candidate[:3, :3])
        ]
    return EstimatorRun(
        estimator=f"{artifact.method} (camera)",
        artifacts=(
            EvidenceArtifact(
                "rotation",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(with_offset_scan(estimates, artifact.offset_scan)),
        compared=candidate,
        time_offset=time_offset_of(
            artifact.dofs,
            artifact.time_offset_s,
            run_options.evaluation.solver.time_offset_bound_s,
            scan=artifact.offset_scan,
        ),
        notes=(
            f"intrinsics: {intrinsics_source}",
            stride_note,
            *(external_camera_notes(external, artifact) if external is not None else ()),
        ),
    )


EXTERNAL_CAMERA_PAIRS = frozenset({"camera-imu", "camera-focal"})


def external_camera_key(source: ExternalCameraSource | None) -> dict[str, Any]:
    """Cache-key entry of a camera outside the bag: its frames and any given clock offset."""

    if source is None:
        return {}
    return {
        "external_camera": source.digest(),
        "external_camera_clock_offset_s": source.clock_offset_s,
    }


def external_camera_notes(source: ExternalCameraSource, artifact: Any) -> tuple[str, ...]:
    """Where the camera came from and how its clock was placed on the IMU's."""

    alignment = artifact.options.get("camera_clock_alignment", "clock offset not recorded")
    return (
        f"external camera ({source.kind}): {source.path}",
        f"{alignment}; the time offset below is the remainder after it",
    )


# --------------------------------------------------------------- camera-focal
#
# camera-focal judges the deployed *intrinsics* (fx, fy), not an extrinsic. The candidate
# is the focal length of the camchain / CameraInfo that camera-imu also uses; the estimate
# is a scale s (f_est = s * f_candidate, the camera/gyro rate ratio measured with features
# normalized by the candidate focal). It consumes this run's camera-imu *estimate* (rotation,
# clock offset, gyro bias), like the standalone `calibrex camera-imu focal` consumes the
# rotation artifact. The candidate extrinsic is not used: a wrong candidate rotation would
# leak rate between camera axes, while the estimated rotation is what the data support. The
# estimate depends on the candidate only through the normalization of the tracked features
# (s absorbs it to first order), so it is cached under the camera model, the camera-imu
# estimate and the options, never under the candidate extrinsic.

FOCAL_RATE_FLOOR_NOTE = (
    "the focal scale is the camera/gyro rate ratio about the camera y (fx) and x (fy) axes; "
    "it also absorbs anything else that scales tracked rotations, so the optical-axis ratio "
    "(which must be 1) is the control"
)
_ROTATION_AXIS_NAMES = ("roll", "pitch", "yaw")
FOCAL_MAX_ROTATION_STD_DEG = 0.5
"""Largest camera-imu rotation std (any axis) for which camera-focal runs.

A rotation error of ``d`` mixes angular rate between camera axes by about ``sin d``
(0.9 % per 0.5 deg at equal rates), the size of the focal-scale floor. Axes are
therefore not required to pass camera-imu's own 0.3 deg observability bound, only
to be known to 0.5 deg; looser rotations make the focal ratio unreliable, so the
pair is skipped instead of judged.
"""


def _camera_imu_dependency(ctx: PairContext) -> tuple[EstimatorRun, Any]:
    """This run's camera-imu result for the same camera and IMU, or a missing_dependency skip."""

    run = ctx.controls.memo.get((PAIR_RUN_KEY, "camera-imu", tuple(ctx.pair.frames)))
    if run is None:
        raise CheckSkipError(
            "missing_dependency",
            "camera-focal reuses this check's camera-imu rotation, clock offset and gyro bias; "
            "camera-imu gave no result for this camera (not selected with --pairs or --camera, "
            "skipped, or failed)",
        )
    rotation = next((i.artifact for i in run.artifacts if i.role == "rotation"), None)
    problems: list[str] = []
    if not run.solved or getattr(rotation, "rotation_quat_xyzw", None) is None:
        problems.append("camera-imu produced no rotation estimate")
    if run.policy_status == "fail":
        problems.append("camera-imu failed its own held-out check")
    offset_problem = offset_scan_problem(getattr(rotation, "offset_scan", None))
    if offset_problem is not None:
        problems.append(f"camera-imu cannot be used: {offset_problem}")
    loose = [
        f"{item.name} ({item.std:.2f} deg)"
        for item in run.estimates
        if item.name in _ROTATION_AXIS_NAMES
        and not (math.isfinite(item.std) and item.std <= FOCAL_MAX_ROTATION_STD_DEG)
    ]
    if loose:
        problems.append(
            f"camera-imu's rotation std exceeds {FOCAL_MAX_ROTATION_STD_DEG:g} deg about "
            + ", ".join(loose)
        )
    if problems:
        raise CheckSkipError(
            "missing_dependency",
            "camera-focal needs a camera-imu rotation that is solved and known to within "
            f"{FOCAL_MAX_ROTATION_STD_DEG:g} deg about every axis: " + "; ".join(problems),
        )
    return run, rotation


def _rotation_digest(artifact: Any) -> str:
    """SHA-256 of the saved camera-imu rotation artifact (the evidence file's digest)."""

    from calibrex.core.provenance import sha256_path

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "rotation.yaml"
        artifact.save(path)
        digest = sha256_path(path)
    assert digest is not None
    return digest


def run_camera_focal(ctx: PairContext) -> EstimatorRun:
    """Deployed focal lengths against the gyro, on this check's camera-imu estimate."""

    from calibrex.core.camera_focal_scale import (
        CameraFocalScaleArtifact,
        load_camera_focal_scale,
    )
    from calibrex.evaluation.camera_focal import FocalScaleOptions, run_camera_focal_check

    _run, rotation = _camera_imu_dependency(ctx)
    camera_topics = ctx.sensor_topics.get("camera", ())
    imu_topics = ctx.sensor_topics.get("imu", ())
    if select_image_topic(camera_topics, ctx.topic_types) is None or not imu_topics:
        raise CheckSkipError("missing_topic", "camera-focal needs an image and an IMU topic")
    image_topic = require_image_topic(ctx, camera_topics)
    model, intrinsics_source, _key = resolve_camera_intrinsics(ctx, image_topic, ctx.pair.frames[0])
    stride, _stride_note = camera_tracking_stride(ctx, image_topic)
    ctx.controls.progress(
        f"camera-focal: {image_topic} + {imu_topics[0]} (intrinsics: {intrinsics_source})"
    )
    focal_options = FocalScaleOptions()
    rotation_digest = _rotation_digest(rotation)
    external = ctx.controls.external_cameras.get(image_topic)
    try:
        artifact, cached = cached_artifact(
            ctx.controls.cache,
            ctx.controls.bag_sha256,
            "camera_focal_scale",
            {
                "image_topic": image_topic,
                "imu_topic": imu_topics[0],
                "camera": model,
                "frame_stride": stride,
                "max_seconds": ctx.controls.max_duration_s,
                "options": focal_options,
                **image_decoder_key(ctx, image_topic),
                **external_camera_key(external),
                # the camera-imu estimate, not the candidate: the rotation, clock offset, bias
                "rotation_quat_xyzw": rotation.rotation_quat_xyzw,
                "time_offset_s": rotation.time_offset_s,
                "gyro_bias_rps": rotation.gyro_bias_rps,
            },
            loader=load_camera_focal_scale,
            compute=lambda: run_camera_focal_check(
                str(ctx.bag),
                image_topic=image_topic,
                imu_topic=imu_topics[0],
                camera=model,
                rotation_artifact=rotation,
                rotation_artifact_sha256=rotation_digest,
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                frame_stride=stride,
                max_seconds=ctx.controls.max_duration_s,
                options=focal_options,
                command=[
                    "calibrex",
                    "check",
                    str(ctx.bag),
                    "camera-focal",
                    image_topic,
                    imu_topics[0],
                ],
                frames=(
                    iter_external_gray(
                        external,
                        stride=stride,
                        max_seconds=ctx.controls.max_duration_s,
                        time_shift_s=float(rotation.options["camera_clock_offset_s"]),
                    )
                    if external is not None
                    else None
                ),
            ),
            rebase=lambda hit: hit.model_copy(
                update={
                    "provenance": hit.provenance.model_copy(
                        update={"rotation_artifact_sha256": rotation_digest}
                    )
                }
            ),
        )
    except ValueError as exc:
        if "evidence is incomplete" not in str(exc):
            raise
        raise CheckInconclusiveError(
            "no_judgeable_axes",
            f"{exc}: camera-focal compares the camera's and the gyro's rotation rates about "
            "each camera axis, so the camera must turn about all three, briskly (above "
            "3 deg/s) for much of the recording",
        ) from exc
    assert isinstance(artifact, CameraFocalScaleArtifact)
    return EstimatorRun(
        estimator=f"{artifact.method} (camera focal)",
        artifacts=(
            EvidenceArtifact(
                "focal_scale",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=True,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=(),
        compared=ctx.candidate,
        notes=(
            f"intrinsics: {intrinsics_source}",
            "the rotation, clock offset and gyro bias are camera-imu's estimate from this run",
            FOCAL_RATE_FLOOR_NOTE,
        ),
        focal=focal_record_of(artifact, intrinsics_source),
    )


def focal_record_of(artifact: Any, intrinsics_source: str | None = None) -> FocalRecord:
    """The judged quantities of a focal-scale artifact: ``fx`` from the y ratio, ``fy`` from x."""

    bound = float(artifact.options.get("observable_ratio_std", 0.005))
    control_off = artifact.policy_status == "warn"
    ratios = artifact.rate_ratio
    stds = artifact.rate_ratio_std
    components: list[FocalEstimate] = []
    spec: tuple[tuple[Literal["fx", "fy"], int, float, float, float], ...] = (
        ("fx", 1, artifact.fx_used_px, artifact.fx_estimate_px, artifact.fx_std_px),
        ("fy", 0, artifact.fy_used_px, artifact.fy_estimate_px, artifact.fy_std_px),
    )
    for name, index, used, estimate, std_px in spec:
        std = float(stds[index])
        reason: str | None = None
        code: Literal["unobservable", "control_not_detected", "no_estimate"] | None = None
        if control_off:
            code = "control_not_detected"
            reason = (
                "the optical-axis control ratio differs from 1, so something besides the focal "
                "length scales the rotations and the scale is not trusted as a focal length"
            )
        elif std > bound:
            code = "unobservable"
            reason = (
                f"the {'y' if name == 'fx' else 'x'}-axis ratio std {std:.4f} exceeds the "
                f"bound {bound:g}"
            )
        components.append(
            FocalEstimate(
                name=name,
                candidate_px=float(used),
                estimate_px=float(estimate),
                estimate_std_px=float(std_px),
                scale=float(ratios[index]),
                scale_std=std,
                estimated=reason is None,
                unchecked_reason=reason,
                unchecked_code=code,
            )
        )
    return FocalRecord(
        components=tuple(components),
        optical_axis_ratio=float(ratios[2]),
        optical_axis_ratio_std=float(stds[2]),
        intrinsics_source=intrinsics_source,
    )


# ------------------------------------------------------------- vehicle pairs
#
# lidar-vehicle, imu-vehicle, ins-lidar and lidar-wheel_odometry run the estimators
# of the KITTI benchmarks on bag data (see ``vehicle_inputs``). None of them uses
# the candidate: it enters only when the estimate is compared with it, so the
# artifacts are cached. Sweeps are registered as rigid snapshots, like the KITTI
# runners do; a per-point time field is neither required nor used.

ODOMETRY_TYPE = "nav_msgs/msg/Odometry"
TWIST_TYPES = frozenset(
    {
        "geometry_msgs/msg/TwistStamped",
        "geometry_msgs/msg/TwistWithCovarianceStamped",
        *AUTOWARE_VELOCITY_REPORT_TYPES,
    }
)
VEHICLE_PROVENANCE_GENERATOR = "calibrex.check.estimators"
_RIGID_SWEEP_NOTE = (
    "LiDAR sweeps are registered as rigid snapshots; motion within a sweep is not compensated"
)
_PLANAR_NOTE = (
    "The vehicle frame is defined by the motion: it assumes no side slip and no vertical "
    "velocity, and roll needs turns."
)


def _digest_or_topic(ctx: PairContext, *names: str) -> str:
    """The bag digest for artifact provenance (a digest of the topic names without one)."""

    if ctx.controls.bag_sha256:
        return ctx.controls.bag_sha256
    return hashlib.sha256("\0".join(names).encode("utf-8")).hexdigest()


def _lidar_odometry(ctx: PairContext, topic: str) -> Any:
    """LiDAR odometry of a topic, computed once per run and shared by the vehicle pairs."""

    from calibrex.check import vehicle_inputs

    key = ("lidar_odometry", str(ctx.bag), topic, ctx.controls.max_duration_s)
    track = ctx.controls.memo.get(key)
    if track is None:
        ctx.controls.progress(f"vehicle pairs: LiDAR odometry on {topic}")
        track = vehicle_inputs.read_lidar_odometry(
            ctx.bag, topic, max_duration_s=ctx.controls.max_duration_s
        )
        ctx.controls.memo[key] = track
    return track


SEGMENT_BLOCK_STRIDE = 100_000
"""Block-number offset between stream segments, so no block (and no motion) spans two."""


def _lidar_motions(track: Any, *, step: int, block_duration_s: float) -> list[Any]:
    """Blocked LiDAR motions of every odometry segment, pooled as the KITTI runners pool drives."""

    from calibrex.solvers.vehicle_frame_solver import motions_from_poses

    motions: list[Any] = []
    for position, (times, poses) in enumerate(track.segment_slices()):
        motions += motions_from_poses(
            times,
            poses,
            step=step,
            block_duration_s=block_duration_s,
            block_offset=position * SEGMENT_BLOCK_STRIDE,
        )
    return motions


def _segment_note(track: Any) -> tuple[str, ...]:
    count = len(track.segment_slices())
    if count < 2:
        return ()
    return (
        f"the LiDAR stream has {count} segments (gaps over 1 s); odometry and motions are "
        "kept within a segment",
    )


def _rotation_estimates_of(
    records: Sequence[Any], rotation_quat_xyzw: Sequence[float] | None, candidate: FloatArray
) -> list[AxisEstimate]:
    """Roll/pitch/yaw estimates against a candidate rotation of the same convention."""

    if rotation_quat_xyzw is None:
        estimates = rotation_axis_estimates(records, candidate, candidate)
        return [_unestimated(item) for item in estimates]
    from scipy.spatial.transform import Rotation

    estimate = np.asarray(Rotation.from_quat(rotation_quat_xyzw).as_matrix(), dtype=np.float64)
    return rotation_axis_estimates(records, candidate, estimate)


def _vehicle_run(
    artifact: Any,
    *,
    estimator: str,
    cached: bool,
    ctx: PairContext,
    estimates: Sequence[AxisEstimate],
    compared: FloatArray,
    solved: bool,
    time_offset: CheckTimeOffset | None = None,
    notes: Sequence[str] = (),
    role: str = "estimate",
) -> EstimatorRun:
    return EstimatorRun(
        estimator=estimator,
        artifacts=(
            EvidenceArtifact(
                role,
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=compared,
        time_offset=time_offset,
        notes=tuple(notes),
    )


def run_lidar_vehicle(ctx: PairContext) -> EstimatorRun:
    """``R_vehicle_lidar`` from the non-holonomic motion of the LiDAR odometry."""

    from calibrex import __version__
    from calibrex.core.provenance import git_commit
    from calibrex.core.vehicle_frame_rotation import (
        VehicleFrameProvenance,
        load_vehicle_frame_rotation,
    )
    from calibrex.evaluation.vehicle_frame import (
        VehicleFrameRunOptions,
        build_vehicle_frame_artifact,
        evaluate_vehicle_frame,
    )

    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    options = VehicleFrameRunOptions()
    candidate = invert_transform(ctx.candidate)  # T_vehicle_lidar

    def compute() -> Any:
        track = _lidar_odometry(ctx, lidar_topic)
        motions = _lidar_motions(
            track, step=options.step_frames, block_duration_s=options.block_duration_s
        )
        evaluation = evaluate_vehicle_frame(motions, options)
        return build_vehicle_frame_artifact(
            evaluation,
            modality="lidar",
            motions=len(motions),
            references=[],
            options=options,
            include_step=True,
            limitations=[
                _PLANAR_NOTE,
                _RIGID_SWEEP_NOTE,
                "The translation is not estimated.",
                *_segment_note(track),
            ],
            provenance=VehicleFrameProvenance(
                generator=VEHICLE_PROVENANCE_GENERATOR,
                generator_version=__version__,
                git_commit=git_commit(),
                command=["calibrex", "check", str(ctx.bag), "lidar-vehicle", lidar_topic],
                dataset_family=DATASET_FAMILY,
                sequence_ids=[ctx.bag.name],
                sensor=lidar_topic,
                input_sha256=_digest_or_topic(ctx, lidar_topic),
                dataset_license=DATASET_LICENSE,
            ),
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "lidar_vehicle",
        {
            "topic": lidar_topic,
            "max_duration_s": ctx.controls.max_duration_s,
            "options": options,
        },
        loader=load_vehicle_frame_rotation,
        compute=compute,
        rebase=lambda hit: hit,
    )
    return _vehicle_run(
        artifact,
        estimator="vehicle_frame_rotation (lidar)",
        cached=cached,
        ctx=ctx,
        estimates=_rotation_estimates_of(
            artifact.dofs, artifact.rotation_quat_xyzw, candidate[:3, :3]
        ),
        compared=candidate,
        solved=artifact.rotation_quat_xyzw is not None,
        notes=(
            f"LiDAR odometry on {lidar_topic} ({_RIGID_SWEEP_NOTE})",
            "roll needs turns; an axis the drive does not constrain is listed as unchecked",
            "the translation of T_vehicle_lidar is not estimated",
        ),
    )


def _topic_records(ctx: PairContext, slot: str) -> list[CheckTopicRecord]:
    from calibrex.check.planner import slot_of

    return [record for record in ctx.topics if slot_of(record) == slot]


def run_imu_vehicle(ctx: PairContext) -> EstimatorRun:
    """``R_vehicle_imu`` from the body-frame velocity and rates of an INS in the IMU's frame."""

    from calibrex import __version__
    from calibrex.check import vehicle_inputs
    from calibrex.core.provenance import git_commit
    from calibrex.core.vehicle_frame_rotation import (
        VehicleFrameProvenance,
        load_vehicle_frame_rotation,
    )
    from calibrex.evaluation.vehicle_frame import (
        VehicleFrameRunOptions,
        body_motions,
        build_vehicle_frame_artifact,
        evaluate_vehicle_frame,
    )

    imu_frame = ctx.pair.frames[0]
    candidates = [
        record
        for record in _topic_records(ctx, "ins")
        if record.message_type == ODOMETRY_TYPE or record.message_type in TWIST_TYPES
    ]
    if not candidates:
        raise CheckSkipError(
            "missing_topic",
            "imu-vehicle needs the body-frame velocity and angular rate of an INS (a raw IMU "
            "has no velocity): an Odometry or TwistStamped topic of kind 'ins'; name it with "
            "oxts/ins/gnss or pass --topic-kind TOPIC=ins",
        )
    same_frame = [record for record in candidates if record.mapped_frame == imu_frame]
    if not same_frame:
        raise CheckSkipError(
            "unsupported_sensor",
            "the INS velocity topic(s) "
            + ", ".join(f"{r.topic} ({r.mapped_frame})" for r in candidates)
            + f" are not expressed in the IMU frame '{imu_frame}'",
        )
    # Odometry first (its twist is in the child frame by definition), then the busiest.
    same_frame.sort(key=lambda r: (r.message_type != ODOMETRY_TYPE, -(r.message_count or 0)))
    source = same_frame[0]
    options = VehicleFrameRunOptions()
    candidate = invert_transform(ctx.candidate)  # T_vehicle_imu

    def compute() -> Any:
        track = vehicle_inputs.read_twist_track(
            ctx.bag,
            source.topic,
            source.message_type,
            max_duration_s=ctx.controls.max_duration_s,
        )
        if not np.any(np.abs(track.linear_mps) > 1e-9):
            raise CheckSkipError(
                "unsupported_sensor", f"{source.topic} reports zero velocity in every message"
            )
        motions = []
        for position, piece in enumerate(vehicle_inputs.split_at_gaps(track.times_s)):
            motions += body_motions(
                list(track.times_s[piece]),
                list(track.linear_mps[piece]),
                list(track.angular_rps[piece]),
                block_duration_s=options.block_duration_s,
                block_offset=position * SEGMENT_BLOCK_STRIDE,
            )
        evaluation = evaluate_vehicle_frame(motions, options)
        return build_vehicle_frame_artifact(
            evaluation,
            modality="ins",
            motions=len(motions),
            references=[],
            options=options,
            include_step=False,
            limitations=[
                _PLANAR_NOTE,
                f"The velocity and rates are the INS's own navigation solution on {source.topic}, "
                "taken as expressed in the body frame of the IMU.",
                "The translation is not estimated.",
            ],
            provenance=VehicleFrameProvenance(
                generator=VEHICLE_PROVENANCE_GENERATOR,
                generator_version=__version__,
                git_commit=git_commit(),
                command=["calibrex", "check", str(ctx.bag), "imu-vehicle", source.topic],
                dataset_family=DATASET_FAMILY,
                sequence_ids=[ctx.bag.name],
                sensor=source.topic,
                input_sha256=_digest_or_topic(ctx, source.topic),
                dataset_license=DATASET_LICENSE,
            ),
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "imu_vehicle",
        {
            "topic": source.topic,
            "max_duration_s": ctx.controls.max_duration_s,
            "options": options,
        },
        loader=load_vehicle_frame_rotation,
        compute=compute,
        rebase=lambda hit: hit,
    )
    return _vehicle_run(
        artifact,
        estimator="vehicle_frame_rotation (ins)",
        cached=cached,
        ctx=ctx,
        estimates=_rotation_estimates_of(
            artifact.dofs, artifact.rotation_quat_xyzw, candidate[:3, :3]
        ),
        compared=candidate,
        solved=artifact.rotation_quat_xyzw is not None,
        notes=(
            f"velocity and angular rate from {source.topic} ({source.message_type}), "
            f"taken as expressed in '{imu_frame}'; the IMU topic itself carries no velocity",
            "the translation of T_vehicle_imu is not estimated",
        ),
    )


def run_ins_lidar(ctx: PairContext) -> EstimatorRun:
    """``T_ins_lidar`` by trajectory hand-eye calibration of LiDAR odometry against an INS."""

    from calibrex import __version__
    from calibrex.check import vehicle_inputs
    from calibrex.core.ins_lidar_hand_eye import (
        InsLidarHandEyeProvenance,
        load_ins_lidar_hand_eye,
    )
    from calibrex.core.provenance import git_commit
    from calibrex.evaluation.clock_offset_scan import scan_trajectory_offset
    from calibrex.evaluation.ins_lidar_hand_eye import (
        InsLidarRunOptions,
        _odometry_summary,
        build_ins_lidar_artifact,
        build_sensor_motions,
        evaluate_ins_lidar_hand_eye,
    )
    from calibrex.solvers.trajectory_hand_eye_solver import ReferenceTrajectory

    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    ins_topics = [
        topic
        for topic in ctx.sensor_topics.get("ins", ())
        if ctx.topic_types.get(topic) == ODOMETRY_TYPE
    ]
    if not ins_topics:
        raise CheckSkipError(
            "unsupported_sensor",
            "ins-lidar needs an INS pose: a nav_msgs/Odometry topic of kind 'ins' "
            f"(found {', '.join(ctx.sensor_topics.get('ins', ())) or 'none'})",
        )
    ins_topic = ins_topics[0]
    options = InsLidarRunOptions()
    candidate = ctx.candidate  # T_ins_lidar

    def compute() -> Any:
        ins = vehicle_inputs.read_ins_track(
            ctx.bag, ins_topic, max_duration_s=ctx.controls.max_duration_s
        )
        track = _lidar_odometry(ctx, lidar_topic)
        times = list(track.times_s)
        motions = []
        for position, (piece_times, piece_poses) in enumerate(track.segment_slices()):
            motions += build_sensor_motions(
                piece_times,
                piece_poses,
                options,
                block_offset=position * SEGMENT_BLOCK_STRIDE,
                id_prefix=f"segment{position}/",
            )
        reference = ReferenceTrajectory(ins.times_s, ins.poses)
        scan = scan_trajectory_offset(reference, motions, options.solver.time_offset_bound_s)
        evaluation = evaluate_ins_lidar_hand_eye(
            reference,
            motions,
            options,
            search_centre_s=0.0 if scan is None else scan.centre_s,
        )
        return build_ins_lidar_artifact(
            evaluation,
            options,
            odometry=_odometry_summary(list(track.registrations), len(times), []),
            provenance=InsLidarHandEyeProvenance(
                generator=VEHICLE_PROVENANCE_GENERATOR,
                generator_version=__version__,
                git_commit=git_commit(),
                command=["calibrex", "check", str(ctx.bag), "ins-lidar", ins_topic, lidar_topic],
                dataset_family=DATASET_FAMILY,
                drive_ids=[ctx.bag.name],
                input_sha256=_digest_or_topic(ctx, ins_topic, lidar_topic),
                dataset_license=DATASET_LICENSE,
            ),
            reference_calibration=None,
            limitations=[
                _RIGID_SWEEP_NOTE + ".",
                "A reference scale and a clock offset are estimated as nuisance parameters "
                "because INS tracks are not metrically exact and their stamps are logging times.",
                "Vehicle motion is close to planar, so the translation along the vertical "
                "rotation axis cannot be observed without a prior.",
                *_segment_note(track),
            ],
            offset_scan=None
            if scan is None
            else scan.against(
                None if evaluation.result.transform is None else evaluation.result.transform[:3, :3]
            ),
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "ins_lidar",
        {
            "ins_topic": ins_topic,
            "lidar_topic": lidar_topic,
            "max_duration_s": ctx.controls.max_duration_s,
            "options": options,
        },
        loader=load_ins_lidar_hand_eye,
        compute=compute,
        rebase=lambda hit: hit,
    )
    estimates: list[AxisEstimate]
    bound_s = options.solver.time_offset_bound_s
    transform = artifact.transform
    solved = transform is not None and artifact.solver_status == "converged"
    if transform is not None:
        estimates = _rotation_estimates_of(
            artifact.dofs, transform.rotation_quat_xyzw, candidate[:3, :3]
        )
        estimates += translation_axis_estimates(
            [r for r in artifact.dofs if r.name in {"x", "y", "z"}],
            candidate[:3, 3],
            transform.translation_m,
        )
        centre_s = (
            0.0 if artifact.offset_scan is None else artifact.offset_scan.search_centre_s or 0.0
        )
        estimates = _without_edge_translations(
            estimates, (artifact.time_offset_s or 0.0) - centre_s, bound_s
        )
        estimates = with_offset_scan(estimates, artifact.offset_scan)
    else:
        estimates = [
            _unestimated(item)
            for item in rotation_axis_estimates(artifact.dofs, candidate[:3, :3], candidate[:3, :3])
        ]
    return _vehicle_run(
        artifact,
        estimator="ins_lidar_hand_eye",
        cached=cached,
        ctx=ctx,
        estimates=estimates,
        compared=candidate,
        solved=solved,
        time_offset=time_offset_of(
            artifact.dofs,
            artifact.time_offset_s or 0.0,
            bound_s,
            scan=artifact.offset_scan,
        ),
        notes=(
            f"INS pose from {ins_topic}, LiDAR odometry on {lidar_topic} ({_RIGID_SWEEP_NOTE})",
            "an axis constrained only by a prior or by nothing is listed as unchecked",
        ),
    )


def _below(margin: float | None, limit: float) -> bool:
    """Whether a margin was recorded and is too small to decide on."""

    return margin is not None and margin < limit


def run_lidar_wheel(ctx: PairContext) -> EstimatorRun:
    """``R_wheel_lidar`` from LiDAR odometry against wheel speed and yaw rate."""

    from calibrex import __version__
    from calibrex.check import vehicle_inputs
    from calibrex.core.lidar_wheel_odometry import (
        LidarWheelProvenance,
        load_lidar_wheel_odometry,
    )
    from calibrex.core.provenance import git_commit
    from calibrex.evaluation.lidar_wheel import (
        LIMITATIONS,
        LidarWheelRunOptions,
        build_artifact,
        evaluate_lidar_wheel,
    )
    from calibrex.solvers.lidar_wheel_solver import (
        CHECK_MIN_SPEED_MPS,
        YAW_SCAN_MIN_MARGIN,
        IntervalMeanWheelOptions,
        WheelOdometry,
        yaw_rate_scan,
    )

    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    wheel_topics = [
        topic
        for topic in ctx.sensor_topics.get("wheel", ())
        if ctx.topic_types.get(topic) == ODOMETRY_TYPE or ctx.topic_types.get(topic) in TWIST_TYPES
    ]
    if not wheel_topics:
        raise CheckSkipError(
            "unsupported_sensor",
            "lidar-wheel_odometry needs wheel speed and yaw rate from an Odometry or "
            f"TwistStamped topic (found {', '.join(ctx.sensor_topics.get('wheel', ())) or 'none'})",
        )
    wheel_topic = wheel_topics[0]
    wheel_type = ctx.topic_types[wheel_topic]
    options = LidarWheelRunOptions(
        solver=IntervalMeanWheelOptions(min_speed_mps=CHECK_MIN_SPEED_MPS)
    )
    candidate = invert_transform(ctx.candidate)  # T_wheel_lidar

    def compute() -> Any:
        track = _lidar_odometry(ctx, lidar_topic)
        motions = _lidar_motions(
            track, step=options.step_frames, block_duration_s=options.block_duration_s
        )
        twist = vehicle_inputs.read_twist_track(
            ctx.bag, wheel_topic, wheel_type, max_duration_s=ctx.controls.max_duration_s
        )
        wheel = WheelOdometry(twist.times_s, twist.linear_mps[:, 0], twist.angular_rps[:, 2])
        evaluation = evaluate_lidar_wheel(motions, wheel, options)
        return build_artifact(
            evaluation,
            options,
            motions=len(motions),
            references=[],
            provenance=LidarWheelProvenance(
                generator=VEHICLE_PROVENANCE_GENERATOR,
                generator_version=__version__,
                git_commit=git_commit(),
                command=["calibrex", "check", str(ctx.bag), "lidar-wheel", wheel_topic],
                dataset_family=DATASET_FAMILY,
                sequence_ids=[ctx.bag.name],
                wheel_source=f"{wheel_topic} ({wheel_type}): linear.x speed, angular.z yaw rate",
                input_sha256=_digest_or_topic(ctx, wheel_topic, lidar_topic),
                dataset_license=DATASET_LICENSE,
            ),
            limitations=[*LIMITATIONS, _RIGID_SWEEP_NOTE + ".", *_segment_note(track)],
            yaw_scan=yaw_rate_scan(motions, wheel, options.solver),
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "lidar_wheel",
        {
            "wheel_topic": wheel_topic,
            "lidar_topic": lidar_topic,
            "max_duration_s": ctx.controls.max_duration_s,
            "wheel_interval_mean": options.solver.wheel_interval_mean,
            "options": options,
        },
        loader=load_lidar_wheel_odometry,
        compute=compute,
        rebase=lambda hit: hit,
    )
    bound_s = options.solver.time_offset_bound_s
    scan_s = artifact.yaw_scan_time_offset_s
    unclear = _below(artifact.yaw_scan_offset_margin, YAW_SCAN_MIN_MARGIN)
    beyond_s = (
        scan_s if scan_s is not None and abs(scan_s) > bound_s + 1e-6 and not unclear else None
    )
    estimates = _rotation_estimates_of(
        artifact.parameters, artifact.rotation_quat_xyzw, candidate[:3, :3]
    )
    unjudged: dict[str, str] = {}
    if (
        unclear
        or beyond_s is not None
        or time_offset_at_bound(artifact.time_offset_s or 0.0, bound_s)
    ):
        # An offset the search cannot reach turns the speed changes into roll and pitch (up to
        # 2 deg on NCLT); yaw moved by 0.04 deg at most.
        reason = (
            "the motions do not tell whether the clock offset lies inside its "
            f"+/-{bound_s * 1e3:g} ms search; one outside can tilt this axis"
            if unclear
            else "the clock offset lies outside its "
            f"+/-{bound_s * 1e3:g} ms search, or at its edge, which can tilt this axis"
        )
        unjudged = {"roll": reason, "pitch": reason}
    if _below(artifact.yaw_scan_up_margin, YAW_SCAN_MIN_MARGIN):
        # The wrong way up is 180 deg of roll, and moved yaw by up to 7 deg on NCLT.
        unjudged = dict.fromkeys(
            ("roll", "pitch", "yaw"),
            "the motions do not tell which way up the LiDAR is: record longer, with more turns",
        )
    estimates = [
        replace(
            item,
            estimated=False,
            unchecked_reason=unjudged[item.name],
            unchecked_code="unobservable",
        )
        if item.name in unjudged and item.estimated
        else item
        for item in estimates
    ]
    return _vehicle_run(
        artifact,
        estimator="lidar_wheel_odometry",
        cached=cached,
        ctx=ctx,
        estimates=estimates,
        compared=candidate,
        solved=artifact.rotation_quat_xyzw is not None,
        time_offset=time_offset_of(
            artifact.parameters,
            artifact.time_offset_s or 0.0,
            bound_s,
            beyond_s=beyond_s,
            unclear=unclear,
        ),
        notes=(
            f"wheel speed (linear.x) and yaw rate (angular.z) from {wheel_topic} ({wheel_type}); "
            f"LiDAR odometry on {lidar_topic} ({_RIGID_SWEEP_NOTE})",
            "only the rotation is judged: the lever, speed scale and clock offset are reported "
            "in the evidence artifact, not compared with the candidate",
        ),
    )


# ------------------------------------------------------------ gnss-lidar / gnss-imu

GNSS_ROTATION_REASON = (
    "the GNSS antenna's orientation is not defined: the lever arm is a point offset, so "
    "the candidate's rotation about the antenna is not judged"
)
PAIR_RUN_KEY = "pair_run"
"""Memo key prefix under which the runner stores each pair's :class:`EstimatorRun`."""


def _unjudged_rotation_axes(reason: str = GNSS_ROTATION_REASON) -> list[AxisEstimate]:
    names: tuple[CheckAxisName, ...] = ("roll", "pitch", "yaw")
    return [AxisEstimate(name, "deg", 0.0, 0.0, False, reason, "unobservable") for name in names]


def _iter_scans_plain(bag: Path, profile: Any, max_seconds: float | None) -> Any:
    from calibrex.data.livox_ros2 import iter_livox_points

    return iter_livox_points(bag, profile, max_seconds=max_seconds)


GNSS_LIDAR_RIGID_TRANSLATION_FLOOR_M = 0.11
"""Translation floor of gnss-lidar (and gnss-imu) on rigid scans.

Largest measured rigid-minus-deskewed bias 41.5 mm (RTK-SLAM stadtgarten_seq2, y)
plus three times the largest rigid std measured on an estimated axis (22 mm)
= 0.108 m, rounded up to 0.11 m (the observability threshold below, 3 x 20 mm, gives
0.1015 m, the same after rounding).
"""
GNSS_LIDAR_RIGID_OBSERVABLE_TRANSLATION_STD_M = 0.02
"""Largest reported std of a rigid-scan lever-arm axis still called estimated.

Twice the deskewed 0.01 m: the rigid stds measured 11 to 22 mm against 5 to 41 mm.
"""
GNSS_LIDAR_RIGID_CONTROL_M = GNSS_LIDAR_RIGID_TRANSLATION_FLOOR_M
"""The estimator's own known-bad shift must be detectable at the size of the floor."""


def gnss_lidar_run_options(deskew: Literal["constant_velocity", "none"]) -> Any:
    """Estimator options of the gnss-lidar adapter for a deskew mode."""

    from dataclasses import replace as dc_replace

    from calibrex.evaluation.gnss_lidar_lever_arm import GnssLidarRunOptions

    options = GnssLidarRunOptions()
    if deskew == "constant_velocity":
        return options
    return dc_replace(
        options,
        deskew="none",
        lever_arm_control_m=GNSS_LIDAR_RIGID_CONTROL_M,
        solver=dc_replace(
            options.solver,
            observable_translation_std_m=GNSS_LIDAR_RIGID_OBSERVABLE_TRANSLATION_STD_M,
        ),
    )


def run_gnss_lidar(ctx: PairContext) -> EstimatorRun:
    """Antenna lever arm in the LiDAR frame from GNSS positions against LiDAR odometry.

    The planner's candidate is ``T_gnss_lidar``; the estimate is the antenna
    position in the LiDAR frame, the translation of ``T_lidar_gnss``. The fit
    does not use the candidate (it is compared afterwards), so it is cached.
    """

    from calibrex import __version__
    from calibrex.core.gnss_lidar_lever_arm import (
        GnssLidarLeverArmArtifact,
        GnssLidarLeverArmProvenance,
        GnssLidarSegmentSummary,
        load_gnss_lidar_lever_arm,
    )
    from calibrex.core.provenance import git_commit
    from calibrex.data.livox_ros2 import LivoxStreamProfile
    from calibrex.data.navsatfix_track import NavSatFixTrackOptions, read_navsatfix_track
    from calibrex.data.rosbag2 import NAVSATFIX_TYPE
    from calibrex.evaluation.gnss_lidar_lever_arm import (
        RIGID_SCAN_LIMITATIONS,
        RTK_SLAM_LIMITATIONS,
        build_gnss_lidar_artifact,
        collect_windows,
        evaluate_gnss_lidar_lever_arm,
        rebase_gnss_lidar_reference,
    )
    from calibrex.solvers.gnss_lever_arm_solver import GnssTrackModel

    gnss_topic = next(
        (t for t in ctx.sensor_topics.get("gnss", ()) if ctx.topic_types.get(t) == NAVSATFIX_TYPE),
        None,
    )
    if gnss_topic is None:
        raise CheckSkipError(
            "unsupported_sensor",
            f"GNSS topic(s) {', '.join(ctx.sensor_topics.get('gnss', ()))} are not "
            "sensor_msgs/NavSatFix",
        )
    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    deskew, point_time = select_odometry_deskew(
        ctx.bag, lidar_topic, ctx.controls.gnss_lidar_deskew, "--gnss-lidar-deskew"
    )
    rigid = deskew == "none"
    field_name: str | None = None
    encoding: PointTimeEncoding = "offset_s"
    if point_time is not None:
        field_name, encoding = point_time
    profile = LivoxStreamProfile(
        name=f"ros2-pointcloud2:{lidar_topic}",
        point_topic=lidar_topic,
        imu_topic="",
        point_time_field=field_name,
        point_time_encoding=encoding,
        acceleration_unit=assumed_acceleration_unit(ctx.controls.acceleration_unit),
    )
    lever_candidate = invert_transform(ctx.candidate)[:3, 3]  # antenna in the LiDAR frame
    track_options = NavSatFixTrackOptions()
    run_options = gnss_lidar_run_options(deskew)
    max_seconds = (
        ctx.controls.gnss_max_duration_s
        if ctx.controls.gnss_max_duration_s is not None
        else ctx.controls.max_duration_s
    )
    ctx.controls.progress(f"gnss-lidar: {gnss_topic} against LiDAR odometry on {lidar_topic}")

    def compute() -> GnssLidarLeverArmArtifact:
        try:
            track, summary = read_navsatfix_track(ctx.bag, gnss_topic, track_options)
        except ValueError as exc:
            raise CheckSkipError(
                "unsupported_sensor",
                f"{exc}; a lever arm needs RTK-grade fixes (NavSatFix status >= 0 with a "
                f"3-D std of at most {track_options.max_sigma_m:g} m)",
            ) from exc
        model = GnssTrackModel(track.times_s, track.enu_m, track.sigma_m)
        scans = (
            ctx.controls.scan_store.scans(ctx.bag, profile, max_seconds=max_seconds)
            if ctx.controls.scan_store is not None
            else _iter_scans_plain(ctx.bag, profile, max_seconds)
        )
        emit_stage("gnss-lidar: LiDAR odometry windows against the GNSS track")
        segmenter = collect_windows(model, scans, run_options, prefix=f"{ctx.bag.name}/")
        emit_stage("gnss-lidar: lever-arm estimation")
        evaluation = evaluate_gnss_lidar_lever_arm(
            model, segmenter.windows, run_options, reference_lever_arm=lever_candidate
        )
        return build_gnss_lidar_artifact(
            evaluation,
            run_options,
            segments=GnssLidarSegmentSummary(
                scans_read=segmenter.scans_read,
                scans_in_gnss_coverage=segmenter.scans_covered,
                odometry_segments=segmenter.segments,
                unreliable_registrations=segmenter.unreliable,
                windows=len(segmenter.windows),
                gnss_epochs_used=len(track.times_s),
                gnss_epochs_rejected=track.rejected_epochs,
            ),
            provenance=GnssLidarLeverArmProvenance(
                generator=__name__,
                generator_version=__version__,
                git_commit=git_commit(),
                command=["calibrex", "check", str(ctx.bag), "gnss-lidar", gnss_topic, lidar_topic],
                dataset_family=DATASET_FAMILY,
                sequence_ids=[ctx.bag.name],
                input_sha256=_digest_or_topic(ctx, gnss_topic, lidar_topic),
                input_digest_scope=(
                    "bag digest (metadata.yaml in full; storage files by name, size and first "
                    f"64 MiB); GNSS from NavSatFix {gnss_topic}: {summary.kept} of "
                    f"{summary.messages} fixes usable (no fix {summary.rejected_no_fix}, "
                    f"std over {track_options.max_sigma_m:g} m {summary.rejected_sigma}, "
                    f"unknown covariance {summary.rejected_unknown_quality})"
                ),
                dataset_license=DATASET_LICENSE,
            ),
            reference="deployed candidate calibration (antenna position in the LiDAR frame)",
            limitations=(
                *RTK_SLAM_LIMITATIONS[1:],
                *(RIGID_SCAN_LIMITATIONS if rigid else ()),
                "GNSS fixes come from the bag's NavSatFix topic; usable fixes are those with "
                "status >= 0 and a 3-D std (sqrt of the covariance trace) of at most "
                f"{track_options.max_sigma_m:g} m.",
                "The reference is the deployed candidate transform, not metrology.",
            ),
        )

    artifact, from_cache = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "gnss_lidar_lever_arm",
        {
            "gnss_topic": gnss_topic,
            "profile": profile,
            "max_seconds": max_seconds,
            "track": track_options,
            "options": run_options,
        },
        loader=load_gnss_lidar_lever_arm,
        compute=compute,
        rebase=lambda hit: rebase_gnss_lidar_reference(hit, lever_candidate),
    )
    solved = artifact.lever_arm_m is not None and artifact.solver_status == "converged"
    estimates: list[AxisEstimate] = []
    if artifact.lever_arm_m is not None:
        estimates = _unjudged_rotation_axes() + translation_axis_estimates(
            artifact.dofs, lever_candidate, artifact.lever_arm_m
        )
        if artifact.policy_status == "fail":
            reason = "the lever-arm estimate failed its held-out check: " + "; ".join(
                artifact.policy_reasons
            )
            estimates = [
                item if item.unit == "deg" else _unestimated(item, reason) for item in estimates
            ]
        elif rigid:
            estimates = [
                item
                if item.unit == "deg"
                else replace(item, floor=GNSS_LIDAR_RIGID_TRANSLATION_FLOOR_M)
                for item in estimates
            ]
        estimates = _without_edge_translations(
            estimates, artifact.time_offset_s, run_options.solver.time_offset_bound_s
        )
    segments = artifact.segments
    return EstimatorRun(
        estimator=artifact.method,
        artifacts=(
            EvidenceArtifact(
                "lever_arm",
                artifact,
                artifact.policy_status,
                from_cache if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=invert_transform(ctx.candidate),
        time_offset=time_offset_of(
            artifact.dofs, artifact.time_offset_s, run_options.solver.time_offset_bound_s
        ),
        deskew=deskew,
        notes=(
            f"GNSS from NavSatFix {gnss_topic}; "
            + (
                _rigid_note(ctx.controls.gnss_lidar_deskew, "--gnss-lidar-deskew", lidar_topic)
                + "; the time offset includes the driver's scan-stamp convention"
                if rigid
                else f"per-point time: field '{field_name}' read as {encoding}"
            ),
            f"{segments.windows} odometry windows in RTK-grade GNSS coverage "
            f"({segments.scans_in_gnss_coverage} of {segments.scans_read} scans, "
            f"{segments.gnss_epochs_used} usable fixes)",
            "lever arm = antenna position in the LiDAR frame (translation of T_lidar_gnss); "
            "rotation axes are not judged",
        ),
    )


def _find_runs(ctx: PairContext, pair: str, frame: str) -> dict[str, EstimatorRun]:
    """Runs of ``pair`` this check made with ``frame`` first, keyed by the second frame."""

    found: dict[str, EstimatorRun] = {}
    for key, value in ctx.controls.memo.items():
        if key[0] == PAIR_RUN_KEY and key[1] == pair:
            frames = key[2]
            if isinstance(frames, tuple) and frames[0] == frame:
                found[str(frames[1])] = value
    return found


def run_gnss_imu(ctx: PairContext) -> EstimatorRun:
    """Antenna lever arm in the IMU frame, composed from this check's GNSS-LiDAR and IMU-LiDAR.

    The planner's candidate is ``T_gnss_imu``; the estimate is the antenna
    position in the IMU frame, the translation of ``T_imu_gnss``.
    """

    from calibrex.evaluation.gnss_imu_lever_arm import compose_gnss_imu_lever_arm

    gnss_frame, imu_frame = ctx.pair.frames
    gnss_runs = _find_runs(ctx, "gnss-lidar", gnss_frame)
    imu_runs = _find_runs(ctx, "imu-lidar", imu_frame)
    shared = [lidar for lidar in gnss_runs if lidar in imu_runs]
    if not shared:
        missing = [
            name for name, runs in (("gnss-lidar", gnss_runs), ("imu-lidar", imu_runs)) if not runs
        ]
        raise CheckSkipError(
            "missing_dependency",
            "gnss-imu is composed from this check's own gnss-lidar and imu-lidar results for "
            "the same LiDAR; "
            + (
                f"{' and '.join(missing)} gave no result (not selected with --pairs, or skipped)"
                if missing
                else "no LiDAR has both"
            ),
        )
    lidar = shared[0]
    gnss_run, imu_run = gnss_runs[lidar], imu_runs[lidar]
    gnss_artifact = next((i.artifact for i in gnss_run.artifacts if i.role == "lever_arm"), None)
    rotation = next((i.artifact for i in imu_run.artifacts if i.role == "rotation"), None)
    translation = next((i.artifact for i in imu_run.artifacts if i.role == "translation"), None)
    problems: list[str] = []
    if (
        gnss_artifact is None
        or getattr(gnss_artifact, "lever_arm_m", None) is None
        or gnss_run.policy_status == "fail"
    ):
        problems.append("gnss-lidar has no usable lever arm")
    if (
        rotation is None
        or getattr(rotation, "rotation_quat_xyzw", None) is None
        or imu_run.policy_status == "fail"
    ):
        problems.append("imu-lidar has no usable rotation")
    offset_problem = offset_scan_problem(getattr(rotation, "offset_scan", None))
    if offset_problem is not None:
        problems.append(f"imu-lidar cannot be used: {offset_problem}")
    if (
        translation is None
        or getattr(translation, "translation_m", None) is None
        or getattr(translation, "policy_status", None) == "fail"
    ):
        problems.append("imu-lidar has no usable lever arm (translation)")
    if problems or gnss_artifact is None or rotation is None or translation is None:
        raise CheckSkipError(
            "missing_dependency",
            "the composition needs a solved gnss-lidar lever arm and an imu-lidar rotation and "
            "lever arm that passed their held-out checks: " + "; ".join(problems),
        )
    lever_candidate = invert_transform(ctx.candidate)[:3, 3]  # antenna in the IMU frame
    ctx.controls.progress(f"gnss-imu: composing gnss-lidar and imu-lidar for LiDAR {lidar}")
    with tempfile.TemporaryDirectory() as scratch:
        paths: dict[str, Path] = {}
        for name, artifact in (
            ("gnss_lidar_lever_arm", gnss_artifact),
            ("imu_lidar_rotation", rotation),
            ("imu_lidar_translation", translation),
        ):
            paths[name] = Path(scratch) / f"{name}.yaml"
            artifact.save(paths[name])
        composed = compose_gnss_imu_lever_arm(
            paths["gnss_lidar_lever_arm"],
            paths["imu_lidar_rotation"],
            paths["imu_lidar_translation"],
            reference_m=[float(v) for v in lever_candidate],
            reference="deployed candidate calibration (antenna position in the IMU frame)",
            command=["calibrex", "check", str(ctx.bag), "gnss-imu"],
        )
    by_axis = {item.name: item for item in composed.axes}
    rigid = "none" in (gnss_run.deskew, imu_run.deskew)
    estimates = _unjudged_rotation_axes()
    xyz: tuple[Literal["x", "y", "z"], ...] = ("x", "y", "z")
    for index, name in enumerate(xyz):
        record = by_axis[name]
        observable = record.status == "estimated"
        estimates.append(
            AxisEstimate(
                name,
                "m",
                float(lever_candidate[index]) - record.value_m,
                record.std_m,
                observable,
                None
                if observable
                else (
                    f"the composed std is {record.std_m:.4g} m (over the bound) or an input axis "
                    "it depends on is not constrained"
                ),
                None if observable else "unobservable",
                GNSS_LIDAR_RIGID_TRANSLATION_FLOOR_M if rigid else None,
            )
        )
    return EstimatorRun(
        estimator=composed.method,
        artifacts=(EvidenceArtifact("composed_lever_arm", composed, composed.policy_status, None),),
        solved=True,
        policy_status=composed.policy_status,
        policy_reasons=tuple(composed.policy_reasons),
        estimates=tuple(estimates),
        compared=invert_transform(ctx.candidate),
        deskew="none" if rigid else None,
        notes=(
            f"composed from this check's gnss-lidar and imu-lidar evidence (LiDAR {lidar}); "
            "its std assumes independent inputs",
            "lever arm = antenna position in the IMU frame (translation of T_imu_gnss); "
            "rotation axes are not judged",
        ),
    )


# --------------------------------------------------------------- camera-lidar
#
# camera-lidar aligns image edges with LiDAR depth discontinuities (Levinson and Thrun's
# objective, pooled over frames; see calibrex.evaluation.camera_lidar_edge). The search
# starts at the candidate, so the estimate depends on it and the cache key includes it.
# Only the rotation is estimated: parallax resolves translation too weakly on every
# recording tried, and the artifact says so.

CAMERA_LIDAR_TRANSLATION_REASON = (
    "translation is not estimated: the edge objective sees it only through parallax, and on "
    "the recordings evaluated its estimate differed from the reference by up to 11 cm; a "
    "checkerboard recording with --board measures it"
)


# An INS twist is the best velocity source, wheel odometry the least (it slips and may
# report the rear axle's motion only); an IMU gives rotation alone and comes last.
_MOTION_KIND_RANK = {"ins": 0, "unknown": 1, "wheel": 2}


def camera_lidar_motion_source(
    ctx: PairContext, lidar_frame: str
) -> tuple[str, str, FloatArray] | None:
    """The velocity topic that moves LiDAR points to the image time, if the bag has one.

    Returns ``(topic, message type, T_body_lidar)`` for the best odometry or twist topic
    (rotation and translation), else an IMU (rotation only), whose frame is connected to
    the LiDAR in the candidate tree; ``None`` when there is none or motion is turned off.
    """

    from calibrex.evaluation.camera_lidar_motion import IMU_TYPE, ODOMETRY_TYPE, TWIST_TYPES

    tree = ctx.controls.frame_tree
    if tree is None or ctx.controls.camera_lidar_motion == "none":
        return None

    def connected(record: CheckTopicRecord, types: frozenset[str]) -> bool:
        return (
            ctx.topic_types.get(record.topic) in types
            and record.mapped_frame is not None
            and tree.connected(record.mapped_frame, lidar_frame)
        )

    velocity_types = frozenset({ODOMETRY_TYPE, *TWIST_TYPES})
    velocity = sorted(
        (record for record in ctx.topics if connected(record, velocity_types)),
        key=lambda record: (
            _MOTION_KIND_RANK.get(record.odometry_kind or "unknown", 1),
            record.role != "odometry",
            record.topic,
        ),
    )
    gyro = sorted(
        (record for record in ctx.topics if connected(record, frozenset({IMU_TYPE}))),
        key=lambda record: record.topic,
    )
    for record in (*velocity, *gyro):
        assert record.mapped_frame is not None
        relation = tree.lookup(record.mapped_frame, lidar_frame)
        if relation is not None:
            return (
                record.topic,
                ctx.topic_types[record.topic],
                transform_matrix(relation.translation_m, relation.rotation_quat_xyzw),
            )
    return None


def camera_lidar_axis_estimates(
    artifact: CameraLidarEdgeArtifact, candidate: FloatArray
) -> list[AxisEstimate]:
    """The per-axis estimates a camera-lidar edge-alignment artifact gives the verdict."""

    solved = artifact.transform is not None
    estimate = (
        transform_matrix(artifact.transform.translation_m, artifact.transform.rotation_quat_xyzw)
        if artifact.transform is not None
        else candidate
    )
    errors = rotation_errors_deg(candidate[:3, :3], estimate[:3, :3])
    by_name = {record.name: record for record in artifact.dofs}
    names: tuple[CheckAxisName, ...] = ("roll", "pitch", "yaw", "x", "y", "z")
    estimates: list[AxisEstimate] = []
    for index, name in enumerate(names):
        record = by_name[name]
        rotation = index < 3
        unit: Literal["deg", "m"] = "deg" if rotation else "m"
        error = (
            errors[index] if rotation else float(candidate[index - 3, 3] - estimate[index - 3, 3])
        )
        control = record.known_bad_control
        if record.status == "estimated":
            estimates.append(AxisEstimate(name, unit, error, record.std_reported, True))
            continue
        code: Literal[
            "unobservable",
            "control_not_detected",
            "no_estimate",
            "start_disagreement",
            "edge_disagreement",
        ] = "unobservable"
        disagreement = (artifact.start_disagreement_deg or {}).get(name)
        edge_disagreement = (artifact.edge_disagreement_deg or {}).get(name)
        if not solved:
            reason, code = "the estimator produced no estimate", "no_estimate"
        elif disagreement is not None:
            bound = artifact.options.get("start_agreement_deg")
            reason = (
                f"optima from different search starts differ on this axis by up to "
                f"{disagreement:.3g} deg (above {bound:g} deg), so the data support no single "
                "value; the candidate may be off on this axis"
            )
            code = "start_disagreement"
        elif edge_disagreement is not None:
            bound = artifact.options.get("edge_agreement_deg")
            reason = (
                "a fit from the cross-beam depth edges alone (object tops and undersides) "
                + (
                    "gave no estimate"
                    if edge_disagreement >= 180.0
                    else f"differs on this axis by {edge_disagreement:.3g} deg"
                )
                + (f" (above {bound:g} deg)" if isinstance(bound, (int, float)) else "")
                + ", so one kind of edge alone may hold this optimum"
            )
            code = "edge_disagreement"
        elif not rotation:
            reason = CAMERA_LIDAR_TRANSLATION_REASON
        elif control is not None and not control.detected:
            reason = (
                f"the estimator's known-bad control on this axis ({control.amount:g} deg) was "
                f"not detected on held-out frames (t = {control.min_t_statistic or 0.0:.1f}), "
                "so the estimate is not trusted as a yardstick"
            )
            code = "control_not_detected"
        else:
            bound = ", at the search bound" if record.at_search_bound else ""
            reason = (
                f"not constrained by the data (reported std {record.std_reported:.4g} deg{bound})"
            )
        estimates.append(AxisEstimate(name, unit, error, record.std_reported, False, reason, code))
    return estimates


def run_camera_lidar(ctx: PairContext) -> EstimatorRun:
    """``T_camera_lidar`` rotation by aligning LiDAR depth edges with image edges."""

    if ctx.controls.board is not None:
        return run_camera_lidar_board(ctx)
    from calibrex.core.camera_lidar_edge import load_camera_lidar_edge
    from calibrex.evaluation.camera_lidar_edge import (
        CameraLidarRunInputs,
        EdgeAlignmentOptions,
        EdgeCamera,
        run_ros2_camera_lidar_edge,
    )
    from calibrex.evaluation.camera_lidar_motion import read_lidar_motion

    image_topic = require_image_topic(ctx, ctx.sensor_topics.get("camera", ()))
    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    camera_frame, lidar_frame = ctx.pair.frames[0], ctx.pair.frames[1]
    model, intrinsics_source, _key = resolve_camera_intrinsics(ctx, image_topic, camera_frame)
    distortion = model.distortion_model
    if distortion == "atan":  # resolve_camera_intrinsics refuses it for this pair
        raise CheckSkipError("unsupported_sensor", "camera-lidar cannot project the atan model")
    camera = EdgeCamera(model.fx, model.fy, model.cx, model.cy, distortion, tuple(model.distortion))
    point_time = detect_point_time(ctx.bag, lidar_topic)
    candidate = ctx.candidate  # T_camera_lidar
    options = EdgeAlignmentOptions(
        max_seconds=ctx.controls.max_duration_s,
        start_scan_min_control_t=ctx.controls.camera_lidar_start_scan_min_control_t,
        start_agreement_deg=ctx.controls.camera_lidar_start_agreement_deg,
        cross_beam_edges=ctx.controls.camera_lidar_edge_agreement_deg is not None,
        edge_agreement_deg=ctx.controls.camera_lidar_edge_agreement_deg,
    )
    motion_source = camera_lidar_motion_source(ctx, lidar_frame)
    motions: list[Any] = []

    def lidar_motion() -> Any:
        if motion_source is None:
            return None
        if not motions:
            motions.append(read_lidar_motion(ctx.bag, *motion_source))
        return motions[0]

    ctx.controls.progress(
        f"camera-lidar: {image_topic} + {lidar_topic} (intrinsics: {intrinsics_source})"
    )
    command = ("calibrex", "check", str(ctx.bag), "camera-lidar", image_topic, lidar_topic)
    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "camera_lidar_edge",
        {
            "image_topic": image_topic,
            "lidar_topic": lidar_topic,
            "camera": camera,
            "point_time": point_time,
            "candidate": [round(float(v), 9) for v in candidate.ravel()],
            "options": options,
            "motion": None
            if motion_source is None
            else {
                "topic": motion_source[0],
                "type": motion_source[1],
                "t_body_lidar": [round(float(v), 9) for v in motion_source[2].ravel()],
            },
            **image_decoder_key(ctx, image_topic),
        },
        loader=load_camera_lidar_edge,
        compute=lambda: run_ros2_camera_lidar_edge(
            ctx.bag,
            CameraLidarRunInputs(
                image_topic=image_topic,
                lidar_topic=lidar_topic,
                camera=camera,
                candidate=candidate,
                point_time=point_time,
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                parent_frame=camera_frame,
                child_frame=lidar_frame,
                reference="deployed candidate calibration (T_camera_lidar)",
                command=command,
                input_sha256=_digest_or_topic(ctx, image_topic, lidar_topic),
                input_digest_scope=(
                    "bag digest (metadata.yaml in full; storage files by name, size and first "
                    "64 MiB)"
                ),
                motion=lidar_motion(),
            ),
            options,
            **(
                {"preparation_cache": ctx.controls.edge_preparation_cache}
                if ctx.controls.edge_preparation_cache is not None
                else {}
            ),
        ),
        rebase=lambda hit: hit,
    )
    solved = artifact.transform is not None
    estimates = camera_lidar_axis_estimates(artifact, candidate)
    samples = artifact.samples
    notes = [
        f"intrinsics: {intrinsics_source}",
        f"{samples.frames} frame(s), {samples.edge_points} LiDAR edge points; the camera frame "
        "must be the optical frame (z forward)",
    ]
    motion = artifact.motion_compensation
    if motion is not None:
        moved = (
            f"median {motion.median_rotation_deg:.2f} deg"
            + (
                f", {motion.median_translation_m:.3f} m"
                if motion.median_translation_m is not None
                else ""
            )
            if motion.median_rotation_deg is not None
            else "no frame had a motion sample nearby"
        )
        notes.append(
            f"LiDAR points moved to the image time with {motion.source_topic} "
            f"({'rotation and translation' if motion.kind == 'twist' else 'gyro, rotation only'}"
            f"; {moved})"
        )
    elif ctx.controls.camera_lidar_motion == "none":
        notes.append("scans used as recorded (--camera-lidar-motion none)")
    else:
        notes.append(
            "scans used as recorded: no odometry, twist or IMU topic is connected to the LiDAR "
            "in the frame tree"
        )
    if artifact.objective is not None:
        notes.append(
            f"edge-alignment objective {artifact.objective.start:.4f} at the candidate, "
            f"{artifact.objective.estimate:.4f} at the estimate"
        )
    images: tuple[OverlayImage, ...] = ()
    if ctx.controls.camera_lidar_overlay:
        ctx.controls.progress("camera-lidar: drawing the overlay images")
        try:
            images, overlay_note = _camera_lidar_overlays(
                ctx,
                (image_topic, lidar_topic),
                camera,
                candidate,
                point_time,
                options,
                lidar_motion,
                artifact,
            )
        except Exception as exc:  # an illustration must never fail the pair
            overlay_note = f"overlay not drawn: {type(exc).__name__}: {exc}"
        notes.append(overlay_note)
    return EstimatorRun(
        estimator=f"{artifact.method} (camera-lidar)",
        artifacts=(
            EvidenceArtifact(
                "edge_alignment",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=candidate,
        notes=tuple(notes),
        images=images,
    )


BOARD_AXIS_PERMUTATION = np.array(
    [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)
"""``T_camera_lidar`` of a LiDAR (x forward, y left, z up) looking where the optical frame does."""


def run_camera_lidar_board(ctx: PairContext) -> EstimatorRun:
    """``T_camera_lidar``, all six axes, from a checkerboard held still at several poses."""

    from calibrex import __version__
    from calibrex.core.board_camera_lidar import load_board_camera_lidar
    from calibrex.core.provenance import git_commit
    from calibrex.evaluation.board_camera_lidar import Checkerboard, calibrate_board
    from calibrex.evaluation.board_camera_lidar_bag import (
        BoardCaptureOptions,
        board_artifact,
        read_board_poses,
    )

    assert ctx.controls.board is not None
    board = Checkerboard.parse(ctx.controls.board)
    image_topic = require_image_topic(ctx, ctx.sensor_topics.get("camera", ()))
    lidar_topic = _require_lidar_topic(ctx, ctx.sensor_topics.get("lidar", ()))
    camera_frame, lidar_frame = ctx.pair.frames[0], ctx.pair.frames[1]
    model, intrinsics_source, _key = resolve_camera_intrinsics(ctx, image_topic, camera_frame)
    tree = ctx.controls.frame_tree
    from_tree = tree is not None and tree.connected(camera_frame, lidar_frame)
    start = np.asarray(ctx.candidate if from_tree else BOARD_AXIS_PERMUTATION, dtype=np.float64)
    options = BoardCaptureOptions(max_seconds=ctx.controls.max_duration_s)
    camera: dict[str, object] = {
        "fx": model.fx,
        "fy": model.fy,
        "cx": model.cx,
        "cy": model.cy,
        "distortion_model": model.distortion_model,
        "distortion": list(model.distortion),
    }
    command = (
        "calibrex",
        "check",
        str(ctx.bag),
        "--pairs",
        "camera-lidar",
        "--board",
        ctx.controls.board,
    )
    ctx.controls.progress(
        f"camera-lidar (board {ctx.controls.board}): {image_topic} + {lidar_topic} "
        f"(intrinsics: {intrinsics_source})"
    )

    def compute() -> Any:
        capture = read_board_poses(
            ctx.bag, image_topic, lidar_topic, board, model, options, progress=ctx.controls.progress
        )
        result = calibrate_board(capture.poses, board, start)
        return board_artifact(
            result,
            board,
            start,
            camera_frame=camera_frame,
            lidar_frame=lidar_frame,
            poses=capture.poses,
            capture=capture,
            camera=camera,
            options={**options.__dict__, "start": "frame tree" if from_tree else "lidar axes"},
            provenance={
                "generator": "calibrex.check (board camera-lidar)",
                "generator_version": __version__,
                "git_commit": git_commit(),
                "command": list(command),
                "image_topic": image_topic,
                "lidar_topic": lidar_topic,
                "intrinsics_source": intrinsics_source,
                "input_sha256": _digest_or_topic(ctx, image_topic, lidar_topic),
            },
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "board_camera_lidar",
        {
            "image_topic": image_topic,
            "lidar_topic": lidar_topic,
            "board": ctx.controls.board,
            "camera": camera,
            "start": [round(float(v), 9) for v in start.ravel()],
            "options": options.__dict__,
            **image_decoder_key(ctx, image_topic),
        },
        loader=load_board_camera_lidar,
        compute=compute,
        rebase=lambda hit: hit,
    )
    solved = artifact.transform is not None
    estimate = (
        transform_matrix(artifact.transform.translation_m, artifact.transform.rotation_quat_xyzw)
        if artifact.transform is not None
        else start
    )
    errors = rotation_errors_deg(start[:3, :3], estimate[:3, :3])
    by_name = {axis.name: axis for axis in artifact.axes}
    estimates: list[AxisEstimate] = []
    names: tuple[CheckAxisName, ...] = ("roll", "pitch", "yaw", "x", "y", "z")
    for index, name in enumerate(names):
        unit: Literal["deg", "m"] = "deg" if index < 3 else "m"
        error = errors[index] if index < 3 else float(start[index - 3, 3] - estimate[index - 3, 3])
        axis = by_name.get(name)
        if axis is None:
            estimates.append(
                AxisEstimate(
                    name,
                    unit,
                    0.0,
                    math.inf,
                    False,
                    "the estimator produced no estimate: " + "; ".join(artifact.policy_reasons),
                    "no_estimate",
                )
            )
            continue
        std = axis.std if axis.std is not None else math.inf
        estimates.append(
            AxisEstimate(
                name,
                unit,
                error,
                std,
                axis.observed,
                None if axis.observed else axis.reason,
                None if axis.observed else "unobservable",
            )
        )
    used = sum(1 for pose in artifact.poses if pose.used)
    notes = [
        f"intrinsics: {intrinsics_source}",
        f"board {ctx.controls.board}: {used} of {len(artifact.poses)} still pose(s) used "
        f"({artifact.images_with_board or 0} of {artifact.images_searched or 0} searched "
        "image(s) showed the board); the camera frame must be the optical frame (z forward)",
        "started from the frame tree's camera-lidar transform (the candidate or --tf prior)"
        if from_tree
        else "started from the LiDAR axes x forward, y left, z up (no --tf prior connects the "
        "frames); unobserved translation keeps the start's value",
    ]
    return EstimatorRun(
        estimator=f"{artifact.method} (camera-lidar)",
        artifacts=(
            EvidenceArtifact(
                "board_planes",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=start,
        notes=tuple(notes),
    )


def _camera_lidar_overlays(
    ctx: PairContext,
    topics: tuple[str, str],
    camera: Any,
    candidate: FloatArray,
    point_time: Any,
    options: Any,
    motion: Callable[[], Any],
    artifact: Any,
) -> tuple[tuple[OverlayImage, ...], str]:
    """The first synchronized scan drawn on its image under the candidate and the estimate.

    The scan is paired and moved to the image time exactly as the estimator does it.
    """

    from calibrex.data.ros2_camera_lidar import load_camera_lidar_frames
    from calibrex.evaluation.camera_lidar_edge import visible_time_rule
    from calibrex.evaluation.camera_lidar_motion import move_frames_to_image_time
    from calibrex.visualization.camera_lidar_check_overlay import (
        encode_overlay,
        neighbour_scans,
        overlay_rgb,
        register_neighbours,
    )

    image_topic, lidar_topic = topics
    frames = load_camera_lidar_frames(
        ctx.bag,
        image_topic,
        lidar_topic,
        spacing_s=options.effective_spacing_s,
        max_frames=1,
        max_seconds=options.max_seconds,
        max_gap_s=options.max_gap_s,
        point_time=point_time,
        reference_time=visible_time_rule(camera, candidate) if point_time is not None else None,
    )
    if not frames:
        return (), "overlay not drawn: no image within the pairing gap of a scan"
    drawn = frames[0]
    points, used = register_neighbours(
        drawn.points, neighbour_scans(ctx.bag, lidar_topic, drawn.time_s)
    )
    if used:
        # Registered neighbours sit in the drawn scan's frame; they are moved with it.
        offsets = drawn.point_time_offsets_s
        frames = [
            replace(
                drawn,
                points=points.astype(np.float32),
                point_time_offsets_s=None
                if offsets is None
                else np.concatenate([offsets, np.zeros(len(points) - len(offsets))]),
            )
        ]
    moving = motion()
    if moving is not None:
        frames, _summary = move_frames_to_image_time(frames, moving)
    frame = frames[0]
    images = [
        encode_overlay(
            "overlay_candidate", overlay_rgb(frame.image, frame.points, camera, candidate)
        )
    ]
    if artifact.transform is not None:
        estimate = transform_matrix(
            artifact.transform.translation_m, artifact.transform.rotation_quat_xyzw
        )
        images.append(
            encode_overlay(
                "overlay_estimate", overlay_rgb(frame.image, frame.points, camera, estimate)
            )
        )
    scans = f" with {used} neighbouring scan(s) registered to it" if used else ""
    return tuple(images), (
        f"overlay: the scan at {frame.time_s:.2f} s{scans} ({len(frame.points)} points) drawn "
        "on its image under the candidate" + (" and the estimate" if len(images) > 1 else "")
    )


def run_camera_camera(ctx: PairContext) -> EstimatorRun:
    """A stereo pair's ``T_first_second`` rotation from its rectified row offsets."""

    from calibrex.core.provenance import git_commit
    from calibrex.core.stereo_rotation import StereoRotationProvenance, load_stereo_rotation
    from calibrex.evaluation.camera_lidar_motion import IMU_TYPE, read_lidar_motion
    from calibrex.evaluation.stereo_rotation import (
        StereoRotationOptions,
        StereoTiming,
        estimate_stereo_rotation,
        read_stereo_frames,
        shared_view_fraction,
        stereo_camera,
    )

    topics: list[str] = []
    for key in ("first", "second"):
        topics.append(require_image_topic(ctx, ctx.sensor_topics.get(key, ())))
    left_topic, right_topic = topics
    left_frame, right_frame = ctx.pair.frames[0], ctx.pair.frames[1]
    left_model, left_source, _ = resolve_camera_intrinsics(ctx, left_topic, left_frame)
    right_model, right_source, _ = resolve_camera_intrinsics(ctx, right_topic, right_frame)
    ctx.controls.progress(f"camera-camera: {left_topic} + {right_topic}")
    candidate = ctx.candidate  # T_first_second
    options = StereoRotationOptions(max_seconds=ctx.controls.max_duration_s)
    command = ["calibrex", "check", str(ctx.bag), "camera-camera", left_topic, right_topic]
    gyro = _camera_gyro(ctx, left_frame)

    def compute() -> Any:
        motion = (
            read_lidar_motion(ctx.bag, gyro[0], IMU_TYPE, gyro[1]) if gyro is not None else None
        )
        tolerance = options.max_unsynchronised_gap_s if motion is not None else options.max_gap_s
        frames = read_stereo_frames(ctx.bag, left_topic, right_topic, options, max_gap_s=tolerance)
        pairs = frames.pairs
        timing = None
        if motion is not None and gyro is not None and pairs:
            sampled = [motion.velocity_at(float(time)) for time in frames.left_times_s]
            covered = [index for index, rate in enumerate(sampled) if rate is not None]
            rates = [rate[0] for rate in sampled if rate is not None]
            pairs = [pairs[index] for index in covered]
            timing = StereoTiming(
                gaps_s=(frames.right_times_s - frames.left_times_s)[covered],
                rates_rad_s=np.asarray(rates, dtype=np.float64).reshape(-1, 3),
                source=f"gyro {gyro[0]}",
            )
        if not pairs:
            raise CheckSkipError(
                "missing_topic",
                f"no image of {left_topic} and {right_topic} within "
                f"{tolerance * 1e3:g} ms of each other"
                + (" with the gyro's rate at the time" if motion is not None else ""),
            )
        left_height, left_width = pairs[0][0].shape
        right_height, right_width = pairs[0][1].shape
        left_camera = stereo_camera(left_model, left_width, left_height)
        right_camera = stereo_camera(right_model, right_width, right_height)
        shared = shared_view_fraction(left_camera, right_camera, candidate)
        if shared < options.min_shared_view:
            raise CheckSkipError(
                "no_shared_view",
                f"under the candidate the cameras share {shared:.0%} of the first one's view "
                f"(at 10 m), less than {options.min_shared_view:.0%}: not a stereo pair",
            )
        return estimate_stereo_rotation(
            pairs,
            left_camera,
            right_camera,
            candidate,
            provenance=StereoRotationProvenance(
                generator="calibrex.check.estimators.run_camera_camera",
                generator_version="0.1",
                git_commit=git_commit(),
                command=command,
                left_topic=left_topic,
                right_topic=right_topic,
                left_frame=left_frame,
                right_frame=right_frame,
                intrinsics_source=f"{left_source}; {right_source}",
                bag_sha256=ctx.controls.bag_sha256 or None,
            ),
            options=options,
            timing=timing,
        )

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "stereo_rotation",
        {
            "left_topic": left_topic,
            "right_topic": right_topic,
            "left_camera": left_model,
            "right_camera": right_model,
            "candidate": [round(float(v), 9) for v in candidate.ravel()],
            "gyro": None
            if gyro is None
            else {"topic": gyro[0], "t_imu_camera": [round(float(v), 9) for v in gyro[1].ravel()]},
            "options": options,
            **image_decoder_key(ctx, left_topic),
            **image_decoder_key(ctx, right_topic),
        },
        loader=load_stereo_rotation,
        compute=compute,
        rebase=lambda hit: hit,
    )
    by_name = {axis.name: axis for axis in artifact.axes}
    estimates: list[AxisEstimate] = []
    for name in ("roll", "pitch", "yaw"):
        axis = by_name.get(name)
        if axis is None:
            estimates.append(
                AxisEstimate(
                    name, "deg", 0.0, 0.0, False, "; ".join(artifact.policy_reasons), "no_estimate"
                )
            )
            continue
        response = axis.control_response
        control_missed = response is None or not (
            options.min_response <= response <= options.max_response
        )
        estimates.append(
            AxisEstimate(
                name,
                "deg",
                axis.candidate_error_deg,
                axis.std_deg,
                axis.observable,
                None if axis.observable else axis.reason,
                None
                if axis.observable
                else "control_not_detected"
                if control_missed
                else "unobservable",
            )
        )
    return EstimatorRun(
        estimator=artifact.method,
        artifacts=(
            EvidenceArtifact(
                "rotation",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=artifact.policy_status != "inconclusive",
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=candidate,
        time_offset=CheckTimeOffset(
            estimate_s=artifact.time_offset_s,
            std_s=artifact.time_offset_std_s,
            status=artifact.time_offset_status or "unobservable",
        )
        if artifact.time_offset_s is not None
        else None,
        notes=(
            f"intrinsics: {left_source}; {right_source}",
            "rotation only: the translation between the cameras is not judged",
            f"timing: {artifact.timing_source}, the cameras' clock offset fitted"
            if artifact.timing_source
            else "timing: no gyro connected to the cameras, so the pairs must be synchronised",
        ),
    )


def _camera_gyro(ctx: PairContext, camera_frame: str) -> tuple[str, FloatArray] | None:
    """An IMU topic connected to the camera in the candidate tree, and ``T_imu_camera``."""

    tree = ctx.controls.frame_tree
    if tree is None:
        return None
    for record in sorted(ctx.topics, key=lambda item: item.topic):
        if record.role != "imu" or record.mapped_frame is None:
            continue
        if ctx.topic_types.get(record.topic) != "sensor_msgs/msg/Imu":
            continue
        relation = tree.lookup(record.mapped_frame, camera_frame)
        if relation is not None:
            return record.topic, transform_matrix(
                relation.translation_m, relation.rotation_quat_xyzw
            )
    return None


def run_radar_imu(ctx: PairContext) -> EstimatorRun:
    """``T_radar_imu`` rotation from the radar's Doppler ego velocity against the IMU."""

    from calibrex.core.imu_lidar_rotation import load_imu_lidar_rotation
    from calibrex.data.imu_read_end import imu_read_end_s
    from calibrex.data.ros2_camera_imu import load_ros2_imu
    from calibrex.evaluation.imu_lidar_rotation import rebase_rotation_reference
    from calibrex.evaluation.radar_imu_rotation import RadarImuOptions, run_radar_imu_rotation

    radar_topics = ctx.sensor_topics.get("radar", ())
    imu_topics = ctx.sensor_topics.get("imu", ())
    if not radar_topics or not imu_topics:
        raise CheckSkipError("missing_topic", "the pair needs a radar topic and an IMU topic")
    radar_topic, imu_topic = radar_topics[0], imu_topics[0]
    ctx.controls.progress(f"radar-imu: {radar_topic} + {imu_topic}")
    unit = assumed_acceleration_unit(ctx.controls.acceleration_unit)
    try:
        imu = load_ros2_imu(
            ctx.bag,
            imu_topic,
            acceleration_unit=unit,
            read_end_s=imu_read_end_s(ctx.bag, radar_topic, ctx.controls.max_duration_s),
        )
    except ValueError as exc:
        raise CheckInconclusiveError("estimator_failed", str(exc)) from exc
    unit_note: str | None = None
    if ctx.controls.acceleration_unit == "auto":
        unit, unit_note = detected_acceleration_unit(imu, imu_topic)
    else:
        unit_problem = acceleration_unit_problem(imu, unit, imu_topic)
        if unit_problem is not None:
            raise CheckInconclusiveError("estimator_failed", unit_problem)
    candidate = ctx.candidate  # T_radar_imu
    options = RadarImuOptions()
    command = ["calibrex", "check", str(ctx.bag), "radar-imu", radar_topic, imu_topic]

    def compute() -> Any:
        try:
            return run_radar_imu_rotation(
                ctx.bag,
                radar_topic=radar_topic,
                imu_topic=imu_topic,
                dataset_family=DATASET_FAMILY,
                dataset_license=DATASET_LICENSE,
                acceleration_unit=unit,
                reference_rotation=candidate[:3, :3],
                reference="deployed candidate calibration (T_radar_imu)",
                options=options,
                max_seconds=ctx.controls.max_duration_s,
                command=command,
            )
        except ValueError as exc:
            raise CheckInconclusiveError("estimator_failed", str(exc)) from exc

    artifact, cached = cached_artifact(
        ctx.controls.cache,
        ctx.controls.bag_sha256,
        "radar_imu_rotation",
        {
            "radar_topic": radar_topic,
            "imu_topic": imu_topic,
            "acceleration_unit": unit,
            "max_seconds": ctx.controls.max_duration_s,
            "options": options,
        },
        loader=load_imu_lidar_rotation,
        compute=compute,
        rebase=lambda hit: rebase_rotation_reference(hit, candidate[:3, :3]),
    )
    solved = artifact.rotation_quat_xyzw is not None and artifact.solver_status == "converged"
    if artifact.rotation_quat_xyzw is not None:
        estimates = rotation_axis_estimates(
            artifact.dofs, candidate[:3, :3], _pose_rotation(artifact)
        )
    else:
        estimates = [
            _unestimated(item)
            for item in rotation_axis_estimates(artifact.dofs, candidate[:3, :3], candidate[:3, :3])
        ]
    lever = artifact.options.get("lever_arm_m")
    notes = [f"Doppler field: {artifact.options.get('doppler_field')}"]
    if unit_note is not None:
        notes.append(unit_note)
    if lever is not None:
        notes.append(
            "lever arm fitted as a nuisance (not judged): "
            + ", ".join(f"{value:+.3f}" for value in lever)
            + " m in the IMU frame"
        )
    notes.append(
        f"gyro bias from the {artifact.options.get('gyro_bias_source')}, refined by the fit"
    )
    return EstimatorRun(
        estimator=f"{artifact.method} (radar)",
        artifacts=(
            EvidenceArtifact(
                "rotation",
                artifact,
                artifact.policy_status,
                cached if ctx.controls.cache is not None else None,
            ),
        ),
        solved=solved,
        policy_status=artifact.policy_status,
        policy_reasons=tuple(artifact.policy_reasons),
        estimates=tuple(estimates),
        compared=candidate,
        time_offset=time_offset_of(
            artifact.dofs, artifact.time_offset_s, options.max_time_offset_s
        ),
        notes=tuple(notes),
    )


ESTIMATORS: dict[str, Adapter] = {
    "imu-lidar": run_imu_lidar,
    "gnss-lidar": run_gnss_lidar,
    "gnss-imu": run_gnss_imu,
    "lidar-lidar": run_lidar_lidar,
    "camera-imu": run_camera_imu,
    "camera-focal": run_camera_focal,
    "camera-lidar": run_camera_lidar,
    "camera-camera": run_camera_camera,
    "lidar-vehicle": run_lidar_vehicle,
    "imu-vehicle": run_imu_vehicle,
    "ins-lidar": run_ins_lidar,
    "lidar-wheel_odometry": run_lidar_wheel,
    "radar-imu": run_radar_imu,
}
WIRED_CHECK_PAIRS: frozenset[str] = frozenset(ESTIMATORS)
