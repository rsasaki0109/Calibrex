"""Targetless camera-IMU rotation, clock offset, and gyro bias from ROS 2 bags.

Camera rotations come from tracked image features (see
:mod:`calibrex.evaluation.visual_rotation`), so no calibration target is
needed.  They are aligned with the gyro by the same held-out evidence as the
IMU-LiDAR rotation: every third window held out, a block jackknife, and 1 deg
and 10 ms known-bad controls that held-out windows must detect.

The result is a ``slac.imu_lidar_rotation/v0.1`` artifact with
``sensor_modality: camera``; its "lidar" frame is the camera frame, so the
rotation is that of ``T_cam_imu`` and the clock offset follows
``t_imu = t_cam + dt``, the conventions of Kalibr's ``T_cam_imu`` and
``timeshift_cam_imu``.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from calibrex import __version__
from calibrex.core.exceptions import DatasetError
from calibrex.core.imu_lidar_rotation import (
    ImuLidarRotationArtifact,
    ImuLidarRotationProvenance,
    ImuLidarWindowSummary,
)
from calibrex.core.provenance import git_commit
from calibrex.data.external_camera import ExternalCameraSource, iter_external_gray
from calibrex.data.imu_read_end import imu_read_end_s
from calibrex.data.livox_ros2 import ImuSamples, bag_input_digest
from calibrex.data.ros2_camera_imu import image_header, iter_gray_images, load_ros2_imu
from calibrex.data.rosbag2 import iter_messages, require_cdr_connection
from calibrex.evaluation.clock_alignment import (
    ClockAlignment,
    ClockAlignmentOptions,
    align_camera_clock,
)
from calibrex.evaluation.clock_offset_scan import scan_gyro_offset
from calibrex.evaluation.imu_lidar_rotation import (
    ImuLidarRunOptions,
    evaluate_imu_lidar_rotation,
    rotation_artifact_from_evaluation,
)
from calibrex.evaluation.visual_rotation import (
    CameraModel,
    CameraRotationTrack,
    VisualRotationOptions,
    track_camera_rotations,
)
from calibrex.solvers.gnss_lever_arm_solver import OdometryWindow
from calibrex.solvers.imu_lidar_rotation_solver import GyroSeries, RotationOptions

FloatArray: TypeAlias = NDArray[np.float64]
CAMERA_LIMITATIONS: tuple[str, ...] = (
    "Camera rotations come from tracked features: essential-matrix fits, or "
    "pure-rotation fits for small-baseline pairs, whose parallax bias grows with "
    "near scenes.",
    "The artifact calls the camera frame 'lidar': the rotation is that of T_cam_imu.",
    "The reference, when given, is a target-based calibration (for example Kalibr); "
    "it is a comparison, not ground truth.",
)


# Camera-specific evidence settings (see docs/benchmarks/hilti_camera_imu.md).
# 0.3 deg: image-tracked rotations carry a per-window scale scatter of 1-8 %
# (median 2 %) that the window jackknife turns into 0.08-0.30 deg on the Hilti
# development recordings, so the 0.1 deg IMU-LiDAR bound marks a well-behaved
# camera unobservable.  1.0 deg: a window must turn by ten times the 0.1 deg
# resolution we ask of the fit to constrain it; the near-static windows seen
# turn by under 0.2 deg, the smallest moving one by 2.5 deg.
CAMERA_OBSERVABLE_ROTATION_STD_DEG: float = 0.3
CAMERA_MIN_WINDOW_ROTATION_DEG: float = 1.0
# Half a window. With whole windows the std jumped from recording to recording and was too
# small where it came out low: error over std 1.4 to 1.8 on TUM-VI pieces of 30 to 120 s.
CAMERA_JACKKNIFE_BLOCK_S: float = 5.0


def default_camera_evaluation_options() -> ImuLidarRunOptions:
    """Return the evaluation options that camera-IMU uses by default."""

    return ImuLidarRunOptions(
        min_window_rotation_deg=CAMERA_MIN_WINDOW_ROTATION_DEG,
        jackknife_block_s=CAMERA_JACKKNIFE_BLOCK_S,
        jackknife_pooled_rotation=True,
        solver=RotationOptions(observable_rotation_std_deg=CAMERA_OBSERVABLE_ROTATION_STD_DEG),
    )


TRACKING_RATE_HZ = 10.0
"""Images are tracked at about this rate: every 4th frame of the 40 Hz Hilti cameras."""
RATE_PROBE_FRAMES = 41
MIN_WINDOWS = 3
"""Camera windows needed for a solve and its held-out check."""


def camera_frame_interval_s(bag: str | Path, image_topic: str) -> float | None:
    """Median interval between the first image header stamps of a topic.

    ``None`` when the topic cannot be read here; the tracking that follows reports why.
    """

    stamps: list[int] = []
    try:
        for connection, timestamp_ns, payload in iter_messages(bag, topics={image_topic}):
            require_cdr_connection(connection)
            stamps.append(
                image_header(connection.message_type, image_topic, timestamp_ns, payload)[0]
            )
            if len(stamps) >= RATE_PROBE_FRAMES:
                break
    except (DatasetError, OSError, ValueError):
        return None
    steps = np.diff(np.asarray(sorted(stamps), dtype=np.float64)) * 1.0e-9
    steps = steps[steps > 0.0]
    return float(np.median(steps)) if len(steps) else None


def tracking_stride(frame_interval_s: float | None) -> int:
    """Every how many images to track so they are about ``1 / TRACKING_RATE_HZ`` apart.

    A 40 Hz camera keeps its stride of 4; a 10 Hz camera is tracked image by image.
    """

    if frame_interval_s is None or frame_interval_s <= 0.0:
        return CameraImuRunOptions.frame_stride
    return max(1, round(1.0 / (frame_interval_s * TRACKING_RATE_HZ)))


@dataclass(frozen=True)
class CameraImuRunOptions:
    """Frame stride and the tracking and evaluation settings."""

    frame_stride: int = 4
    max_seconds: float | None = None
    visual: VisualRotationOptions = field(default_factory=VisualRotationOptions)
    evaluation: ImuLidarRunOptions = field(default_factory=default_camera_evaluation_options)


def camera_rotation_windows(
    bags: Sequence[str | Path],
    image_topic: str,
    camera: CameraModel,
    options: CameraImuRunOptions,
) -> tuple[list[OdometryWindow], list[CameraRotationTrack]]:
    """Track every bag separately and pool their windows."""

    windows: list[OdometryWindow] = []
    tracks = []
    for bag in bags:
        track = track_camera_rotations(
            iter_gray_images(
                bag, image_topic, stride=options.frame_stride, max_seconds=options.max_seconds
            ),
            camera,
            options.visual,
        )
        tracks.append(track)
        for window in track.windows(options.visual):
            windows.append(
                OdometryWindow(
                    f"{Path(bag).name}/{window.window_id}",
                    len(tracks) * 100_000 + window.block,
                    window.times_s,
                    window.poses,
                )
            )
    return windows, tracks


def run_ros2_camera_imu_rotation(
    bags: Sequence[str | Path],
    *,
    image_topic: str,
    imu_topic: str,
    camera: CameraModel,
    dataset_family: str,
    dataset_license: str,
    acceleration_unit: Literal["mps2", "g"] = "mps2",
    reference_rotation: FloatArray | None = None,
    reference: str | None = None,
    options: CameraImuRunOptions | None = None,
    command: list[str] | None = None,
) -> ImuLidarRotationArtifact:
    """Calibrate one camera against the IMU over one or more bags of one rig."""

    opts = options or CameraImuRunOptions()
    if not bags:
        raise ValueError("at least one bag is required")
    samples = [
        load_ros2_imu(
            bag,
            imu_topic,
            acceleration_unit=acceleration_unit,
            read_end_s=imu_read_end_s(bag, image_topic, opts.max_seconds),
        )
        for bag in bags
    ]
    times = np.concatenate([sample.times_s for sample in samples])
    order = np.argsort(times, kind="stable")
    keep = np.r_[True, np.diff(times[order]) > 0.0]
    imu = ImuSamples(
        times_s=times[order][keep],
        gyro_rps=np.concatenate([sample.gyro_rps for sample in samples])[order][keep],
        accel_mps2=np.concatenate([sample.accel_mps2 for sample in samples])[order][keep],
    )
    windows, tracks = camera_rotation_windows(bags, image_topic, camera, opts)
    digest, scope = bag_input_digest(bags)
    return _camera_imu_artifact(
        imu,
        windows,
        tracks,
        [Path(bag).name for bag in bags],
        options=opts,
        reference_rotation=reference_rotation,
        reference=reference,
        command=command,
        dataset_family=dataset_family,
        dataset_license=dataset_license,
        stream_profile=f"ros2-image:{image_topic}+imu:{imu_topic}",
        input_sha256=hashlib.sha256(digest.encode("ascii")).hexdigest(),
        input_digest_scope=scope,
    )


def _camera_imu_artifact(
    imu: ImuSamples,
    windows: list[OdometryWindow],
    tracks: Sequence[CameraRotationTrack],
    sequence_ids: list[str],
    *,
    options: CameraImuRunOptions,
    reference_rotation: FloatArray | None,
    reference: str | None,
    command: list[str] | None,
    dataset_family: str,
    dataset_license: str,
    stream_profile: str,
    input_sha256: str,
    input_digest_scope: str,
    extra: dict[str, object] | None = None,
) -> ImuLidarRotationArtifact:
    opts = options
    if len(windows) < MIN_WINDOWS:
        raise ValueError(
            f"camera tracking produced {len(windows)} windows of "
            f"{opts.visual.window_duration_s:g} s; at least {MIN_WINDOWS} are needed"
        )
    gyro = GyroSeries(imu.times_s, imu.gyro_rps)
    scan = (
        scan_gyro_offset(gyro, windows, opts.evaluation.solver)
        if opts.evaluation.scan_clock_offset
        else None
    )
    evaluation = evaluate_imu_lidar_rotation(
        gyro,
        windows,
        opts.evaluation,
        reference_rotation=reference_rotation,
        search_centre_s=0.0 if scan is None else scan.centre_s,
    )
    frames = sum(len(track.times_s) for track in tracks)
    return rotation_artifact_from_evaluation(
        evaluation,
        opts.evaluation,
        windows=ImuLidarWindowSummary(
            scans_read=frames,
            odometry_segments=sum(track.stats.segments for track in tracks),
            unreliable_registrations=sum(track.stats.failed for track in tracks),
            windows=len(windows),
            rate_intervals=evaluation.interval_count,
            imu_samples=len(imu.times_s),
        ),
        provenance=ImuLidarRotationProvenance(
            generator=__name__,
            generator_version=__version__,
            git_commit=git_commit(),
            command=command or [],
            dataset_family=dataset_family,
            sequence_ids=sequence_ids,
            stream_profile=stream_profile,
            input_sha256=input_sha256,
            input_digest_scope=input_digest_scope,
            dataset_license=dataset_license,
        ),
        reference=reference,
        extra_options={
            "frame_stride": opts.frame_stride,
            "visual_rotation": [
                {
                    "bag": name,
                    "pairs": track.stats.pairs,
                    "essential": track.stats.essential,
                    "pure_rotation": track.stats.pure_rotation,
                    "failed": track.stats.failed,
                }
                for name, track in zip(sequence_ids, tracks, strict=True)
            ],
            "jackknife_block_s": opts.evaluation.jackknife_block_s,
            "jackknife_pooled_rotation": opts.evaluation.jackknife_pooled_rotation,
            "min_window_rotation_deg": opts.evaluation.min_window_rotation_deg,
            "static_windows_excluded": evaluation.static_windows_excluded,
            "static_windows_excluded_reason": (
                f"accumulated window rotation below {opts.evaluation.min_window_rotation_deg:g} "
                "deg: near-static windows carry no rotation information"
            ),
            "essential_inlier_fraction": opts.visual.essential_inlier_fraction,
            "max_features": opts.visual.max_features,
            **(extra or {}),
        },
        limitations=list(CAMERA_LIMITATIONS),
        sensor_modality="camera",
        offset_scan=None if scan is None else scan.against(evaluation.result.rotation),
    )


def run_external_camera_imu_rotation(
    bag: str | Path,
    *,
    source: ExternalCameraSource,
    imu_topic: str,
    camera: CameraModel,
    dataset_family: str,
    dataset_license: str,
    acceleration_unit: Literal["mps2", "g"] = "mps2",
    reference_rotation: FloatArray | None = None,
    reference: str | None = None,
    options: CameraImuRunOptions | None = None,
    clock: ClockAlignmentOptions | None = None,
    command: list[str] | None = None,
) -> tuple[ImuLidarRotationArtifact, ClockAlignment]:
    """Calibrate a camera recorded outside ``bag`` (images or a video) against its IMU.

    The camera is tracked in its own clock. Unless the source gives the clock offset,
    :func:`~calibrex.evaluation.clock_alignment.align_camera_clock` finds it from the
    rotation speeds, and the tracked times are moved onto the IMU clock before the usual
    evaluation, which then fits the remaining fine offset. An offset the search cannot
    tell apart from another raises ``ValueError``: no estimate is better than one made at
    the wrong time.
    """

    opts = options or CameraImuRunOptions()
    imu = load_ros2_imu(bag, imu_topic, acceleration_unit=acceleration_unit)
    track = track_camera_rotations(
        iter_external_gray(source, stride=opts.frame_stride, max_seconds=opts.max_seconds),
        camera,
        opts.visual,
    )
    if source.clock_offset_s is not None:
        alignment = ClockAlignment(
            source.clock_offset_s, float("nan"), float("nan"), 0.0, True,
            f"camera clock + {source.clock_offset_s:.3f} s = IMU clock (given)",
        )  # fmt: skip
    else:
        alignment = align_camera_clock(
            track.times_s, track.orientations, track.segment, imu.times_s, imu.gyro_rps, clock
        )
    if not alignment.accepted or alignment.offset_s is None:
        raise ValueError(f"cannot place the camera on the IMU clock: {alignment.reason}")
    shifted = dataclasses.replace(track, times_s=track.times_s + alignment.offset_s)
    windows = [
        OdometryWindow(f"{source.name}/{w.window_id}", 100_000 + w.block, w.times_s, w.poses)
        for w in shifted.windows(opts.visual)
    ]
    digest, scope = bag_input_digest([bag])
    combined = hashlib.sha256(f"{digest}|{source.digest()}".encode("ascii")).hexdigest()
    artifact = _camera_imu_artifact(
        imu,
        windows,
        [shifted],
        [f"{source.path.name}"],
        options=opts,
        reference_rotation=reference_rotation,
        reference=reference,
        command=command,
        dataset_family=dataset_family,
        dataset_license=dataset_license,
        stream_profile=f"external-{source.kind}:{source.path.name}+imu:{imu_topic}",
        input_sha256=combined,
        input_digest_scope=f"{scope}; camera {source.kind}: frame names, sizes and times",
        extra={
            "camera_clock_offset_s": alignment.offset_s,
            "camera_clock_alignment": alignment.reason,
        },
    )
    return artifact, alignment
