"""Build the ``calibrex check`` artifact for one bag (Phase A: plan only)."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import re
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from calibrex import __version__
from calibrex.check import estimators
from calibrex.check.attribution import build_rotation_attribution, observations_from_run
from calibrex.check.cache import EstimatorCache
from calibrex.check.closure import (
    ClosureEdge,
    build_closure_report,
    closure_floor_verdict,
    edge_from_estimates,
    shared_inputs_of,
)
from calibrex.check.estimators import (
    CheckInconclusiveError,
    CheckSkipError,
    EstimatorRun,
    PairContext,
    RunControls,
    transform_matrix,
)
from calibrex.check.frame_tree import StaticFrameTree, normalize_frame_id
from calibrex.check.hints import format_next_steps, plainly_absent
from calibrex.check.intrinsics_override import IntrinsicsOverride
from calibrex.check.motion_summary import (
    ADVICE_MARK,
    read_gyro,
    recording_motion_note,
    rotation_axis_advice,
    rotation_rates_dps,
)
from calibrex.check.plan_skips import note_skips
from calibrex.check.planner import ALL_WIRED_PAIRS, PAIR_SLOTS, plan_pairs, slot_of
from calibrex.check.progress import CheckProgress, as_progress, paint_verdict
from calibrex.check.roles import (
    classify_topics,
    flag_unreadable_pointclouds,
    map_topics_to_frames,
    mark_radar_pointclouds,
    read_header_frames,
)
from calibrex.check.run_estimates import format_run_estimates
from calibrex.check.tf_sources import (
    LoadedSource,
    camchain_entries,
    load_bag_tf_static,
    load_tf_file,
    merge_hints,
    merge_sources,
    sha256_file,
)
from calibrex.check.verdict import (
    RIGID_SCAN_ROTATION_FLOOR_DEG,
    AxisEstimate,
    VerdictOptions,
    judge_focal,
    judge_pair,
    worst_verdict,
)
from calibrex.core.calibration_check import (
    CalibrationCheckArtifact,
    CheckAxisJudgement,
    CheckBagInput,
    CheckCandidateSource,
    CheckClosureReport,
    CheckEvidenceRef,
    CheckFocalComponent,
    CheckFrameEdge,
    CheckFrameTree,
    CheckOptions,
    CheckPairRecord,
    CheckProvenance,
    CheckRotationAttribution,
    CheckTimeOffset,
    CheckTopicRecord,
    CheckTransform,
    OdometryKind,
    partial_pass_count,
    summarize_pairs,
)
from calibrex.core.camera_lidar_edge import DEFAULT_MIN_CONTROL_T
from calibrex.core.exceptions import DatasetError
from calibrex.core.progress import progress_sink
from calibrex.core.provenance import git_commit
from calibrex.core.query_threads import query_threads
from calibrex.data.acceleration_unit import (
    UNIT_NOTE,
    AccelerationUnitOption,
    assumed_acceleration_unit,
)
from calibrex.data.external_camera import IMAGE_TYPE as EXTERNAL_IMAGE_TYPE
from calibrex.data.external_camera import ExternalCameraSource, external_sources_by_topic
from calibrex.data.livox_ros2 import ScanStore
from calibrex.data.rosbag2 import list_rosbag2_connections, resolve_storage
from calibrex.evaluation.edge_preparation_cache import EdgePreparationCache

INVERTED_CONVENTION_PAIRS = frozenset(
    {
        "imu-lidar",
        "lidar-vehicle",
        "imu-vehicle",
        "lidar-wheel_odometry",
        "gnss-lidar",
        "gnss-imu",
    }
)
"""Pairs whose estimator reports ``T_second_first`` (the sensor's pose in the parent frame)."""
BAG_DIGEST_PREFIX_BYTES = 64 * 1024 * 1024
_DIGEST_CHUNK_BYTES = 8 * 1024 * 1024
BAG_DIGEST_SCOPE = "metadata.yaml in full; each storage file by name, size and first 64 MiB"


def bag_input_digest(bag: str | Path) -> tuple[str, str, str | None]:
    """Digest a bag without reading a tens-of-gigabyte database in full.

    Returns ``(sha256, scope, storage_identifier)``. Follows the precedent of
    the other bag-based artifacts: metadata in full, each storage file by name,
    size and its first 64 MiB.
    """

    bag_path = Path(bag)
    storage_file, storage_id = resolve_storage(bag_path)
    digest = hashlib.sha256()
    if bag_path.is_dir():
        metadata = bag_path / "metadata.yaml"
        if metadata.is_file():
            digest.update(b"metadata.yaml")
            digest.update(metadata.read_bytes())
        files = sorted(
            [*bag_path.glob("*.db3"), *bag_path.glob("*.mcap")], key=lambda item: item.name
        )
        if storage_file not in files:
            files.append(storage_file)
    else:
        files = [storage_file]
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(str(file.stat().st_size).encode("ascii"))
        with file.open("rb") as stream:
            remaining = BAG_DIGEST_PREFIX_BYTES
            while remaining > 0:  # chunked: a browser (WORKERFS) must not hold 64 MiB at once
                chunk = stream.read(min(remaining, _DIGEST_CHUNK_BYTES))
                if not chunk:
                    break
                digest.update(chunk)
                remaining -= len(chunk)
    return digest.hexdigest(), BAG_DIGEST_SCOPE, storage_id


def parse_frame_map(items: Sequence[str]) -> dict[str, str]:
    """Parse repeated ``TOPIC=FRAME`` overrides."""

    overrides: dict[str, str] = {}
    for item in items:
        topic, separator, frame = item.partition("=")
        if not separator or not topic.strip() or not frame.strip():
            msg = f"--frame-map expects TOPIC=FRAME, got {item!r}"
            raise DatasetError(msg)
        overrides[topic.strip()] = normalize_frame_id(frame)
    return overrides


def _source_record(source: LoadedSource, bag: Path) -> CheckCandidateSource:
    path = str(source.path) if source.path is not None else str(bag)
    return CheckCandidateSource(
        kind=source.kind,
        path=path,
        sha256=source.sha256,
        frame_count=len(source.edges),
        notes=list(source.notes),
    )


def _tree_record(tree: StaticFrameTree, overrides: list[str]) -> CheckFrameTree:
    return CheckFrameTree(
        roots=tree.roots,
        frames=tree.frames,
        edges=[
            CheckFrameEdge(
                transform=CheckTransform(
                    parent_frame=edge.parent,
                    child_frame=edge.child,
                    translation_m=list(edge.transform.translation_m),
                    rotation_quat_xyzw=list(edge.transform.rotation_quat_xyzw),
                ),
                source=edge.source,
            )
            for edge in tree.edges
        ],
        overrides=overrides,
    )


@dataclass(frozen=True)
class CheckRunOptions:
    """Verdict thresholds and runtime controls for a full (non-plan) run."""

    verdict: VerdictOptions = field(default_factory=VerdictOptions)
    pairs: tuple[str, ...] | None = None
    max_duration_s: float | None = None
    gnss_max_duration_s: float | None = None
    """Seconds analysed by gnss-lidar (so by gnss-imu's GNSS input); ``None``: max_duration_s."""
    camera: str | None = None
    imu_lidar_translation: bool = True
    acceleration_unit: AccelerationUnitOption = "auto"
    """auto = told from each IMU's gravity; the pair's notes name a unit other than m/s^2."""
    imu_lidar_deskew: Literal["auto", "gyro", "none"] = "auto"
    """imu-lidar deskew: auto = per-point time when the cloud has it, rigid scans otherwise."""
    rigid_scan_rotation_floor_deg: float = RIGID_SCAN_ROTATION_FLOOR_DEG
    lidar_lidar_deskew: Literal["auto", "constant_velocity", "none", "both"] = "auto"
    """lidar-lidar: auto = per-point time when the reference cloud has it, rigid scans otherwise;
    both = also correct the sweeps of the map and the target scans (needs both clouds' times)."""
    gnss_lidar_deskew: Literal["auto", "constant_velocity", "none"] = "auto"
    """gnss-lidar: auto = per-point time when the cloud has it, rigid scans otherwise."""
    camera_lidar_motion: Literal["auto", "none"] = "auto"
    """camera-lidar: auto = move points to the image time with a velocity topic when one is
    connected to the LiDAR, scans as recorded otherwise."""
    evidence_dir: Path | None = None
    base_dir: Path | None = None
    cache_dir: Path | None = None
    """Estimator cache directory; ``None`` disables the cache (the CLI defaults to the user dir)."""
    scan_memory_mb: int = 2048
    """Memory for reusing decoded LiDAR scans across passes; 0 re-reads the bag every pass."""
    query_threads: int | None = None
    """Threads of the LiDAR estimators' nearest-neighbour queries: 0 uses every available
    CPU, ``None`` leaves the process setting (one thread unless set). The estimates do not
    depend on it."""
    camera_lidar_start_scan_min_control_t: float | None = None
    """Extra held-out control margin for adopting camera-LiDAR fits from distant starts."""
    camera_lidar_start_agreement_deg: float | None = None
    """Experimental: withhold and warn on camera-LiDAR axes where search starts disagree."""
    camera_lidar_edge_agreement_deg: float | None = None
    """Experimental: add cross-beam depth edges and withhold camera-LiDAR axes where a fit
    from them alone disagrees by more than this (deg)."""
    camera_lidar_lidar_agreement_deg: float | None = None
    """Experimental: withhold a camera-lidar axis that does not pass unless a fit of the same
    camera to another LiDAR of the bag also deviates from its candidate by more than this
    (deg), in the same direction."""
    camera_lidar_overlay: bool = False
    """Write camera-lidar overlay images to the evidence directory (``check --html``)."""
    board: str | None = None
    external_cameras: tuple[ExternalCameraSource, ...] = ()
    """Cameras outside the bag (``--camera-source NAME=PATH``): image folders or videos."""
    intrinsics: tuple[IntrinsicsOverride, ...] = ()
    """Camera intrinsics by image topic (``--intrinsics [TOPIC=]CAMCHAIN[:camN]``)."""
    """camera-lidar from a checkerboard held still at several poses (``COLUMNSxROWSxSQUARE_M``,
    inner corners and square size) instead of targetless edge alignment."""
    edge_preparation_cache: EdgePreparationCache | None = field(
        default=None, repr=False, compare=False
    )
    """Caller-owned preprocessing reuse; candidate checks and evidence are rerun."""
    finished_label: Callable[[EstimatorRun], str] | None = field(
        default=None, repr=False, compare=False
    )
    """The word the progress report shows for a finished pair (``calibrex estimate`` reports
    estimated / partial / failed); ``None`` shows the check verdict."""

    def __post_init__(self) -> None:
        margin = self.camera_lidar_start_scan_min_control_t
        if margin is not None and not (math.isfinite(margin) and margin >= DEFAULT_MIN_CONTROL_T):
            raise ValueError(
                "camera_lidar_start_scan_min_control_t must be finite and at least "
                f"{DEFAULT_MIN_CONTROL_T:g}"
            )
        agreement = self.camera_lidar_start_agreement_deg
        if agreement is not None and not (math.isfinite(agreement) and agreement > 0.0):
            raise ValueError("camera_lidar_start_agreement_deg must be finite and positive")
        edge = self.camera_lidar_edge_agreement_deg
        if edge is not None and not (math.isfinite(edge) and edge > 0.0):
            raise ValueError("camera_lidar_edge_agreement_deg must be finite and positive")
        lidar = self.camera_lidar_lidar_agreement_deg
        if lidar is not None and not (math.isfinite(lidar) and lidar > 0.0):
            raise ValueError("camera_lidar_lidar_agreement_deg must be finite and positive")


def classify_bag_topics(
    bag: Path,
    connections: Sequence[Any],
    topic_kinds: Mapping[str, OdometryKind] | None,
) -> tuple[list[CheckTopicRecord], dict[str, str | None]]:
    """Classify the bag's topics and read their header frame ids (before frame mapping)."""

    candidates = classify_topics(connections, topic_kinds)
    unknown_topics = sorted(
        topic
        for topic in (topic_kinds or {})
        if not any(
            record.topic == topic and record.role in {"odometry", "twist"} for record in candidates
        )
    )
    if unknown_topics:
        msg = "--topic-kind: not an odometry or twist topic of the bag: " + ", ".join(
            unknown_topics
        )
        raise DatasetError(msg)
    candidates = mark_radar_pointclouds(bag, flag_unreadable_pointclouds(bag, candidates))
    return candidates, read_header_frames(bag, candidates)


def _external_camera_frame(name: str, sources: Sequence[LoadedSource]) -> str:
    """The frame of camera ``name``: its camchain frame when a camchain names it, else ``name``."""

    for source in sources:
        if source.path is None or source.kind not in {"kalibr_camchain", "rtk_slam_calib"}:
            continue
        for key, frame, _entry in camchain_entries(source.path):
            if name in {key, frame}:
                return frame
    return name


def _quiet(_message: str) -> None:
    return None


def build_calibration_check(
    bag: str | Path,
    *,
    tf_files: Sequence[str | Path] = (),
    vehicle_frame: str | None = None,
    frame_overrides: Mapping[str, str] | None = None,
    topic_kinds: Mapping[str, OdometryKind] | None = None,
    command: Sequence[str] | None = None,
    wired_pairs: frozenset[str] = ALL_WIRED_PAIRS,
    run: CheckRunOptions | None = None,
    progress: Callable[[str], None] | CheckProgress = _quiet,
    on_pair_result: Callable[[CheckPairRecord, EstimatorRun | None], None] | None = None,
) -> CalibrationCheckArtifact:
    """Read candidate extrinsics, classify topics and plan the pair checks.

    With ``run`` the native estimator of every wired, selected pair is executed
    and the candidate is judged against it (see :mod:`calibrex.check.verdict`);
    without it the result is a plan (every runnable pair ``planned``).
    ``on_pair_result`` observes completed pairs and their native estimate, when
    available; browser workers use it to transport the inputs of rig closure.
    """

    bag_path = Path(bag)
    input_sha256, scope, storage_id = bag_input_digest(bag_path)
    connections = list_rosbag2_connections(bag_path, check_data=False)

    sources: list[LoadedSource] = []
    bag_source = load_bag_tf_static(bag_path)
    if bag_source is not None:
        sources.append(bag_source)
    file_sources = [load_tf_file(path) for path in tf_files]
    sources.extend(file_sources)
    tree, overrides = merge_sources(bag_source, file_sources)
    hints = merge_hints(file_sources)

    candidates, header_frames = classify_bag_topics(bag_path, connections, topic_kinds)
    externals = run.external_cameras if run is not None else ()
    for source in externals:
        frame = _external_camera_frame(source.name, file_sources)
        candidates.append(
            CheckTopicRecord(
                topic=source.topic,
                message_type=EXTERNAL_IMAGE_TYPE,
                role="camera",
                header_frame_id=frame,
                notes=[f"camera outside the bag ({source.kind}): {source.path}"],
            )
        )
        header_frames[source.topic] = frame
    topics: list[CheckTopicRecord] = map_topics_to_frames(
        candidates, header_frames, tree, hints, frame_overrides
    )
    vehicle = normalize_frame_id(vehicle_frame) if vehicle_frame else None
    planner_pairs = wired_pairs if run is None else estimators.WIRED_CHECK_PAIRS
    pairs = plan_pairs(topics, tree, vehicle_frame=vehicle, wired_pairs=planner_pairs)

    notes = [f"{len(connections) - len(topics)} bag topic(s) without a sensor role are not listed"]
    options_record: CheckOptions | None = None
    evidence_dir_record: str | None = None
    overall: str | None = None
    closures: CheckClosureReport | None = None
    attribution: CheckRotationAttribution | None = None
    if run is None:
        notes.insert(0, "plan only; no pair solver was run")
        pairs = note_skips(bag_path, pairs, lambda pair: _sensor_topics(pair, topics))
    else:
        topic_types = {connection.topic: connection.message_type for connection, _ in connections}
        topic_types.update({source.topic: EXTERNAL_IMAGE_TYPE for source in externals})
        base_dir = run.base_dir or Path.cwd()
        evidence_dir = run.evidence_dir or base_dir / "calibrex_check_evidence"
        pairs, run_memo = _run_pairs(
            pairs,
            run,
            bag=bag_path,
            topics=topics,
            topic_types=topic_types,
            sources=sources,
            evidence_dir=evidence_dir,
            base_dir=base_dir,
            progress=as_progress(progress),
            bag_sha256=input_sha256,
            frame_tree=tree,
            on_pair_result=on_pair_result,
        )
        closure_edges = _closure_edges(pairs, run_memo)
        closures = build_closure_report(pairs, closure_edges, run.verdict)
        attribution = build_rotation_attribution(
            observations_from_run(pairs, closure_edges), run.verdict
        )
        overall = (
            worst_verdict([*(pair.status for pair in pairs), closure_floor_verdict(closures) or ""])
            or "inconclusive"
        )
        options_record = CheckOptions(
            sigma_k=run.verdict.sigma_k,
            rotation_floor_deg=run.verdict.rotation_floor_deg,
            translation_floor_m=run.verdict.translation_floor_m,
            detection_probe_deg=run.verdict.detection_probe_deg,
            focal_scale_floor=run.verdict.focal_scale_floor,
            max_duration_s=run.max_duration_s,
            gnss_max_duration_s=run.gnss_max_duration_s,
            pairs=list(run.pairs) if run.pairs is not None else None,
            camera=run.camera,
            imu_lidar_translation=run.imu_lidar_translation,
            acceleration_unit=assumed_acceleration_unit(run.acceleration_unit),
            imu_lidar_deskew=run.imu_lidar_deskew,
            rigid_scan_rotation_floor_deg=run.rigid_scan_rotation_floor_deg,
            lidar_lidar_deskew=run.lidar_lidar_deskew,
            gnss_lidar_deskew=run.gnss_lidar_deskew,
            camera_lidar_motion=run.camera_lidar_motion,
            camera_lidar_start_scan_min_control_t=run.camera_lidar_start_scan_min_control_t,
            camera_lidar_start_agreement_deg=run.camera_lidar_start_agreement_deg,
            camera_lidar_edge_agreement_deg=run.camera_lidar_edge_agreement_deg,
            camera_lidar_lidar_agreement_deg=run.camera_lidar_lidar_agreement_deg,
            board=run.board,
            topic_kinds=dict(topic_kinds or {}),
        )
        evidence_dir_record = _relative(evidence_dir, base_dir)
        notes.insert(
            0,
            "full run: each wired pair's native estimator was run and the candidate judged "
            "against it (tolerance = max(sigma_k * std, floor); pass within 1x, fail beyond 2x)",
        )
        if run.gnss_max_duration_s is not None:
            notes.append(
                f"gnss-lidar analysed the first {run.gnss_max_duration_s:g} s "
                "(--gnss-max-duration-s)"
            )
        if run.max_duration_s is not None:
            notes.append(
                f"only the first {run.max_duration_s:g} s of the sensor streams were analysed"
            )
    return CalibrationCheckArtifact(
        plan_only=run is None,
        bag=CheckBagInput(
            path=str(bag_path),
            storage_identifier=storage_id,
            topic_count=len(connections),
            input_sha256=input_sha256,
            input_digest_scope=scope,
        ),
        vehicle_frame=vehicle,
        candidate_sources=[_source_record(source, bag_path) for source in sources],
        topics=topics,
        frame_tree=_tree_record(tree, overrides),
        pairs=pairs,
        summary=summarize_pairs(pairs),
        overall_verdict=overall,
        options=options_record,
        closures=closures,
        rotation_attribution=attribution,
        evidence_dir=evidence_dir_record,
        provenance=CheckProvenance(
            generator="calibrex check",
            generator_version=__version__,
            git_commit=git_commit(),
            command=list(command or []),
            input_sha256=input_sha256,
            input_digest_scope=scope,
            created_at=datetime.now(timezone.utc).isoformat(),
            notes=notes,
        ),
    )


def _relative(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "x"


def _sensor_topics(
    pair: CheckPairRecord, topics: Sequence[CheckTopicRecord]
) -> dict[str, tuple[str, ...]]:
    """Topics of each pair sensor: keyed ``first``/``second`` and by role (when distinct)."""

    slots = PAIR_SLOTS[pair.pair]

    def of(frame: str, slot: str) -> tuple[str, ...]:
        matched = [
            record for record in topics if record.mapped_frame == frame and slot_of(record) == slot
        ]
        # PointCloud2 before other LiDAR formats, then the busiest topic first.
        matched.sort(
            key=lambda r: (
                (r.message_type != estimators.POINTCLOUD2_TYPE, -(r.message_count or 0))
                if slot == "lidar"
                else (False, -(r.message_count or 0))
            )
        )
        return tuple(record.topic for record in matched)

    result: dict[str, tuple[str, ...]] = {}
    for index, key in enumerate(("first", "second")):
        if index < len(pair.frames):
            result[key] = of(pair.frames[index], slots[index])
    if slots[0] != slots[1]:
        result[slots[0]] = result.get("first", ())
        result[slots[1]] = result.get("second", ())
    return result


def _run_pairs(
    plan: Sequence[CheckPairRecord],
    run: CheckRunOptions,
    *,
    bag: Path,
    topics: Sequence[CheckTopicRecord],
    topic_types: Mapping[str, str],
    sources: Sequence[LoadedSource],
    evidence_dir: Path,
    base_dir: Path,
    progress: CheckProgress,
    bag_sha256: str = "",
    frame_tree: StaticFrameTree | None = None,
    on_pair_result: Callable[[CheckPairRecord, EstimatorRun | None], None] | None = None,
) -> tuple[list[CheckPairRecord], dict[tuple[object, ...], Any]]:
    selected = set(run.pairs) if run.pairs is not None else None
    controls = RunControls(
        max_duration_s=run.max_duration_s,
        gnss_max_duration_s=run.gnss_max_duration_s,
        camera=run.camera,
        imu_lidar_translation=run.imu_lidar_translation,
        acceleration_unit=run.acceleration_unit,
        imu_lidar_deskew=run.imu_lidar_deskew,
        rigid_scan_rotation_floor_deg=run.rigid_scan_rotation_floor_deg,
        lidar_lidar_deskew=run.lidar_lidar_deskew,
        gnss_lidar_deskew=run.gnss_lidar_deskew,
        camera_lidar_motion=run.camera_lidar_motion,
        camera_lidar_start_scan_min_control_t=run.camera_lidar_start_scan_min_control_t,
        camera_lidar_start_agreement_deg=run.camera_lidar_start_agreement_deg,
        camera_lidar_edge_agreement_deg=run.camera_lidar_edge_agreement_deg,
        camera_lidar_overlay=run.camera_lidar_overlay,
        board=run.board,
        external_cameras=external_sources_by_topic(run.external_cameras),
        intrinsics=run.intrinsics,
        frame_tree=frame_tree,
        progress=progress,
        cache=EstimatorCache(run.cache_dir) if run.cache_dir is not None else None,
        bag_sha256=bag_sha256,
        scan_store=ScanStore(run.scan_memory_mb << 20) if run.scan_memory_mb > 0 else None,
        edge_preparation_cache=run.edge_preparation_cache,
    )
    results: list[CheckPairRecord] = []
    to_run = sum(1 for record in plan if _will_run(record, run, topics))
    progress.run_started(to_run)
    started_pairs = 0
    for record in plan:
        if record.status == "skipped" and record.reason_code == "method_not_wired":
            if record.pair in estimators.WIRED_CHECK_PAIRS:
                record = record.model_copy(
                    update={
                        "reason_code": "not_selected",
                        "reason": f"{record.pair} was not selected by --pairs",
                    }
                )
            results.append(record)
            continue
        if record.status != "planned":
            results.append(record)
            continue
        if selected is not None and record.pair not in selected:
            results.append(
                _skipped(record, "not_selected", f"{record.pair} was not selected by --pairs")
            )
            continue
        sensor_topics = _sensor_topics(record, topics)
        if not _camera_selected(record, sensor_topics, run.camera):
            results.append(
                _skipped(
                    record, "not_selected", f"camera {run.camera} was not selected by --camera"
                )
            )
            continue
        started_pairs += 1
        with query_threads(run.query_threads):
            results.append(
                _run_one(
                    record,
                    run,
                    bag=bag,
                    topics=topics,
                    topic_types=topic_types,
                    sensor_topics=sensor_topics,
                    sources=sources,
                    controls=controls,
                    evidence_dir=evidence_dir,
                    base_dir=base_dir,
                    progress=progress,
                    position=(started_pairs, to_run),
                )
            )
        if on_pair_result is not None:
            on_pair_result(
                results[-1],
                controls.memo.get((estimators.PAIR_RUN_KEY, record.pair, tuple(record.frames))),
            )
    if run.camera_lidar_lidar_agreement_deg is not None:
        results = apply_lidar_agreement(
            results, controls.memo, run.verdict, run.camera_lidar_lidar_agreement_deg
        )
    progress.run_finished()
    return results, controls.memo


LIDAR_AGREEMENT_NOTE_NONE = (
    "--camera-lidar-lidar-agreement-deg: no other LiDAR fit of this camera was available, "
    "so no axis was confirmed or withheld"
)


def apply_lidar_agreement(
    results: Sequence[CheckPairRecord],
    memo: dict[tuple[object, ...], Any],
    options: VerdictOptions,
    limit_deg: float,
) -> list[CheckPairRecord]:
    """The opt-in second-LiDAR rule for camera-lidar, applied after every pair has run.

    A judged camera-lidar rotation axis that does not pass is withheld (unchecked, code
    ``lidar_disagreement``, no forced warning) unless the fit of the same camera to another
    LiDAR deviates from its own candidate by more than ``limit_deg`` on that axis, with the
    same sign, and reads within ``limit_deg`` of this fit. A real camera error moves the
    camera against every LiDAR alike, by the same amount; a false optimum of one LiDAR's
    edges in one scene does not. Passing axes stay as judged. The other fit's own judgement
    does not matter, only its raw estimate.
    """

    def key(record: CheckPairRecord) -> tuple[object, ...]:
        return (estimators.PAIR_RUN_KEY, record.pair, tuple(record.frames))

    fits = [
        record
        for record in results
        if record.pair == "camera-lidar"
        and record.status in ("pass", "warn", "fail", "inconclusive")
        and len(record.frames) == 2
        and isinstance(memo.get(key(record)), EstimatorRun)
    ]
    fit_ids = {id(record) for record in fits}
    updated = list(results)
    for index, record in enumerate(results):
        if id(record) not in fit_ids:
            continue
        outcome: EstimatorRun = memo[key(record)]
        others = [
            memo[key(other)]
            for other in fits
            if other is not record and other.frames[0] == record.frames[0]
        ]
        if not others:
            updated[index] = record.model_copy(
                update={"notes": [*record.notes, LIDAR_AGREEMENT_NOTE_NONE]}
            )
            continue
        if not outcome.solved or outcome.policy_status == "fail":
            continue
        status = {axis.name: axis.status for axis in judge_pair(outcome.estimates, options).axes}
        estimates: list[AxisEstimate] = []
        withheld: list[str] = []
        for item in outcome.estimates:
            if item.unit != "deg" or not item.estimated or status.get(item.name) in (None, "pass"):
                estimates.append(item)
                continue
            readings = [
                other_item.candidate_error
                for other in others
                if other.solved
                for other_item in other.estimates
                if other_item.name == item.name
            ]
            if any(
                abs(value) > limit_deg
                and np.sign(value) == np.sign(item.candidate_error)
                and abs(value - item.candidate_error) <= limit_deg
                for value in readings
            ):
                estimates.append(item)
                continue
            withheld.append(item.name)
            shown = ", ".join(f"{value:+.2g}" for value in readings) or "no estimate"
            estimates.append(
                dataclasses.replace(
                    item,
                    estimated=False,
                    unchecked_code="lidar_disagreement",
                    unchecked_reason=(
                        f"this axis deviates by {item.candidate_error:+.2g} deg, but the fit of "
                        f"the same camera to another LiDAR reads {shown} deg (not beyond "
                        f"{limit_deg:g} deg in the same direction and within {limit_deg:g} deg "
                        "of this fit), so one LiDAR's view of the scene may hold this optimum"
                    ),
                )
            )
        if not withheld:
            continue
        changed = dataclasses.replace(outcome, estimates=tuple(estimates))
        memo[key(record)] = changed
        judged = _judge(record, changed, options, record.runtime_s or 0.0)
        judged["notes"] = list(record.notes)
        updated[index] = CheckPairRecord.model_validate({**record.model_dump(), **judged})
    return updated


def _closure_edges(
    pairs: Sequence[CheckPairRecord], memo: Mapping[tuple[object, ...], Any]
) -> dict[tuple[str, tuple[str, ...]], ClosureEdge]:
    """The estimate of every pair that produced one, keyed for the closure graph."""

    edges: dict[tuple[str, tuple[str, ...]], ClosureEdge] = {}
    for record in pairs:
        outcome = memo.get((estimators.PAIR_RUN_KEY, record.pair, tuple(record.frames)))
        transform = record.compared_transform
        if outcome is None or transform is None or not outcome.solved:
            continue
        edges[(record.pair, tuple(record.frames))] = edge_from_estimates(
            record.pair,
            transform.parent_frame,
            transform.child_frame,
            outcome.compared,
            outcome.estimates,
            outcome.estimator,
            shared_inputs_of(record.pair, record.frames),
        )
    return edges


def _skipped(record: CheckPairRecord, code: str, reason: str) -> CheckPairRecord:
    return CheckPairRecord.model_validate(
        {
            **record.model_dump(),
            "status": "skipped",
            "reason_code": code,
            "reason": reason,
        }
    )


def _will_run(
    record: CheckPairRecord, run: CheckRunOptions, topics: Sequence[CheckTopicRecord]
) -> bool:
    """Whether :func:`_run_pairs` will start this pair's estimator."""

    if record.status != "planned":
        return False
    if run.pairs is not None and record.pair not in run.pairs:
        return False
    return _camera_selected(record, _sensor_topics(record, topics), run.camera)


CAMERA_PAIRS = frozenset({"camera-imu", "camera-focal", "camera-lidar", "camera-camera"})


def _camera_selected(
    record: CheckPairRecord, sensor_topics: Mapping[str, Sequence[str]], camera: str | None
) -> bool:
    """Whether ``--camera`` keeps a camera pair: one of its cameras is the selected one."""

    if camera is None or record.pair not in CAMERA_PAIRS:
        return True
    keys = ("first", "second") if record.pair == "camera-camera" else ("camera",)
    camera_topics = [topic for key in keys for topic in sensor_topics.get(key, ())]
    return camera in camera_topics or camera in record.frames


def _scan_total(
    record: CheckPairRecord,
    run: CheckRunOptions,
    topics: Sequence[CheckTopicRecord],
    sensor_topics: Mapping[str, tuple[str, ...]],
) -> int | None:
    """Messages one pass reads, for the progress ETA; unknown when a duration cap applies."""

    if run.max_duration_s is not None or run.gnss_max_duration_s is not None:
        return None
    for role in ("lidar", "camera"):
        named = sensor_topics.get(role, ())
        if named:
            counts = [item.message_count for item in topics if item.topic == named[0]]
            return counts[0] if counts and counts[0] else None
    return None


def _label(record: CheckPairRecord) -> str:
    return f"{record.pair} ({' / '.join(record.sensors)})"


_MOTION_NOTE_PAIRS = frozenset({"imu-lidar", "camera-imu"})


def _advise_unchecked_rotation(
    record: CheckPairRecord,
    outcome: EstimatorRun,
    judged: dict[str, Any],
    bag: Path,
    sensor_topics: Mapping[str, Sequence[str]],
    controls: RunControls,
) -> None:
    """Append what to record to the reason of each rotation axis the data left unjudged.

    The rates are the IMU's, turned into the frame the pair's errors are given in with the
    compared rotation; one extra pass over the IMU topic, only when an axis is unchecked.
    """

    unchecked = [
        axis
        for axis in judged.get("unchecked_axes") or []
        if axis["unit"] == "deg"
        and axis.get("reason_code") in {"unobservable", "control_not_detected"}
    ]
    imu_topics = sensor_topics.get("imu", ())
    if not unchecked or not imu_topics or record.pair not in _MOTION_NOTE_PAIRS:
        return
    gyro = read_gyro(bag, imu_topics[0], max_duration_s=controls.max_duration_s)
    if gyro is None:
        return
    rates = rotation_rates_dps(gyro[1], outcome.compared[:3, :3])
    frame = str(judged["compared_transform"]["parent_frame"])
    for axis in unchecked:
        advice = rotation_axis_advice(
            axis["name"],
            frame,
            rates,
            camera=record.pair == "camera-imu",
            duration_s=float(gyro[0][-1] - gyro[0][0]),
        )
        axis["reason"] = f"{axis['reason']}{ADVICE_MARK}{advice}"


def _run_one(
    record: CheckPairRecord,
    run: CheckRunOptions,
    *,
    bag: Path,
    topics: Sequence[CheckTopicRecord],
    topic_types: Mapping[str, str],
    sensor_topics: Mapping[str, tuple[str, ...]],
    sources: Sequence[LoadedSource],
    controls: RunControls,
    evidence_dir: Path,
    base_dir: Path,
    progress: CheckProgress,
    position: tuple[int, int] = (1, 1),
) -> CheckPairRecord:
    assert record.candidate_transform is not None
    candidate = transform_matrix(
        record.candidate_transform.translation_m, record.candidate_transform.rotation_quat_xyzw
    )
    context = PairContext(
        bag=bag,
        pair=record,
        topic_types=topic_types,
        sensor_topics=sensor_topics,
        candidate=candidate,
        sources=sources,
        controls=controls,
        topics=topics,
    )
    progress.pair_started(position[0], position[1], _label(record))
    progress.set_scan_total(_scan_total(record, run, topics, sensor_topics))
    started = time.monotonic()
    try:
        with progress_sink(progress.on_event):
            outcome = estimators.ESTIMATORS[record.pair](context)
    except CheckSkipError as exc:
        progress.pair_skipped(_label(record), exc.code, exc.reason)
        return _skipped(record, exc.code, exc.reason)
    except CheckInconclusiveError as exc:
        progress.pair_failed(_label(record), exc.reason)
        return CheckPairRecord.model_validate(
            {
                **record.model_dump(),
                "status": "inconclusive",
                "verdict": "inconclusive",
                "reason_code": exc.code,
                "reason": exc.reason,
                "runtime_s": time.monotonic() - started,
            }
        )
    except Exception as exc:  # one failing estimator must not lose the other pairs
        runtime = time.monotonic() - started
        progress.pair_failed(_label(record), f"{type(exc).__name__}: {exc}")
        return CheckPairRecord.model_validate(
            {
                **record.model_dump(),
                "status": "inconclusive",
                "verdict": "inconclusive",
                "reason_code": "estimator_error",
                "reason": f"the estimator raised {type(exc).__name__}: {exc}",
                "runtime_s": runtime,
            }
        )
    runtime = time.monotonic() - started
    controls.memo[(estimators.PAIR_RUN_KEY, record.pair, tuple(record.frames))] = outcome
    judged = _judge(record, outcome, run.verdict, runtime)
    if judged.get("reason_code") == "no_judgeable_axes" and record.pair in _MOTION_NOTE_PAIRS:
        imu_topics = sensor_topics.get("imu", ())
        note = (
            recording_motion_note(
                bag,
                imu_topics[0],
                max_duration_s=controls.max_duration_s,
                camera=record.pair == "camera-imu",
            )
            if imu_topics
            else None
        )
        if note:
            judged["reason"] = f"{judged['reason']}; {note}"
    _advise_unchecked_rotation(record, outcome, judged, bag, sensor_topics, controls)
    evidence = _write_evidence(record, outcome, evidence_dir, base_dir)
    update = {**judged, "evidence": [item.model_dump() for item in evidence]}
    if evidence:
        update["evidence_artifact"] = evidence[0].path
    if outcome.evidence_from_cache is not None:
        update["evidence_from_cache"] = outcome.evidence_from_cache
    shown = run.finished_label(outcome) if run.finished_label else str(update["status"])
    progress.pair_finished(_label(record), shown, runtime, outcome.evidence_from_cache)
    return CheckPairRecord.model_validate({**record.model_dump(), **update})


def _transform_fields(matrix: object, parent: str, child: str) -> CheckTransform:
    from scipy.spatial.transform import Rotation

    array = np.asarray(matrix, dtype=float)
    return CheckTransform(
        parent_frame=parent,
        child_frame=child,
        translation_m=[float(value) for value in array[:3, 3]],
        rotation_quat_xyzw=[
            float(value) for value in Rotation.from_matrix(array[:3, :3]).as_quat()
        ],
    )


def _judge(
    record: CheckPairRecord,
    outcome: EstimatorRun,
    options: VerdictOptions,
    runtime_s: float,
) -> dict[str, object]:
    if outcome.focal is not None:
        return _judge_focal(record, outcome, options, runtime_s)
    judgement = judge_pair(outcome.estimates, options)
    status: str = judgement.verdict
    reason_code: str | None = None
    reason: str | None = None
    if not outcome.solved:
        status = "inconclusive"
        reason_code = "estimator_failed"
        reason = "the estimator did not produce an estimate: " + "; ".join(outcome.policy_reasons)
    elif outcome.policy_status == "fail":
        status = "inconclusive"
        reason_code = "estimator_failed"
        reason = (
            "the estimator failed its own held-out check, so its estimate is not a "
            "reliable yardstick: " + "; ".join(outcome.policy_reasons)
        )
    elif not judgement.axes:
        reason_code = "no_judgeable_axes"
        reason = "no axis was constrained by the data: " + "; ".join(
            f"{item.name} ({item.reason})" for item in judgement.unchecked
        )
    parent, child = (
        (record.frames[1], record.frames[0])
        if record.pair in INVERTED_CONVENTION_PAIRS
        else (record.frames[0], record.frames[1])
    )
    return {
        "status": status,
        "verdict": status,
        "reason_code": reason_code,
        "reason": reason,
        "compared_transform": _transform_fields(outcome.compared, parent, child).model_dump(),
        "estimator": outcome.estimator,
        "estimator_policy_status": outcome.policy_status,
        "estimator_policy_reasons": list(outcome.policy_reasons),
        "axes": [axis.model_dump() for axis in judgement.axes],
        "unchecked_axes": [axis.model_dump() for axis in judgement.unchecked],
        "coverage": judgement.coverage,
        "time_offset": outcome.time_offset.model_dump() if outcome.time_offset else None,
        "runtime_s": runtime_s,
        "notes": list(outcome.notes),
        "deskew": outcome.deskew,
    }


def _judge_focal(
    record: CheckPairRecord,
    outcome: EstimatorRun,
    options: VerdictOptions,
    runtime_s: float,
) -> dict[str, object]:
    """Judge camera-focal: the focal scale record replaces the per-axis judgements."""

    assert outcome.focal is not None
    judgement = judge_focal(outcome.focal, options)
    status: str = judgement.verdict
    reason_code: str | None = None
    reason: str | None = None
    if outcome.policy_status == "fail":
        status = "inconclusive"
        reason_code = "estimator_failed"
        reason = (
            "the estimator failed its own held-out check, so its estimate is not a "
            "reliable yardstick: " + "; ".join(outcome.policy_reasons)
        )
    elif not judgement.record.components:
        reason_code = "no_judgeable_axes"
        reason = "no focal length was constrained by the data: " + "; ".join(
            f"{item.name} ({item.reason})" for item in judgement.record.unchecked
        )
    return {
        "status": status,
        "verdict": status,
        "reason_code": reason_code,
        "reason": reason,
        "compared_transform": None,
        "estimator": outcome.estimator,
        "estimator_policy_status": outcome.policy_status,
        "estimator_policy_reasons": list(outcome.policy_reasons),
        "axes": [],
        "unchecked_axes": [],
        "focal_scale": judgement.record.model_dump(),
        "coverage": judgement.coverage,
        "time_offset": None,
        "runtime_s": runtime_s,
        "notes": list(outcome.notes),
        "deskew": None,
    }


def _write_evidence(
    record: CheckPairRecord,
    outcome: EstimatorRun,
    evidence_dir: Path,
    base_dir: Path,
) -> list[CheckEvidenceRef]:
    refs: list[CheckEvidenceRef] = []
    stem = _safe_name(f"{record.pair}_{'_'.join(record.sensors)}")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for item in outcome.artifacts:
        suffix = "" if len(outcome.artifacts) == 1 else f"_{_safe_name(item.role)}"
        path = evidence_dir / f"{stem}{suffix}.yaml"
        item.artifact.save(path)
        refs.append(
            CheckEvidenceRef(
                path=_relative(path, base_dir),
                sha256=sha256_file(path),
                schema_version=str(item.artifact.schema_version),
                role=item.role,
                policy_status=item.policy_status,
                from_cache=item.from_cache,
            )
        )
    for image in outcome.images:
        path = evidence_dir / f"{stem}_{_safe_name(image.role)}{image.suffix}"
        path.write_bytes(image.data)
        refs.append(
            CheckEvidenceRef(
                path=_relative(path, base_dir),
                sha256=sha256_file(path),
                schema_version=image.media_type,
                role=image.role,
            )
        )
    return refs


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    paint_column: int | None = None,
) -> list[str]:
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    lines = ["  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))).rstrip()]
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        cells = [row[i].ljust(widths[i]) for i in range(len(headers))]
        if paint_column is not None:
            # colour after padding so the escape codes do not skew the column widths
            cells[paint_column] = paint_verdict(cells[paint_column], row[paint_column].split()[0])
        lines.append("  ".join(cells).rstrip())
    return lines


def _format_axis(axis: CheckAxisJudgement) -> str:
    unit = "deg" if axis.unit == "deg" else "m"
    return f"{axis.name} {abs(axis.candidate_error):.3g}/{axis.tolerance:.3g} {unit}" + (
        "" if axis.status == "pass" else f" [{axis.status}]"
    )


def _format_focal(item: CheckFocalComponent) -> str:
    return f"{item.name} scale {item.scale:.4f} (|s-1| {abs(item.scale_error) * 100:.2g} %/" + (
        f"{item.tolerance * 100:.2g} %)" + ("" if item.status == "pass" else f" [{item.status}]")
    )


def _closure_lines(artifact: CalibrationCheckArtifact) -> list[str]:
    report = artifact.closures
    if report is None:
        return []
    lines = ["", "closure of the estimates (independent estimates against each other):"]
    for edge in report.edges:
        if edge.role != "independent":
            why = _clip(edge.reason or "", 90, " ...")
            lines.append(f"  {edge.pair}: {edge.role} ({why}); not in any loop")
    if not report.loops:
        lines.append("  no loop: fewer than two independent estimates share a frame")
    for loop in report.loops:
        label = " + ".join(
            f"{m.pair}{'' if m.direction == 'forward' else '^-1'}" for m in loop.members
        )
        judged = "; ".join(
            f"{a.name} {a.candidate_error:+.3g}/{a.tolerance:.3g} {a.unit}"
            + ("" if a.status == "pass" else f" [{a.status}]")
            for a in loop.axes
        )
        lines.append(f"  {loop.kind} {label}: {loop.verdict}" + (f" ({judged})" if judged else ""))
        for item in loop.unchecked_axes:
            lines.append(f"    unchecked {item.name}: {item.reason}")
        lines.extend(f"    {note}" for note in loop.notes)
    if report.verdict == "fail":
        lines.append("  a failing loop raises the overall verdict to warn: the estimators disagree")
    return lines


def _attribution_lines(artifact: CalibrationCheckArtifact) -> list[str]:
    report = artifact.rotation_attribution
    if report is None or not report.groups:
        return []
    lines = ["", "which frame's rotation the pair errors point to (informational):"]
    for group in report.groups:
        lines.append(f"  {', '.join(group.frames)}: {group.status}")
        lines.append(f"    {group.summary}")
    return lines


def _rigid_summary(pair: str, artifact: CalibrationCheckArtifact) -> str:
    """The summary line of a pair whose LiDAR scans were treated as rigid."""

    if pair == "imu-lidar":
        floor = (
            artifact.options.rigid_scan_rotation_floor_deg
            if artifact.options is not None
            and artifact.options.rigid_scan_rotation_floor_deg is not None
            else RIGID_SCAN_ROTATION_FLOOR_DEG
        )
        floors = f"rotation floor {floor:g} deg"
    elif pair == "lidar-lidar":
        floors = (
            f"rotation floor {estimators.LIDAR_LIDAR_RIGID_ROTATION_FLOOR_DEG:g} deg, "
            f"translation floor {estimators.LIDAR_LIDAR_RIGID_TRANSLATION_FLOOR_M:g} m"
        )
    else:
        floors = f"translation floor {estimators.GNSS_LIDAR_RIGID_TRANSLATION_FLOOR_M:g} m"
    clock = (
        "; the time offset includes the driver's scan-stamp convention"
        if pair != "lidar-lidar"
        else ""
    )
    return f"scans treated as rigid (deskew none): {floors}{clock}"


_CLOCK_NOTES = ("external camera", "camera clock + ")
"""Starts of the notes of a pair whose camera is on another clock than the bag."""


def shown_notes(pair: CheckPairRecord, artifact: CalibrationCheckArtifact) -> list[str]:
    """What the text summary says about how a pair was read; the HTML report shows the same."""

    if pair.status == "skipped":
        return []
    rigid = [_rigid_summary(pair.pair, artifact)] if pair.deskew == "none" else []
    return rigid + [n for n in pair.notes if n.startswith((*_CLOCK_NOTES, UNIT_NOTE))]


OVERALL_MEANING: dict[str, str] = {
    "pass": "every pair that ran judged an axis, and every judged axis agrees with this "
    "recording within its tolerance",
    "warn": "a judged axis is beyond its tolerance but within twice it, or the estimates "
    "disagree with each other: look at the pairs marked warn",
    "fail": "a judged axis is beyond twice its tolerance: on this recording the deployed "
    "transform of that pair disagrees with the estimate on that axis",
    "inconclusive": "a pair could not judge any axis on this recording and nothing warned or "
    "failed: an inconclusive pair says nothing about its calibration (see the notes and "
    "next steps)",
}
"""One line under the overall verdict: what it means, and where to look."""

NOTHING_CHECKED = (
    "no pair could be checked, so this says nothing about the calibration: the next steps say "
    "what is missing"
)
"""Under an ``inconclusive`` overall verdict when every pair was skipped."""

_REASON_LIMIT = 240


def _clip(
    text: str,
    limit: int = _REASON_LIMIT,
    suffix: str = " ... (the JSON artifact has the full text)",
) -> str:
    """A long reason cut for the terminal; the artifact keeps the full text."""

    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + suffix


def _axes_with(pair: Any, status: str) -> str:
    """The pair's judged axes with ``status``, or what else gave it that verdict."""

    names: list[str] = [axis.name for axis in pair.axes if axis.status == status]
    if pair.focal_scale is not None:
        names += [item.name for item in pair.focal_scale.components if item.status == status]
    return ", ".join(names) if names else "see its reason"


_DISPUTED_CODES = frozenset({"edge_disagreement", "lidar_disagreement"})


def disputed_axes(pair: Any) -> list[str]:
    """Unchecked axes on which two fits of the recording disagree (the candidate may be off).

    These are not merely unobservable: an opt-in camera-lidar rule withheld them, because a
    fit from the cross-beam edges alone disagrees with the fit from all edges, or because a
    fit to another LiDAR does not confirm the deviation. The verdict does not count them;
    the summary names them.
    """

    return [
        item.name
        for item in getattr(pair, "unchecked_axes", ())
        if item.reason_code in _DISPUTED_CODES
    ]


def _unchecked_lines(pair: Any) -> list[str]:
    """``unchecked AXES: reason`` with axes that share a reason on one line.

    A pair whose estimator produced nothing already says so in its reason line, so its
    axes are not listed again.
    """

    grouped: dict[str, list[str]] = {}
    for item in pair.unchecked_axes:
        if not pair.axes and item.reason_code == "no_estimate" and pair.reason:
            continue
        grouped.setdefault(item.reason, []).append(item.name)
    return [f"unchecked {', '.join(names)}: {reason}" for reason, names in grouped.items()]


_VERDICT_HEADERS = (
    "pair",
    "sensors",
    "verdict",
    "reason",
    "|delta|/tolerance",
    "unchecked",
    "detectable",
)


def _stacked_rows(rows: Sequence[Sequence[str]], color: bool) -> list[str]:
    """The verdict table as one block per pair, for a terminal narrower than the table."""

    lines: list[str] = []
    for row in rows:
        verdict = paint_verdict(row[2]) if color else row[2]
        lines.append(f"{row[0]}: {verdict}" + (f" [{row[3]}]" if row[3] else ""))
        for header, cell in zip(_VERDICT_HEADERS, row, strict=True):
            if header in {"sensors", "|delta|/tolerance", "unchecked", "detectable"} and (
                cell not in {"", "-"}
            ):
                lines.append(f"    {header}: {cell}")
    return lines


def _verdict_lines(
    artifact: CalibrationCheckArtifact, color: bool = False, width: int | None = None
) -> list[str]:
    lines: list[str] = []
    rows: list[list[str]] = []
    quiet: dict[str, list[str]] = {}
    for pair in artifact.pairs:
        sensors = " / ".join(pair.sensors) if pair.sensors else "-"
        if pair.status == "skipped" and pair.reason_code in {"not_selected", "method_not_wired"}:
            names = quiet.setdefault(pair.reason_code, [])
            if pair.pair not in names:
                names.append(pair.pair)
            continue
        if not artifact.plan_only and plainly_absent(pair):
            names = quiet.setdefault("no topic in the bag", [])
            if pair.pair not in names:
                names.append(pair.pair)
            continue
        if pair.status == "skipped":
            rows.append([pair.pair, sensors, "skipped", pair.reason_code or "", "", "", ""])
            continue
        judged = "; ".join(_format_axis(axis) for axis in pair.axes) or "-"
        disputed = disputed_axes(pair)
        unchecked = (
            ", ".join(
                f"{axis.name} (disputed)" if axis.name in disputed else axis.name
                for axis in pair.unchecked_axes
            )
            or "-"
        )
        detect = "; ".join(
            f"{axis.name} {axis.detectable_error:.3g} {axis.unit}" for axis in pair.axes
        )
        judged_names: list[str] = [axis.name for axis in pair.axes]
        if pair.focal_scale is not None:
            scale = pair.focal_scale
            judged = "; ".join(_format_focal(item) for item in scale.components) or "-"
            unchecked = ", ".join(item.name for item in scale.unchecked) or "-"
            detect = "; ".join(
                f"{item.name} {item.detectable_error * 100:.2g} %" for item in scale.components
            )
            judged_names = [item.name for item in scale.components]
        verdict: str = pair.status
        if pair.coverage == "partial" and judged_names:
            verdict += f" (partial: {', '.join(judged_names)} only"
            verdict += f"; {', '.join(disputed)} disputed)" if disputed else ")"
        rows.append(
            [
                pair.pair,
                sensors,
                verdict,
                pair.reason_code or "",
                judged,
                unchecked,
                detect or "-",
            ]
        )
    table = _table(_VERDICT_HEADERS, rows)
    if width is not None and rows and max(len(line) for line in table) > width:
        lines.extend(_stacked_rows(rows, color))
    elif color:
        lines.extend(_table(_VERDICT_HEADERS, rows, paint_column=2))
    else:
        lines.extend(table)
    for code, names in quiet.items():
        lines.append(f"  {code.replace('_', ' ')}: {', '.join(names)}")
    ran = [pair.pair for pair in artifact.pairs if pair.status != "skipped"]
    for pair in artifact.pairs:
        # two records of one pair (two LiDARs against the IMU) are told apart by sensors
        label: str = pair.pair
        if ran.count(pair.pair) > 1 and pair.sensors:
            label = f"{pair.pair} ({' / '.join(pair.sensors)})"
        if pair.status != "skipped" and pair.reason:
            lines.append(f"  {label}: {_clip(pair.reason)}")
        if pair.deskew == "none":
            lines.append(f"  {label}: {_rigid_summary(pair.pair, artifact)}")
        for note in pair.notes:
            if note.startswith(_CLOCK_NOTES):
                lines.append(f"  {pair.pair} ({pair.sensors[0]}): {note}")
            elif note.startswith(UNIT_NOTE):
                lines.append(f"  {label}: {note}")
        if pair.time_offset is not None:
            offset = pair.time_offset
            std = f" +- {offset.std_s * 1e3:.2f}" if offset.std_s is not None else ""
            lines.append(
                f"  {label}: time offset {offset.estimate_s * 1e3:.2f}{std} ms "
                f"({offset.status}; reported, not judged)"
            )
            if offset.note != CheckTimeOffset.model_fields["note"].default:
                lines.append(
                    f"    {_clip(offset.note.removeprefix('reported only; not judged. '), 400)}"
                )
        lines.extend(f"  {label}: {text}" for text in _unchecked_lines(pair))
        if pair.focal_scale is not None:
            for focal in pair.focal_scale.unchecked:
                lines.append(f"  {label}: unchecked {focal.name}: {focal.reason}")
            if pair.focal_scale.optical_axis_ratio is not None:
                lines.append(
                    f"  {label}: optical-axis control ratio "
                    f"{pair.focal_scale.optical_axis_ratio:.4f} (must be 1)"
                )
    lines.extend(_closure_lines(artifact))
    lines.extend(_attribution_lines(artifact))
    lines.append("")
    overall = str(artifact.overall_verdict)
    lines.append(f"overall verdict: {paint_verdict(overall) if color else overall}")
    if overall == "inconclusive" and all(pair.status == "skipped" for pair in artifact.pairs):
        lines.append(f"  {NOTHING_CHECKED}")
    elif overall in OVERALL_MEANING:
        lines.append(f"  {OVERALL_MEANING[overall]}")
    for status in ("fail", "warn"):
        named = [
            f"{pair.pair} ({_axes_with(pair, status)})"
            for pair in artifact.pairs
            if pair.status == status
        ]
        if named:
            lines.append(f"  {status}: {'; '.join(named)}")
    for pair in artifact.pairs:
        disputed = disputed_axes(pair)
        if pair.status == "pass" and disputed:
            judged = ", ".join(axis.name for axis in pair.axes)
            lines.append(
                f"WARNING: {pair.pair} passed on {judged} only; {', '.join(disputed)} "
                f"{'is' if len(disputed) == 1 else 'are'} disputed: two fits of the recording "
                "disagree there, so the candidate may be off on "
                f"{'it' if len(disputed) == 1 else 'them'} (see the unchecked line above; "
                "--fail-on partial exits 1 on it)"
            )
    for source in same_recording_sources(artifact):
        lines.append(
            f"WARNING: {Path(source).name} was estimated from this same recording, so a pass "
            "only shows that the estimate fits the data it came from; check it on a "
            "different recording of the rig"
        )
    partial_passes = partial_pass_count(artifact)
    if partial_passes:
        lines.append(
            f"WARNING: {partial_passes} pair(s) passed with partial coverage: "
            "unchecked axes were not judged, so the pass covers only the judged axes "
            "(--fail-on partial exits 1 on it)"
        )
    return lines


_ESTIMATED_FROM = re.compile(
    r"^# calibrex estimate: frames estimated from bag .* \(sha256 ([0-9a-f]{16})\)\."
)


def same_recording_sources(artifact: CalibrationCheckArtifact) -> list[str]:
    """``--tf`` files that ``calibrex estimate`` wrote from the bag this check read."""

    found: list[str] = []
    for source in artifact.candidate_sources:
        if source.path is None:
            continue
        try:
            with Path(source.path).open(encoding="utf-8") as stream:
                first = stream.readline()
        except (OSError, UnicodeDecodeError):
            continue
        match = _ESTIMATED_FROM.match(first)
        if match and artifact.bag.input_sha256.startswith(match.group(1)):
            found.append(source.path)
    return found


_WRAPPED_HEADS = ("WARNING: ", "bag: ")


def wrap_notes(lines: Sequence[str], width: int) -> list[str]:
    """Wrap the indented note lines to ``width`` columns with a hanging indent.

    Table rows (which start at column zero) are left alone: a wrapped row no longer reads
    as a row. Column-zero sentences that are not rows (``WARNING:``, ``bag:``) wrap too.
    """

    wrapped: list[str] = []
    for line in lines:
        indent = len(line) - len(line.lstrip(" "))
        prose = line.startswith(_WRAPPED_HEADS)
        if (indent == 0 and not prose) or len(line) <= width or "\x1b" in line:
            wrapped.append(line)
            continue
        wrapped.extend(
            textwrap.wrap(
                line.strip(),
                width=width,
                initial_indent=" " * indent,
                subsequent_indent=" " * (indent + 4),
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    return wrapped


def format_check_table(
    artifact: CalibrationCheckArtifact,
    *,
    color: bool = False,
    width: int | None = None,
    recording_s: float | None = None,
    max_duration_s: float | None = None,
    estimating: bool = False,
) -> str:
    """Render the artifact as a human-readable report.

    ``color`` paints the verdict column (pass green, warn yellow, fail red, inconclusive and
    skipped dim) with ANSI codes; the text is otherwise identical. ``width`` wraps the notes
    and next steps to that many columns (a terminal's); ``None`` leaves every line whole.
    A plan also shows rough first-run times, from ``recording_s`` (the bag's length) and
    ``max_duration_s`` (``--max-duration-s``). ``estimating`` words a plan for
    ``calibrex estimate``, which needs no calibration.
    """

    lines = [
        f"calibrex {'estimate' if estimating else 'check'} "
        f"({'plan' if artifact.plan_only else 'run'})",
        f"bag: {artifact.bag.path} ({artifact.bag.topic_count} topics)",
        "",
        "candidate sources:",
    ]
    if artifact.candidate_sources:
        for source in artifact.candidate_sources:
            digest = f" sha256={source.sha256[:12]}" if source.sha256 else ""
            lines.append(f"  {source.kind}: {source.path} ({source.frame_count} frames){digest}")
            lines.extend(f"    note: {note}" for note in source.notes)
    else:
        lines.append("  none (no /tf_static in the bag and no --tf file)")
    tree = artifact.frame_tree
    lines.append(
        f"frame tree: {len(tree.frames)} frames, {len(tree.roots)} root(s)"
        + (f" [{', '.join(tree.roots)}]" if tree.roots else "")
    )
    lines.extend(f"  override: {item}" for item in tree.overrides)
    lines.append("")
    lines.append("topics:")
    topic_rows = [
        [
            topic.topic,
            topic.role or "-",
            topic.header_frame_id or "-",
            (
                f"{topic.mapped_frame} ({topic.frame_source})"
                if topic.mapped_frame is not None
                else ("UNMAPPED" if topic.role not in {"tf_static", None} else "-")
            ),
        ]
        for topic in artifact.topics
    ]
    topic_table = _table(["topic", "role", "header frame", "tree frame"], topic_rows)
    if width is not None and max(len(line) for line in topic_table) > width:
        for name, role, header, frame in topic_rows:  # one block per topic, cells wrap
            lines.append(f"{name}: {role}")
            lines.append(f"    header frame: {header}; tree frame: {frame}")
    else:
        lines.extend(topic_table)
    unmapped = [
        topic.topic
        for topic in artifact.topics
        if topic.role not in {"tf_static", None} and topic.mapped_frame is None
    ]
    if unmapped:
        lines.append(f"unmapped topics: {', '.join(unmapped)}")
    for topic in artifact.topics:
        if topic.ignored_reason:
            lines.append(f"ignored topic {topic.topic}: {topic.ignored_reason}")
    lines.append("")
    lines.append(
        f"pairs (vehicle frame '{artifact.vehicle_frame}'):"
        if artifact.vehicle_frame
        else "pairs (no --vehicle-frame: vehicle pairs are skipped):"
    )
    if artifact.plan_only:
        # what a run would do first; the pairs of a sensor the bag has not got, on one line
        absent = [pair for pair in artifact.pairs if plainly_absent(pair)]
        pair_rows = [
            [
                pair.pair,
                " / ".join(pair.sensors) if pair.sensors else "-",
                pair.status,
                pair.reason_code or "",
                pair.reason or "",
            ]
            for pair in sorted(artifact.pairs, key=lambda pair: pair.status != "planned")
            if not plainly_absent(pair)
        ]
        if pair_rows:
            lines.extend(_table(["pair", "sensors", "status", "reason", "detail"], pair_rows))
        if absent:
            names = ", ".join(dict.fromkeys(pair.pair for pair in absent))
            lines.append(f"  no topic in the bag: {names}")
    else:
        lines.extend(_verdict_lines(artifact, color, width))
    summary = artifact.summary
    counts = ", ".join(f"{name}={count}" for name, count in summary.status_counts.items())
    lines.append("")
    lines.append(
        f"summary: {summary.pair_count} pair record(s), {summary.runnable_count} runnable"
        + (f" ({counts})" if counts else "")
    )
    lines.extend(
        format_run_estimates(artifact, recording_s=recording_s, max_duration_s=max_duration_s)
    )
    lines.extend(format_next_steps(artifact, estimating=estimating))
    if width is not None:
        lines = wrap_notes(lines, max(width, 40))
    return "\n".join(lines)
