"""Next-step hints for skipped pairs and unmapped topics of ``calibrex check``.

Hints are presentation only: they are rendered in the text output and are not
part of the ``slac.calibration_check`` artifact.  The one exception in content
is the excitation diagnosis of an unobservable translation axis, which the
artifact carries (``unchecked_axes[].excitation``) and the hint only renders.
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, get_args

import yaml

from calibrex.check.motion_summary import ADVICE_MARK
from calibrex.core.calibration_check import (
    CHECK_FRAMES_SCHEMA_VERSION,
    CalibrationCheckArtifact,
    CheckPairRecord,
    CheckReasonCode,
    CheckTopicRecord,
)

TF_FLAG_HINT = (
    "pass the calibration with --tf FILE (URDF, Kalibr camchain-imucam, RTK-SLAM "
    "calib.yaml, a FAST-LIO/FAST-LIVO config, or slac.check_frames YAML; "
    "--write-frames-template FILE writes a "
    "starter YAML for this bag); with no calibration at all, calibrex estimate BAG "
    "--output DIR estimates one from the bag"
)

LIDAR_LIDAR_PRIOR_HINT = (
    "lidar-lidar registration and camera-lidar edge alignment start from a rough extrinsic: "
    "pass a prior with --tf FILE (a slac.check_frames YAML or URDF that connects the two "
    "frames to within a few degrees and decimetres); only that start is used, the estimate "
    "comes from the bag"
)

TEMPLATE_SCHEMA_VERSION = "slac.check_frames_template/v0.1"

# Message types expected by each sensor slot of ``missing_topic``.
SLOT_MESSAGE_TYPES: dict[str, str] = {
    "imu": "sensor_msgs/msg/Imu",
    "lidar": "sensor_msgs/msg/PointCloud2 or a Livox CustomMsg",
    "camera": (
        "sensor_msgs/msg/Image or CompressedImage (plus a CameraInfo or a Kalibr camchain for "
        "its intrinsics)"
    ),
    "gnss": "sensor_msgs/msg/NavSatFix",
    "radar": "sensor_msgs/msg/PointCloud2 with a float Doppler field (for example v_doppler_mps)",
    "ins": "nav_msgs/msg/Odometry classified as ins (--topic-kind TOPIC=ins)",
    "wheel": "nav_msgs/msg/Odometry or TwistStamped classified as wheel (--topic-kind TOPIC=wheel)",
}

# One actionable hint per reason code; ``{expected}`` is filled for missing_topic.
REASON_HINTS: dict[str, str] = {
    "missing_topic": "the bag lacks a topic for this pair; expected {expected}",
    "frame_not_in_tree": (
        "the sensor frame is not in the candidate tree: add it to --tf, or map the "
        "topic onto a tree frame with --frame-map TOPIC=FRAME"
    ),
    "frames_not_connected": (
        "the two frames are in different trees: add the joining transform to --tf "
        "(a slac.check_frames entry with the missing parent) so they share a root"
    ),
    "degenerate_frames": (
        "both sensors are stamped in one frame: point the topics at their sensor "
        "frames with --frame-map TOPIC=FRAME, or list the sensor frames in --tf"
    ),
    "no_candidate_calibration": TF_FLAG_HINT,
    "no_shared_view": (
        "the two cameras do not look at the same scene under the candidate, so they are not "
        "a stereo pair: nothing to do unless the candidate's camera rotation is wrong"
    ),
    "no_vehicle_frame": (
        "vehicle pairs are opt-in for ground vehicles: add --vehicle-frame base_link "
        "(use your vehicle frame name)"
    ),
    "method_not_wired": "no check method exists for this pair yet; nothing to do",
    "not_selected": "re-run without --pairs, or add this pair to --pairs",
    "unsupported_sensor": (
        "this sensor type is not supported by the pair's estimator; select another "
        "pair with --pairs"
    ),
    "missing_intrinsics": (
        "the camera has no usable intrinsics: calibrate them (calibrex intrinsics guide "
        "with a checkerboard, or calibrex intrinsics rotate without one) and pass the "
        "camchain with --intrinsics TOPIC=FILE, or record a calibrated CameraInfo topic"
    ),
    "missing_dependency": (
        "an optional dependency is missing: install the extra named in the reason "
        "(for example pip install 'calibrex[opencv]')"
    ),
    "estimator_error": (
        "the estimator crashed: re-run with a shorter --max-duration-s and report "
        "the reason as an issue"
    ),
    "estimator_failed": (
        "the estimator did not converge: the bag may lack excitation or overlap; "
        "try a longer --max-duration-s or a more dynamic bag"
    ),
    "no_judgeable_axes": (
        "no axis was observable in this bag, so none can be judged: use a bag with "
        "more rotation and translation"
    ),
}

ALL_REASON_CODES: tuple[str, ...] = get_args(CheckReasonCode)
NO_ESTIMATE_CODES = frozenset({"estimator_error", "estimator_failed"})
"""Reason codes of a pair that ran and is inconclusive because it produced no estimate."""
_SAID_BY_THE_REASON = frozenset({"unsupported_sensor", "missing_dependency"})
"""Codes with many causes (a slow IMU, no RTK fix, no ``camera-imu`` result): the reason says it."""
OPENCV_PAIRS = frozenset({"camera-imu", "camera-focal"})
"""Pairs a run skips without OpenCV (camera-focal reads camera-imu's result)."""


def opencv_missing() -> bool:
    return importlib.util.find_spec("cv2") is None


def _missing_slots(reason: str) -> list[str]:
    if reason.startswith("no topic for: "):
        slots = reason.removeprefix("no topic for: ").split(" (")[0]
        return [name.strip() for name in slots.split(",") if name.strip()]
    if reason.startswith("needs two distinct "):
        return [reason.split()[3]]
    return []


def plainly_absent(pair: CheckPairRecord) -> bool:
    """A pair skipped because the bag has none of a sensor it needs (not a second one)."""

    return (
        pair.status == "skipped"
        and pair.reason_code == "missing_topic"
        and not (pair.reason or "").startswith("needs two distinct ")
    )


def pair_hint(pair: CheckPairRecord, topics: Sequence[CheckTopicRecord] = ()) -> str | None:
    """Return the actionable hint for a skipped pair, or ``None`` for other pairs."""

    if pair.status != "skipped" or pair.reason_code is None:
        return None
    template = REASON_HINTS[pair.reason_code]
    if pair.reason_code in _SAID_BY_THE_REASON and pair.reason:
        return f"{pair.pair}: skipped, {pair.reason}"
    if pair.reason_code != "missing_topic":
        return template
    names = _missing_slots(pair.reason or "")
    if (pair.reason or "").startswith("needs two distinct "):
        slot = names[0]
        return (
            f"needs a second distinct {slot} sensor (found one); expected another "
            f"{SLOT_MESSAGE_TYPES.get(slot, slot)} topic with its own frame_id"
        )
    expected = (
        "; ".join(f"{name}: {SLOT_MESSAGE_TYPES.get(name, name)}" for name in names)
        or "a topic for each sensor of the pair"
    )
    hint = template.format(expected=expected)
    unknown = sorted(
        t.topic for t in topics if t.role in {"odometry", "twist"} and t.odometry_kind == "unknown"
    )
    if unknown and any(name in {"ins", "wheel"} for name in names):
        hint += f"; classify an odometry topic with --topic-kind {unknown[0]}=wheel|ins"
    return hint


def topic_hint(topic: CheckTopicRecord, *, tree_frames: Sequence[str] = ()) -> str | None:
    """Return the actionable hint for a sensor topic that maps to no tree frame."""

    if topic.role in {"tf_static", None} or topic.mapped_frame is not None:
        return None
    if topic.ignored_reason:
        return None
    header = topic.header_frame_id
    if not tree_frames:
        if header:
            return (
                f"{topic.topic}: header frame '{header}' has no transform; give it in "
                f"--tf, or map the topic with --frame-map {topic.topic}=FRAME"
            )
        return f"{topic.topic}: no header frame_id; map it with --frame-map {topic.topic}=FRAME"
    known = f"header frame '{header}' is not in the tree" if header else "no header frame_id"
    listed = ", ".join(tree_frames[:4]) + (", ..." if len(tree_frames) > 4 else "")
    return (
        f"{topic.topic}: {known}; add this sensor's transform to --tf, or, only if one of "
        f"the tree frames ({listed}) is this sensor, map it with "
        f"--frame-map {topic.topic}=FRAME"
    )


def excitation_hints(pair: str, axes: Sequence[Any]) -> list[str]:
    """One next step per unobservable translation axis that carries an excitation diagnosis.

    ``axes`` are records with ``name``, ``status`` (or ``reason_code``) and an
    ``excitation`` (:class:`~calibrex.core.excitation.AxisExcitation`).  Axes the
    estimator did not run (cause ``unsolved``) and observable ones give no hint.
    """

    hints: list[str] = []
    for axis in axes:
        excitation = getattr(axis, "excitation", None)
        if excitation is None or excitation.cause in {"observable", "unsolved"}:
            continue
        hints.append(f"{pair} lever arm {excitation.recommendation}")
    return hints


def acceleration_unit_hints(pairs: Iterable[Any]) -> dict[str, str]:
    """Per pair that could not use the accelerometer in the stated unit, the run to make next.

    ``pairs`` are check or estimate pair records; the reason of the pair or of an unjudged
    axis carries the option (see :mod:`calibrex.data.acceleration_unit`).
    """

    hints: dict[str, str] = {}
    for pair in pairs:
        axes = (*getattr(pair, "axes", ()), *getattr(pair, "unchecked_axes", ()))
        for item in (pair, *axes):
            _, marker, unit = (getattr(item, "reason", None) or "").partition(
                "run again with --acceleration-unit "
            )
            if marker:
                hints[pair.pair] = (
                    f"{pair.pair}: the IMU's acceleration is in the other unit; run again with "
                    f"--acceleration-unit {unit.split()[0]}"
                )
                break
    return hints


def _example_map(artifact: CalibrationCheckArtifact) -> str:
    for topic in artifact.topics:
        if topic.header_frame_id and topic.role not in {"tf_static", None}:
            return f"--frame-map {topic.topic}={topic.header_frame_id.strip().lstrip('/')}"
    return "--frame-map /imu=imu_link"


def _tf_flags(artifact: CalibrationCheckArtifact) -> str:
    """The run's own ``--tf`` arguments (the bag's ``/tf_static`` needs none)."""

    paths = [
        source.path
        for source in artifact.candidate_sources
        if source.kind != "bag_tf_static" and source.path
    ]
    return "".join(f" --tf {path}" for path in paths)


NOT_ESTIMATED_PAIRS = frozenset({"camera-focal", "camera-camera"})
"""Pairs with nothing to export: ``camera-focal`` judges intrinsics, ``camera-camera``
only the rotation of a pair whose translation it cannot see."""


def tf_direction_step(artifact: CalibrationCheckArtifact) -> str | None:
    """Says so when a tf source would agree with the recording if it were inverted."""

    # Imported here: it needs the estimators, whose tf readers import this module.
    from calibrex.check.tf_direction import tf_direction_finding

    finding = tf_direction_finding(artifact)
    if finding is None:
        return None
    paths = [
        source.path or source.kind
        for source in artifact.candidate_sources
        if finding.source in (None, source.kind)
    ]
    where = "the bag's /tf_static" if finding.source == "bag_tf_static" else ", ".join(paths)
    return (
        f"{', '.join(finding.pairs)}: the transforms of {where} may be written in the other "
        "direction: inverted, they agree with this recording. Before changing the calibration, "
        "check that each one maps child points into the parent frame (p_parent = T p_child)"
    )


def lidar_pair_step(artifact: CalibrationCheckArtifact) -> str | None:
    """Advises ``lidar-lidar`` when ``imu-lidar`` alone leaves the tf untested.

    Either it judged no axis at all, or it warned or failed without judging roll, pitch and yaw,
    which the direction of a tf needs. Silent unless ``--pairs`` left out a pair of LiDARs that
    the calibration connects.
    """

    ran = [pair for pair in artifact.pairs if pair.status != "skipped"]
    imu_lidar = [pair for pair in ran if pair.pair == "imu-lidar"]
    unclear = any(
        pair.status in ("warn", "fail")
        and len({"roll", "pitch", "yaw"} & {axis.name for axis in pair.axes}) < 3
        for pair in imu_lidar
    )
    nothing_judged = bool(imu_lidar) and all(pair.status == "inconclusive" for pair in imu_lidar)
    lidars = [pair for pair in artifact.pairs if pair.pair == "lidar-lidar"]
    left_out = any(pair.reason_code == "not_selected" and len(pair.frames) == 2 for pair in lidars)
    if artifact.plan_only or not (unclear or nothing_judged) or not left_out:
        return None
    if any(pair.status != "skipped" for pair in lidars) or tf_direction_step(artifact):
        return None
    command = (
        f"(calibrex check {artifact.bag.path}{_tf_flags(artifact)} "
        f"--pairs {','.join([*dict.fromkeys(pair.pair for pair in ran), 'lidar-lidar'])})"
    )
    if nothing_judged:
        return (
            "imu-lidar: no axis could be judged. The bag has more than one LiDAR; checking them "
            "against each other needs no IMU and may still judge the tf between them, though not "
            f"the IMU's {command}"
        )
    return (
        "imu-lidar: not every rotation axis is judged, so this run cannot tell a wrong mounting "
        "from a tf written in the other direction. The bag has more than one LiDAR; checking "
        f"them against each other may tell {command}"
    )


_FOCAL_CAMERA_AXIS = {"fx": 1, "fy": 0}
"""The camera axis (x, y, z = 0, 1, 2) whose rotation rate each focal length scales."""
_ALIGNED_COSINE = 0.9
"""A camera axis reads the gyro axis it is within about 25 deg of."""


def _imu_axis(pair: CheckPairRecord, camera_axis: int) -> int | None:
    """The IMU axis along a camera axis under the deployed mounting; ``None`` when oblique."""

    transform = pair.candidate_transform
    if transform is None:
        return None
    x, y, z, w = transform.rotation_quat_xyzw
    row = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )[camera_axis]
    best = max(range(3), key=lambda axis: abs(row[axis]))
    return best if abs(row[best]) >= _ALIGNED_COSINE else None


def _gyro_or_lens(
    scales: Sequence[tuple[float, float]], along: Sequence[tuple[str, float, float]], axis: str
) -> str:
    """What cameras facing along the gyro axis say: their rotation needs no focal length.

    ``scales`` are the focal scale errors with their stds, ``along`` the optical-axis ratios
    minus one of the cameras that face along the same axis.
    """

    if not along:
        return (
            f"no camera of this run faces along that axis, so it cannot tell them apart: include "
            f"one that does, or check the gyro's scale about its {axis} axis"
        )
    error, _ = max(scales, key=lambda item: abs(item[0]))
    noise = max(std for _, std in scales)
    weights = [1.0 / max(std, 1e-6) ** 2 for _, _, std in along]
    ratio = sum(w * item[1] for w, item in zip(weights, along, strict=True)) / sum(weights)
    std = sum(weights) ** -0.5
    names = " and ".join(name for name, _, _ in along)
    reads = f"{names} face{'s' if len(along) == 1 else ''} along that axis, where the focal length"
    reads += f" has no effect, and read{'s' if len(along) == 1 else ''} {100 * ratio:+.1f} %"
    if ratio * error > 0 and abs(ratio) >= max(2.0 * std, 0.5 * abs(error)):
        return f"{reads} too: this points to the gyro, not the focal length"
    if abs(ratio) < 2.0 * std and abs(error - ratio) > 3.0 * float((std**2 + noise**2) ** 0.5):
        return f"{reads}: this points to the focal length"
    return f"{reads}, which does not settle it"


def focal_cause_steps(artifact: CalibrationCheckArtifact) -> list[str]:
    """Whether a ``camera-focal`` warning is the lens or the gyro, one step per gyro axis.

    The focal scale is the camera's rotation rate over the gyro's, so a gyro whose scale is off
    looks like a wrong focal length, on every camera that turns about the same gyro axis.
    """

    focal = [
        pair
        for pair in artifact.pairs
        if pair.pair == "camera-focal" and pair.focal_scale is not None and len(pair.frames) == 2
    ]
    flagged: dict[tuple[str, int | None], list[tuple[str, str, float, float]]] = {}
    for pair in focal:
        assert pair.focal_scale is not None
        for item in pair.focal_scale.components:
            if item.status in ("warn", "fail"):
                axis = _imu_axis(pair, _FOCAL_CAMERA_AXIS[item.name])
                flagged.setdefault((pair.frames[1], axis), []).append(
                    (pair.frames[0], item.name, item.scale_error, item.scale_std)
                )
    steps: list[str] = []
    for (imu, axis), found in flagged.items():
        what = ", ".join(f"{name} of {camera} ({100 * e:+.1f} %)" for camera, name, e, _ in found)
        head = f"camera-focal: {what} may be the gyro's scale and not the lens"
        if axis is None:
            steps.append(
                f"{head}: the camera's rotation rate is compared with the gyro's. Check the "
                "gyro's scale before changing the intrinsics"
            )
            continue
        along = [
            (pair.frames[0], scale.optical_axis_ratio - 1.0, scale.optical_axis_ratio_std)
            for pair in focal
            if (scale := pair.focal_scale) is not None
            and pair.frames[1] == imu
            and scale.optical_axis_ratio is not None
            and scale.optical_axis_ratio_std is not None
            and _imu_axis(pair, 2) == axis
        ]
        letter = "xyz"[axis]
        steps.append(
            f"{head}: a scale error about the {letter} axis of {imu} looks the same; "
            + _gyro_or_lens([(e, std) for _, _, e, std in found], along, letter)
        )
    return steps


def verdict_steps(artifact: CalibrationCheckArtifact) -> list[str]:
    """What to do about each pair that warned or failed, as commands to copy.

    One recording disagreeing with the deployed calibration does not yet say the
    calibration is wrong: the same rig on another recording tells a real error (it
    disagrees there too) from a recording that could not judge the axis well.
    """

    if artifact.plan_only:
        return []
    bag = artifact.bag.path
    tf = _tf_flags(artifact)
    steps: list[str] = []
    ran = Counter(pair.pair for pair in artifact.pairs if pair.status != "skipped")
    for pair in artifact.pairs:
        if pair.status not in ("fail", "warn"):
            continue
        label: str = pair.pair
        if ran[pair.pair] > 1 and pair.sensors:  # two LiDARs: say which, as the table does
            label = f"{pair.pair} ({' / '.join(pair.sensors)})"
        axes: list[str] = [axis.name for axis in pair.axes if axis.status == pair.status]
        if pair.focal_scale is not None:
            axes += [c.name for c in pair.focal_scale.components if c.status == pair.status]
        # camera-focal reads camera-imu's result, so a check of it alone is skipped
        selected = "camera-imu,camera-focal" if pair.pair == "camera-focal" else pair.pair
        where = f" on {', '.join(axes)}" if axes else ""
        how_far = "twice its tolerance" if pair.status == "fail" else "its tolerance"
        steps.append(
            f"{label} {pair.status}s{where}: this recording disagrees with the deployed "
            f"calibration beyond {how_far}. Before changing it, check another recording of "
            f"the same rig (calibrex check OTHER_BAG{tf} --pairs {selected}): a real "
            "error disagrees there too"
        )
        if pair.pair in NOT_ESTIMATED_PAIRS:
            continue
        steps.append(
            f"{pair.pair}: if it does, estimate a new value from this recording "
            f"(calibrex estimate {bag}{tf} --pairs {pair.pair} --output estimate/) and "
            f"confirm it on the other one (calibrex check OTHER_BAG --tf "
            f"estimate/frames.yaml --pairs {pair.pair})"
        )
    return steps


def _lacks_only_unreadable(pair: CheckPairRecord, unreadable: Collection[str]) -> bool:
    """Whether every role a skipped pair lacks has a topic the check could not read."""

    _head, marker, roles = (pair.reason or "").partition("no topic for:")
    missing = {role.strip() for role in roles.split(",") if role.strip()} if marker else set()
    return bool(missing) and missing <= set(unreadable)


def collect_next_steps(
    artifact: CalibrationCheckArtifact, *, estimating: bool = False
) -> list[str]:
    """Deduplicated next steps: failing pairs first, then skipped pairs and unmapped topics.

    ``estimating`` is for a ``calibrex estimate`` plan: a missing calibration is the normal
    case there, and only the pairs that start from a rough one need ``--tf``.
    """

    steps: list[str] = []

    def add(text: str | None) -> None:
        if text and text not in steps:
            steps.append(text)

    add(tf_direction_step(artifact))  # before the steps that would estimate a new calibration
    add(lidar_pair_step(artifact))
    for text in [*verdict_steps(artifact), *focal_cause_steps(artifact)]:
        add(text)
    # A sensor topic the check cannot read (a missing decompressor, a packet stream) comes
    # before the pairs it leaves without a topic: their "no topic" hints would mislead.
    unreadable = {
        topic.role: topic for topic in artifact.topics if topic.ignored_reason and topic.role
    }
    for topic in unreadable.values():
        add(f"{topic.topic} ({topic.role}) cannot be used: {topic.ignored_reason}")
    tree_frames = list(artifact.frame_tree.frames)
    if artifact.candidate_sources:
        for topic in artifact.topics:
            add(topic_hint(topic, tree_frames=tree_frames))
    elif not estimating:
        # without candidates, --tf is the real step; name the frames it must contain
        detected = sorted(
            {
                t.header_frame_id.strip().lstrip("/")
                for t in artifact.topics
                if t.role not in {"tf_static", None} and not t.ignored_reason and t.header_frame_id
            }
        )
        add(f"no calibration found in the bag (/tf_static) or on the command line: {TF_FLAG_HINT}")
        if detected:
            add(
                f"the --tf file must contain the sensor frames {', '.join(detected)} "
                "(topics map to them by header frame_id), or map a topic explicitly "
                f"with --frame-map TOPIC=FRAME (for example {_example_map(artifact)})"
            )
    wrong_unit = acceleration_unit_hints(artifact.pairs)
    for text in wrong_unit.values():
        add(text)
    stuck: dict[str, list[str]] = {}  # pairs that ran and produced no estimate, by cause
    for pair in artifact.pairs:
        if pair.reason_code == "estimator_failed" and pair.pair in wrong_unit:
            continue  # the unit is the cause, not the motion
        if pair.status == "inconclusive" and pair.reason_code in NO_ESTIMATE_CODES:
            names = stuck.setdefault(pair.reason_code, [])
            if pair.pair not in names:
                names.append(pair.pair)
    for code, names in stuck.items():
        add(f"{', '.join(names)}: {REASON_HINTS[code]}")
    absent: list[str] = []  # named on one line; --plan says what each missing sensor expects
    absent_slots: list[str] = []
    for pair in artifact.pairs:
        if pair.reason_code in {"method_not_wired", "not_selected"}:
            continue
        hint = pair_hint(pair, artifact.topics)
        if hint is None:
            continue
        if hint == TF_FLAG_HINT and estimating:
            add(LIDAR_LIDAR_PRIOR_HINT)
            continue
        if hint == TF_FLAG_HINT and not artifact.candidate_sources:
            continue  # already the first step above
        if pair.reason_code == "missing_topic" and _lacks_only_unreadable(pair, unreadable):
            continue  # the unreadable topic's step above says what to do
        classify = "classify an odometry topic" in hint  # a topic is there, unclassified
        if plainly_absent(pair) and not classify:
            if pair.pair not in absent:
                absent.append(pair.pair)
            absent_slots += [
                slot
                for slot in _missing_slots(pair.reason or "")
                if slot not in absent_slots and slot not in unreadable
            ]
            continue
        add(f"{pair.pair}: {hint}" if pair.reason_code == "missing_topic" else hint)
    if absent_slots and artifact.plan_only:
        expected = "; ".join(
            f"{slot}: {SLOT_MESSAGE_TYPES.get(slot, slot)}" for slot in absent_slots
        )
        add(
            f"the bag has no topic for {', '.join(absent_slots)}, which is fine if the rig has "
            f"none; expected {expected}"
        )
    elif absent and not artifact.plan_only:
        add(
            f"{', '.join(absent)}: skipped, the bag has no topic for them "
            "(calibrex check BAG --plan lists what each expects)"
        )
    if artifact.plan_only and opencv_missing():
        needs = [p.pair for p in artifact.pairs if p.pair in OPENCV_PAIRS and p.status == "planned"]
        if needs:
            add(
                f"{', '.join(dict.fromkeys(needs))}: planned, but a run would skip them here: "
                "OpenCV is not installed (pip install 'calibrex[opencv]')"
            )
    for pair in artifact.pairs:
        for text in excitation_hints(pair.pair, pair.unchecked_axes):
            add(text)
        for axis in pair.unchecked_axes:  # rotation axes: the runner's recording advice
            _reason, mark, advice = axis.reason.partition(ADVICE_MARK)
            if mark:
                add(f"{pair.pair} ({pair.sensors[0]}): to judge {advice}")
    return steps


def format_next_steps(artifact: CalibrationCheckArtifact, *, estimating: bool = False) -> list[str]:
    """Text lines of the ``next steps`` block (empty when nothing needs doing)."""

    steps = collect_next_steps(artifact, estimating=estimating)
    if not steps:
        return []
    return ["", "next steps:", *(f"  - {step}" for step in steps)]


def frames_template(topics: Sequence[CheckTopicRecord], *, base_frame: str = "base_link") -> str:
    """A starter ``slac.check_frames`` YAML naming the bag's sensor frames.

    The template carries ``schema_version: slac.check_frames_template/v0.1``,
    which ``--tf`` refuses until the user has filled in the TODO transforms and
    changed the version to ``slac.check_frames/v0.1``; a template is never
    mistaken for a calibration.
    """

    role_of: dict[str, str] = {}
    topic_frames: dict[str, str] = {}
    for topic in topics:
        if topic.role in {"tf_static", None} or topic.ignored_reason:
            continue
        frame = (topic.header_frame_id or "").strip().lstrip("/")
        if not frame:
            continue
        role_of.setdefault(frame, topic.role)
        topic_frames[topic.topic] = frame
    lines = [
        "# calibrex check frames template -- NOT a calibration.",
        "# 1. Replace every TODO (translation, rotation) with your measured T_parent_frame",
        "#    (maps frame points into the parent frame; quaternion order x, y, z, w),",
        f"#    and set each parent (the placeholder {base_frame} may not be right).",
        "# 2. Change schema_version below to slac.check_frames/v0.1. --tf refuses the",
        "#    template version and any file that still contains a TODO value.",
        "# 3. Run: calibrex check <bag> --tf THIS_FILE",
        f"schema_version: {TEMPLATE_SCHEMA_VERSION}",
        "frames:",
    ]
    sensor_frames = [frame for frame in role_of if frame != base_frame]
    if not sensor_frames:
        lines.append("  # no sensor frame ids were found in the topic headers; add entries by hand")
        sensor_frames = ["sensor_frame"]
    for frame in sensor_frames:
        lines.extend(
            [
                f"  - name: {frame}  # {role_of.get(frame, 'sensor')}",
                f"    parent: {base_frame}  # TODO: the frame this sensor is measured against",
                "    translation_m: [TODO, TODO, TODO]  # measured x, y, z in metres",
                "    rotation_quat_xyzw: [TODO, TODO, TODO, TODO]  # measured rotation",
            ]
        )
    if topic_frames:
        lines.append(yaml.safe_dump({"topic_frames": topic_frames}, sort_keys=True).rstrip())
    return "\n".join(lines) + "\n"


def write_frames_template(path: str | Path, topics: Sequence[CheckTopicRecord]) -> Path:
    """Write :func:`frames_template` to ``path``."""

    target = Path(path)
    target.write_text(frames_template(topics), encoding="utf-8")
    return target


def _todo_frames(payload: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    frames = payload.get("frames")
    for index, entry in enumerate(frames if isinstance(frames, list) else []):
        if not isinstance(entry, Mapping):
            continue
        leaves: list[Any] = []
        for value in entry.values():
            leaves.extend(value if isinstance(value, list) else [value])
        if any(isinstance(leaf, str) and leaf.strip().upper() == "TODO" for leaf in leaves):
            names.append(str(entry.get("name", f"#{index}")))
    return names


def template_refusal(path: Path, payload: Mapping[str, Any]) -> str | None:
    """The error message for an unedited template (version marker or TODO values)."""

    version = str(payload.get("schema_version", ""))
    todo = _todo_frames(payload) if version.startswith("slac.check_frames") else []
    if todo:
        return (
            f"{path}: still has TODO placeholder values for frame(s) {', '.join(todo)}; this is "
            "a calibrex check frames template, not a calibration. Fill in the measured "
            f"transforms and set schema_version to {CHECK_FRAMES_SCHEMA_VERSION}"
        )
    if version.startswith("slac.check_frames_template/"):
        return (
            f"{path}: this is a calibrex check frames template, not a calibration; fill in "
            f"the transforms and change schema_version to {CHECK_FRAMES_SCHEMA_VERSION}"
        )
    return None
