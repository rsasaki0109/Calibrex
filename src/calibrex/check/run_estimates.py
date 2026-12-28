"""Rough first-run times for a ``calibrex check --plan``, so a long run is not a surprise.

The figures are wall-clock seconds per second of recording analysed, measured on a 4-core
machine (imu-lidar: 5-13 s per second, its deskewed LiDAR odometry dominates; the camera
pairs: about 0.5-1 s per second). They are only a guide: they are printed, never recorded
in the artifact. A second run on the same bag reuses the cached intermediate results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from calibrex.check.plan_skips import would_skip
from calibrex.core.calibration_check import CalibrationCheckArtifact

PER_SECOND_RATES: dict[str, tuple[float, float]] = {
    "imu-lidar": (5.0, 13.0),
    "camera-imu": (0.5, 1.0),
    "camera-focal": (0.5, 1.0),
}
"""Wall-clock seconds per analysed second of recording (low, high), on a 4-core machine."""
FIXED_SECONDS: dict[str, tuple[float, float]] = {
    "camera-lidar": (10.0, 60.0),
}
"""Pairs whose work is capped (camera-lidar reads a fixed number of frames)."""
ASSUMED_LIDAR_HZ = 10.0
"""Used to guess the recording's length from the LiDAR count when the bag does not say."""
LONG_RUN_S = 180.0
"""A plan whose slowest pair may take longer than this suggests ways to finish sooner."""


@dataclass(frozen=True)
class PairEstimate:
    pair: str
    low_s: float
    high_s: float


def analysed_seconds(
    artifact: CalibrationCheckArtifact,
    recording_s: float | None,
    max_duration_s: float | None,
) -> tuple[float | None, str]:
    """Seconds a run would analyse, and where the figure comes from."""

    source = "recording"
    seconds = recording_s
    if seconds is None:
        counts = [
            topic.message_count
            for topic in artifact.topics
            if topic.role == "lidar" and topic.message_count
        ]
        if counts:
            seconds = max(counts) / ASSUMED_LIDAR_HZ
            source = f"guessed from the LiDAR message count at {ASSUMED_LIDAR_HZ:g} Hz"
    if max_duration_s is not None and (seconds is None or max_duration_s < seconds):
        return max_duration_s, "--max-duration-s"
    return seconds, source


def estimate_pairs(
    artifact: CalibrationCheckArtifact, analysed_s: float | None
) -> list[PairEstimate]:
    """A rough range for each planned pair that has measured figures."""

    estimates: list[PairEstimate] = []
    for pair in artifact.pairs:
        if pair.status != "planned" or would_skip(pair):
            continue
        if pair.pair in FIXED_SECONDS:
            low, high = FIXED_SECONDS[pair.pair]
            estimates.append(PairEstimate(pair.pair, low, high))
        elif pair.pair in PER_SECOND_RATES and analysed_s is not None:
            low, high = PER_SECOND_RATES[pair.pair]
            estimates.append(PairEstimate(pair.pair, low * analysed_s, high * analysed_s))
    return estimates


def _span(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, math.ceil(seconds / 10) * 10):d} s"
    return f"{math.ceil(seconds / 60):d} min"


def format_run_estimates(
    artifact: CalibrationCheckArtifact,
    *,
    recording_s: float | None,
    max_duration_s: float | None = None,
) -> list[str]:
    """Lines for the ``--plan`` report; empty when no planned pair has a figure."""

    if not artifact.plan_only:
        return []
    analysed_s, source = analysed_seconds(artifact, recording_s, max_duration_s)
    estimates = estimate_pairs(artifact, analysed_s)
    if not estimates:
        return []
    lines = ["", "first run, roughly (measured on a 4-core machine; yours may differ):"]
    if analysed_s is not None:
        lines.append(
            f"  analyses the whole {analysed_s:.0f} s recording"
            if source == "recording"
            else f"  analyses {analysed_s:.0f} s ({source})"
        )
    width = max(len(item.pair) for item in estimates)
    for item in estimates:
        lines.append(f"  {item.pair:<{width}}  {_span(item.low_s)} - {_span(item.high_s)}")
    others = [
        pair.pair
        for pair in artifact.pairs
        if pair.status == "planned"
        and not would_skip(pair)
        and pair.pair not in {item.pair for item in estimates}
    ]
    if others:
        lines.append(f"  no figure for: {', '.join(others)}")
    lines.append("  a second run on the same bag reuses the cache and takes seconds")
    slowest = max(estimates, key=lambda item: item.high_s)
    if slowest.high_s > LONG_RUN_S:
        rest = ",".join(item.pair for item in estimates if item.pair != slowest.pair)
        tip = (
            f"  to finish sooner: --pairs runs only the pairs you name (--pairs {rest} "
            f"leaves out {slowest.pair})"
            if rest
            else "  to finish sooner:"
        )
        if max_duration_s is None:
            tip += (
                (", and" if rest else "")
                + " --max-duration-s 60 analyses only the first minute (fewer motions, so "
                "verdicts are more often inconclusive)"
            )
        if tip.rstrip(":") != "  to finish sooner":
            lines.append(tip)
    return lines
