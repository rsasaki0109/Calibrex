"""A coarse clock-offset scan between two sensors that both measure rotation.

The rotation estimators search the clock offset within a narrow range, by descent from
zero. With the true offset outside that range, or a motion that repeats, they can settle on
a wrong offset inside it, and on a mounting that is up to 180 deg off. This scan needs only
the angular rates: at every offset the best mounting rotation has a closed form, so it can
look much further. It says where the estimator should search, and compares its answer with the
best one a search width or more away.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]

RATE_SCAN_BOUND_S = 1.0
"""How far the scan looks (s)."""
RATE_SCAN_MIN_MARGIN = 2.0
"""Below this margin (in sigmas) the scan cannot tell the two answers apart."""


@dataclass(frozen=True)
class RateOffsetScan:
    """Where the angular rates agree best, and how sure that is.

    ``margin`` is how much better that offset fits than ``rival_offset_s``, the best one a
    search width or more away, over the scatter of the difference between
    blocks. ``rival_rotation_deg`` is how far apart the two mountings are, and ``rotation``
    the mounting at the best offset (it turns the other sensor's rates into this one's).
    ``explained`` is the share of the squared rates that agrees there (capped as the costs are):
    near 1 at the true offset, less where a motion only resembles itself.
    """

    time_offset_s: float
    margin: float
    rival_offset_s: float
    rival_rotation_deg: float
    rotation: FloatArray
    explained: float


def scan_rate_offset(
    start_s: FloatArray,
    end_s: FloatArray,
    rates_rps: FloatArray,
    other_rates_at: Callable[[FloatArray, FloatArray], FloatArray],
    *,
    search_bound_s: float,
    scan_bound_s: float = RATE_SCAN_BOUND_S,
    step_s: float = 0.01,
    block_s: float = 5.0,
) -> RateOffsetScan | None:
    """Scan the clock offset ``t_other = t + offset`` within ``+/- scan_bound_s``.

    ``rates_rps`` are the mean angular rates of one sensor over ``[start_s, end_s]`` in its
    own frame, and ``other_rates_at(start, end)`` those of the other sensor, which must cover
    every interval moved by the scan bound. Constant rate biases do not matter. ``None``
    when the recording is too short to compare blocks.
    """

    _, block = np.unique(np.floor((start_s - start_s.min()) / block_s), return_inverse=True)
    blocks = int(block.max()) + 1
    if len(start_s) < 20 or blocks < 3:
        return None
    rates = rates_rps - rates_rps.mean(axis=0)
    squares = np.sum(rates**2, axis=1)
    cap = float(np.mean(squares))
    silent = float(np.sum(np.minimum(squares, cap)))
    count = round(scan_bound_s / step_s)
    offsets = np.arange(-count, count + 1) * step_s
    costs = np.empty((len(offsets), blocks))
    rotations = np.empty((len(offsets), 3, 3))
    for index, offset in enumerate(offsets):
        other = other_rates_at(start_s + offset, end_s + offset)
        other = other - other.mean(axis=0)
        left, _, right_t = np.linalg.svd(rates.T @ other)
        turn = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(left @ right_t)) or 1.0)])
        rotations[index] = left @ turn @ right_t
        error = np.sum((rates - other @ rotations[index].T) ** 2, axis=1)
        costs[index] = np.bincount(block, np.minimum(error, cap), minlength=blocks)
    totals = costs.sum(axis=1)
    best = int(np.argmin(totals))
    others = np.flatnonzero(np.abs(offsets - offsets[best]) >= search_bound_s - 1e-6)
    rival = int(others[np.argmin(totals[others])])
    cosine = 0.5 * (float(np.trace(rotations[best].T @ rotations[rival])) - 1.0)
    return RateOffsetScan(
        time_offset_s=float(offsets[best]),
        margin=block_margin(costs[best], costs[rival]),
        rival_offset_s=float(offsets[rival]),
        rival_rotation_deg=math.degrees(math.acos(min(1.0, max(-1.0, cosine)))),
        rotation=rotations[best],
        explained=1.0 - float(totals[best]) / max(silent, 1e-12),
    )


def block_margin(chosen: FloatArray, other: FloatArray) -> float:
    """How surely ``chosen`` costs less than ``other``, in sigmas over the blocks."""

    difference = other - chosen
    if len(difference) < 3:
        return 0.0
    sigma = float(np.std(difference, ddof=1)) * math.sqrt(len(difference))
    return float(np.sum(difference)) / max(sigma, 1e-12)
