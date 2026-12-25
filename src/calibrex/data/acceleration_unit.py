"""The unit of an accelerometer, told from the gravity in its samples."""

from __future__ import annotations

from typing import Literal

import numpy as np

from calibrex.data.livox_ros2 import STANDARD_GRAVITY_MPS2, ImuSamples

AccelerationUnit = Literal["mps2", "g"]
AccelerationUnitOption = Literal["auto", "mps2", "g"]
"""``auto`` takes the unit from the gravity in the samples of each IMU."""

UNIT_NAMES: dict[AccelerationUnit, str] = {"mps2": "m/s^2", "g": "g"}
UNIT_NOTE = "acceleration unit "
"""Starts the note of a pair whose IMU does not plainly record the default m/s^2."""

GRAVITY_NORM_TOLERANCE = 0.15
"""A unit fits when the median deviation of the acceleration norm from 1 g is at most this
fraction of it.

Spent recordings, post hoc: 0.03 on FAST-LIVO hku2 (hand-held, in g; worst 20 s 0.036) and 0.001
on five NCLT sessions (in m/s^2). An IMU that reports gravity-free acceleration has no such
norm: its values spread too widely around any level to pass for 1 g.
"""


def assumed_acceleration_unit(option: AccelerationUnitOption) -> AccelerationUnit:
    """The unit to read samples in before looking at them: m/s^2 unless the option states one."""

    return "mps2" if option == "auto" else option


def _median_is_1_g(samples: ImuSamples, level: float) -> bool:
    """Whether the acceleration norm keeps near ``level``, the value 1 g would read as."""

    norms = np.linalg.norm(np.asarray(samples.accel_mps2, dtype=np.float64), axis=1)
    norms = norms[np.isfinite(norms)]
    if not len(norms):
        return False
    return float(np.median(np.abs(norms / level - 1.0))) <= GRAVITY_NORM_TOLERANCE


def contradicting_acceleration_unit(
    samples: ImuSamples, stated: AccelerationUnit
) -> AccelerationUnit | None:
    """The unit the samples are in when it is clearly not the ``stated`` one, else ``None``.

    ``samples`` were read with ``stated``, so their acceleration is in m/s^2 only if it is
    right. ``None`` also covers samples that show gravity in neither unit.
    """

    other: AccelerationUnit = "g" if stated == "mps2" else "mps2"
    # what 1 g reads as when the samples are in the other unit
    level = 1.0 if stated == "mps2" else STANDARD_GRAVITY_MPS2**2
    return other if _median_is_1_g(samples, level) else None


def detected_acceleration_unit(
    samples: ImuSamples, topic: str
) -> tuple[AccelerationUnit, str | None]:
    """The unit of ``topic`` for ``auto``, and a note unless it is plainly the default m/s^2.

    ``samples`` were read as m/s^2, which also stays the unit when gravity shows in neither.
    """

    if contradicting_acceleration_unit(samples, "mps2") == "g":
        return "g", (
            f"{UNIT_NOTE}detected: {topic} records acceleration in g (its median norm is about "
            "1 g in that unit); converted to m/s^2"
        )
    if _median_is_1_g(samples, STANDARD_GRAVITY_MPS2):
        return "mps2", None
    return "mps2", (
        f"{UNIT_NOTE}assumed: {topic} read as m/s^2, its samples show 1 g in neither unit "
        "(state it with --acceleration-unit)"
    )


def acceleration_unit_problem(
    samples: ImuSamples, stated: AccelerationUnit, topic: str
) -> str | None:
    """Why the accelerations of ``topic`` cannot be used as stated, with the option to pass."""

    actual = contradicting_acceleration_unit(samples, stated)
    if actual is None:
        return None
    return (
        f"{topic} records acceleration in {UNIT_NAMES[actual]}, not in {UNIT_NAMES[stated]}: its "
        f"median norm is about 1 g in that unit; run again with --acceleration-unit {actual}"
    )
