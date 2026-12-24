"""Notice an accelerometer whose stated unit contradicts the gravity in its samples."""

from __future__ import annotations

from typing import Literal

import numpy as np

from calibrex.data.livox_ros2 import STANDARD_GRAVITY_MPS2, ImuSamples

AccelerationUnit = Literal["mps2", "g"]

GRAVITY_NORM_TOLERANCE = 0.15
"""A unit fits when the median deviation of the acceleration norm from 1 g is at most this
fraction of it.

Spent recordings, post hoc: 0.03 on FAST-LIVO hku2 (hand-held, in g; worst 20 s 0.036) and 0.001
on five NCLT sessions (in m/s^2). An IMU that reports gravity-free acceleration has no such
norm: its values spread too widely around any level to pass for 1 g.
"""


def contradicting_acceleration_unit(
    samples: ImuSamples, stated: AccelerationUnit
) -> AccelerationUnit | None:
    """The unit the samples are in when it is clearly not the ``stated`` one, else ``None``.

    ``samples`` were read with ``stated``, so their acceleration is in m/s^2 only if it is
    right. ``None`` also covers samples that show gravity in neither unit.
    """

    norms = np.linalg.norm(np.asarray(samples.accel_mps2, dtype=np.float64), axis=1)
    norms = norms[np.isfinite(norms)]
    if not len(norms):
        return None
    other: AccelerationUnit = "g" if stated == "mps2" else "mps2"
    # what 1 g reads as when the samples are in the other unit
    level = 1.0 if stated == "mps2" else STANDARD_GRAVITY_MPS2**2
    if float(np.median(np.abs(norms / level - 1.0))) <= GRAVITY_NORM_TOLERANCE:
        return other
    return None


def acceleration_unit_problem(
    samples: ImuSamples, stated: AccelerationUnit, topic: str
) -> str | None:
    """Why the accelerations of ``topic`` cannot be used as stated, with the option to pass."""

    actual = contradicting_acceleration_unit(samples, stated)
    if actual is None:
        return None
    names = {"mps2": "m/s^2", "g": "g"}
    return (
        f"{topic} records acceleration in {names[actual]}, not in {names[stated]}: its median norm "
        f"is about 1 g in that unit; run again with --acceleration-unit {actual}"
    )
