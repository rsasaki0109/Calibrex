"""Schema-valid record of the coarse clock-offset scan beside a rotation estimate."""

from __future__ import annotations

from pydantic import Field

from calibrex.core.result import StrictModel


class ClockOffsetScanRecord(StrictModel):
    """Where two sensors' angular rates agree best, over more than the estimator searches.

    The estimator looks only within ``search_bound_s``. When the scan's best offset lies
    outside it, or when it cannot tell the two sides apart, the estimator's own clock offset
    is not to be trusted, and neither is a mounting rotation that depends on it.
    """

    time_offset_s: float = Field(description="The offset at which the angular rates agree best.")
    margin: float = Field(
        description=(
            "How surely (in sigmas over 5 s blocks) that offset fits better than the best one "
            "on the other side of the estimator's search edge."
        )
    )
    rival_offset_s: float = Field(description="That best offset on the other side.")
    rival_rotation_deg: float = Field(
        ge=0.0, description="Angle between the mounting rotations at the two offsets."
    )
    estimate_rotation_deg: float | None = Field(
        default=None,
        ge=0.0,
        description="Angle between the scan's mounting rotation and the estimate.",
    )
    search_bound_s: float = Field(gt=0.0, description="How far the estimator itself looks.")
