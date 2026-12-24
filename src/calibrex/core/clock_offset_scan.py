"""Schema-valid record of the coarse clock-offset scan beside a rotation estimate."""

from __future__ import annotations

from pydantic import Field

from calibrex.core.result import StrictModel


class ClockOffsetScanRecord(StrictModel):
    """Where two sensors' angular rates agree best, over more than the estimator searches.

    The estimator looks within ``search_bound_s`` of zero, or of ``search_centre_s`` when the
    scan found the offset further out. When the scan cannot tell its best offset from another
    one, the estimator's own clock offset is not to be trusted, and neither is a mounting
    rotation that depends on it.
    """

    time_offset_s: float = Field(description="The offset at which the angular rates agree best.")
    margin: float = Field(
        description=(
            "How surely (in sigmas over 5 s blocks) that offset fits better than the rival "
            "one. Before 0.7.3 the rival was the best offset on the other side of the edge "
            "of the estimator's search around zero."
        )
    )
    rival_offset_s: float = Field(
        description="The best offset at least search_bound_s away from it."
    )
    rival_rotation_deg: float = Field(
        ge=0.0, description="Angle between the mounting rotations at the two offsets."
    )
    estimate_rotation_deg: float | None = Field(
        default=None,
        ge=0.0,
        description="Angle between the scan's mounting rotation and the estimate.",
    )
    explained_share: float | None = Field(
        default=None,
        le=1.0,
        description=(
            "Share of the squared angular rates that agrees at that offset: near 1 at the true "
            "one, less where the motion only resembles itself."
        ),
    )
    search_bound_s: float = Field(gt=0.0, description="How far the estimator itself looks.")
    search_centre_s: float | None = Field(
        default=None,
        description="The offset the estimator searched around, when not zero.",
    )
