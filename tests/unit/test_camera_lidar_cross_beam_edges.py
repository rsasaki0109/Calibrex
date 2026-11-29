"""Cross-beam depth edges: object tops between vertically adjacent beams."""

from __future__ import annotations

import numpy as np
import pytest

from calibrex.evaluation.camera_lidar_edge import EdgeAlignmentOptions, lidar_depth_edges

GROUND_Z = -1.7
BOX_X, BOX_HALF_WIDTH, BOX_TOP = 10.0, 2.0, 0.5
WALL_X = 30.0


def _cast(elevations_deg: np.ndarray, azimuth_step_deg: float = 0.2) -> np.ndarray:
    """A spinning LiDAR's returns from a ground plane, a box and a far wall (x forward)."""

    azimuth = np.radians(np.arange(-40.0, 40.0, azimuth_step_deg))
    points = []
    for elevation in np.radians(elevations_deg):
        direction = np.stack(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.full_like(azimuth, np.sin(elevation)),
            ],
            axis=1,
        )
        best = np.full(azimuth.shape, np.inf)
        if np.sin(elevation) < 0.0:
            best = np.minimum(best, GROUND_Z / direction[:, 2])
        to_box = BOX_X / direction[:, 0]
        hit = to_box[:, None] * direction
        on_box = (np.abs(hit[:, 1]) <= BOX_HALF_WIDTH) & (hit[:, 2] <= BOX_TOP)
        best = np.where(on_box, np.minimum(best, to_box), best)
        to_wall = WALL_X / direction[:, 0]
        best = np.minimum(best, to_wall)
        points.append(direction * best[:, None])
    return np.concatenate(points).astype(np.float32)


OPTIONS = {"min_jump_m": 0.3, "exponent": 0.5, "max_points": 20000, "min_ring_fraction": 0.5}


def test_cross_beam_edges_mark_the_box_top_between_the_beams() -> None:
    elevations = np.arange(-15.0, 10.01, 1.0)
    points = _cast(elevations)
    along, _along_weights, rings, _ = lidar_depth_edges(points, **OPTIONS)
    both, weights, both_rings, _ = lidar_depth_edges(points, cross_beam=True, **OPTIONS)
    assert rings == both_rings >= len(elevations) - 2
    assert weights.shape == (len(both),) and np.all(weights > 0.0)
    along_set = {tuple(p) for p in along.round(4)}
    extra = np.asarray([p for p in both.round(4) if tuple(p) not in along_set])
    assert len(extra) > 50
    # Every added edge is on the box's top, within half a beam spacing at 10 m.
    assert np.allclose(extra[:, 0], BOX_X, atol=0.05)
    assert np.all(np.abs(extra[:, 1]) <= BOX_HALF_WIDTH + 0.05)
    half_spacing_m = BOX_X * np.tan(np.radians(0.5)) + 0.01
    assert np.all(np.abs(extra[:, 2] - BOX_TOP) <= half_spacing_m)
    # The last beam on the box (2 deg) is 0.15 m below its top; halfway to the next is closer.
    last_beam_z = BOX_X * np.tan(np.radians(2.0))
    assert abs(float(np.mean(extra[:, 2])) - BOX_TOP) < 0.5 * (BOX_TOP - last_beam_z)


def test_cross_beam_edges_ignore_the_smooth_ground() -> None:
    points = _cast(np.arange(-24.0, -3.9, 0.5))
    points = points[points[:, 2] < GROUND_Z + 1e-3]  # the ground alone
    along, _, _, _ = lidar_depth_edges(points, **OPTIONS)
    both, _, _, _ = lidar_depth_edges(points, cross_beam=True, **OPTIONS)
    assert len(both) == len(along)


def test_cross_beam_option_is_off_and_absent_by_default() -> None:
    assert EdgeAlignmentOptions().cross_beam_edges is False
    assert "cross_beam_edges" not in EdgeAlignmentOptions().as_dict()
    assert EdgeAlignmentOptions(cross_beam_edges=True).as_dict()["cross_beam_edges"] is True
    points = _cast(np.arange(-15.0, 10.01, 1.0))
    default = lidar_depth_edges(points, **OPTIONS)
    off = lidar_depth_edges(points, cross_beam=False, **OPTIONS)
    assert all(np.array_equal(a, b) for a, b in zip(default[:2], off[:2], strict=True))


def test_cross_beam_edges_alone() -> None:
    points = _cast(np.arange(-15.0, 10.01, 1.0))
    along, _, _, _ = lidar_depth_edges(points, **OPTIONS)
    both, _, _, _ = lidar_depth_edges(points, cross_beam=True, **OPTIONS)
    alone, _, _, _ = lidar_depth_edges(points, cross_beam=True, along_beam=False, **OPTIONS)
    assert len(alone) == len(both) - len(along) > 50
    assert np.allclose(alone[:, 0], BOX_X, atol=0.05)
    assert "along_beam_edges" not in EdgeAlignmentOptions(cross_beam_edges=True).as_dict()
    record = EdgeAlignmentOptions(cross_beam_edges=True, along_beam_edges=False).as_dict()
    assert record["along_beam_edges"] is False
    with pytest.raises(ValueError, match="needs cross_beam_edges"):
        EdgeAlignmentOptions(along_beam_edges=False)
