"""LiDAR-LiDAR extrinsic by registering one LiDAR's scans to the other's local maps.

A reference LiDAR's odometry places its scans in one frame; around each sample
time a local map is built from its nearby scans.  A scan of the target LiDAR
taken at that time must then land on the map through ``P X``, where ``P`` is
the reference pose ``T_odom_reference`` and ``X = T_reference_target`` is the
extrinsic.  All samples are solved jointly for one ``X`` by Gauss-Newton on
point-to-plane residuals with Huber weights, re-associating correspondences
between iterations.

Unlike motion-based hand-eye calibration, which needs each LiDAR's relative
motion to be accurate and fails when one odometry is weak (a 16-beam LiDAR
turned on its side, for example), every sample constrains all six degrees of
freedom directly from the scene, and the LiDARs need only a small overlap in
what they see over a few seconds.

A sample may also give every target point its own reference pose
(``point_poses``): the reference trajectory evaluated at that point's capture
time.  This accumulates several sparse target scans into one sample and
deskews them along the reference trajectory, which a sparse, non-repetitive
LiDAR on a shaking platform (the Unitree L1 on a Go2's head) needs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from calibrex.core.query_threads import query_workers

FloatArray: TypeAlias = NDArray[np.float64]
EXTRINSIC_DOFS: tuple[str, ...] = ("roll", "pitch", "yaw", "x", "y", "z")
MapBackend: TypeAlias = Literal["cpu", "cuda"]


class _MapRuntime(Protocol):
    def identity(self) -> str: ...

    def residuals(self, sample: MapSample, extrinsic: FloatArray) -> FloatArray: ...

    def normal_equations(
        self, samples: Sequence[MapSample], extrinsic: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...


def _map_runtime(
    samples: Sequence[MapSample], options: MapSampleOptions, backend: MapBackend,
) -> _MapRuntime | None:
    if backend == "cpu":
        return None
    if backend != "cuda":
        raise ValueError("map registration backend must be cpu or cuda")
    if any(sample.point_poses is not None for sample in samples):
        raise ValueError(
            "CUDA map registration does not support per-point reference poses "
            "(target accumulation or target deskew); use the cpu backend"
        )
    try:
        from calibrex.solvers.cuda_lidar_map_adapter import CudaMapRuntime
    except ImportError as exc:
        message = "CUDA map registration requires the optional calibrex[cuda] adapter"
        raise ValueError(message) from exc
    return CudaMapRuntime(samples, options)


@dataclass(frozen=True)
class MapSampleOptions:
    """Correspondence gating, robust loss, and iterations."""

    max_correspondence_m: float = 0.5
    normal_neighbours: int = 10
    max_planarity_ratio: float = 0.2
    huber_m: float = 0.05
    iterations: int = 15
    convergence_rotation_rad: float = 1.0e-6
    convergence_translation_m: float = 1.0e-5
    query_workers: int = 1

    def __post_init__(self) -> None:
        if type(self.query_workers) is not int or self.query_workers < 1:
            raise ValueError("map query_workers must be a positive integer")


class _MapNormals:
    """Cache independent native eigensolves for reached map points."""

    def __init__(
        self, points: FloatArray, tree: cKDTree, options: MapSampleOptions,
    ) -> None:
        self.points = points
        self.tree = tree
        self.options = options
        self.normals: FloatArray = np.zeros_like(points)
        self.planar: NDArray[np.bool_] = np.zeros(len(points), dtype=bool)
        self.done: NDArray[np.bool_] = np.zeros(len(points), dtype=bool)

    def ensure(self, indices: NDArray[np.intp]) -> None:
        missing = np.unique(indices[~self.done[indices]])
        if not len(missing):
            return
        k = min(self.options.normal_neighbours, len(self.points))
        _, neighbours = self.tree.query(
            self.points[missing], k=k,
            workers=query_workers(self.options.query_workers, len(missing)),
        )
        values = self.points[neighbours]
        centered = values - values.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centered, centered) / max(k, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        self.normals[missing] = eigenvectors[:, :, 0]
        self.planar[missing] = (
            eigenvalues[:, 0] <= self.options.max_planarity_ratio * eigenvalues[:, 1]
        )
        self.done[missing] = True


@dataclass
class MapSample:
    """One target scan and the reference map around its time."""

    time_s: float
    block: int
    reference_pose: FloatArray  # T_odom_reference at the sample time
    target_points: FloatArray  # (N, 3) in the target LiDAR frame
    map_points: FloatArray  # (M, 3) in the odometry frame
    # (N, 4, 4) T_odom_reference at each target point's capture time, or None to use
    # ``reference_pose`` for every point.
    point_poses: FloatArray | None = None
    _tree: cKDTree | None = None
    _normals: FloatArray | None = None
    _planar: NDArray[np.bool_] | None = None
    _normal_cache: _MapNormals | None = field(default=None, repr=False, compare=False)

    def _cached_normals(self, options: MapSampleOptions) -> _MapNormals:
        if self._tree is None:
            self._tree = cKDTree(self.map_points)
        if self._normal_cache is None:
            self._normal_cache = _MapNormals(self.map_points, self._tree, options)
        return self._normal_cache

    def prepare(self, options: MapSampleOptions) -> None:
        """Build the map's kd-tree and planar normals once."""

        if self._normals is not None and self._planar is not None:
            return
        cache = self._cached_normals(options)
        cache.ensure(np.arange(len(self.map_points), dtype=np.intp))
        self._normals = cache.normals
        self._planar = cache.planar

    def residuals(
        self, extrinsic: FloatArray, options: MapSampleOptions
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Point-to-plane residuals, their normals, and the transformed points."""

        residual, normals, points, _ = self.residuals_with_poses(extrinsic, options)
        return residual, normals, points

    def world_points(self, extrinsic: FloatArray) -> FloatArray:
        """Target points in the odometry frame through ``P X`` (per point if given)."""

        if self.point_poses is None:
            transform = self.reference_pose @ extrinsic
            return np.asarray(self.target_points @ transform[:3, :3].T + transform[:3, 3])
        in_reference = self.target_points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        poses = self.point_poses
        return np.asarray(
            np.einsum("nij,nj->ni", poses[:, :3, :3], in_reference) + poses[:, :3, 3]
        )

    def residuals_with_poses(
        self, extrinsic: FloatArray, options: MapSampleOptions
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """As :meth:`residuals`, plus the reference pose(s) of the kept points.

        The poses are ``(4, 4)`` without ``point_poses`` and ``(K, 4, 4)`` with.
        """

        if self._tree is None:
            self._tree = cKDTree(self.map_points)
        world = self.world_points(extrinsic)
        distances, indices = self._tree.query(
            world, distance_upper_bound=options.max_correspondence_m,
            workers=query_workers(options.query_workers, len(world)),
        )
        valid = np.isfinite(distances)
        normals, planar = self._normals, self._planar
        if normals is None or planar is None:
            cache = self._cached_normals(options)
            cache.ensure(indices[valid])
            normals, planar = cache.normals, cache.planar
        valid[valid] &= planar[indices[valid]]
        normals = normals[indices[valid]]
        targets = self.map_points[indices[valid]]
        residual = np.einsum("ij,ij->i", world[valid] - targets, normals)
        poses = self.reference_pose if self.point_poses is None else self.point_poses[valid]
        return residual, normals, self.target_points[valid], poses


_NATIVE_MAP_RESIDUALS = MapSample.residuals


@dataclass(frozen=True)
class MapExtrinsicResult:
    """Joint estimate of ``X = T_reference_target`` with its analytic covariance."""

    status: Literal["converged", "max_iterations", "insufficient_samples"]
    transform: FloatArray | None
    covariance: FloatArray | None  # 6x6 over (left rotation about reference axes, translation)
    sigma_m: float | None
    samples: int
    correspondences: int
    iterations: int
    execution_backend: str = "numpy_scipy"


def solve_map_extrinsic(
    samples: Sequence[MapSample],
    initial: FloatArray,
    options: MapSampleOptions | None = None,
    *,
    backend: MapBackend = "cpu",
    _runtime: _MapRuntime | None = None,
) -> MapExtrinsicResult:
    """Gauss-Newton with Huber weights over every sample's correspondences.

    The update is a left perturbation of ``X``: a rotation ``w`` about the
    reference LiDAR's axes and a translation ``v`` in its frame,
    ``X <- (Exp(w), v) X``.
    """

    opts = options or MapSampleOptions()
    runtime = _runtime if _runtime is not None else _map_runtime(samples, opts, backend)
    identity = "numpy_scipy" if runtime is None else runtime.identity()
    if len(samples) < 3:
        return MapExtrinsicResult("insufficient_samples", None, None, None, len(samples), 0, 0,
                                  identity)
    extrinsic = np.asarray(initial, dtype=np.float64).copy()
    hessian = np.eye(6)
    sigma = opts.huber_m
    count = 0
    status: Literal["converged", "max_iterations", "insufficient_samples"] = "max_iterations"
    iteration = 0
    for iteration in range(1, opts.iterations + 1):
        hessian = np.zeros((6, 6))
        gradient = np.zeros(6)
        stacked: list[FloatArray] = []
        count = 0
        for sample in (samples if runtime is None else ()):
            if sample.point_poses is None:
                residual, normals, points = sample.residuals(extrinsic, opts)
                poses = sample.reference_pose
            else:
                residual, normals, points, poses = sample.residuals_with_poses(extrinsic, opts)
            if len(residual) == 0:
                continue
            jacobian = _jacobian(poses, extrinsic, normals, points)
            weight = np.minimum(1.0, opts.huber_m / np.maximum(np.abs(residual), 1e-12))
            hessian += jacobian.T @ (jacobian * weight[:, None])
            gradient += jacobian.T @ (weight * residual)
            stacked.append(residual)
            count += len(residual)
        if runtime is not None:
            hessian, gradient, residual = runtime.normal_equations(samples, extrinsic)
            stacked = [residual]
            count = len(residual)
        if count < 30:
            return MapExtrinsicResult(
                "insufficient_samples", None, None, None, len(samples), count, iteration, identity
            )
        step = -np.linalg.solve(hessian + 1e-9 * np.eye(6), gradient)
        update = np.eye(4)
        update[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix()
        update[:3, 3] = step[3:]
        # Left perturbation about the reference frame: rotate X, then translate.
        extrinsic = np.block(
            [
                [
                    update[:3, :3] @ extrinsic[:3, :3],
                    (update[:3, :3] @ extrinsic[:3, 3] + step[3:])[:, None],
                ],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ]
        )
        residuals = np.concatenate(stacked)
        sigma = max(float(1.4826 * np.median(np.abs(residuals))), 1e-6)
        if (
            np.linalg.norm(step[:3]) < opts.convergence_rotation_rad
            and np.linalg.norm(step[3:]) < opts.convergence_translation_m
        ):
            status = "converged"
            break
    covariance = np.linalg.inv(hessian + 1e-12 * np.eye(6)) * sigma**2
    return MapExtrinsicResult(status, extrinsic, covariance, sigma, len(samples), count, iteration,
                              identity)


def chi_square(
    samples: Sequence[MapSample],
    extrinsic: FloatArray,
    sigma_m: float,
    options: MapSampleOptions | None = None,
    *,
    backend: MapBackend = "cpu",
    _runtime: _MapRuntime | None = None,
) -> tuple[float, float, int]:
    """Clipped chi-square, median absolute residual, and correspondences for fixed ``X``.

    Points whose correspondence falls outside the gate contribute the clip
    value, so a wrong extrinsic cannot lower its score by losing points.
    """

    opts = options or MapSampleOptions()
    runtime = _runtime if _runtime is not None else _map_runtime(samples, opts, backend)
    total = 0.0
    residual_parts: list[FloatArray] = []
    count = 0
    for sample in samples:
        if runtime is None:
            residual, _, _ = sample.residuals(extrinsic, opts)
        else:
            residual = runtime.residuals(sample, extrinsic)
        lost = len(sample.target_points) - len(residual)
        total += float(np.sum(np.minimum((residual / sigma_m) ** 2, 25.0))) + 25.0 * lost
        residual_parts.append(residual)
        count += len(residual)
    stacked = np.concatenate(residual_parts) if residual_parts else np.zeros(0)
    median = float(np.median(np.abs(stacked))) if len(stacked) else math.nan
    return total, median, count


def perturb_extrinsic(extrinsic: FloatArray, dof: str, amount: float) -> FloatArray:
    """Left-perturb one DoF: a rotation (rad) about a reference axis, or a translation (m)."""

    index = EXTRINSIC_DOFS.index(dof)
    moved = extrinsic.copy()
    if index < 3:
        axis = np.zeros(3)
        axis[index] = amount
        rotation = Rotation.from_rotvec(axis).as_matrix()
        moved[:3, :3] = rotation @ extrinsic[:3, :3]
        moved[:3, 3] = rotation @ extrinsic[:3, 3]
    else:
        moved[index - 3, 3] += amount
    return moved


def _jacobian(
    pose: FloatArray, extrinsic: FloatArray, normals: FloatArray, points: FloatArray
) -> FloatArray:
    """d(residual)/d(w, v) for the left perturbation of ``X``.

    ``pose`` is one ``(4, 4)`` reference pose or one per point, ``(N, 4, 4)``.
    """

    # q = P (Exp(w) X p + v) with p_ref = X p the point in the reference frame.
    in_reference = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    if pose.ndim == 3:
        normals_in_reference = np.einsum("nk,nkj->nj", normals, pose[:, :3, :3])
    else:
        normals_in_reference = normals @ pose[:3, :3]
    rotation_part = np.cross(in_reference, normals_in_reference)
    return np.column_stack([rotation_part, normals_in_reference])
