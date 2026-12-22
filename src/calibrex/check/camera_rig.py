"""A synthetic camera + LiDAR rig in a hall, for the browser calibration simulator.

A pinhole camera and a 32-beam LiDAR look forward from one hand-held rig that walks up and
down the aisle of a 20 x 14 x 5 m hall with two rows of pillars and crates on both sides.
The image is rendered and the scan ray-cast analytically against those boxes, so
the truth is exact: ``T_camera_lidar`` is known, and ``calibrex check``'s camera-lidar pair
(edge alignment) can be run on a deployed value turned away from it. Every surface has its
own shade, so the box outlines the LiDAR sees as depth edges are also edges in the image.
Image and scan are taken at the same instant (1 Hz), so no motion compensation is needed,
unless a clock offset between the two is asked for.

camera-lidar judges rotation only: its edge objective sees translation through parallax
alone, too weakly to judge, so the simulator injects rotation errors only.

The data is simulated: it shows how the verdicts respond to the error, the noise and the
motion, not how well the check does on a real recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

CAMERA_PAIR = "camera-lidar"
CAMERA_FRAME = "camera_optical"
LIDAR_FRAME = "lidar"
IMAGE_TOPIC = "/camera/image_raw"
INFO_TOPIC = "/camera/camera_info"
LIDAR_TOPIC = "/lidar/points"
FRAME_RATE_HZ = 1.0
WIDTH, HEIGHT = 320, 240
FOCAL_PX = 240.0
CX, CY = 160.0, 120.0
IMAGE_NOISE = 2.0
"""Standard deviation of the image's pixel noise (grey levels)."""
_START_S = 1.7e9
_FIELDS = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1)]

R_CAMERA_LIDAR_NOMINAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
"""``camera <- lidar`` of a camera looking along the LiDAR's ``x`` (optical frame, z forward)."""
TRUE_TURN_DEG = (1.5, -2.0, 1.0)
"""The true mounting's small turn away from nominal (rotation vector about the camera axes)."""
TRUE_TRANSLATION_M = (0.05, -0.08, -0.10)

Box = tuple[tuple[float, float, float], tuple[float, float, float]]

ROOM: Box = ((0.0, 0.0, 0.0), (20.0, 14.0, 5.0))
"""The hall's interior (min, max corners, m)."""


def _hall_obstacles() -> tuple[Box, ...]:
    pillars = [
        ((x - 0.2, y - 0.2, 0.0), (x + 0.2, y + 0.2, 5.0))
        for x in (4.0, 8.0, 12.0, 16.0)
        for y in (3.5, 10.5)
    ]
    rng = np.random.default_rng(7)
    crates: list[Box] = []
    while len(crates) < 22:
        x, y = rng.uniform(1.0, 19.0), rng.uniform(1.0, 13.0)
        if 5.0 < y < 9.0:  # keep the aisle the rig walks free
            continue
        w, d, h = rng.uniform(0.6, 1.6), rng.uniform(0.6, 1.6), rng.uniform(0.5, 2.2)
        crates.append(
            (
                (round(x, 2), round(y, 2), 0.0),
                (round(x + w, 2), round(y + d, 2), round(h, 2)),
            )
        )
    return (*pillars, *crates)


OBSTACLES: tuple[Box, ...] = _hall_obstacles()
"""Pillars in two rows and crates on both sides of a free aisle (min, max corners, m)."""

_ROOM_SHADES = (150.0, 120.0, 175.0, 105.0, 70.0, 205.0)
"""Grey of the room's faces: walls x-, x+, y-, y+, then floor and ceiling."""
_BOX_SHADES = (60.0, 215.0, 95.0, 235.0, 40.0, 185.0, 140.0, 25.0, 200.0, 80.0, 245.0)
"""Grey of the boxes, cycled."""
_FACE_LIGHT = np.array([0.8, 0.9, 1.0, 0.85, 0.7, 1.1])
"""Lighting of a box face by its normal: -x, +x, -y, +y, -z (bottom), +z (top)."""

_ELEVATIONS = np.radians(np.linspace(-20.0, 20.0, 32))
_AZIMUTHS = np.radians(np.arange(-50.0, 50.0, 0.25))


def _lidar_beams() -> np.ndarray:
    elevation: np.ndarray = np.repeat(_ELEVATIONS, len(_AZIMUTHS))
    azimuth: np.ndarray = np.tile(_AZIMUTHS, len(_ELEVATIONS))
    beams: np.ndarray = np.column_stack(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    return beams


LIDAR_BEAMS = _lidar_beams()
"""Unit beams of one scan (LiDAR frame): 32 rings over +-20 deg, the front 100 deg."""


def _pixel_rays() -> np.ndarray:
    u, v = np.meshgrid(np.arange(WIDTH, dtype=float), np.arange(HEIGHT, dtype=float))
    rays: np.ndarray = np.stack(
        [(u - CX) / FOCAL_PX, (v - CY) / FOCAL_PX, np.ones_like(u)], axis=-1
    ).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


PIXEL_RAYS = _pixel_rays()
"""Unit ray of every pixel in the camera's optical frame, row-major."""


def raycast_shaded(origin: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Range (m) and the grey of the surface each unit direction from ``origin`` hits first."""

    safe = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
    inverse = 1.0 / safe
    low, high = (np.asarray(corner) for corner in ROOM)
    near, far = (low - origin) * inverse, (high - origin) * inverse
    exits = np.maximum(near, far)
    axis = np.argmin(exits, axis=1)
    ranges: np.ndarray = exits[np.arange(len(axis)), axis]
    positive = directions[np.arange(len(axis)), axis] > 0
    shade: np.ndarray = np.asarray(_ROOM_SHADES)[2 * axis + positive]
    for box, (box_low, box_high) in enumerate(OBSTACLES):
        near = (np.asarray(box_low) - origin) * inverse
        far = (np.asarray(box_high) - origin) * inverse
        entries = np.minimum(near, far)
        axis = np.argmax(entries, axis=1)
        enter = entries[np.arange(len(axis)), axis]
        leave = np.min(np.maximum(near, far), axis=1)
        hit = (enter <= leave) & (enter > 0.0) & (enter < ranges)
        # the face entered is the one facing the ray: its normal points against it
        facing = directions[np.arange(len(axis)), axis] < 0
        light = _FACE_LIGHT[2 * axis + facing]
        ranges = np.where(hit, enter, ranges)
        shade = np.where(hit, _BOX_SHADES[box % len(_BOX_SHADES)] * light, shade)
    return ranges, shade


def rig_pose(times_s: np.ndarray, excitation: float = 1.0) -> tuple[Rotation, np.ndarray]:
    """The LiDAR's attitude ``R_world_lidar`` and position (m) at ``times_s``.

    The rig walks up and down the hall's aisle looking from side to side, so the camera sees
    the pillars and crates from changing places; ``excitation`` scales its roll and
    pitch sway (0 keeps it level).
    """

    t = np.asarray(times_s, dtype=float)
    position = np.column_stack(
        [
            10.0 - 6.0 * np.cos(0.12 * t),
            7.0 + 0.8 * np.sin(0.31 * t),
            1.4 + 0.2 * np.sin(0.5 * t),
        ]
    )
    angles = np.column_stack(
        [
            0.12 * excitation * np.sin(0.7 * t),
            0.10 * excitation * np.sin(0.9 * t + 0.5) - 0.05,
            1.3 * np.sin(0.23 * t),
        ]
    )
    return Rotation.from_euler("xyz", angles), position


def true_extrinsic() -> tuple[Rotation, np.ndarray]:
    """``T_camera_lidar``: rotation and translation (m) of the LiDAR in the camera frame."""

    turn = Rotation.from_rotvec(np.radians(TRUE_TURN_DEG))
    return turn * Rotation.from_matrix(R_CAMERA_LIDAR_NOMINAL), np.array(TRUE_TRANSLATION_M)


def deployed_extrinsic(error_deg: tuple[float, float, float]) -> tuple[Rotation, np.ndarray]:
    """``T_camera_lidar`` turned by ``error_deg`` (xyz Euler) about the camera's axes.

    These are the axes ``calibrex check`` reports this pair's roll, pitch and yaw about: the
    optical frame's x (right), y (down) and z (forward). The translation is kept: this pair
    does not judge it.
    """

    rotation, translation = true_extrinsic()
    turn = Rotation.from_euler("xyz", error_deg, degrees=True)
    return turn * rotation, translation


EDGE_JUMP_M = 0.3
"""A range jump between neighbouring beams of a ring that makes the nearer point an edge."""


def depth_edges(points: np.ndarray) -> np.ndarray:
    """Mask of the scan's depth-edge points: nearer side of a range jump along a ring.

    These are the points the edge alignment scores against the image's edges (the
    object outlines); the browser draws them to show where they land in the image.
    """

    xyz = np.asarray(points, dtype=float)
    ranges = np.linalg.norm(xyz, axis=1)
    elevation = np.arcsin(np.clip(xyz[:, 2] / np.maximum(ranges, 1e-9), -1.0, 1.0))
    ring = np.argmin(np.abs(elevation[:, None] - _ELEVATIONS[None, :]), axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    order = np.lexsort((azimuth, ring))
    step = float(_AZIMUTHS[1] - _AZIMUTHS[0])
    same_ring = ring[order][1:] == ring[order][:-1]
    adjacent = same_ring & (np.diff(azimuth[order]) < 1.5 * step)
    jump = np.diff(ranges[order])
    edge = np.zeros(len(xyz), dtype=bool)
    edge[order[:-1][adjacent & (jump > EDGE_JUMP_M)]] = True  # the next point is farther
    edge[order[1:][adjacent & (jump < -EDGE_JUMP_M)]] = True  # the previous point is farther
    return edge


@dataclass(frozen=True)
class CameraRig:
    times_s: np.ndarray  # frame stamps (image and scan; taken together when offset_s is 0)
    images: list[np.ndarray]  # per frame, mono8 (HEIGHT x WIDTH)
    points: list[np.ndarray]  # per frame, in the LiDAR frame (float32)
    excitation: float
    noise_m: float
    offset_s: float = 0.0  # a scan stamped t was taken at t + offset


def camera_pose(
    lidar_attitude: Rotation, lidar_position: np.ndarray
) -> tuple[Rotation, np.ndarray]:
    """The camera's world pose from the LiDAR's, through the true ``T_camera_lidar``."""

    rotation, translation = true_extrinsic()
    lidar_camera = rotation.inv()  # R_lidar_camera
    origin = -lidar_camera.apply(translation)  # camera origin in the LiDAR frame
    return lidar_attitude * lidar_camera, lidar_position + lidar_attitude.apply(origin)


def synthetic_camera_rig(
    *,
    duration_s: float = 20.0,
    noise_m: float = 0.01,
    excitation: float = 1.0,
    seed: int = 0,
    offset_s: float = 0.0,
) -> CameraRig:
    """Render the image and ray-cast the scan at 1 Hz for ``duration_s``, with noise.

    With ``offset_s`` the LiDAR's clock is off: its scan stamped ``t`` was taken at
    ``t + offset_s`` while the image stamped ``t`` was taken at ``t``.
    """

    rng = np.random.default_rng(seed)
    times = np.arange(0.0, duration_s, 1.0 / FRAME_RATE_HZ)
    attitude, position = rig_pose(times, excitation)
    late_attitude, late_position = rig_pose(times + offset_s, excitation)
    images, clouds = [], []
    for index in range(len(times)):
        lidar = attitude[index]
        ranges, _ = raycast_shaded(late_position[index], late_attitude[index].apply(LIDAR_BEAMS))
        keep = (ranges > 0.3) & (ranges < 30.0)
        measured = ranges[keep] + rng.normal(0.0, noise_m, int(keep.sum()))
        clouds.append((LIDAR_BEAMS[keep] * measured[:, None]).astype("<f4"))
        camera, origin = camera_pose(lidar, position[index])
        _, shade = raycast_shaded(origin, camera.apply(PIXEL_RAYS))
        noisy = shade + rng.normal(0.0, IMAGE_NOISE, shade.shape)
        images.append(np.clip(np.round(noisy), 0, 255).astype(np.uint8).reshape(HEIGHT, WIDTH))
    return CameraRig(times, images, clouds, excitation, noise_m, offset_s)


def write_camera_bag(rig: CameraRig, directory: Path) -> Path:
    """The rig as a ROS 2 bag: ``Image`` (mono8), ``CameraInfo`` and ``PointCloud2``."""

    from calibrex.data.ros_cdr_writer import encode_camera_info, encode_image, encode_pointcloud2
    from calibrex.data.rosbag2_writer import Rosbag2Writer

    bag = directory / "camera_rig"
    with Rosbag2Writer(bag) as writer:
        writer.add_topic(IMAGE_TOPIC, "sensor_msgs/msg/Image")
        writer.add_topic(INFO_TOPIC, "sensor_msgs/msg/CameraInfo")
        writer.add_topic(LIDAR_TOPIC, "sensor_msgs/msg/PointCloud2")
        for t, image, points in zip(rig.times_s, rig.images, rig.points, strict=True):
            ns = round((t + _START_S) * 1e9)
            writer.write(
                INFO_TOPIC,
                ns,
                encode_camera_info(
                    frame_id=CAMERA_FRAME,
                    timestamp_ns=ns,
                    height=HEIGHT,
                    width=WIDTH,
                    k=(FOCAL_PX, 0.0, CX, 0.0, FOCAL_PX, CY, 0.0, 0.0, 1.0),
                ),
            )
            writer.write(
                IMAGE_TOPIC,
                ns,
                encode_image(
                    frame_id=CAMERA_FRAME,
                    timestamp_ns=ns,
                    height=HEIGHT,
                    width=WIDTH,
                    encoding="mono8",
                    step=WIDTH,
                    data=image.tobytes(),
                ),
            )
            writer.write(
                LIDAR_TOPIC,
                ns,
                encode_pointcloud2(
                    frame_id=LIDAR_FRAME,
                    timestamp_ns=ns,
                    fields=_FIELDS,
                    point_step=12,
                    data=points.tobytes(),
                ),
            )
    return bag


def write_camera_frames(rotation: Rotation, translation: np.ndarray, path: Path) -> Path:
    """A ``--tf`` frames file with the LiDAR mounted on the camera by ``T_camera_lidar``."""

    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "slac.check_frames/v0.1",
                "frames": [
                    {
                        "name": LIDAR_FRAME,
                        "parent": CAMERA_FRAME,
                        "translation_m": [float(v) for v in translation],
                        "rotation_quat_xyzw": [float(v) for v in rotation.as_quat()],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path
