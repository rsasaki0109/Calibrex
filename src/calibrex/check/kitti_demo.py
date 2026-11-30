"""A real recording for ``calibrex demo kitti-check``: KITTI raw drive 2011_09_26_0005.

The demo downloads one 15 s drive and its day's calibration from KITTI's own server,
converts the drive with ``calibrex convert kitti-raw`` (camera ``image_02``), and checks
the camera-LiDAR pair twice: with KITTI's calibration, and with the camera turned a few
degrees. Every step is a command a user can run on their own bag. The archives are
pinned by size and SHA-256 and are never redistributed by Calibrex; KITTI is licensed
CC BY-NC-SA 3.0 (cite Geiger et al., IJRR 2013).
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

KITTI_BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
DRIVE = "2011_09_26_drive_0005_sync"
DAY = "2011_09_26"
CAMERA = "image_02"
CAMERA_FRAME = "cam2_optical"
TURN_AXIS = "y"
TURN_DEG = 3.0
"""The turned candidate is KITTI's calibration with the camera turned this much in pitch."""
KITTI_NOTICE = (
    "KITTI raw data, CC BY-NC-SA 3.0, downloaded from KITTI's server (Geiger, Lenz, "
    "Stiller and Urtasun, Vision meets Robotics: The KITTI Dataset, IJRR 2013)"
)


@dataclass(frozen=True)
class Archive:
    """One pinned download."""

    name: str
    url: str
    size_bytes: int
    sha256: str
    members: tuple[str, ...]
    """Member path prefixes extracted from the archive; the rest is skipped."""


ARCHIVES = (
    Archive(
        name=f"{DRIVE}.zip",
        url=f"{KITTI_BASE_URL}2011_09_26_drive_0005/{DRIVE}.zip",
        size_bytes=645_940_900,
        sha256="eaa3635b6ad6a707a8bab53ca38567ada8c78eb743e96d558497872fa436c136",
        members=tuple(f"{DAY}/{DRIVE}/{part}/" for part in (CAMERA, "velodyne_points", "oxts")),
    ),
    Archive(
        name=f"{DAY}_calib.zip",
        url=f"{KITTI_BASE_URL}{DAY}_calib.zip",
        size_bytes=4_068,
        sha256="e0108cfd000cf802c14ed94fba38601185c792e5640abba015a34b7a85b812e0",
        members=(f"{DAY}/calib_",),
    ),
)


class DownloadError(RuntimeError):
    """A download did not reproduce its pinned size and SHA-256."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch_url(url: str, target: Path, progress: Callable[[int, int], None] | None) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "calibrex-demo"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, total)


def fetch(
    archive: Archive,
    directory: Path,
    *,
    downloader: Callable[[str, Path, Callable[[int, int], None] | None], None] = _fetch_url,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """The archive in ``directory``, downloaded unless a verified copy is already there."""

    directory.mkdir(parents=True, exist_ok=True)
    target = directory / archive.name
    if (
        target.is_file()
        and target.stat().st_size == archive.size_bytes
        and _sha256(target) == archive.sha256
    ):
        return target
    partial = target.with_suffix(target.suffix + ".part")
    downloader(archive.url, partial, progress)
    size = partial.stat().st_size
    if size != archive.size_bytes or _sha256(partial) != archive.sha256:
        partial.unlink(missing_ok=True)
        raise DownloadError(
            f"{archive.name}: the download does not match its pin ({size} bytes, expected "
            f"{archive.size_bytes}); try again, or download {archive.url} yourself into "
            f"{directory}"
        )
    partial.replace(target)
    return target


def extract(archive: Archive, path: Path, directory: Path) -> None:
    """Extract the archive's demo members (skipping the other cameras) into ``directory``."""

    root = directory.resolve()
    with zipfile.ZipFile(path) as zipped:
        for member in zipped.infolist():
            if member.is_dir() or not member.filename.startswith(archive.members):
                continue
            target = (directory / member.filename).resolve()
            if not target.is_relative_to(root):
                raise DownloadError(f"{archive.name}: unsafe member path {member.filename}")
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(member) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)


def turned_frames(bag: Path, target: Path) -> Path:
    """A ``slac.check_frames/v0.1`` file with the camera turned ``TURN_DEG`` in pitch.

    The camera's transform from the bag's ``/tf_static`` is turned about the camera's own
    ``TURN_AXIS``: ``T_camera_lidar' = Rot(TURN_AXIS, TURN_DEG) T_camera_lidar``, which a
    check that sees it reads as ``+TURN_DEG`` on pitch.
    """

    from calibrex.check.tf_sources import load_bag_tf_static

    source = load_bag_tf_static(bag)
    edges = [edge for edge in source.edges if edge.child == CAMERA_FRAME]  # type: ignore[union-attr]
    if len(edges) != 1:
        raise ValueError(f"the converted bag has no single {CAMERA_FRAME} transform")
    edge = edges[0]
    axis = np.eye(3)["xyz".index(TURN_AXIS)]
    turn = Rotation.from_rotvec(np.radians(-TURN_DEG) * axis)
    rotation = Rotation.from_quat(edge.transform.rotation_quat_xyzw) * turn
    payload = {
        "schema_version": "slac.check_frames/v0.1",
        "frames": [
            {
                "name": edge.child,
                "parent": edge.parent,
                "translation_m": [float(value) for value in edge.transform.translation_m],
                "rotation_quat_xyzw": [float(value) for value in rotation.as_quat()],
            }
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target
