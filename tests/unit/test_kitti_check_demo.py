"""calibrex demo kitti-check: pinned downloads, selective extraction, the turned camera."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from calibrex.check import kitti_demo as demo
from calibrex.cli.main import _build_parser as build_parser


def _archive(payload: bytes, members: tuple[str, ...] = ("a/",)) -> demo.Archive:
    return demo.Archive(
        name="x.zip",
        url="https://example.invalid/x.zip",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        members=members,
    )


def test_fetch_verifies_the_pin_and_reuses_a_verified_copy(tmp_path: Path) -> None:
    payload = b"kitti" * 100
    archive = _archive(payload)
    calls: list[str] = []

    def downloader(url: str, target: Path, progress: object) -> None:
        calls.append(url)
        target.write_bytes(payload)

    path = demo.fetch(archive, tmp_path, downloader=downloader)
    assert path.read_bytes() == payload
    demo.fetch(archive, tmp_path, downloader=downloader)
    assert len(calls) == 1  # the second call reuses the verified file


def test_fetch_rejects_a_download_that_differs_from_the_pin(tmp_path: Path) -> None:
    archive = _archive(b"expected")

    def downloader(url: str, target: Path, progress: object) -> None:
        target.write_bytes(b"something else")

    with pytest.raises(demo.DownloadError, match="does not match its pin"):
        demo.fetch(archive, tmp_path, downloader=downloader)
    assert not list(tmp_path.iterdir())  # no partial file is left behind


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, data in entries.items():
            zipped.writestr(name, data)
    return buffer.getvalue()


def test_extract_takes_only_the_demo_members(tmp_path: Path) -> None:
    data = _zip({"d/image_02/0.png": b"img", "d/image_00/0.png": b"other", "d/oxts/0.txt": b"o"})
    path = tmp_path / "x.zip"
    path.write_bytes(data)
    demo.extract(_archive(data, ("d/image_02/", "d/oxts/")), path, tmp_path / "out")
    out = tmp_path / "out"
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["d/image_02/0.png", "d/oxts/0.txt"]


def test_extract_refuses_a_path_outside_the_directory(tmp_path: Path) -> None:
    data = _zip({"../evil.txt": b"x"})
    path = tmp_path / "x.zip"
    path.write_bytes(data)
    with pytest.raises(demo.DownloadError, match="unsafe"):
        demo.extract(_archive(data, ("../",)), path, tmp_path / "out")


def test_turned_frames_turn_the_camera_in_pitch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Rotation.from_euler("xyz", [-90.0, 0.0, -90.0], degrees=True)
    edge = SimpleNamespace(
        child=demo.CAMERA_FRAME,
        parent="imu_link",
        transform=SimpleNamespace(
            translation_m=[1.0, 0.0, 0.5], rotation_quat_xyzw=list(original.as_quat())
        ),
    )
    monkeypatch.setattr(
        "calibrex.check.tf_sources.load_bag_tf_static",
        lambda bag: SimpleNamespace(edges=[edge]),
    )
    path = demo.turned_frames(tmp_path / "bag", tmp_path / "turned.yaml")
    (frame,) = yaml.safe_load(path.read_text())["frames"]
    assert frame["name"] == demo.CAMERA_FRAME and frame["parent"] == "imu_link"
    turned = Rotation.from_quat(frame["rotation_quat_xyzw"])
    # T_camera_parent' = Rot(y, 3 deg) T_camera_parent, i.e. the inverse of the stored rotation.
    delta = (turned.inv() * original).as_rotvec(degrees=True)
    assert np.allclose(delta, [0.0, demo.TURN_DEG, 0.0], atol=1e-9)


def test_the_demo_command_is_wired() -> None:
    args = build_parser().parse_args(["demo", "kitti-check", "--output-dir", "x"])
    assert args.func.__name__ == "_cmd_demo_kitti_check"
    assert args.output_dir == Path("x") and args.keep_download is False


def test_the_pins_name_kittis_server() -> None:
    for archive in demo.ARCHIVES:
        assert archive.url.startswith(demo.KITTI_BASE_URL)
        assert len(archive.sha256) == 64 and archive.size_bytes > 0
