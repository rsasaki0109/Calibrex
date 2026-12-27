"""``--redact-paths``: the HTML reports of check, estimate and drift name no directory."""

from __future__ import annotations

import html
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.unit import test_check_drift as drift_fixture
from tests.unit.check_fixtures import default_tf, write_check_bag
from tests.unit.test_check_estimate import _imu_lidar_full, _install

from calibrex.check import estimators
from calibrex.check.estimators import EstimatorRun, PairContext
from calibrex.cli.main import main
from calibrex.data.acceleration_unit import UNIT_NOTE
from calibrex.visualization.redaction import PathRedactor, argument_paths

SECRETS = ("client x", "client%20x", "site-7", "results-y")


def _with_notes(ctx: PairContext) -> EstimatorRun:
    """A run whose notes name a topic and a file, as those of a real estimator do."""

    run = _imu_lidar_full(ctx)
    notes = (f"{UNIT_NOTE}detected: /imu records g", f"external camera (video): {ctx.bag}")
    return EstimatorRun(**{**vars(run), "notes": notes})


def _leaks(page: str) -> list[str]:
    return [secret for secret in SECRETS if secret in page]


@pytest.fixture(params=["relative", "absolute"])
def site(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory whose names must not leak, as the command line would give it."""

    monkeypatch.chdir(tmp_path)
    (tmp_path / "client x" / "site-7").mkdir(parents=True)
    root = Path() if request.param == "relative" else tmp_path
    return root / "client x" / "site-7"


def test_check_and_estimate_reports_name_no_directory(
    site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag = write_check_bag(site / "bag.db3", tf_messages=[default_tf()])
    _install(monkeypatch, {"imu-lidar": _with_notes})
    out = site / "results-y"
    out.mkdir()
    common = [str(bag), "--no-cache", "-q", "--html"]
    result = out / "check.json"
    runs = {
        "check": ["check", *common, "check.html", "--output", str(result), "--fail-on", "never"],
        "estimate": ["estimate", *common, "estimate.html", "--output", str(out / "est")],
        "render": ["render", str(out / "est" / "bag_estimate.json"), "--html", "./again.html"],
    }
    for name, argv in runs.items():
        report = Path(next(a for a in argv if a.endswith(".html")))
        report = report if name != "render" else Path("again.html").absolute()
        argv = [str(report) if a == "./again.html" else a for a in argv]
        assert main(argv) == 0
        assert _leaks(report.read_text(encoding="utf-8")), name  # the default is unchanged
        assert main([*argv, "--redact-paths"]) == 0
        page = report.read_text(encoding="utf-8")
        assert not _leaks(page), name
        assert ".../bag.db3" in page
        assert "/imu records g" in page  # a topic is not a path


def test_drift_report_names_no_directory(site: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bags = [write_check_bag(site / f"rec{n}.db3") for n in (1, 2, 3)]
    _drift_estimators(monkeypatch)
    argv = ["drift", *map(str, bags), "--output", str(site / "results-y"), "--no-cache", "-q"]
    argv += ["--html", "drift.html", "--fail-on", "never"]
    for extra, leaks in (([], True), (["--redact-paths"], False)):
        drift_fixture._set_errors((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
        assert main([*argv, *extra]) == 0
        page = Path("drift.html").read_text(encoding="utf-8")
        assert bool(_leaks(page)) is leaks
        assert "rec3.db3 disagrees" in page
    assert "calibrex estimate '.../rec3.db3'" in html.unescape(page)

    # the saved artifact gives the same page, without the recordings
    for bag in bags:
        bag.unlink()
    result = str(site / "results-y" / "calibration_drift.json")
    again = Path("again.html").absolute()
    assert main(["render", result, "--html", str(again), "--redact-paths"]) == 0
    assert again.read_text(encoding="utf-8") == page
    assert main(["render", result]) == 0
    assert _leaks((site / "results-y" / "calibration_drift.html").read_text(encoding="utf-8"))
    assert main(["render", result, "--format", "evidence-card"]) != 0


def _drift_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    table: dict[str, Callable[[PairContext], EstimatorRun]] = dict.fromkeys(
        estimators.ESTIMATORS, drift_fixture._skip
    )
    table["imu-lidar"] = drift_fixture._stub
    monkeypatch.setattr(estimators, "ESTIMATORS", table)


@pytest.mark.parametrize("command", ["check", "estimate", "drift"])
def test_the_option_needs_a_report(
    tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    bags = [str(tmp_path / name) for name in ("a", "b")][: 2 if command == "drift" else 1]
    argv = [command, *bags, "--redact-paths", "--output", str(tmp_path / "o")]
    assert main(argv) != 0
    assert "--redact-paths needs --html" in capsys.readouterr().err


def test_known_paths_are_found_when_relative_or_with_spaces() -> None:
    redact = PathRedactor(
        paths=argument_paths(["--tf", "a b/rig.yaml", "--output=x/out", "--camera", "/cam0/image"]),
        keep=["/cam0/image", "/imu"],
    )
    assert redact("read 'a b/rig.yaml' and x/out/frames.yaml.") == (
        "read '.../rig.yaml' and .../frames.yaml."
    )
    assert redact("/cam0/image, /imu: m/s^2 and yaw/pitch") == (
        "/cam0/image, /imu: m/s^2 and yaw/pitch"
    )
    assert redact("/home/me/a b/rig.yaml") == ".../rig.yaml"
