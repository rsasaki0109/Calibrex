"""The cross-beam agreement rule: withhold axes the two fits disagree on."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "_cross_beam_screen", ROOT / "tools" / "av2_cross_beam_agreement_screen.py"
)
assert spec is not None and spec.loader is not None
screen = importlib.util.module_from_spec(spec)
sys.modules["_cross_beam_screen"] = screen
spec.loader.exec_module(screen)

START = Rotation.from_euler("xyz", [-90.0, 0.0, -90.0], degrees=True)


def _fit(delta_deg: tuple[float, float, float] | None) -> SimpleNamespace:
    start = SimpleNamespace(
        translation_m=[0.1, 0.0, -0.2],
        rotation_quat_xyzw=START.as_quat(),
        model_dump_json=lambda: "start",
    )
    if delta_deg is None:
        return SimpleNamespace(start_transform=start, transform=None)
    estimate = Rotation.from_rotvec(delta_deg, degrees=True) * START
    return SimpleNamespace(
        start_transform=start,
        transform=SimpleNamespace(rotation_quat_xyzw=estimate.as_quat()),
    )


def test_raw_delta_is_the_correction_about_the_camera_axes() -> None:
    delta = screen.raw_delta(_fit((3.0, -0.2, 0.1)))
    assert delta is not None
    assert abs(delta["roll"] - 3.0) < 1e-9
    assert abs(delta["pitch"] + 0.2) < 1e-9
    assert abs(delta["yaw"] - 0.1) < 1e-9


def test_disagreeing_axes_are_withheld_and_agreeing_ones_kept() -> None:
    # 22052525 x+3: the cross-beam fit stays at the turn, the default fit returns.
    assert screen.withheld_axes(_fit((0.0, 0.1, 0.0)), _fit((-3.0, 0.1, 0.0))) == {"roll"}
    assert screen.withheld_axes(_fit((-3.0, 0.1, 0.2)), _fit((-2.9, 0.0, -0.2))) == set()
    assert screen.withheld_axes(_fit((0.0, 0.0, 0.0)), _fit((0.0, 0.0, 0.51))) == {"yaw"}


def test_a_missing_fit_withholds_every_axis() -> None:
    assert screen.withheld_axes(_fit(None), _fit((0.0, 0.0, 0.0))) == set(screen.AXES)
    assert screen.withheld_axes(_fit((0.0, 0.0, 0.0)), _fit(None)) == set(screen.AXES)


def test_runs_and_criteria_are_fixed() -> None:
    assert screen.LIMIT_DEG == 0.5
    assert screen.RUNS[0] == "baseline" and len(screen.RUNS) == 7
    assert screen.TURNS["inject_x+3"] == "x:3" and screen.TURNS["inject_z+1"] == "z:1"
    assert "no_3deg_judged_right" in screen.CRITERIA
