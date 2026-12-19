"""The showcase scene (examples/showcase): it traces without a collision, its one diagnostic is the grating's
placeholder holder, and its spectral lines land where the grating equation puts them."""

import math
from pathlib import Path

import pytest

from optomech import load_scene, summarize, trace

SHOWCASE = Path(__file__).parents[2] / "examples" / "showcase"


def test_confocal_spectrometer_lines_land_where_the_grating_equation_puts_them():
    # sin(beta) = lambda / d + sin(alpha): 300 lines/mm; the beam from the collimator and the way to the focusing
    # mirror are atan(40 / 200) either side of the grating's zero position, and the grating is turned from it by
    # asin(lambda_0 / (2 d cos(atan(40 / 200)))) so that 637 nm goes to the sensor's centre. The focusing mirror,
    # 10.155 deg off its axis, turns an angle into 200 cos(10.155 deg) mm times its tangent on the sensor.
    scene = load_scene(str(SHOWCASE / "confocal_spectrometer.yaml"))
    out = summarize(scene, trace(scene), collisions="primitives")
    assert out["collisions"] == [] and out["mechanics"]["unmounted"] == ["ferrule"]
    assert len(out["diagnostics"]) == 1 and "'grating'" in out["diagnostics"][0] and "placeholder" in out["diagnostics"][0]

    half = math.atan2(40, 200)
    alpha = half - math.asin(300e-6 * 637 / (2 * math.cos(half)))
    f_t = 200 * math.cos((math.radians(9) + half) / 2)

    def beta(nm):
        return math.asin(300e-6 * nm + math.sin(alpha))

    lines = {"NV0 575": 575, "NV- 637": 637, "sideband 659": 659, "sideband 680": 680, "sideband 698": 698}
    spots = out["detectors"]["spectrum"]["by_source"]
    for name, nm in lines.items():
        assert spots[name]["centroid_mm"][0] == pytest.approx(f_t * math.tan(beta(nm) - beta(637)), abs=0.006)
    # the long-pass filter (OD > 5 at 532 nm) keeps the laser from the spectrometer and passes the emission
    assert spots["laser"]["power"] < 1e-4 * spots["NV- 637"]["power"]
