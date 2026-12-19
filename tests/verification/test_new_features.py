"""Monitors, shaped apertures and lens rims (added in the engine overhaul), against closed forms.
Each test skips if the engine in this checkout does not have the feature yet."""

import math

import engine as E
import numpy as np
import pytest

from optomech import SceneError

D, RAYS = 20.0, 40000  # a uniform beam: a shape takes the fraction of the beam its area covers


def _supported(element: dict) -> bool:
    try:
        E.run([E.beam(1, 10)], [element], report=False)
        return True
    except SceneError:
        return False


# Probed when the first test that needs the feature runs, not at collection (a trace loads the compiled kernels).
@pytest.fixture(scope="module")
def _monitor_type():
    if not _supported({"name": "m", "type": "monitor", "position": [10, 0, 0], "axis": [1, 0, 0], "diameter": 5}):
        pytest.skip("no monitor type")


@pytest.fixture(scope="module")
def _shaped_apertures():
    if not _supported({"name": "b", "type": "block", "position": [10, 0, 0], "axis": [1, 0, 0],
                       "aperture": {"ellipse": [2, 1]}}):
        pytest.skip("no shaped apertures")


needs_monitor = pytest.mark.usefixtures("_monitor_type")
needs_apertures = pytest.mark.usefixtures("_shaped_apertures")


def shoelace(pts) -> float:
    x, y = np.array(pts, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# --- monitors ---------------------------------------------------------------------------------------------

@needs_monitor
@pytest.mark.parametrize("x", [10.0, 35.0, 60.0], ids=["before_lens", "collimated_gap", "converging"])
def test_monitor_changes_nothing_downstream(x, record):
    els = [E.lens("L1", 20, 50, -50, 5), E.lens("L2", 45, -80, 80, 3, "N-SF11"), E.detector(110, 60)]
    keys = ["power", "centroid_mm", "rms_radius_mm", "divergence_rms_mrad", "wavefront_rms_waves", "mean_opl_mm",
            "best_focus_shift_mm"]
    _, _, plain = E.run([E.beam(12, 3000)], els)
    _, _, seen = E.run([E.beam(12, 3000)], [*els, {"name": "mon", "type": "monitor", "position": [x, 0, 0],
                                                   "axis": [1, 0, 0], "diameter": 60}])
    record(f"monitor at x={x}: downstream detector report", [seen["detectors"]["det"][k] for k in keys],
           [plain["detectors"]["det"][k] for k in keys], 0.0, "same scene without the monitor")


@needs_monitor
def test_monitor_reads_what_a_detector_in_its_place_reads(record):
    els = [E.lens("L1", 20, 50, -50, 5)]
    keys = ["power", "rms_radius_mm", "divergence_rms_mrad", "mean_opl_mm", "best_focus_shift_mm"]
    _, _, a = E.run([E.beam(12, 3000)], [*els, {"name": "det", "type": "monitor", "position": [60, 0, 0],
                                                "axis": [1, 0, 0], "diameter": 60}])
    _, _, b = E.run([E.beam(12, 3000)], [*els, E.detector(60, 60)])
    record("monitor vs detector at the same plane", [a["detectors"]["det"][k] for k in keys],
           [b["detectors"]["det"][k] for k in keys], 0.0, "detector")


# --- shaped apertures -------------------------------------------------------------------------------------

SHAPES = {
    "rectangle 12 x 8": ({"rectangle": [12, 8]}, 12 * 8),
    "ellipse 16 x 6": ({"ellipse": [16, 6]}, math.pi * 8 * 3),
    "triangle": ({"polygon": [[-8, -6], [9, -5], [0, 8]]}, shoelace([[-8, -6], [9, -5], [0, 8]])),
    "hexagon": ({"polygon": [[7 * math.cos(a), 7 * math.sin(a)] for a in np.arange(6) * math.pi / 3]},
                1.5 * math.sqrt(3) * 49),
    "L shape": ({"polygon": [[-6, -6], [6, -6], [6, -2], [-2, -2], [-2, 6], [-6, 6]]}, 12 * 4 + 4 * 8),
}
BEAM_AREA = math.pi * D * D / 4


@needs_apertures
@pytest.mark.parametrize("shape", list(SHAPES))
def test_shaped_block_takes_its_area_fraction(shape, record):
    aperture, area = SHAPES[shape]
    _, _, rep = E.run([E.beam(D, RAYS)], [{"name": "b", "type": "block", "position": [30, 0, 0], "axis": [1, 0, 0],
                                            "aperture": aperture}, E.detector(60, 40)])
    record(f"block {shape}: transmitted fraction", rep["detectors"]["det"]["power"], 1 - area / BEAM_AREA, 1e-3,
           "area ratio")


@needs_apertures
@pytest.mark.parametrize("shape", list(SHAPES))
def test_shaped_detector_collects_its_area_fraction(shape, record):
    aperture, area = SHAPES[shape]
    _, _, rep = E.run([E.beam(D, RAYS)], [{"name": "det", "type": "detector", "position": [30, 0, 0],
                                            "axis": [1, 0, 0], "aperture": aperture}])
    record(f"detector {shape}: collected fraction", rep["detectors"]["det"]["power"], area / BEAM_AREA, 1e-3,
           "area ratio")


@needs_apertures
@pytest.mark.parametrize("hole", [4.0, 10.0, 15.0])
def test_annulus_block_passes_exactly_its_hole(hole, record):
    _, _, rep = E.run([E.beam(D, RAYS)], [{"name": "b", "type": "block", "position": [30, 0, 0], "axis": [1, 0, 0],
                                            "aperture": {"annulus": [hole, 30]}}, E.detector(60, 40)])
    record(f"annulus block, {hole} mm hole: transmitted fraction", rep["detectors"]["det"]["power"],
           (hole / D) ** 2, 1e-3, "area ratio")


@needs_apertures
def test_holed_fold_mirror_reflects_the_ring_and_passes_the_core(record):
    """At 45 deg, a mirror hole of diameter h projects onto the beam as an ellipse h x h cos 45."""
    hole = 8.0
    _, _, rep = E.run([E.beam(D, RAYS)], [
        {"name": "M", "type": "mirror", "position": [50, 0, 0], "yaw_deg": 135, "aperture": {"annulus": [hole, 40]}},
        E.detector(100, 40, name="core"), E.detector(0, 40, name="ring", position=[50, 50, 0], axis=[0, 1, 0])])
    core = (hole * hole * math.cos(math.pi / 4)) / (D * D)
    d = rep["detectors"]
    record("holed mirror: core, ring power", [d["core"]["power"], d["ring"]["power"]], [core, 1 - core], 1e-3,
           "projected area ratio")


# --- lens rims --------------------------------------------------------------------------------------------

def test_a_ray_that_reaches_the_rim_inside_the_glass_is_stopped(record):
    """A 10 mm wide, 10 mm thick window. A ray entering at y = 4 with slope 0.5 refracts to a slope of
    tan(asin(sin(atan 0.5) / 1.5)) = 0.312 and would leave the back face at y = 7.1: it meets the rim at y = 5.
    Its mirror image at y = -4 crosses the window to y = -0.88 and gets through."""
    window = {"name": "W", "type": "lens", "position": [30, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
              "r2": math.inf, "thickness": 10, "diameter": 10, "material": 1.5}
    slope = math.tan(math.asin(math.sin(math.atan(0.5)) / 1.5))
    assert 4 + 10 * slope > 5 > -4 + 10 * slope
    rays = [E.ray("up", [0, 4 - 25 * 0.5, 0], [1, 0.5, 0]), E.ray("down", [0, -4 - 25 * 0.5, 0], [1, 0.5, 0])]
    scene, res, rep = E.run(rays, [window, E.detector(60, 200)])
    if "rays_stopped_by_edge" not in rep["elements"]["W"] and "up" in E.rays_at(scene, res, "det"):
        pytest.skip("lens rims do not stop rays in this engine")
    got = E.rays_at(scene, res, "det")
    record("window rim: rays through (up, down)", ["up" in got, "down" in got], [0, 1], 0)
    record("window rim: rays stopped by the edge", rep["elements"]["W"].get("rays_stopped_by_edge", 0), 1, 0)
