"""First-order optics: focal points, image distances, magnification and chromatic focal shift, measured the
way a user reads them off the report (best_focus_shift_mm, centroid_mm) and compared with optiland's paraxial
solution and with the thin- and thick-lens formulas."""

import math

import engine as E
import pytest
import reference as ref
from test_raytrace_vs_optiland import AL1225, LA1131

LENSES = {
    "biconvex": E.lens("L", 20, 50, -50, 5),
    "LA1131": E.lens("L", 20, **LA1131),
    "LA1131_flipped": E.lens("L", 20, **LA1131, flip=True),
    "LA1509": E.lens("L", 20, 51.5, math.inf, 3.59),
    "meniscus_SF11": E.lens("L", 20, 30, 60, 4, "N-SF11"),
    "AL1225-B": E.lens("L", 20, **AL1225, diameter=12.5),
}


def focus_x(sources, elements, det_x):
    _, _, rep = E.run(sources, [*elements, E.detector(det_x)])
    d = rep["detectors"]["det"]
    assert d["collimated"] is False, d
    return det_x + d["best_focus_shift_mm"]


@pytest.mark.parametrize("name", list(LENSES))
def test_back_focal_point_matches_optiland(name, record):
    lens = LENSES[name]
    o = ref.coaxial([lens], 200, 587.6)
    want = ref.axis_crossing(o, 0, 1e-4, 0.0, 587.6)
    got = focus_x([E.beam(0.02, 200)], [lens], want + 1.0)  # a thin beam: the paraxial focus
    record(f"{name}: back focal point x (mm)", got, want, 2e-5, "optiland paraxial ray")


@pytest.mark.parametrize("name", list(LENSES))
def test_effective_focal_length_from_the_report_matches_optiland(name, record):
    """EFL = beam height / exit slope for a thin collimated beam: report tilt of a single off-axis ray."""
    lens, h = LENSES[name], 1e-3
    scene, res, _ = E.run([E.ray("r", [0, h, 0], [1, 0, 0])], [lens, E.detector(150)], report=False)
    d = E.rays_at(scene, res, "det")["r"]["dir"]
    record(f"{name}: EFL (mm)", -h / (d[1] / d[0]), ref.paraxial_efl(ref.coaxial([lens], 150, 587.6)), 1e-4,
           "optiland paraxial f2")


def test_thick_lens_formula_for_a_constant_index():
    r1, r2, t, n = 40.0, -60.0, 6.0, 1.6
    efl = 1 / ((n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2)))
    bfl = efl * (1 - (n - 1) * t / (n * r1))
    got = focus_x([E.beam(0.02, 200)], [E.lens("L", 20, r1, r2, t, n)], 20 + t / 2 + bfl + 0.5)
    assert got - (20 + t / 2) == pytest.approx(bfl, abs=2e-5)


@pytest.mark.parametrize("name", ["biconvex", "LA1131", "meniscus_SF11"])
@pytest.mark.parametrize("object_distance", [-150.0, -250.0, -600.0])
def test_finite_conjugate_image_matches_optiland(name, object_distance, record):
    lens = LENSES[name]
    obj = 20 + object_distance
    o = ref.coaxial([lens], 2000, 587.6, start=obj)
    want = ref.axis_crossing(o, obj, 0.0, 1e-5, 587.6, start=obj)
    src = {"name": "p", "type": "point", "position": [obj, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 0.005,
           "wavelength_nm": 587.6, "rays": 200}
    got = focus_x([src], [lens], want + 1.0)
    record(f"{name} object at {object_distance} mm: image x (mm)", got, want, 2e-4, "optiland paraxial ray")


@pytest.mark.parametrize("name", ["biconvex", "LA1131", "meniscus_SF11"])
def test_transverse_magnification_matches_optiland(name, record):
    """An object point 0.5 mm off axis images at m * 0.5 mm, with m from optiland's paraxial rays."""
    lens, obj, y = LENSES[name], -180.0, 0.5
    o = ref.coaxial([lens], 2000, 587.6, start=obj)
    image_x = ref.axis_crossing(o, obj, 0.0, 1e-5, 587.6, start=obj)
    chief = ref.trace(ref.coaxial([lens], image_x, 587.6, start=obj), [[obj, y * 1e-3, 0]],
                      [[1, -y * 1e-3 / (20 - obj), 0]], 587.6, start=obj)  # paraxial chief ray (scaled)
    m = chief["pos"][0, 1] / (y * 1e-3)
    src = {"name": "p", "type": "point", "position": [obj, y, 0], "axis": [1, -y / (20 - obj), 0],
           "half_angle_deg": 0.005, "wavelength_nm": 587.6, "rays": 200}
    _, _, rep = E.run([src], [lens, E.detector(image_x)])
    # Local x of a detector facing +x is world +y.
    record(f"{name}: image height of a 0.5 mm object (mm)", rep["detectors"]["det"]["centroid_mm"][0], m * y,
           2e-5, "optiland paraxial ray")


@pytest.mark.parametrize("name", ["biconvex", "LA1131", "meniscus_SF11"])
def test_chromatic_focal_shift_matches_optiland(name, record):
    lens = LENSES[name]
    shift = {}
    for wl in (486.1, 656.3):
        o = ref.coaxial([lens], 200, wl)
        want = ref.axis_crossing(o, 0, 1e-4, 0.0, wl)
        shift[wl] = (focus_x([E.beam(0.02, 200, wl)], [lens], want + 1.0), want)
    record(f"{name}: focus(C) - focus(F) (mm)", shift[656.3][0] - shift[486.1][0],
           shift[656.3][1] - shift[486.1][1], 4e-5, "optiland paraxial ray")


def ideal(f):
    return {"name": "O", "type": "ideal_lens", "focal_length": f, "diameter": 60, "position": [100, 0, 0],
            "axis": [1, 0, 0]}


@pytest.mark.parametrize("f, s", [(50.0, -120.0), (50.0, -75.0), (100.0, -300.0)])
def test_ideal_lens_obeys_the_thin_lens_equation_at_any_aperture(f, s, record):
    """1/s' = 1/f + 1/s and m = s'/s for every ray of a wide cone: the ideal lens maps ray slopes linearly."""
    s_img, y = 1 / (1 / f + 1 / s), 1.0
    src = {"name": "p", "type": "point", "position": [100 + s, y, 0], "axis": [1, 0, 0], "half_angle_deg": 5.0,
           "wavelength_nm": 600, "rays": 400}
    _, _, rep = E.run([src], [ideal(f), E.detector(100 + s_img, 400)])
    d = rep["detectors"]["det"]
    record(f"ideal f={f} s={s}: RMS spot in the thin-lens image plane (mm)", d["rms_radius_mm"], 0.0, 1e-9)
    record(f"ideal f={f} s={s}: image height (mm)", d["centroid_mm"][0], s_img / s * y, 1e-6)  # report has 6 decimals


def test_ideal_lens_images_a_virtual_object(record):
    """A beam converging on a point 20 mm behind an f = 30 lens focuses at s' = 1 / (1/30 + 1/20) = 12 mm."""
    f, s, y = 30.0, 20.0, 1.0
    s_img = 1 / (1 / f + 1 / s)
    rays = [E.ray(f"r{i}", [50, h, 0], [1, (y - h) / (100 + s - 50), 0], 600) for i, h in enumerate(range(-8, 9, 2))]
    scene, res, _ = E.run(rays, [ideal(f), E.detector(100 + s_img, 400)], report=False)
    hits = E.rays_at(scene, res, "det")
    record("ideal f=30, virtual object at +20 mm: image heights (mm)", [hits[r["name"]]["pos"][1] for r in rays],
           [s_img / s * y] * len(rays), 1e-9)
