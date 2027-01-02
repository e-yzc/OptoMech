"""Conic mirrors (a mirror's `conic` and `asphere`): a paraboloid focuses an on-axis collimated beam to a point, where
a sphere of the same vertex radius has the third-order spherical aberration of a mirror; an ellipsoid images one
focus onto the other; a hyperboloid sends light from its real focus as if from its virtual one. Scene errors."""

import math

import numpy as np
import pytest
from physics_bench import det, ideal, run

from optomech import SceneError, scene_from_dict
from optomech.parts.catalog import list_parts, load_part

R, H, X_M = 200.0, 10.0, 300.0  # vertex radius, beam radius, mirror vertex


def _mirror(radius, x=X_M, diameter=40.0, **shape):
    return {"name": "M", "type": "mirror", "position": [x, 0, 0], "axis": [-1, 0, 0], "diameter": diameter,
            "radius": radius, **shape}


def _collimated(n=400):
    # Between the paraxial focus (x = 200) and the mirror, so the returning light meets the detector from the front.
    return {"name": "src", "type": "collimated", "position": [250, 0, 0], "axis": [1, 0, 0], "diameter": 2 * H,
            "wavelength_nm": 633, "rays": n}


def _sphere_spot(n):
    """RMS radius at the paraxial focus of a sphere of radius R for the sunflower heights of an n-ray collimated
    source (trace._launch: h_i = H sqrt(i / (n - 1)), equal weights): exact reflection, then its third-order part
    h^3 / (2 R^2), the transverse spherical aberration of a mirror."""
    h = H * np.sqrt(np.arange(n) / (n - 1))
    theta = np.arcsin(h / R)  # angle of incidence on the sphere
    z = R - np.sqrt(R * R - h * h)  # sag where the ray meets it (towards the source)
    # The reflected ray leaves at 2 theta to the axis towards it; the paraxial focal plane is R / 2 from the vertex.
    ta = h - (R / 2 - z) * np.tan(2 * theta)
    return math.sqrt(np.mean(ta ** 2)), math.sqrt(np.mean((h ** 3 / (2 * R * R)) ** 2))


def test_paraboloid_focuses_collimated_light_to_a_point_where_a_sphere_has_spherical_aberration():
    n = 400
    focus = det(X_M - R / 2, axis=(-1, 0, 0))
    parabola = run([_mirror(R, conic=-1), focus], source=_collimated(n))["detectors"]["det"]
    assert parabola["power"] == pytest.approx(1.0)
    assert parabola["rms_radius_mm"] == pytest.approx(0, abs=5e-7)
    sphere = run([_mirror(R), focus], source=_collimated(n))["detectors"]["det"]
    exact, third = _sphere_spot(n)
    assert sphere["rms_radius_mm"] == pytest.approx(exact, abs=5e-7)  # the report rounds to 1 nm
    assert exact == pytest.approx(third, rel=0.01)  # H / R = 0.05: higher orders are below 1%
    assert third == pytest.approx(H ** 3 / (4 * R * R), rel=0.01)  # over the full disk, <h^6> = H^6 / 4


def test_ellipsoid_images_one_focus_onto_the_other():
    radius, e = 100.0, 0.5
    near, far = radius / (1 + e), radius / (1 - e)  # from the vertex
    src = {"name": "src", "type": "point", "position": [X_M - near, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 15,
           "wavelength_nm": 633, "rays": 400}
    image = det(X_M - far, axis=(-1, 0, 0))
    ellipse = run([_mirror(radius, conic=-e * e), image], source=src)["detectors"]["det"]
    assert ellipse["power"] == pytest.approx(1.0)
    assert ellipse["rms_radius_mm"] == pytest.approx(0, abs=5e-7)
    sphere = run([_mirror(radius), image], source=src)["detectors"]["det"]
    assert sphere["rms_radius_mm"] > 0.1


def test_hyperboloid_sends_light_from_its_real_focus_as_if_from_its_virtual_one():
    # A Cassegrain secondary's mechanism: rays from the real focus R / (1 + e) in front of a concave hyperboloid leave
    # it on lines through its virtual focus R / (e - 1) behind. An ideal lens one focal length from that point
    # collimates them exactly, and a second brings them to a point.
    radius, e = 100.0, 2.0
    real, virtual = radius / (1 + e), radius / (e - 1)
    src = {"name": "src", "type": "point", "position": [X_M - real, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 10,
           "wavelength_nm": 633, "rays": 400}
    f1, f2 = 200.0, 50.0
    x1 = X_M + virtual - f1
    lenses = [{**ideal(x1, f1, diameter=40, name="L1"), "axis": [-1, 0, 0]},
              {**ideal(x1 - 50, f2, diameter=40, name="L2"), "axis": [-1, 0, 0]}]
    image = det(x1 - 50 - f2, axis=(-1, 0, 0))
    hyperbola = run([_mirror(radius, conic=-e * e), *lenses, image], source=src)["detectors"]["det"]
    assert hyperbola["power"] == pytest.approx(1.0)
    assert hyperbola["rms_radius_mm"] == pytest.approx(0, abs=5e-7)
    sphere = run([_mirror(radius), *lenses, image], source=src)["detectors"]["det"]
    assert sphere["rms_radius_mm"] > 0.005


def test_aspheric_term_on_a_flat_mirror_reflects_at_its_local_slope():
    # z = A4 r^4: a ray at height h meets a normal tilted by atan(4 A4 h^3) and leaves at twice that to the axis.
    a4, h, x_det = 2e-5, 5.0, 200.0
    src = {"name": "src", "type": "collimated", "position": [250, h, 0], "axis": [1, 0, 0], "diameter": 0.02,
           "wavelength_nm": 633, "rays": 1}
    out = run([_mirror(math.inf, asphere=[a4]), det(x_det, axis=(-1, 0, 0), diameter=60)], source=src)
    z = a4 * h ** 4  # along the mirror's axis (-x), towards the light: the face is concave, the ray bends back
    y = h - (X_M - z - x_det) * math.tan(2 * math.atan(4 * a4 * h ** 3))
    assert math.hypot(*out["detectors"]["det"]["centroid_mm"]) == pytest.approx(y, abs=1e-6)


def _build(**shape):
    scene_from_dict({"sources": [_collimated(1)], "elements": [_mirror(**shape)]})


@pytest.mark.parametrize("shape, text", [
    ({"radius": 22.0, "conic": 0.5}, "beyond the edge of its surface"),  # this oblate ellipsoid closes 18 mm out
    ({"radius": 15.0, "conic": 0}, "beyond the edge of its surface"),
    ({"radius": math.inf, "conic": -1}, "give its vertex 'radius'"),
    ({"radius": 100.0, "conic": "parabola"}, "'conic' is the conic constant"),
    ({"radius": 100.0, "asphere": 1e-5}, "'asphere' must be a list"),
])
def test_conic_mirror_errors_say_what_to_change(shape, text):
    with pytest.raises(SceneError, match=text):
        _build(**shape)


def test_paraboloid_and_hyperboloid_take_any_opening():
    # (1 + k) c^2 r^2 < 1 holds at every r for k <= -1: a diameter beyond the vertex sphere is a surface still.
    for k in (-1, -3):
        _build(radius=15.0, conic=k)


def test_generic_parabolic_mirrors_focus_at_their_focal_length():
    # Every record is a paraboloid of vertex radius 2 f; the steepest of each size is traced (the rest add no path).
    records = [load_part(p["part_number"]) for p in list_parts("mirror", "Generic") if p["part_number"].startswith("GPM")]
    assert {r["mechanical"]["diameter"] for r in records} == {25.4, 50.8}
    for r in records:
        assert r["optical"]["conic"] == -1 and r["optical"]["radius"] == pytest.approx(2 * r["nominal"]["efl"])
    for d in (25.4, 50.8):
        record = min((r for r in records if r["mechanical"]["diameter"] == d), key=lambda r: r["nominal"]["efl"])
        f = record["nominal"]["efl"]
        src = {**_collimated(200), "diameter": 0.8 * d, "position": [X_M - f / 2, 0, 0],
               "wavelength_nm": sum(record["optical"]["wavelength_range_nm"]) / 2}
        el = {"name": "M", "part": record["part_number"], "position": [X_M, 0, 0], "axis": [-1, 0, 0]}
        out = run([el, det(X_M - f, axis=(-1, 0, 0), diameter=10)], source=src)["detectors"]["det"]
        assert out["rms_radius_mm"] == pytest.approx(0, abs=5e-7)
        assert out["power"] == pytest.approx(record["optical"]["reflectance"])
