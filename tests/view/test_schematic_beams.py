"""Schematic ray propagation through optical components."""

from __future__ import annotations

import json
import math

import pytest
import yaml
from physics_bench import CHIEF_ONLY, EXAMPLE, det, gaussian, ideal

from optomech.engine.trace import ghost_orders, trace
from optomech.scene import scene_from_dict
from optomech.view import server as viewer


def _marginal(scene, source=0):
    """The schematic's marginal rays of one source, as (start, end) pairs of numpy points, in trace order."""
    import numpy as np

    from optomech.view.bench.payload import schematic_rays
    rows = [r for r in schematic_rays(scene, trace(scene)) if r[7] == source and r[8] == 1]
    return [(np.array(r[:3]), np.array(r[3:6])) for r in rows]


def _point_scene(angle, rays, *elements):
    source = {k: v for k, v in CHIEF_ONLY.items() if k != "diameter"}
    source.update(name="p", type="point", half_angle_deg=angle, wavelength_nm=633, rays=rays)
    return scene_from_dict({"sources": [source], "elements": list(elements)})


def test_schematic_rays_collimate_at_an_ideal_lens():
    """A point source at an ideal lens's focus: its marginal rays leave parallel at f tan(half-angle)."""
    scene = _point_scene(5, 50, ideal(50, 50, diameter=30, name="L"), det(120, diameter=40))
    after = [(a, b) for a, b in _marginal(scene) if a[0] > 49]
    assert len(after) == 2
    for a, b in after:
        assert abs(abs(a[1]) - 50 * math.tan(math.radians(5))) < 1e-3 and abs(b[1] - a[1]) < 1e-6


def test_schematic_follows_the_full_anamorphic_prism_pair():
    scene = scene_from_dict(yaml.safe_load(EXAMPLE.with_name("prism_pair.yaml").read_text()))
    res = trace(scene, ghost_order=ghost_orders(scene))
    payload = viewer.build_payload(scene, res)
    assert payload["report"]["detectors"]["cam"]["power"] > 0.98
    chief = [r[3:6] for r in payload["schematic_rays"] if r[8] == 0]
    assert len(chief) == 5
    for point, end in zip(chief, res.seg_end[res.seg_ray == 0], strict=True):
        assert point == pytest.approx(end, abs=5.1e-5)
    assert len([r for r in payload["schematic_rays"] if r[8] == 1 and r[3] == 300]) == 2


def test_schematic_transmits_an_oblique_window_without_ghosts():
    from physics_bench import window

    from optomech.view.bench.payload import schematic_rays

    plate = window(1.5, yaw=math.degrees(math.atan(1.5)), thickness=1, position=[20, 0, 0])
    scene = scene_from_dict(dict(sources=[dict(CHIEF_ONLY, diameter=1)], elements=[plate, det(100)]))
    result = trace(scene, ghost_order=2)
    assert result.ghost_segments
    rows = schematic_rays(scene, result)
    assert len(rows) == 9
    y = sorted(r[4] for r in rows if r[3] == 100)
    assert len(y) == 3 and y[2] - y[0] == pytest.approx(1, abs=1e-4)


def test_schematic_follows_total_internal_reflection_in_a_prism():
    from optomech.view.bench.payload import schematic_rays

    prism = dict(name="P", type="prism", position=[20, 0, 0], axis=[1, 0, 0], material="N-BK7",
                 profile=[[-5, -5], [5, 5], [-5, 5]], height=10)
    scene = scene_from_dict(dict(sources=[dict(CHIEF_ONLY, diameter=1)], elements=[prism, det(20, 100, axis=(0, 1, 0))]))
    rows = schematic_rays(scene, trace(scene))
    assert [r[3] for r in rows if r[4] == 100] == pytest.approx([20, 20.5, 19.5])


def test_schematic_rays_focus_at_a_lens_back_focal_length():
    """A collimated beam through a plano-convex lens crosses the axis at its paraxial back focal length."""
    from optomech.parts.materials import refractive_index
    n = float(refractive_index("N-BK7", 0.5876))
    R, t = 25.0, 4.0
    f = R / (n - 1)
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "name": "b", "diameter": 4, "rays": 50}],
                             "elements": [{"name": "L", "type": "lens", "r1": R, "r2": ".inf", "thickness": t,
                                           "material": "N-BK7", "diameter": 25, "position": [20, 0, 0],
                                           "axis": [1, 0, 0]},
                                          det(20 + t / 2 + f + 20, diameter=40)]})
    a, b = [(a, b) for a, b in _marginal(scene) if a[0] > 20 + t / 2 - 1e-6 and a[1] > 0][0]
    crossing = a[0] - a[1] * (b[0] - a[0]) / (b[1] - a[1])
    assert abs(crossing - (20 + t / 2 + f - t / n)) < 1e-3


def test_schematic_rays_keep_a_beam_through_a_fold():
    """A 45 degree mirror turns the beam; both marginal rays meet the mirror where the next segment starts."""
    import numpy as np
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "name": "b", "diameter": 4, "wavelength_nm": 633, "rays": 50}],
                             "elements": [{"name": "M", "type": "mirror", "diameter": 25, "position": [30, 0, 0],
                                           "axis": [-1, 1, 0]},
                                          det(30, 40, axis=(0, 1, 0), diameter=40)]})
    segs = _marginal(scene)
    before, after = segs[:2], segs[2:]
    assert sorted(round(a[1], 6) for a, _ in before) == [-2, 2]
    assert sorted(round(a[0], 6) for a, _ in after) == [28, 32]  # still 4 mm wide, now along y
    assert {tuple(np.round(b, 6)) for _, b in before} == {tuple(np.round(a, 6)) for a, _ in after}


def test_schematic_rays_focus_at_half_a_concave_mirror_radius():
    """A collimated beam off a concave mirror of radius R crosses its axis R / 2 before the mirror."""
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "name": "b", "diameter": 4, "wavelength_nm": 633, "rays": 50}],
                             "elements": [{"name": "M", "type": "mirror", "diameter": 25, "radius": 80,
                                           "position": [100, 0, 0], "axis": [-1, 0, 0]},
                                          det(-20, axis=(-1, 0, 0), diameter=40)]})
    a, b = [(a, b) for a, b in _marginal(scene) if b[0] < a[0] and a[1] > 0][0]
    crossing = a[0] - a[1] * (b[0] - a[0]) / (b[1] - a[1])
    assert abs(crossing - (100 - 80 / 2)) < 1e-3


def test_schematic_rays_of_a_gaussian_leave_at_its_divergence():
    """A Gaussian source's marginal rays leave its waist at the 1/e^2 far-field angle, lambda / (pi w0)."""
    w0 = 0.0024
    scene = scene_from_dict({"sources": [gaussian(w0, wavelength_nm=800, rays=200, name="g")],
                             "elements": [det(20, diameter=40)]})
    theta = 800e-6 / (math.pi * w0)
    slopes = sorted((b[1] - a[1]) / (b[0] - a[0]) for a, b in _marginal(scene))
    assert abs(slopes[0] + theta) < 1e-2 * theta and abs(slopes[1] - theta) < 1e-2 * theta  # rounded to 0.1 um


def test_payload_carries_the_schematic_rays():
    scene = _point_scene(5, 20, det(20, diameter=40))
    p = viewer.build_payload(scene, trace(scene), max_rays=5)
    json.dumps(p, allow_nan=False)
    assert [r[8] for r in p["schematic_rays"]] == [0, 1, 1]


def test_schematic_names_the_stop_and_fits_the_beam_to_it():
    """A cone wider than a lens is cut to the lens's aperture, and the lens is named as that source's stop."""
    scene = _point_scene(20, 50, ideal(50, 50, diameter=10, name="L"), det(120, diameter=40))
    p = viewer.build_payload(scene, trace(scene), max_rays=5)
    assert p["schematic_stops"] == {"p": "L"}
    at_lens = [r for r in p["schematic_rays"] if r[8] == 1 and abs(r[3] - 50) < 1e-6]
    assert sorted(round(r[4], 4) for r in at_lens) == [-5, 5]
