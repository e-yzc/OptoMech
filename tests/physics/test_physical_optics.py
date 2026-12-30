"""Check optical path propagation against independent scalar diffraction results."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, LAM, _mach_zehnder, _michelson_data, det, gaussian, ideal

from optomech import physical_optics, scene_from_dict, trace_coherent, trace_report


def test_michelson_projects_the_recombined_field_into_the_fibre():
    # Both paths put the waist at the output. A mirror shift d adds 2d to the path.
    for fraction, expected in [(0, 1.), (.125, .5), (.25, 0.)]:
        data = _michelson_data(d1=fraction * LAM, waist_position=200, back=False)
        data["elements"][-1]["mode_field_diameter"] = 1.
        data["field"] = dict(model="physical", detector="out", source="src", width_mm=4, samples=96)
        scene = scene_from_dict(data)
        report = trace_report(scene)["physical"]
        if fraction == .125:
            compact = trace_coherent(scene, batch_size=17, memory_mb=64, fallback=False)
            assert compact.segment_recording == "routes"
            assert len(compact.seg_ray) < scene.sources[0].rays
            assert physical_optics(scene, result=compact, **scene.physical_field).report == report
        assert len(report["paths"]) == 2
        assert report["incoherent_power"] == pytest.approx(.5)
        assert report["power"] == pytest.approx(expected, abs=1e-7)
        assert report["coupled_power"] == pytest.approx(expected, abs=1e-7)
        if expected:
            assert report["coupling"] == pytest.approx(1.)
        else:
            assert "coupling" not in report and "coupling_error" in report


def test_opposite_image_parities_cancel_unpolarized_fringe():
    # One arm has one extra reflection. The two input polarizations give
    # complementary fringes at each port of the final 50:50 splitter.
    scene = _mach_zehnder()
    out = physical_optics(scene, "out1", source="src", width_mm=5, samples=96)
    assert len(out.components) == 2
    assert out.report["power"] == pytest.approx(.5)
    assert out.irradiance.sum() * (5 / 96)**2 == pytest.approx(.5)


def test_pinhole_at_gaussian_focus_counts_diffracted_light():
    # Geometric rays cross at the centre. The finite waist only partly fits.
    radius, f, w = .06, 100, .25
    stop = dict(name="hole", type="block", aperture={"annulus": [2 * radius, 5]},
                position=[2 * f, 0, 0], axis=[1, 0, 0])
    scene = scene_from_dict(dict(sources=[gaussian(w, rays=256)], elements=[ideal(f, f), stop, det(205)],
                                 field=dict(model="physical", source="src", detector="det", width_mm=3, samples=512)))
    report = trace_report(scene)
    waist = .000633 * f / (math.pi * w)
    expected = 1 - math.exp(-2 * (radius / waist)**2)
    assert report["detectors"]["det"]["power"] == pytest.approx(1.)
    physical = report["physical"]
    assert physical["path"][1]["power"] == pytest.approx(expected, abs=.01)
    assert physical["power"] == pytest.approx(expected, abs=.01)


def test_phase_ramp_and_fold_transport_the_field_frame():
    mirror = dict(name="fold", type="mirror", diameter=6, position=[20, 0, 0], yaw_deg=135, reflectance=.8)
    ramp = dict(name="ramp", type="phase_plate", reflects=False, diameter=6, position=[20, 10, 0], axis=[0, 1, 0],
                phase={"ramp": {"period_um": 100}}, efficiency=.5)
    scene = scene_from_dict(dict(sources=[gaussian(.18, rays=256)], elements=[mirror, ramp, det(20, 60, axis=(0, 1, 0))]))
    result = physical_optics(scene, "det", source="src", width_mm=2, samples=128)
    # Grid x reflects from +y to +x. Plate x is -x, so the spot moves left.
    assert result.report["x_axis_world"] == pytest.approx([1., 0., 0.])
    assert result.report["centroid_mm"] == pytest.approx([-50 * .633 / 100, 0.], abs=1e-5)
    assert result.report["power"] == pytest.approx(.4, abs=1e-8)


def test_flat_top_first_airy_minimum_and_encircled_energy():
    src = dict(CHIEF_ONLY, diameter=1, wavelength_nm=500, rays=256)
    scene = scene_from_dict(dict(sources=[src], elements=[ideal(.001, 100), det(100.001)]))
    out = physical_optics(scene, "det", source="src", width_mm=2, samples=384)
    r = np.hypot(out.x_mm, out.x_mm[:, None])
    minimum = 1.21967 * .0005 * 100
    intensity = np.abs(out.field)**2
    assert intensity[np.abs(r - minimum) < .001].max() < .001 * intensity.max()
    assert intensity[r < minimum].sum() * (2 / 384)**2 == pytest.approx(.8378, abs=.003)


@pytest.mark.parametrize("automatic", [False, True])
def test_multiscale_four_f_relay_retains_power_and_gouy_phase(automatic):
    f, w = 100., .4
    mid = dict(name="mid", type="filter", diameter=2., transmittance=1., axis=[1, 0, 0], position=[2*f, 0, 0])
    scene = scene_from_dict(dict(sources=[gaussian(w, rays=256)],
                                 elements=[ideal(f, f), mid, ideal(3*f, f, name="B"), det(4*f)],
                                 field=dict(model="physical", source="src", detector="det", samples=256,
                                            width_mm=3.2, plane_widths_mm={"mid": .42, "B": 3.2}, output_width_mm=3.2)))
    result = (physical_optics(scene, "det", source="src", samples=256) if automatic
              else physical_optics(scene, **scene.physical_field))
    windows = [p["width_mm"] for p in result.report["path"]]
    if automatic:
        assert windows[1] == pytest.approx(8 * .000633 * f / (math.pi * w))
        assert windows[0] == windows[2] == windows[3]
    else:
        assert windows == [3.2, .42, 3.2, 3.2]
    assert result.report["power"] == pytest.approx(1., abs=1e-9)
    assert result.report["d4sigma_mm"] == pytest.approx([2*w, 2*w], abs=1e-6)
    assert abs(np.angle(-result.field[128, 128]*np.exp(-2j*np.pi*4*f/.000633))) < 1e-5
