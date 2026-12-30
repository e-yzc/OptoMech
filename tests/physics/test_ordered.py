"""Fixed prescriptions share the benchmark ray, aperture and power conventions."""

import numpy as np
import pytest

from optomech.analysis.irradiance import irradiance
from optomech.engine.trace import trace
from optomech.scene import load_prescription, prescription_from_dict
from optomech.sequential.design import PreparedPrescription


def test_normal_plate_and_total_internal_reflection():
    plate = dict(name="plate", r1=".inf", r2=".inf", thickness=6, diameter=10, material=1.5, gap_after=12)
    data = dict(kind="sequential", name="plate", lenses=[plate], wavelengths_nm=[589], entrance_pupil_mm=10)
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=3, detailed=True)["by_source"]["source_1"]
    assert result["power"] == pytest.approx((1 - (0.5 / 2.5)**2)**2)
    assert result["mean_opl_mm"] == pytest.approx(10 + 1.5*6 + 12)
    np.testing.assert_allclose(result["rays"][:, :2] ** 2 @ np.ones(2), np.linspace(0, 25, 7))
    geometric = p.trace(geometry_only=True)["by_source"]["source_1"]
    assert geometric["power"] is None and geometric["mean_opl_mm"] is None
    assert geometric["rms_radius_mm"] == pytest.approx(result["rms_radius_mm"])
    # At the spherical exit sin(i) = pupil radius / |R|, critical radius = 4 mm.
    plate["r2"] = -6
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=1)["by_source"]["source_1"]
    assert result["tir"] == 3 and result["hits"] == 4
    assert p.trace(geometry_only=True)["by_source"]["source_1"]["tir"] == 3


def test_ordered_hits_and_direct_image_match_bench():
    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"), rays=103)
    t = trace(p.scene, block=False)
    h = t.detector_hits[p.detector]
    result = p.trace(batch_size=29, detailed=True)
    rows = np.concatenate([block["rays"] for block in result["by_source"].values()])
    expected = np.column_stack([h["x"], h["y"], h["dir"], h["power"], h["opl"]])
    np.testing.assert_allclose(rows[:, :7], expected, rtol=1e-13, atol=1e-13)
    opts = {"source": "source_2", "bins": (15, 21), "size_mm": (0.2, 0.2)}
    actual = p.irradiance(batch_size=31, **opts)
    reference = irradiance(p.scene, t, p.detector, **opts)
    np.testing.assert_allclose(actual["irradiance_per_mm2"], reference["irradiance_per_mm2"], rtol=1e-13)


@pytest.mark.parametrize("strategy", ["projected", "active-set"])
def test_ordered_focal_lengths_and_weighted_jacobian(strategy):
    from optomech.sequential.optimize import _Trials

    lens = dict(name="pcx", r1=50, r2=".inf", thickness=3, diameter=12, material=1.5, gap_after=97)
    plan = dict(variables=[dict(of="pcx", vary="r1", bounds=[48, 55])],
                objectives=[dict(measure="effective_focal_length_mm", target=101, weight=4),
                            dict(measure="focal_position_mm", target=99),
                            dict(measure="opd_rms_mm", weight=2)])
    spec = prescription_from_dict(dict(kind="sequential", name="pcx", lenses=[lens], wavelengths_nm=[550],
                                      entrance_pupil_mm=5, optimize=plan))
    p = PreparedPrescription(spec, rays=69)
    trials = _Trials(p, 64)
    x = trials.initial
    residual, jac, values = trials.evaluate(x, True)
    # Power of one curved entrance surface is (n-1)/R. Rear principal
    # plane is one reduced thickness behind the last vertex toward the lens.
    np.testing.assert_allclose([v["value"] for v in values[:2]], [100, 98])
    np.testing.assert_allclose(jac[:2, 0], [4, 2])
    assert residual @ residual == pytest.approx(5 + 2*values[2]["value"]**2, abs=1e-12)
    plus, minus = (trials.evaluate(x+d, False)[0] for d in (1e-3, -1e-3))
    np.testing.assert_allclose(jac[:, 0], (plus-minus)/.002, atol=2e-10)
    solved, report = p.optimize(strategy=strategy)
    assert report["converged"] and solved.lenses[0].r1 == pytest.approx(50.5)
    assert p.trace(batch_size=1) == p.trace()


def test_sequential_pupil_transfer():
    from optomech.sequential.imaging import _diffraction, _transfer

    n = 256
    x = np.arange(n)-n//2
    # Scale the clear radius to put the first zero of J1 on pixel four.
    radius = 3.8317059702*n/(2*np.pi*4)
    intensity, peak = _diffraction((np.hypot(x, x[:, None]) < radius).astype(complex))
    assert intensity[n//2, n//2+4]/peak < 1e-6
    f = np.minimum(1., np.arange(n//2+1)/(2*radius))
    theory = 2/np.pi*(np.arccos(f)-f*np.sqrt(1-f*f))
    np.testing.assert_allclose(_transfer(intensity, 1)["mtf"], theory, atol=.002)
    rect = np.outer(abs(x) < 13, abs(x) < 21)
    intensity, peak = _diffraction(rect.astype(complex))
    np.testing.assert_allclose(intensity[n//2]/peak, (np.sinc(x*41/n)/np.sinc(x/n))**2, atol=1e-14)


def test_sequential_spectral_power_and_focus():
    from optomech.scene import SceneError

    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"))
    image = p.imaging(weights=[1, 2, 0], defocus_mm=[1.6])
    powers = [b["power"] for b in p.trace()["by_source"].values()]
    assert np.sum(image["psf_per_mm2"])*image["pixel_mm"]**2 == pytest.approx(powers[0]+2*powers[1])
    assert image["encircled_energy"]["fraction"][-1] == pytest.approx(1)
    assert image["through_focus"][0]["strehl"] > image["strehl"]
    weighted = sum(np.array(s["otf"]["real"])*s["power"] for s in image["by_source"].values())
    np.testing.assert_allclose(image["mtf"], abs(weighted)/image["power"], atol=1e-14)
    for s in image["by_source"].values():
        assert s["sampled_strehl"] == pytest.approx(s["strehl"], abs=.002)
    assert p.exit_pupil(486.1)["opd_mm"][0] == 0
    with pytest.raises(SceneError, match="undersampled"):
        p.imaging(defocus_mm=[10])


def test_off_axis_chief_and_tangential_frame():
    # The chief goes through the vertex of the spherical face. Its normals
    # at both interfaces are axial, so Snell gives the chief intercept exactly.
    lens = dict(name="pcx", r1=50, r2=".inf", thickness=3, diameter=12, material=1.5, gap_after=98)
    spec = prescription_from_dict(dict(kind="sequential", name="pcx", lenses=[lens], wavelengths_nm=[550],
                                      entrance_pupil_mm=4))
    p = PreparedPrescription(spec, rays=1027)
    image = p.imaging(field_deg=[0., 2.], samples=128)
    theta = np.deg2rad(2.)
    height = 98*np.tan(theta)+3*np.tan(np.arcsin(np.sin(theta)/1.5))
    np.testing.assert_allclose(image["reference_image_mm"], [0, height], atol=1e-12)
    # All fields share the entrance pupil. The chief heights follow Snell.
    fields = p.trace_fields([(0, 0), (0, 2), (-2, 0)], detailed=True)["fields"]
    for field, expected in zip(fields, ([0, 0], [0, height], [-height, 0])):
        rays = field["by_source"]["source_1"]["rays"]
        np.testing.assert_allclose(rays[0, :2], expected, atol=1e-12)
        other = p.trace(field_deg=field["field_deg"], batch_size=17, detailed=True)
        np.testing.assert_array_equal(rays, other["by_source"]["source_1"]["rays"])
    axial, tilted = (f["by_source"]["source_1"]["aberrations"] for f in fields[:2])
    assert axial["back_focal_length_mm"] == pytest.approx(98.)
    assert axial["distortion_percent"] is None
    for axis in ("tangential", "sagittal"):
        assert axial[f"{axis}_curvature_mm"] == pytest.approx(0., abs=1e-9)
    assert tilted["distortion_percent"] == pytest.approx(100*(height/(100*np.tan(theta))-1))
    assert image["tangential_axis"] == [0, 1]
    assert image["mtf"][0] == image["sagittal_mtf"][0] == pytest.approx(1)
    assert 0 < image["by_source"]["source_1"]["opd_rms_waves"] < .1


def test_variant_v_guarded_first_step_and_bound_release():
    from optomech.sequential.model import Lens, Optimization, Prescription

    lenses = (Lens("a", 24, -380, 3.26, 12, "N-SK16", 6),
              Lens("b", -23, 21, 1, 12, "N-F2", 4.75),
              Lens("c", 82, -19, 2.95, 12, "N-SK16", 42.21))
    bounds = tuple((lens.name, key, radius - abs(radius)/4, radius + abs(radius)/4)
                   for lens in lenses for key, radius in (("r1", lens.r1), ("r2", lens.r2)))
    # Independent V replay. The speculative first step hits two bounds and skips
    # correction. The next ordinary step releases both and improves the raw step.
    for cap, rms in [(1, 0.048025365217), (2, 0.000979603950)]:
        spec = Prescription("triplet", lenses, (587.6,), 6, Optimization(bounds, cap))
        p = PreparedPrescription(spec, rays=1024)
        chosen, report = p.optimize(fields_deg=[(0, 0), (3, 0), (6, 0)])
        assert report["iterations"] == cap and not report["converged"]
        assert np.sqrt(report["merit"]) == pytest.approx(rms, rel=1e-6)
        a, _, c = chosen.lenses
        if cap == 1:
            assert a.r2 == -285 and c.r1 == 61.5
        else:
            assert a.r2 < -285 and c.r1 > 61.5


@pytest.mark.parametrize("strategy", ["projected", "active-set"])
def test_multi_field_merit_is_mean_square_over_colours_and_fields(strategy):
    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"), rays=101)
    fields = [[0, 0], [2, 0]]
    solved, report = p.optimize(fields_deg=fields, batch_size=35, strategy=strategy)
    assert report["converged"] and report["merit"] < report["initial_merit"]
    chosen = PreparedPrescription(solved, rays=p.rays).trace_fields(fields)
    values = [row["rms_radius_mm"]**2 for f in chosen["fields"] for row in f["by_source"].values()]
    assert report["merit"] == pytest.approx(np.mean(values), rel=1e-10)
