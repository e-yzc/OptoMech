"""Live Optiland 0.7.1 objective imports. No vendor prescriptions are redistributed."""
from importlib.metadata import version

import numpy as np
import pytest

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import from_optiland, system_from_dict, to_optiland

WIDE = ("WideAngle100FOV", "ProjectionLens120FOV", "ProjectionLens160FOV", "WideAngle170FOV")
OBJECTIVES = (
    "TripletTelescopeObjective", "CookeTriplet", "DoubleGauss", "ReverseTelephoto", "ObjectiveUS008879901",
    "TelescopeObjective48Inch", "HeliarLens", "TessarLens", "LensWithFieldCorrector", "PetzvalLens", "Telephoto",
    *WIDE,
)


def _points(count):
    j = np.arange(count)
    azimuth = j * (np.pi * (3 - np.sqrt(5.)))
    return np.sqrt(j[:, None] / (count - 1)) * np.column_stack((np.cos(azimuth), np.sin(azimuth)))


@pytest.fixture(scope="module")
def reference():
    pytest.importorskip("optiland")
    if version("optiland") != "0.7.1":
        pytest.skip("reference objectives and interchange schema pinned to Optiland 0.7.1")
    from optiland.samples import objectives
    return objectives


@pytest.mark.parametrize("name", OBJECTIVES)
def test_objective_import(reference, name, record):
    from optiland.optic import Optic

    optic = getattr(reference, name)()
    data = optic.to_dict()
    system = from_optiland(data, warnings=[], aiming="iterative" if name in WIDE else "paraxial")
    # Include the persistent surface table in the comparison.
    system = system_from_dict(system.data())
    exported = to_optiland(system)
    assert exported["aperture"] == data["aperture"]
    rebuilt = Optic.from_dict(exported)
    label = f"Optiland 0.7.1 {name}"
    record("EPD (mm)", system.entrance_pupil_mm, optic.paraxial.EPD(), 1e-9, label)
    trace = PreparedPrescription(system, rays=257).surface_trace
    for i, nm in enumerate(system.wavelengths_nm):
        expected = [optic.surfaces[k].material_post.n(nm / 1000).item() for k in trace.numbers]
        record(f"indices at {nm:g} nm", trace.tables[i][:, 4], expected, 1e-11, label)
        restored = [rebuilt.surfaces[k].material_post.n(nm / 1000).item() for k in trace.numbers]
        record(f"round-trip indices at {nm:g} nm", restored, expected, 1e-11, label)
    if name not in WIDE:
        return

    # Use the original optic instance. Reloading its JSON can discard its
    # chosen ray aimer, which is essential at these field angles.
    from optiland.rays.ray_aiming.initialization import get_stop_radius_strategy
    radius = get_stop_radius_strategy(optic, "iterative").calculate_stop_radius()
    record("marginal stop radius (mm)", trace.aiming_radius_mm, radius, 1e-10, label)
    pupil = _points(257)
    for i, nm in enumerate(system.wavelengths_nm):
        for field in system.fields_deg:
            result = trace.aim(i, field, pupil)
            assert result["converged"].all(), (name, nm, field, result["converged"].sum())
            np.testing.assert_allclose(result["stop_xy_mm"], radius * pupil, rtol=0, atol=1e-12)
            rays = trace.sample(i, field, pupil)
            assert (rays[:, 8] == 0).all(), (name, nm, field)
        # At maximum field compare the actual branch reached by each solver.
        # Optiland's defaults allow a small stop residual. Re-aim at its
        # measured hits so that residual does not propagate into the image.
        # Keep the reference rim inside the unit disk even after a 1e-6 mm stop error.
        interior = pupil * (1. - 1e-5)
        ref = optic.trace_generic(np.zeros(len(pupil)), np.ones(len(pupil)), *interior.T, nm / 1000)
        stop = optic.surfaces[optic.surfaces.stop_index]
        measured = np.column_stack((stop.x, stop.y))
        np.testing.assert_allclose(measured, radius * interior, rtol=0, atol=1.1e-6)
        got = trace.sample(i, system.fields_deg[-1], measured / radius)
        assert (got[:, 8] == 0).all()
        record(f"{nm:g} nm image xy (mm)", got[:, :2], np.column_stack((ref.x, ref.y)), 1e-9, label)
        record(f"{nm:g} nm direction", got[:, 2:5], np.column_stack((ref.L, ref.M, ref.N)), 1e-9, label)


@pytest.mark.parametrize("kind", ["annulus", "spider", "biconic"])
def test_extended_surface(reference, kind, record):
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.physical_apertures.radial import RadialAperture
    from optiland.physical_apertures.spider import SpiderAperture

    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=2., is_stop=True)
    if kind == "biconic":
        optic.surfaces.add(index=2, surface_type="biconic", radius_x=40., radius_y=80.,
                           conic_x=-0.75, conic_y=0.5, thickness=4., material=IdealMaterial(1.5), tol=1e-13)
    else:
        aperture = RadialAperture(5., 2.) if kind == "annulus" else SpiderAperture(0.5, 4, 0.1, -0.3)
        optic.surfaces.add(index=2, thickness=4., aperture=aperture)
    optic.surfaces.add(index=3, thickness=80.)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10.)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.)
    optic.fields.add(y=4.)
    optic.wavelengths.add(.55, is_primary=True)
    system = from_optiland(optic.to_dict(), warnings=[])
    pupil = _points(10001) * (1. - 1e-10)
    y = float(kind == "biconic")
    ray = optic.trace_generic(np.zeros(len(pupil)), np.full(len(pupil), y), *pupil.T, .55)
    trace = PreparedPrescription(system, rays=len(pupil)).surface_trace
    got = trace.sample(0, (0., 4.*y), pupil)
    if kind == "biconic":
        assert (got[:, 8] == 0).all()
        label = "Optiland 0.7.1 BiconicGeometry"
        record("image xy (mm)", got[:, :2], np.column_stack((ray.x, ray.y)), 1e-9, label)
        record("direction", got[:, 2:5], np.column_stack((ray.L, ray.M, ray.N)), 1e-10, label)
    else:
        expected = aperture.contains(*(5. * pupil.T))
        assert np.array_equal(got[:, 8] == 0, expected)
        assert np.array_equal(ray.i > 0, expected)
    # The exported geometry and aperture must survive the reference parser too.
    rebuilt = Optic.from_dict(to_optiland(system))
    again = rebuilt.trace_generic(np.zeros(len(pupil)), np.full(len(pupil), y), *pupil.T, .55)
    np.testing.assert_array_equal(again.i > 0, ray.i > 0)
    np.testing.assert_allclose(again.x, ray.x, atol=1e-9, rtol=0)
