"""Trace identical rays through a finite-conjugate cemented doublet in two engines."""
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

EXAMPLE = Path(__file__).parents[2] / "examples/sequential/doublet.yaml"
WAVES = (486.1, 587.6, 656.3)
FIELDS = ((0., 0.), (1., -2.))
COUNT = 73


@pytest.fixture(scope="module")
def objective():
    return _doublet(50., 40.)


def _doublet(front_radius, gap):
    """Construct the reference directly so no OptoMech index, sag or interchange code is shared."""
    pytest.importorskip("optiland")
    from optiland.materials import Material
    from optiland.optic import Optic

    bk7 = Material("N-BK7", catalog="schott", match_policy="strict")
    sf5 = Material("N-SF5", catalog="schott", match_policy="strict")
    lens = Optic()
    lens.surfaces.add(index=0, thickness=200)
    lens.surfaces.add(index=1, thickness=3, is_stop=True)
    lens.surfaces.add(index=2, radius=front_radius, thickness=4, material=bk7)
    lens.surfaces.add(index=3, radius=-25, thickness=2, material=sf5)
    lens.surfaces.add(index=4, radius=-80, conic=-0.5, thickness=gap, surface_type="even_asphere",
                      coefficients=[0., 1e-7, -2e-10], tol=1e-14, max_iter=100)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 4.)
    lens.fields.set_type("angle")
    for x, y in FIELDS:
        lens.fields.add(x=x, y=y)
    for nm in WAVES:
        lens.wavelengths.add(nm / 1000, is_primary=nm == 587.6)
    return lens


@pytest.fixture(scope="module")
def traced(objective):
    # Exercise the regular file loader, including the stop, both fields and all three wavelength weights.
    return PreparedPrescription(load_prescription(EXAMPLE), rays=COUNT).trace(batch_size=17, detailed=True)


def _launch(field):
    # With no power ahead of the stop, the entrance pupil is the stop itself, at z=0.
    j = np.arange(COUNT)
    azimuth = j * (np.pi * (3 - np.sqrt(5.)))
    radius = 2 * np.sqrt(j / (COUNT - 1))
    pupil = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), np.zeros(COUNT)))
    origin = np.tile(-200 * np.r_[np.tan(np.deg2rad(field)), 1.], (COUNT, 1))
    directions = pupil - origin
    return origin, directions / np.linalg.norm(directions, axis=1, keepdims=True)


@pytest.mark.parametrize("field_index", range(len(FIELDS)))
@pytest.mark.parametrize("wave_index", range(len(WAVES)))
def test_doublet_per_ray(objective, traced, field_index, wave_index, record):
    from optiland.rays import RealRays
    from reference import fresnel_transmission

    nm, field = WAVES[wave_index], FIELDS[field_index]
    origin, direction = _launch(field)
    rays = RealRays(*origin.T, *direction.T, np.ones(COUNT), np.full(COUNT, nm / 1000))
    objective.surfaces.trace(rays)
    block = traced["fields"][field_index]["by_source"][f"source_{wave_index + 1}"]
    assert block["wavelength_nm"] == nm
    assert block["hits"] == COUNT
    got = block["rays"]
    assert np.all(got[:, 8] == 0)
    label = f"doublet {field} at {nm} nm"
    reference = f"Optiland {version('optiland')}"
    record(f"{label} image XY (mm)", got[:, :2], np.column_stack((rays.x, rays.y)), 1e-9, reference)
    record(f"{label} direction", got[:, 2:5], np.column_stack((rays.L, rays.M, rays.N)), 1e-11, reference)
    record(f"{label} optical path from object (mm)", got[:, 6], rays.opd, 1e-9, reference)

    # Use the Optiland directions on either side of each interface to infer
    # incidence. Apply the unpolarized Fresnel mean at each of the three faces.
    ns = [float(np.asarray(objective.surfaces[i].material_post.n(nm / 1000)).item()) for i in (2, 3)]
    group = dict(position=[6, 0, 0], radii=[50, -25, -80], thicknesses=[4, 2], materials=ns)
    transmission = fresnel_transmission(objective, [group], nm)["mean"]
    incident = (0.25, 0.5, 0.25)[wave_index]
    record(f"{label} transmission", got[:, 5] * COUNT / incident, transmission, 1e-12,
           f"Fresnel equations at {reference} angles")
    xy = np.column_stack((rays.x, rays.y))
    centroid = np.average(xy, axis=0, weights=transmission)
    rms = np.sqrt(np.average(np.sum((xy - centroid)**2, axis=1), weights=transmission))
    record(f"{label} weighted RMS (mm)", block["rms_radius_mm"], rms, 1e-9, reference)


def test_model_glass_path_across_wavelengths(record):
    """Measure the index via the optical path increment through a 5 mm plane plate."""
    pytest.importorskip("optiland")
    from optiland.materials import AbbeMaterial

    from optomech.sequential.exchange import Face, System

    system = System("Abbe plate", 2., list(WAVES),
                    [Face(thickness=20), Face(stop=True, material=1.62, abbe=48., thickness=5, semi_diameter=3),
                     Face(thickness=10, semi_diameter=3), Face()])
    glass = AbbeMaterial(1.62, 48., model="buchdahl")
    blocks = PreparedPrescription(system, rays=1).trace()["by_source"]
    for i, nm in enumerate(WAVES, start=1):
        n = float(np.asarray(glass.n(nm / 1000)).item())
        block = blocks[f"source_{i}"]
        record(f"{nm} nm index from OPL", (block["mean_opl_mm"] - 30.) / 5, n, 1e-12,
               f"Optiland {version('optiland')} Buchdahl")


@pytest.mark.parametrize("mirror", [False, True])
def test_tilted_system_in_exported_optic(mirror, record):
    """Check position, sign, rotation order and reflection after loading the exported schema."""
    pytest.importorskip("optiland")
    from optiland.optic import Optic
    from optiland.rays import RealRays

    from optomech.sequential.exchange import Face, System, to_optiland

    curved = Face(radius=-80, tilt_deg=[2., -3., 5.], decenter_mm=[0.5, -0.25],
                  mirror=mirror, thickness=-15 if mirror else 15, material=None if mirror else 1.5)
    # Exit the glass before the image so both engines measure direction in air.
    faces = [Face(thickness=200.), Face(stop=True, thickness=5.), curved]
    if not mirror:
        faces.append(Face(thickness=5.))
    system = System("tilted", 4., [550.], [*faces, Face()])
    optic = Optic.from_dict(to_optiland(system))
    origin, direction = _launch((0., 0.))
    rays = RealRays(*origin.T, *direction.T, np.ones(COUNT), np.full(COUNT, .55))
    optic.surfaces.trace(rays)
    block = PreparedPrescription(system, rays=COUNT).trace(detailed=True)["by_source"]["source_1"]
    assert block["hits"] == COUNT
    got = block["rays"]
    label = "tilted mirror" if mirror else "tilted refractor"
    reference = f"Optiland {version('optiland')}"
    record(f"{label} image XY (mm)", got[:, :2], np.column_stack((rays.x, rays.y)), 1e-10, reference)
    record(f"{label} direction", got[:, 2:5], np.column_stack((rays.L, rays.M, rays.N)), 1e-12, reference)


@pytest.mark.parametrize("distance", [np.inf, 200.])
def test_iterative_internal_stop(distance, record):
    """Aim through a strong positive singlet. Each engine solves its own nonlinear inverse."""
    pytest.importorskip("optiland")
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic

    from optomech.sequential.exchange import Face, System

    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    lens.surfaces.add(index=1, radius=24, thickness=5, material=IdealMaterial(1.6))
    lens.surfaces.add(index=2, radius=-40, thickness=8)
    lens.surfaces.add(index=3, is_stop=True, thickness=16)
    lens.surfaces.add(index=4)
    lens.set_aperture("float_by_stop_size", 6.)
    lens.fields.set_type("angle")
    lens.fields.add(x=0., y=0.)
    lens.fields.add(x=0., y=6.)
    lens.wavelengths.add(.55, is_primary=True)
    lens.ray_tracer.set_aiming("iterative", max_iter=35, tol=1e-12)
    system = System("internal stop", 9.8159509202454, [550.], [
        Face(thickness=distance), Face(radius=24, thickness=5, material=1.6, semi_diameter=12),
        Face(radius=-40, thickness=8, semi_diameter=10), Face(stop=True, thickness=16, semi_diameter=3), Face(),
    ], fields_deg=[[0., 6.]], aiming="iterative")
    prepared = PreparedPrescription(system, rays=COUNT)
    j = np.arange(COUNT)
    angle = j * (np.pi * (3 - np.sqrt(5.)))
    r = np.sqrt(j / (COUNT - 1))
    pupil = np.column_stack((r * np.cos(angle), r * np.sin(angle)))
    rays = lens.trace_generic(np.zeros(COUNT), np.ones(COUNT), *pupil.T, .55)
    stop = np.column_stack((lens.surfaces[3].x, lens.surfaces[3].y))
    solution = prepared.surface_trace.aim(0, (0., 6.), pupil)
    assert solution["converged"].all()
    assert solution["iterations"].max() > 0
    block = prepared.trace(detailed=True, batch_size=13)["by_source"]["source_1"]
    assert block["hits"] == block["aiming"]["converged"] == COUNT
    got = block["rays"]
    reference = f"Optiland {version('optiland')} iterative"
    record("aimed stop XY (mm)", solution["stop_xy_mm"], stop, 1e-9, reference)
    record("aimed image XY (mm)", got[:, :2], np.column_stack((rays.x, rays.y)), 1e-9, reference)
    record("aimed image direction", got[:, 2:5], np.column_stack((rays.L, rays.M, rays.N)), 1e-10, reference)


def _reference_rms(front_radius, gap):
    """Field-weighted variance from Optiland ray positions and unpolarized Fresnel power."""
    from optiland.rays import RealRays
    from reference import fresnel_transmission

    lens = _doublet(front_radius, gap)
    moments = []
    for field in FIELDS:
        origin, direction = _launch(field)
        positions, slopes, powers = [], [], []
        for nm, weight in zip(WAVES, (1, 2, 1), strict=True):
            rays = RealRays(*origin.T, *direction.T, np.ones(COUNT), np.full(COUNT, nm / 1000))
            lens.surfaces.trace(rays)
            ns = [float(np.asarray(lens.surfaces[i].material_post.n(nm / 1000)).item()) for i in (2, 3)]
            group = dict(position=[6, 0, 0], radii=[front_radius, -25, -80], thicknesses=[4, 2], materials=ns)
            positions.append(np.column_stack((rays.x, rays.y)))
            slopes.append(np.column_stack((rays.L / rays.N, rays.M / rays.N)))
            powers.append(weight * fresnel_transmission(lens, [group], nm)["mean"])
        xy, power = np.concatenate(positions), np.concatenate(powers)
        slope = np.concatenate(slopes)
        xy -= np.average(xy, axis=0, weights=power)
        slope -= np.average(slope, axis=0, weights=power)
        moments.append([np.average(v.sum(axis=1), weights=power) for v in (xy*xy, xy*slope, slope*slope)])
    # Independent best gap for the given radius. The intercept on a translated
    # sensor moves linearly with gap, so the weighted variance is quadratic.
    a, b, c = np.average(moments, axis=0, weights=[1., .5])
    return np.sqrt(a), gap - b/c, np.sqrt(a - b*b/c)


def test_optimized_polychromatic_lens(record):
    pytest.importorskip("optiland")
    spec = load_prescription(EXAMPLE.with_name("optimize_doublet.yaml"))
    solved, report = PreparedPrescription(spec, rays=COUNT).optimize()
    front, gap = solved.surfaces[2].radius, solved.surfaces[4].thickness
    assert report["converged"]
    assert front == 35.  # active lower bound
    before, _, _ = _reference_rms(50., 40.)
    after, predicted, _ = _reference_rms(front, gap)
    _, _, neighboring_best = _reference_rms(front + 0.1, gap)
    assert after < neighboring_best
    assert after < 0.02 * before
    reference = f"Optiland {version('optiland')} with Fresnel weights"
    record("starting polychromatic RMS (mm)", report["initial_rms_mm"], before, 1e-10, reference)
    record("optimized polychromatic RMS (mm)", report["rms_mm"], after, 1e-10, reference)
    record("optimized gap at active radius bound (mm)", gap, predicted, 1e-6, reference)


@pytest.mark.parametrize("trial,front,gap", [(0, 49.85, 40.), (1, 50.15, 40.), (8, 50., 39.7), (9, 50., 40.3)])
def test_tolerance_probes_vs_optiland(trial, front, gap, record):
    """Rebuild each manufactured objective separately in the independent tracer."""
    from optomech import prepare_tolerance

    optic = _doublet(front, gap)
    from optiland.rays import RealRays
    from reference import fresnel_transmission

    study = prepare_tolerance(EXAMPLE.parents[1] / "tolerancing/doublet.yaml")
    readings = study.sensitivity()["trials"][trial]["result"]["measurements"]
    for f, field in enumerate(FIELDS):
        for w, nm in enumerate(WAVES):
            origin, direction = _launch(field)
            rays = RealRays(*origin.T, *direction.T, np.ones(COUNT), np.full(COUNT, nm/1000))
            optic.surfaces.trace(rays)
            ns = [float(np.asarray(optic.surfaces[i].material_post.n(nm/1000)).item()) for i in (2, 3)]
            lens = dict(position=[6, 0, 0], radii=[front, -25, -80], thicknesses=[4, 2], materials=ns)
            power = fresnel_transmission(optic, [lens], nm)["mean"]
            xy = np.column_stack((rays.x, rays.y))
            centroid = np.average(xy, axis=0, weights=power)
            rms = np.sqrt(np.average(np.sum((xy-centroid)**2, axis=1), weights=power))
            k = f*len(WAVES)+w
            label = f"probe {trial} field {field} {nm} nm"
            reference = f"Optiland {version('optiland')} + unpolarized Fresnel"
            record(label+" RMS (mm)", readings[k]["value"], rms, 1e-9, reference)
            record(label+" transmission", readings[6+k]["value"], power.mean(), 1e-12, reference)
