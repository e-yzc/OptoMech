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
    """Construct the reference directly so no OptoMech index, sag or interchange code is shared."""
    pytest.importorskip("optiland")
    from optiland.materials import Material
    from optiland.optic import Optic

    bk7 = Material("N-BK7", catalog="schott", match_policy="strict")
    sf5 = Material("N-SF5", catalog="schott", match_policy="strict")
    lens = Optic()
    lens.surfaces.add(index=0, thickness=200)
    lens.surfaces.add(index=1, thickness=3, is_stop=True)
    lens.surfaces.add(index=2, radius=50, thickness=4, material=bk7)
    lens.surfaces.add(index=3, radius=-25, thickness=2, material=sf5)
    lens.surfaces.add(index=4, radius=-80, conic=-0.5, thickness=40, surface_type="even_asphere",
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
