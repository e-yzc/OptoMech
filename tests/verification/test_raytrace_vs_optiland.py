"""Real rays, one at a time, through the engine and through optiland: where each lands, which way it goes,
and its optical path must agree to rounding. This checks refraction (vector Snell's law), surface
intersection for spheres, conics and even aspheres, `flip`, the sign conventions, dispersion and the optical
path, all at once and in 3D (skew rays included)."""

import math

import engine as E
import numpy as np
import pytest
import reference as ref

LA1131 = dict(r1=25.75, r2=math.inf, thickness=5.34, material="N-BK7")
AL1225 = dict(r1=12.780, r2=math.inf, thickness=4.0, material="N-BK7", conic1=-0.6,
              asphere1=[1.842989761529e-6, -3.817225154451e-9, -2.434545726277e-11, 3.173049559587e-14,
                        -3.700237030871e-15, 6.510782069663e-17, -4.960414659811e-19])

# name: (lenses, image plane x, largest ray height that stays inside every clear aperture)
# A cemented achromat (crown N-BK7, flint SF5, 100 mm): three faces, the middle one between the two glasses.
CEMENTED = {"name": "D", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
            "radii": [62.75, -45.71, -128.23], "thicknesses": [4.0, 2.5], "materials": ["N-BK7", "SF5"]}

SYSTEMS = {
    "biconvex": ([E.lens("L", 20, 50, -50, 5)], 70, 8),
    "meniscus_SF11": ([E.lens("L", 20, 30, 60, 4, "N-SF11")], 60, 7),
    "biconcave_silica": ([E.lens("L", 20, -40, 40, 3, "fused silica")], 60, 8),
    "LA1131": ([E.lens("L", 20, **LA1131)], 70, 8),
    "LA1131_flipped": ([E.lens("L", 20, **LA1131, flip=True)], 70, 8),
    "hyperbolic_face": ([E.lens("L", 20, 20, math.inf, 6, 1.5, conic1=-2.25)], 60, 8),
    "conic_back_face": ([E.lens("L", 20, math.inf, -25, 5, "N-BK7", conic2=-0.8)], 70, 8),
    "AL1225-B": ([E.lens("L", 20, **AL1225, diameter=12.5)], 50, 4.5),
    "AL1225-B_flipped": ([E.lens("L", 20, **AL1225, diameter=12.5, flip=True)], 50, 4.5),
    "air_spaced_doublet": ([E.lens("L1", 20, 60, -45, 6, "N-BK7"), E.lens("L2", 27, -44, -200, 2.5, "N-SF11")],
                           110, 8),
    "cemented_doublet": ([CEMENTED], 120, 9),
    "cemented_doublet_flipped": ([{**CEMENTED, "flip": True}], 120, 9),
    "cemented_triplet": ([{"name": "T", "type": "lens", "position": [22, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
                           "radii": [70.0, -40.0, 45.0, -90.0], "thicknesses": [5.0, 2.0, 5.0],
                           "materials": ["N-BK7", "N-SF11", "N-BK7"]}], 100, 8),
}

WAVELENGTHS = [486.1, 587.6, 656.3]


def launch(kind: str, h: float):
    """Rays across the pupil: on axis, skew and off-axis field, or diverging from a point."""
    pts = [(u, v) for u in np.linspace(-1, 1, 5) for v in np.linspace(-1, 1, 5) if u * u + v * v <= 1.0]
    if kind == "collimated":
        return [([0, h * u, h * v], [1, 0, 0]) for u, v in pts]
    if kind == "field":  # 3 deg off axis in both y and z, from a plane where the beam is centred on the lens
        d = np.array([1, math.tan(math.radians(3)), math.tan(math.radians(-2))])
        shift = -d[1:] / d[0] * 20
        return [([0, h * 0.7 * u + shift[0], h * 0.7 * v + shift[1]], d) for u, v in pts]
    # a point 30 mm before the start plane, its cone filling 0.8 h at the first lens 50 mm away
    return [([0, -30 * s * u, -30 * s * v], [1, s * u, s * v]) for u, v in pts for s in [0.8 * h / 50]]


@pytest.mark.parametrize("wavelength", WAVELENGTHS)
@pytest.mark.parametrize("kind", ["collimated", "field", "point"])
@pytest.mark.parametrize("system", list(SYSTEMS))
def test_every_ray_lands_where_optiland_puts_it(system, kind, wavelength, record):
    lenses, image_x, h = SYSTEMS[system]
    start = launch(kind, h)
    rays = [E.ray(f"r{i}", p, d, wavelength) for i, (p, d) in enumerate(start)]
    scene, res, _ = E.run(rays, [*lenses, E.detector(image_x)], report=False)
    eng = E.rays_at(scene, res, "det")
    assert len(eng) == len(rays), f"{len(rays) - len(eng)} rays did not reach the image plane"
    o = ref.coaxial(lenses, image_x, wavelength)
    want = ref.trace(o, [p for p, _ in start], [d for _, d in start], wavelength)
    got = {k: np.stack([eng[f"r{i}"][k] for i in range(len(rays))]) for k in ("pos", "dir", "opl")}
    record(f"{system} {kind} {wavelength} nm: landing point (mm)", got["pos"], want["pos"], 1e-9, "optiland")
    record(f"{system} {kind} {wavelength} nm: direction", got["dir"], want["dir"], 1e-11, "optiland")
    record(f"{system} {kind} {wavelength} nm: optical path (mm)", got["opl"], want["opl"], 1e-9, "optiland")


@pytest.mark.parametrize("kind", ["collimated", "field", "point"])
@pytest.mark.parametrize("system", list(SYSTEMS))
def test_every_ray_keeps_the_power_the_fresnel_equations_give_it(system, kind, record):
    """Each face loses the unpolarized Fresnel reflectance at the angle optiland's ray meets it. (The angle is 0 for
    a ray on the axis, where the faces of these lenses pass a known 92%: the test does not reduce to that.)"""
    lenses, image_x, h = SYSTEMS[system]
    start = launch(kind, h)
    rays = [E.ray(f"r{i}", p, d) for i, (p, d) in enumerate(start)]
    scene, res, _ = E.run(rays, [*lenses, E.detector(image_x)], report=False)
    eng = E.rays_at(scene, res, "det")
    o = ref.coaxial(lenses, image_x, 587.6)
    ref.trace(o, [p for p, _ in start], [d for _, d in start], 587.6)
    want = ref.fresnel_transmission(o, lenses, 587.6)
    got = np.array([eng[f"r{i}"]["power"] for i in range(len(rays))])
    assert np.ptp(want["mean"]) > 1e-6  # the rays meet the faces at angles that change what they pass
    record(f"{system} {kind}: power through the faces (unpolarized Fresnel per face)", got, want["mean"], 1e-12,
           "Fresnel equations at optiland's angles")
    if kind == "collimated":  # meridional rays: the polarized result is exact, and the model's gap is second order
        record(f"{system} {kind}: power against s and p carried through (model gap)", got, want["polarized"],
               FRESNEL_MODEL, "Fresnel equations, s and p carried through")


# The engine loses the unpolarized mean of the s and p reflectances at each face, as if the light were unpolarized
# again between faces; carrying the s and p powers through differs by the second order in Rs - Rp: for a window of
# index 1.5, 3e-6 of the power at 10 degrees, 5e-5 at 20, 3e-3 at 50 (docs/validation/known-limits.md). These systems meet
# their faces within about 25 degrees.
FRESNEL_MODEL = 2e-4
