"""The same coaxial systems built in optiland (https://github.com/HarrisonKramer/optiland), an independent
sequential ray tracer, with its own glass data (the refractiveindex.info database).

Coordinates: optiland's optical axis z is the engine's +x, starting at the engine x `start`; optiland x, y are
the engine y, z. Lenses are given as the engine's scene dicts and converted here, so a mistake in how the engine
reads its own scene format (flip, sign of radii, asphere coefficients) shows up as a disagreement.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

# optiland is imported where it is used, not at collection: it takes seconds to load (scipy, pandas).
if importlib.util.find_spec("optiland") is None:
    pytest.skip("could not import 'optiland': No module named 'optiland'", allow_module_level=True)

_GLASS = {"N-BK7": ("N-BK7", "SCHOTT"), "SF5": ("glass/schott/SF5.yml", None), "N-SF11": ("N-SF11", "SCHOTT"), "FUSED SILICA": ("SiO2", "Malitson")}


def material(spec):
    from optiland.materials import IdealMaterial, Material

    if isinstance(spec, (int, float)):
        return IdealMaterial(n=float(spec))
    name, ref = _GLASS[spec.upper()]
    if ref is None:  # by its database file: optiland's lookup by name gives N-SF5 for SF5
        import optiland
        from optiland.materials import MaterialFile
        return MaterialFile(str(Path(optiland.__file__).parent / "database" / "data-nk" / name))
    return Material(name, reference=ref)


def index(spec, wavelength_nm: float) -> float:
    return float(np.asarray(material(spec).n(wavelength_nm / 1000)).ravel()[0])


def _faces(spec: dict) -> list[dict]:
    """The faces of an engine lens dict, in the order light along +x meets them, as optiland surfaces; 'mat' is
    what follows each (the engine's material name or index, 'air' after the last)."""
    if "radii" in spec:  # glasses cemented face to face
        radii, ts, mats = list(spec["radii"]), list(spec["thicknesses"]), list(spec["materials"])
        if spec.get("flip"):
            radii, ts, mats = [-r for r in reversed(radii)], ts[::-1], mats[::-1]
        z, out = float(spec["position"][0]) - sum(ts) / 2, []
        for i, r in enumerate(radii):
            out.append({"r": float(r), "k": 0.0, "a": [], "z": z, "mat": mats[i] if i < len(mats) else "air"})
            z += ts[i] if i < len(ts) else 0.0
        return out
    t, x = float(spec["thickness"]), float(spec["position"][0])
    front = {"r": float(spec["r1"]), "k": float(spec.get("conic1", 0.0)), "a": list(spec.get("asphere1", []))}
    back = {"r": float(spec["r2"]), "k": float(spec.get("conic2", 0.0)), "a": list(spec.get("asphere2", []))}
    if spec.get("flip"):
        # Seen from the other side, a face's sag changes sign: radius and polynomial terms flip, the conic stays.
        front, back = ({"r": -f["r"], "k": f["k"], "a": [-c for c in f["a"]]} for f in (back, front))
    return [{**front, "z": x - t / 2, "mat": spec["material"]}, {**back, "z": x + t / 2, "mat": "air"}]


def optic_with_stop(stop_thickness: float):
    """An Optiland optic with an object at infinity and a stop at the launch plane."""
    from optiland import optic

    o = optic.Optic()
    o.surfaces.add(index=0, thickness=np.inf)
    o.surfaces.add(index=1, thickness=stop_thickness, is_stop=True)
    return o


def set_on_axis_field(o, wavelength_nm: float, epd: float = 1.0):
    o.set_aperture("EPD", epd)
    o.fields.set_type("angle")
    o.fields.add(y=0)
    o.wavelengths.add(wavelength_nm / 1000, is_primary=True)


def coaxial(lenses: list[dict], image_x: float, wavelength_nm: float, start: float = 0.0, epd: float = 1.0):
    """An optiland Optic of engine lens dicts along +x, with a plane image surface at engine x = image_x."""
    faces = []
    for spec in sorted(lenses, key=lambda s: s["position"][0]):
        faces += [(f, "air" if f["mat"] == "air" else material(f["mat"])) for f in _faces(spec)]
    first = faces[0][0]["z"] if faces else image_x
    o = optic_with_stop(first - start)
    for i, (face, mat) in enumerate(faces):
        nxt = faces[i + 1][0]["z"] if i + 1 < len(faces) else image_x
        kw = {"thickness": nxt - face["z"], "material": mat, "radius": face["r"], "conic": face["k"]}
        if face["a"]:
            # optiland's coefficients start at r^2. Its Newton solve stops at |sag error| < tol (1e-6 mm by
            # default), far coarser than the engine's; ask for the float64 floor.
            kw.update(surface_type="even_asphere", coefficients=[0.0] + face["a"], tol=1e-15, max_iter=100)
        o.surfaces.add(index=i + 2, **kw)
    o.surfaces.add(index=len(faces) + 2)
    set_on_axis_field(o, wavelength_nm, epd)
    return o


def trace(o, positions, directions, wavelength_nm: float, start: float = 0.0) -> dict[str, np.ndarray]:
    """Real rays from engine-world points (x = start) and directions; returns engine-world hits on the image."""
    from optiland.rays import RealRays

    p, d = np.asarray(positions, float), np.asarray(directions, float)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    n = len(p)
    rays = RealRays(p[:, 1], p[:, 2], p[:, 0] - start, d[:, 1], d[:, 2], d[:, 0], np.ones(n),
                    np.full(n, wavelength_nm / 1000))
    o.surfaces.trace(rays)
    g = lambda v: np.asarray(v, float).ravel()  # noqa: E731
    return {"pos": np.stack([g(rays.z) + start, g(rays.x), g(rays.y)], -1),
            "dir": np.stack([g(rays.N), g(rays.L), g(rays.M)], -1),
            "opl": g(rays.opd)}


def fresnel_transmission(o, lenses: list[dict], wavelength_nm: float) -> dict[str, np.ndarray]:
    """After trace(o, ...): the power each ray keeps through the lens faces, from the textbook Fresnel equations at
    the angle optiland's rays meet each face. A face's normal is taken from the ray's directions on either side
    (vector Snell's law: n1 d_in - n2 d_out lies along it), so only optiland's geometry is used. 'mean': each face
    passes 1 - (Rs + Rp) / 2, the engine's model; 'polarized': the s and p powers carried through every face and
    then averaged, exact for unpolarized light on a meridional ray (its plane of incidence is the same at every face).
    (optiland's own FresnelCoating gives |E|^2 without the n cos(theta) factor of power across a face, and its
    polarized trace drops a SimpleCoating, so neither is used.)"""
    ns = [1.0]
    for spec in sorted(lenses, key=lambda s: s["position"][0]):
        ns += [1.0 if f["mat"] == "air" else index(f["mat"], wavelength_nm) for f in _faces(spec)]
    surf = o.surfaces.surfaces
    direction = lambda i: np.stack([np.asarray(surf[i].L, float).ravel(), np.asarray(surf[i].M, float).ravel(),  # noqa: E731
                                    np.asarray(surf[i].N, float).ravel()], -1)
    mean = ts = tp = 1.0
    for j in range(len(ns) - 1):
        n1, n2 = ns[j], ns[j + 1]
        d_in, d_out = direction(j + 1), direction(j + 2)  # surface 1 is the launch plane, faces start at 2
        m = n1 * d_in - n2 * d_out
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        ci = np.abs((d_in * m).sum(1))
        ct = np.abs((d_out * m).sum(1))
        rs = ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)) ** 2
        rp = ((n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)) ** 2
        mean, ts, tp = mean * (1 - (rs + rp) / 2), ts * (1 - rs), tp * (1 - rp)
    return {"mean": mean, "polarized": (ts + tp) / 2}


def axis_crossing(o, x0: float, height: float, slope: float, wavelength_nm: float, start: float = 0.0,
                  eps: float = 1e-6) -> float:
    """Engine x where a ray from (x0, height) with a tiny slope crosses the axis again after the last surface:
    the paraxial image of an object point at x0 (height 0) or the back focal point (slope 0, tiny height)."""
    a = trace(o, [[start, height + slope * (start - x0), 0.0]], [[1.0, slope, 0.0]], wavelength_nm, start)
    y, m = a["pos"][0, 1], a["dir"][0, 1] / a["dir"][0, 0]
    return float(a["pos"][0, 0] - y / m)


def paraxial_efl(o) -> float:
    return float(np.asarray(o.paraxial.f2()).ravel()[0])


def sunflower_disc(n: int, radius: float) -> np.ndarray:
    """n points spread evenly over a disc (equal area each), as (u, v)."""
    i = np.arange(n) + 0.5
    r = radius * np.sqrt(i / n)
    a = i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


# --- beam measures from reference rays, computed from their textbook definitions ------------------------------

def tan_disc(n: int, half_angle_deg: float) -> np.ndarray:
    """Directions of a point source filling a cone, spread evenly over the disc of slopes (tan u)."""
    s = sunflower_disc(n, math.tan(math.radians(half_angle_deg)))
    return np.stack([np.ones(n), s[:, 0], s[:, 1]], -1)


def rms_radius(hits) -> float:
    yz = hits["pos"][:, 1:]
    return float(np.sqrt(((yz - yz.mean(0)) ** 2).sum(1).mean()))


def divergence_mrad(hits) -> float:
    d = hits["dir"] / np.linalg.norm(hits["dir"], axis=1, keepdims=True)
    m = d.mean(0)
    m /= np.linalg.norm(m)
    ang = np.arccos(np.clip(d @ m, -1, 1))
    return float(1e3 * np.sqrt((ang ** 2).mean()))


def best_focus_shift(hits) -> float:
    """Shift of the plane x = const that minimises the RMS spot (rays as straight lines)."""
    p, d = hits["pos"][:, 1:], hits["dir"][:, 1:] / hits["dir"][:, :1]
    dp, dv = p - p.mean(0), d - d.mean(0)
    return float(-(dp * dv).sum() / (dv * dv).sum())


def wavefront_rms_plane(hits, wavelength_nm: float) -> float:
    """RMS optical path error from a plane wave: path to the plane through the beam centre normal to the mean
    direction, with piston and tilt fitted out."""
    d = hits["dir"] / np.linalg.norm(hits["dir"], axis=1, keepdims=True)
    m = d.mean(0)
    m /= np.linalg.norm(m)
    c = hits["pos"].mean(0)
    t = ((c - hits["pos"]) @ m) / (d @ m)
    path = hits["opl"] + t
    cross = hits["pos"] + t[:, None] * d - c
    A = np.stack([np.ones(len(path)), cross[:, 1], cross[:, 2]], -1)
    res = path - A @ np.linalg.lstsq(A, path, rcond=None)[0]
    return float(np.sqrt((res ** 2).mean()) / (wavelength_nm * 1e-6))


def wavefront_rms_sphere(hits, wavelength_nm: float, centre, radius: float) -> float:
    """RMS optical path difference on a reference sphere of `radius` about the image point `centre`
    (the textbook exit-pupil definition), piston removed. Each ray is followed back from the image plane to
    where it crosses the sphere."""
    d = hits["dir"] / np.linalg.norm(hits["dir"], axis=1, keepdims=True)
    q = hits["pos"] - np.asarray(centre, float)
    b = (q * d).sum(1)
    s = -b - np.sqrt(b * b - ((q * q).sum(1) - radius ** 2))  # the crossing before the image (s < 0)
    opd = hits["opl"] + s
    return float(np.sqrt(((opd - opd.mean()) ** 2).mean()) / (wavelength_nm * 1e-6))
