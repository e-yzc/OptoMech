"""Helpers shared by the physics tests: tiny scenes, a run that traces and summarizes, detectors."""


import math
import sys
from pathlib import Path

import numpy as np

from optomech import scene_from_dict, summarize, trace

CHIEF_ONLY = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
              "diameter": 0.02, "wavelength_nm": 587.6, "rays": 1}


def run(elements, source=None, **kw):
    source = source or {**CHIEF_ONLY, "rays": 50}
    scene = scene_from_dict({"sources": [source], "elements": elements})
    return summarize(scene, trace(scene, **kw))


def det(x, y=0.0, axis=(1, 0, 0), name="det", diameter=20):
    return {"name": name, "type": "detector", "position": [x, y, 0], "axis": list(axis), "diameter": diameter}


def window(n, yaw=0.0, **coating):
    return {"name": "W", "type": "lens", "position": [50, 0, 0], "yaw_deg": yaw, "r1": math.inf, "r2": math.inf,
            "thickness": 10, "diameter": 25, "material": n, **coating}


def entry_face(n, theta_deg):
    """A flat face met at theta_deg, then a hemisphere centred where the ray enters: it leaves at normal incidence,
    where s and p reflect alike, so the power that passes is (1 - R(theta)) (1 - R0) exactly, also for unpolarized
    light (two tilted faces would need the s and p shares carried between them, which the engine does not)."""
    t = 10.0
    a = math.radians(theta_deg)
    axis = [math.cos(a), math.sin(a), 0.0]
    return {"name": "W", "type": "lens", "position": [50 + t / 2 * axis[0], t / 2 * axis[1], 0], "axis": axis,
            "r1": math.inf, "r2": -t, "thickness": t, "diameter": 16, "material": n}


def monitor(x, name="back", diameter=20):
    return {"name": name, "type": "monitor", "position": [x, 0, 0], "axis": [1, 0, 0], "diameter": diameter}


def ideal(x, f, diameter=5.0, name="O"):
    return {"name": name, "type": "ideal_lens", "position": [x, 0, 0], "axis": [1, 0, 0], "focal_length": f,
            "diameter": diameter}


# ---------------------------------------------------------------- mechanics

TABLE = {"part": "MB4560/M", "corner": [-112.5, -137.5]}  # holes on multiples of 25 mm
STACK = {"optic_mount": "LMR1/M", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}


def bench(elements, height=75.0):
    src = {**CHIEF_ONLY, "position": [0, 0, height], "wavelength_nm": 633}
    scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": elements})
    return summarize(scene, trace(scene))


def lens(name, x, y=0.0, z=75.0, **mount):
    return {"name": name, "part": "LA1509", "position": [x, y, z], "axis": [1, 0, 0], "mount": {**STACK, **mount}}


def mirror(pitch=0.0):
    stack = {**STACK, "optic_mount": "KM100"}
    return {"name": "M", "part": "BB1-E02", "position": [100, 0, 75], "yaw_deg": 180, "pitch_deg": pitch, "mount": stack}


def mounted(elements):
    """Scene data of a bench: a chief ray 75 mm over the breadboard and these elements."""
    src = {**CHIEF_ONLY, "position": [0, 0, 75], "wavelength_nm": 633}
    return {"name": "bench", "table": TABLE, "sources": [src], "elements": elements}


def mounted_scene(elements):
    return scene_from_dict(mounted(elements))


# ---------------------------------------------------------------- generic laser box


def boxed(elements=(), size=(100, 40, 40), height=75.0, x=0.0):
    src = {**CHIEF_ONLY, "position": [x, 0, height], "wavelength_nm": 633, "body": {"size": list(size)}}
    scene = scene_from_dict({"table": TABLE, "sources": [src], "elements": list(elements)})
    return scene, summarize(scene, trace(scene))


def camera(x=100.0, **mount):
    stack = {k: v for k, v in STACK.items() if k != "optic_mount"}
    return {"name": "cam", "part": "CS165MU/M", "position": [x, 0, 75], "axis": [1, 0, 0], "mount": {**stack, "adapter": "AE4M6M", **mount}}


# ---------------------------------------------------------------- MCP server


def call(tool, arguments=None, over_stdio=False):
    """Call one tool of the MCP server, in this process or through a real stdin/stdout connection."""
    import asyncio

    from mcp import Client, StdioServerParameters

    from optomech.mcp_server import server

    async def go():
        target = StdioServerParameters(command=sys.executable, args=["-m", "optomech.cli", "mcp"]) if over_stdio else server
        async with Client(target) as client:
            return await client.call_tool(tool, arguments or {})

    return asyncio.run(go())


EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "beam_expander.yaml"


HYPERBOLA = {"r": 25.0, "n": 1.5, "t": 6.0}  # a plano-convex lens whose curved face has conic -n^2: focal distance r / (n - 1)


# ---------------------------------------------------------------- optimizer


def solve(elements, variables, targets, source=None, sources=None, **kw):
    import yaml

    from optomech.optimize.solver import optimize

    text = yaml.safe_dump({"sources": sources or [source or {**CHIEF_ONLY, "diameter": 16, "rays": 300}], "elements": elements,
                           "optimize": {"variables": variables, "targets": targets}})
    result, solved = optimize(text, use_vendor=False, **kw)
    return result, yaml.safe_load(solved)


# ---------------------------------------------------------------- wave optics: Gaussian beamlets

LAM = 633e-6  # mm


def gaussian(w0, waist_position=0.0, wavelength_nm=633, rays=1000, **kw):
    return {"name": "src", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0], "waist_diameter": 2 * w0,
            "waist_position": waist_position, "wavelength_nm": wavelength_nm, "rays": rays, **kw}


def wave_at(elements, source, name="det", device="cpu", dtype=None):
    out = run(elements, source=source, device=device, dtype=dtype)
    return out["detectors"][name]["wave"]


FIBRE = 0.025  # a paraxial fibre mode radius for the tests, mm (theta = 0.01 rad at 780 nm)


def fibre_pair(dx=0.0, dy=0.0, mfd=2 * FIBRE):
    # Two perfect lenses 2f apart (a 4f system) image the first fibre's waist onto the second, at magnification -1.
    # Any other spacing moves the image waist off the back focal plane, by Self's lens formula.
    lenses = [{"name": f"L{i}", "type": "ideal_lens", "position": [x, 0, 0], "axis": [1, 0, 0], "focal_length": 25,
               "diameter": 15} for i, x in ((1, 25), (2, 75))]
    face = {"name": "fibre", "type": "detector", "position": [100 + dx, dy, 0], "axis": [1, 0, 0], "diameter": 2.5,
            "mode_field_diameter": mfd}
    return lenses + [face]


def spherically_aberrated_fibre(alpha, rays, w=1.0, f=50.0, n=1.5):
    """A Gaussian beam (waist w at the source) through a thin plate whose face has sag A4 r^4, then a perfect lens f
    onto a fibre whose mode matches the unaberrated focus. The plate adds the phase k (n - 1) A4 r^4 = alpha t^2,
    t = 2 r^2 / w^2, at the lens."""
    a4 = 4 * alpha / ((2 * math.pi / LAM) * (n - 1) * w**4)
    wf = LAM * f / (math.pi * w)
    return [{"name": "plate", "type": "lens", "position": [19.3, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
             "r2": math.inf, "asphere1": [a4], "thickness": 1.0, "diameter": 10, "material": n},
            {"name": "L", "type": "ideal_lens", "position": [20, 0, 0], "axis": [1, 0, 0], "focal_length": f,
             "diameter": 10},
            {"name": "fibre", "type": "detector", "position": [20 + f, 0, 0], "axis": [1, 0, 0], "diameter": 2,
             "mode_field_diameter": 2 * wf}], gaussian(w, rays=rays)


def _asphere_at_origin(c, conic, asphere, radius):
    """An even asphere about the world z axis at the origin, packed for the kernels: local and world coordinates
    differ only by a turn about z, which an asphere does not see."""
    from optomech.engine import kernels as K
    from optomech.scene import Surface, frame_from_axis

    s = Surface("s", "e", "refract", (0.0, 0.0, 0.0), frame_from_axis((0, 0, 1)), radius, c, conic, asphere=asphere,
                material_before="air", material_after=1.5)
    return s, K.pack_geometry([s], [])[:4]


def culled_surface_rays(geometry, count):
    """Return the seeded rays rejected by the span search and the hit count among the rest."""
    from optomech.engine import kernels as K

    sf, si, sa, sp = geometry
    rng = np.random.default_rng(3)
    culled, met = [], 0
    for _ in range(count):
        p = np.array([*rng.uniform(-14, 14, 2), rng.uniform(-8, 8)])
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        ta, tb = K._asphere_span(0, *p, *d, 1e-9, sf, si, sa)
        if tb > ta:
            met += np.isfinite(K._surface(0, *p, *d, 1e-9, sf, si, sa, sp)[0])
        else:
            culled.append((p, d))
    return culled, met


def fold(name, type_, **kw):
    """A plane element at x = 100 turned 45 degrees: what it reflects goes to +y."""
    return {"name": name, "type": type_, "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4, **kw}


# ---------------------------------------------------------------- interferometers: two paths to one detector

def _rows(hits, m):
    n = hits["x"].shape[0]
    return {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in hits.items()}


def _michelson_data(d1=0.0, tilt_deg=0.0, w0=0.5, rays=200, *, arm1=50.0, arm2=50.0, block=None,
                    waist_position=0.0, back=True, **line):
    """A Michelson: a 50:50 splitter at x = 50, end mirrors arm1 along +x and arm2 along +y from it, the output port
    on a detector 50 mm along -y. d1 moves the first mirror along its axis; block leaves out arm 1 or 2."""
    els = [{"name": "BS", "type": "beamsplitter", "position": [50, 0, 0], "yaw_deg": 135, "diameter": 25.4}]
    if block != 1:
        els.append({"name": "M1", "type": "mirror", "position": [50 + arm1 + d1, 0, 0], "yaw_deg": 180 + tilt_deg,
                    "diameter": 25.4})
    if block != 2:
        els.append({"name": "M2", "type": "mirror", "position": [50, arm2, 0], "yaw_deg": 270, "diameter": 25.4})
    els.append({"name": "out", "type": "detector", "position": [50, -50, 0], "axis": [0, -1, 0], "diameter": 25})
    if back:
        els.append({"name": "back", "type": "monitor", "position": [25, 0, 0], "axis": [-1, 0, 0], "diameter": 25})
    return {"sources": [gaussian(w0, waist_position, rays=rays, **line)], "elements": els}


def _michelson(w0=0.5, arm1=50.0, arm2=50.0, **kw):
    return scene_from_dict(_michelson_data(w0=w0, arm1=arm1, arm2=arm2, back=False, **kw))


def _mach_zehnder(d=0.0, periscope=False, polarization=None):
    """A Mach-Zehnder, 0.4 of the light into arm B at BS1 (so the paths are told apart by power), its ports out1 (+x)
    and out2 (+y) after BS2; d moves arm A's mirrors along x. Flat: arm A turns by one mirror, arm B by two (2 and 3
    reflections to out1). Periscope: each arm climbs 100 mm by two mirrors out of the table plane, which turns its
    image by 90 deg."""
    r2 = math.sqrt(0.5)
    split = {"type": "beamsplitter", "yaw_deg": 135, "diameter": 25.4}
    mirror = {"type": "mirror", "diameter": 25.4}
    h = 100.0 if periscope else 0.0
    els = [{"name": "BS1", **split, "position": [50, 0, 0], "reflectance": 0.4},
           {"name": "BS2", **split, "position": [150, 100, h]},
           {"name": "out1", "type": "detector", "position": [200, 100, h], "axis": [1, 0, 0], "diameter": 25},
           {"name": "out2", "type": "detector", "position": [150, 150, h], "axis": [0, 1, 0], "diameter": 25}]
    if periscope:
        els += [{"name": "MA1", **mirror, "position": [150 + d, 0, 0], "axis": [-r2, 0, r2]},
                {"name": "MA2", **mirror, "position": [150 + d, 0, h], "axis": [0, r2, -r2]},
                {"name": "MB1", **mirror, "position": [50, 100, 0], "axis": [0, -r2, r2]},
                {"name": "MB2", **mirror, "position": [50, 100, h], "axis": [r2, 0, -r2]}]
    else:
        els += [{"name": "MA", **mirror, "position": [150 + d, 0, 0], "yaw_deg": 135},
                {"name": "MB1", **mirror, "position": [50, 50, 0], "yaw_deg": -22.5},
                {"name": "MB2", **mirror, "position": [100, 100, 0], "yaw_deg": -67.5}]
    src = gaussian(0.5, rays=200)
    if polarization is not None:
        src["polarization"] = polarization
    return scene_from_dict({"sources": [src], "elements": els})


def _path_fields(hits, pts):
    """The field of each path to a detector at pts, with its path phase whole (groups() takes off the least optical
    path of the light it is given): {path key: (field (m,), power of the path, optical path of its central ray)}.
    Polarized hits (a scene traced as unpolarized light, where paths meet, or one that names its polarization): the
    copy along the source's local x (pol_copy 0, which is all of a named polarization), its field's larger component,
    and the power of both copies."""
    from optomech import wave

    out = {}
    n = hits["x"].shape[0]
    both = 1.0
    if "pol_copy" in hits:
        m = hits["pol_copy"] == 0
        both = 2.0 if (~m).any() else 1.0
        hits = {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in hits.items()}
        n = hits["x"].shape[0]
    for key in np.unique(hits["path"]).tolist():
        m = hits["path"] == key
        sub = {k: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in hits.items()}
        b = wave.groups(sub)[0]
        lit = sub["beam_source"] >= 0
        E = wave.field(b, pts)[0]
        if E.ndim == 2:
            E = E[:, int(np.argmax((np.abs(E) ** 2).sum(0)))]
        E = E * np.exp(1j * b.k * float(sub["opl"][lit].min()))
        centre = int(np.argmin(np.hypot(sub["x"], sub["y"])))
        out[key] = (E, both * float(sub["power"].sum()), float(sub["opl"][centre]))
    return out


# ---------------------------------------------------------------- cylindrical lenses


CYL_R, CYL_T = 25.84, 5.0  # a plano-convex cylinder, f about 50 mm in N-BK7


def cylinder_lens(deg=0.0, x=50.0, **kw):
    spec = {"name": "C", "type": "lens", "r1": CYL_R, "r2": math.inf, "thickness": CYL_T, "material": "N-BK7",
            "position": [x, 0, 0], "axis": [1, 0, 0], "cylinder_deg": deg}
    return {**spec, **({"diameter": 25.4} if "size" not in kw else {}), **kw}


CLAMP = {"optic_mount": "CH1A", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}


# ---------------------------------------------------------------- gratings and phase plates
#
# A grating 'G' at the origin with its axis along +x: its local x (across the grooves) is world y, its local y
# (along them) world z, its local z (the normal) world x.


def _grating_scene(grating, sources, elements=()):
    return scene_from_dict({"sources": sources, "elements": [
        {"name": "G", "position": [0, 0, 0], "yaw_deg": 0, "diameter": 25, **grating}, *elements]})


def _toward(name, d, wl, dist=60.0, **kw):
    """A collimated source whose rays travel along d and meet the origin."""
    return {"name": name, "type": "collimated", "position": [-dist * c for c in d], "axis": list(d),
            "diameter": 0.02, "wavelength_nm": wl, "rays": 1, **kw}


def _leaving(res, src, bounce=1):
    """The unit direction of a source's chief ray on that bounce (from its segment)."""
    m = (res.seg_ray == res.chief_ray_ids[src]) & (res.seg_bounce == bounce)
    d = res.seg_end[m][0] - res.seg_start[m][0]
    return d / np.linalg.norm(d)
