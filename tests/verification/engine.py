"""Thin access to the engine for the verification suite: build a scene, trace it in float64, read rays back.

Rays are followed one by one through single-ray sources: each `ray(...)` is a source of its own, so its
hit on a detector is found by source name and nothing depends on how the engine samples a beam.
"""

from __future__ import annotations

import math

import numpy as np

from optomech import scene_from_dict, summarize, trace


def ray(name: str, position, direction, wavelength_nm: float = 587.6) -> dict:
    """One ray, as a collimated source of a single ray (its chief ray)."""
    return {"name": name, "type": "collimated", "position": list(map(float, position)),
            "axis": list(map(float, direction)), "diameter": 1e-6, "wavelength_nm": wavelength_nm, "rays": 1}


def beam(diameter: float, rays: int = 2000, wavelength_nm: float = 587.6, position=(0, 0, 0), axis=(1, 0, 0),
         name: str = "beam") -> dict:
    return {"name": name, "type": "collimated", "position": list(position), "axis": list(axis),
            "diameter": diameter, "wavelength_nm": wavelength_nm, "rays": rays}


def detector(x: float, diameter: float = 200.0, name: str = "det", position=None, axis=(1, 0, 0)) -> dict:
    return {"name": name, "type": "detector", "position": list(position or (x, 0, 0)), "axis": list(axis),
            "diameter": diameter}


def lens(name: str, x: float, r1: float, r2: float, thickness: float, material="N-BK7", diameter: float = 25.4,
         flip: bool = False, **extra) -> dict:
    d = {"name": name, "type": "lens", "position": [x, 0, 0], "axis": [1, 0, 0], "r1": r1, "r2": r2,
         "thickness": thickness, "diameter": diameter, "material": material, **extra}
    if flip:
        d["flip"] = True
    return d


def run(sources, elements, block: bool = False, report: bool = True):
    """Trace on the CPU in float64. Returns (scene, result, report or None)."""
    scene = scene_from_dict({"sources": list(sources), "elements": list(elements)})
    res = trace(scene, device="cpu", dtype="float64", block=block)
    return scene, res, (summarize(scene, res, use_vendor=False) if report else None)


def rays_at(scene, res, det: str) -> dict[str, dict[str, np.ndarray]]:
    """Every single-ray source that reached detector `det`: world position, world direction, optical path, power."""
    el = next(e for e in scene.elements if e.name == det)
    s = el.surfaces[0]
    origin, frame = np.array(s.origin), np.array(s.frame)  # frame rows: local x, y, z in world
    hits = res.detector_hits.get(det)
    out = {}
    if hits is None:
        return out
    by_id = {int(r): i for i, r in enumerate(hits["ray"].tolist())}
    for src, rid in res.chief_ray_ids.items():
        i = by_id.get(rid)
        if i is None:
            continue
        local = np.array([float(hits["x"][i]), float(hits["y"][i]), 0.0])
        d_local = hits["dir"][i]
        out[src] = {"pos": origin + local @ frame, "dir": d_local @ frame, "opl": float(hits["opl"][i]),
                    "power": float(hits["power"][i])}
    return out


def rotation(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Rotate about z by yaw, then about the rotated y by -pitch (lifting +x towards +z)."""
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
    return rz @ ry


def reflect(d, n) -> np.ndarray:
    d, n = np.asarray(d, float), np.asarray(n, float)
    n = n / np.linalg.norm(n)
    return d - 2 * (d @ n) * n


def refract(d, n, n1: float, n2: float):
    """Vector Snell's law; None for total internal reflection. `n` may face either way."""
    d, n = np.asarray(d, float) / np.linalg.norm(d), np.asarray(n, float) / np.linalg.norm(n)
    if d @ n > 0:
        n = -n
    eta, cos_i = n1 / n2, -(d @ n)
    k = 1 - eta * eta * (1 - cos_i * cos_i)
    if k < 0:
        return None
    return eta * d + (eta * cos_i - math.sqrt(k)) * n
