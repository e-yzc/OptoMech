"""One-ray alignment for the bench viewer. No scene writes or optimizer state changes."""

from __future__ import annotations

import math

import numpy as np

from ...engine.trace import TraceResult, trace
from ...scene import Scene, SceneError, scene_from_dict
from ...scene.values import _axis, frame_from_axis
from ...scene.yaml_input import load_yaml
from ..documents import _build_scene, _mount_draft, _resolve_auto_mounts, _SceneDoc
from .editing import patch_scene


def _vector(values, count):
    if not isinstance(values, list) or len(values) != count or not all(
            type(v) in (int, float) and abs(v) <= 1e12 for v in values):
        raise SceneError(f"Expected {count} finite coordinates.")
    return np.array(values, float)


def _unit(v):
    length = np.linalg.norm(v)
    if not length > 1e-12:
        raise SceneError("Choose a nonzero beam segment and a distinct target.")
    return v / length


def _angles(axis):
    x, y, z = axis
    return np.degrees([math.atan2(y, x), math.atan2(z, math.hypot(x, y))])


def _path(result: TraceResult, request: dict):
    """Recover native coordinates from the four-decimal drawing, including split branches."""
    ray, bounce = request.get("ray"), request.get("bounce")
    if not all(type(i) is int and 0 <= i < 2**31 for i in (ray, bounce)):
        raise SceneError("Pick an incident ray from this trace.")
    line = _vector(request.get("segment"), 7)
    for j in np.flatnonzero((result.seg_ray == ray) & (result.seg_bounce == bounce)):
        exact = np.r_[result.seg_start[j], result.seg_end[j], result.seg_wavelength_nm[j]]
        if np.max(np.abs(exact - line)) <= 5.001e-5:
            if abs(result.seg_index[j] - 1) > 1e-7:
                raise SceneError("Pick the incident ray outside the glass.")
            return exact[:3], _unit(exact[3:6] - exact[:3]), float(exact[6])
    raise SceneError("The selected segment changed. Refresh rays and choose it again.")


def _outgoing(scene: Scene, port: str):
    """Follow an actual branch through every surface, rejecting apertures and lost orders."""
    res = trace(scene, wave=False, block=False, record_paths=True, max_bounces=24, max_rays=128)
    surfaces = scene.traced_surfaces
    links = res.segment_links
    for last in np.flatnonzero((res.seg_surface == -1) & (res.seg_bounce > 0) & (res.seg_power > 0)):
        if abs(res.seg_index[last]-1) > 1e-7:
            continue
        row, branch = last, ""
        while links["parent"][row] >= 0:
            parent = np.searchsorted(links["id"], links["parent"][row])
            s = surfaces[res.seg_surface[parent]]
            if links["wrong_medium"][parent] or res.seg_clipped[parent] >= 0:
                break
            if s.kind in ("split", "pbs"):
                normal = s.frame[2]
                before = res.seg_end[parent] - res.seg_start[parent]
                after = res.seg_end[row] - res.seg_start[row]
                branch = "reflected" if (before @ normal) * (after @ normal) < 0 else "transmitted"
            if scene.elements[0].type == "grating" and s.orders:
                before = _unit(res.seg_end[parent] - res.seg_start[parent])
                after = _unit(res.seg_end[row] - res.seg_start[row])
                gradient = s.phase_terms[0][2] / (2 * np.pi)
                order = (after - before) @ s.frame[0] / (gradient * res.seg_wavelength_nm[parent] * 1e-6)
                if abs(order - s.orders[0]) > 1e-5:
                    break
            row = parent
        else:
            if branch == port:
                return res.seg_start[last], _unit(res.seg_end[last]-res.seg_start[last])
    raise SceneError("This ray has no clear exit through the selected port or primary order.")


def _solve(residual, starts, low, high):
    """Bounded two-coordinate refinement. Do not step across an invalid optical path."""
    def sample(x):
        try:
            return residual(x)
        except SceneError:
            return None

    for start in starts:
        x = np.clip(start, low, high)
        r = sample(x)
        if r is None:
            continue
        for _ in range(18):
            size = np.linalg.norm(r)
            if size < 1e-7:
                return x
            columns = []
            for step in np.eye(2) * 1e-4:
                for sign in (1, -1):
                    candidate = x + sign*step
                    if np.all(candidate <= high) and np.all(candidate >= low):
                        value = sample(candidate)
                        if value is not None:
                            columns.append((value - r) / (sign * 1e-4))
                            break
                else:
                    columns.append(np.zeros_like(r))
            delta = np.linalg.lstsq(np.stack(columns, axis=1), -r, rcond=1e-8)[0]
            for k in range(8):
                candidate = np.clip(x + delta * 0.5**k, low, high)
                value = sample(candidate)
                if value is not None and np.linalg.norm(value) < size:
                    x, r = candidate, value
                    break
            else:
                break
    raise SceneError("No reachable solution found with this motion. Check travel, aperture and outgoing port.")


def _calculate(data, request, start, direction, wavelength):
    name = request.get("name")
    entry = next((e for e in data["elements"] if e["name"] == name), None)
    if entry is None:
        raise SceneError("Select a component.")
    action, motion = request.get("action"), request.get("motion")
    if action not in ("center", "align", "aim") or motion not in ("turn", "shift", "tilt", "xy"):
        raise SceneError("Choose an alignment action and motion.")
    turning = motion in ("turn", "tilt")
    if action != "aim" and turning != (action == "align"):
        raise SceneError("Incompatible motion.")
    port = request.get("port", "")
    if port not in ("", "reflected", "transmitted"):
        raise SceneError("Choose an outgoing port.")
    # Only this optic is varied. Other components and mechanical blockers are
    # restored for verification against the original launch and full assembly.
    local = {k: data[k] for k in ("materials", "mount_defaults", "table") if k in data}
    local["sources"] = [dict(name=str(name)+"_incident", type="collimated", position=start.tolist(),
                             axis=direction.tolist(), wavelength_nm=wavelength, diameter=1, rays=1)]
    base = scene_from_dict({**local, "elements": [entry]})
    el = base.elements[0]
    centre = np.array(el.position)
    position = np.array(entry["position"])
    axis = np.array(_axis(entry, "alignment"))
    transverse = np.array(frame_from_axis(direction)[:2])
    if motion in ("tilt", "xy"):
        from ...mechanics import table_geometry
        from ...scene.articulation import adjustment_limits

        limits = adjustment_limits(el, (table_geometry(base) or {}).get("top_z", 0.))
        keys = ("adjust_yaw_deg", "adjust_pitch_deg") if turning else ("adjust_x_mm", "adjust_y_mm")
        if not all(k in limits for k in keys):
            raise SceneError("This mount does not provide the selected motion.")
        low, high = np.array([limits[k] for k in keys]).T
        x = np.array([entry.get(k, 0.) for k in keys])
    else:
        x = _angles(axis) if turning else np.zeros(2)
        low, high = ((np.array([x[0]-180, -90]), np.array([x[0]+180, 90])) if turning
                     else (np.full(2, -1e6), np.full(2, 1e6)))

    def changes(v):
        if motion in ("tilt", "xy"):
            return dict(zip(keys, v.tolist(), strict=True))
        if motion == "shift":
            return {"position": (position + v @ transverse).tolist()}
        pose = {"yaw_deg": float(v[0]), "pitch_deg": float(v[1])}
        return {"axis": list(_axis(pose, "alignment"))} if "axis" in entry else pose

    def build(v):
        return scene_from_dict({**local, "elements": [{**entry, **changes(v)}]})

    starts = [x]
    if action == "aim":
        target = _vector(request.get("target"), 3)
        desired = _unit(target - centre)
        if motion == "turn" and (el.type == "mirror" or port == "reflected"):
            normal = _unit(desired - direction)
            if el.type != "mirror" and axis @ normal < 0:
                normal *= -1
            seed = _angles(normal)
            seed[0] = x[0] + (seed[0] - x[0] + 180) % 360 - 180
            starts.insert(0, seed)
    elif action == "align":
        incidence, azimuth = np.radians(_vector([request.get("incidence", 0), request.get("azimuth", 0)], 2))
        if not 0 <= incidence <= math.pi/2:
            raise SceneError("Incidence must be between 0 and 90 degrees.")
        facing = -1 if np.dot(el.axis, direction) < 0 else 1
        desired = facing * (math.cos(incidence)*direction +
                            math.sin(incidence)*np.array([math.cos(azimuth), math.sin(azimuth)]) @ transverse)
        if motion == "turn":
            seed = _angles(desired)
            seed[0] = x[0] + (seed[0] - x[0] + 180) % 360 - 180
            starts.insert(0, seed)
    elif direction @ (centre - start) <= 0:
        raise SceneError("Select a beam travelling toward the component.")

    def residual(v):
        scene = build(v)
        if action == "center":
            return transverse @ (scene.elements[0].position - start)
        if action == "align":
            return np.array(scene.elements[0].axis) - desired
        exit_point, outgoing = _outgoing(scene, port)
        return outgoing - _unit(target - exit_point)

    solved = _solve(residual, starts, low, high)
    return changes(solved), _outgoing(build(solved), port) if action == "aim" else None


def _from_selected_ray(scene, result, index, request, start, direction):
    """Match the actual entrance, even when split branches share a launch ID."""
    links = result.segment_links
    while result.seg_bounce[index] > request["bounce"]:
        parent = links["parent"][index]
        if parent < 0:
            return False
        index = np.searchsorted(links["id"], parent)
        surface = result.seg_surface[index]
        if surface < 0 or scene.traced_surfaces[surface].element != request["name"]:
            return False
    return (np.linalg.norm(result.seg_start[index] - start) < 1e-6
            and np.linalg.norm(_unit(result.seg_end[index] - start) - direction) < 1e-6)


def align(doc: _SceneDoc, request: dict, version: str | None) -> dict:
    """Solve a selected drawn ray without modifying the scene, undo history or optical goals."""
    with doc.lock:
        doc._check_disk(doc.path, version)
        original = doc.original
    draft, moved = _mount_draft(original, {"op": "save", "entries": request.get("entries", [])}, allow_empty=True)
    data = load_yaml(_resolve_auto_mounts(draft, moved)[0] if moved else draft)
    prior = (trace(_build_scene(data, doc.rays, doc.allow_large), wave=False)
             if moved or request.get("entries") else doc.traced_at(version=version).res)
    if request.get("target_name") is not None:
        saved = _build_scene(data, doc.rays, doc.allow_large)
        target = next((e for e in saved.elements if e.name == request["target_name"]), None)
        if target is None or target.name == request.get("name"):
            raise SceneError("Choose another component as the target.")
        request = {**request, "target": list(target.position)}
    start, direction, wavelength = _path(prior, request)
    changes, outgoing = _calculate(data, request, start, direction, wavelength)
    # Reproduce Save's automatic mount selection for the proposed draft.
    # A different carrier can obstruct a path that was clear before the move.
    proposed = patch_scene(draft, {"group": "elements", "name": request["name"], "changes": changes})
    data = load_yaml(_resolve_auto_mounts(proposed, moved | {request["name"]})[0])
    scene = _build_scene(data, doc.rays, doc.allow_large)
    result = trace(scene, wave=False, record_paths=outgoing is not None)
    message = "Draft pose updated. Check the retraced beam and clearances."
    if outgoing is not None:
        origin, travel = outgoing
        goal = np.asarray(request["target"])
        distance = (goal - origin) @ travel
        error = np.linalg.norm(goal - origin - distance * travel)
        if distance <= 0 or error > .001:
            raise SceneError("No forward path reaches the target within 1 µm.")
        for j in np.flatnonzero((result.seg_ray == request["ray"]) & (result.seg_power > 0)):
            if result.seg_bounce[j] <= request["bounce"] or np.linalg.norm(result.seg_start[j] - origin) > 1e-6:
                continue
            if not _from_selected_ray(scene, result, j, request, start, direction):
                continue
            vector = result.seg_end[j] - origin
            if np.linalg.norm(_unit(vector) - travel) > 1e-6:
                continue
            k = result.seg_surface[j]
            if np.linalg.norm(vector) + .001 < distance and k != -1 and not (
                    k >= 0 and scene.traced_surfaces[k].element == request.get("target_name")):
                continue
            message = "Selected geometric ray aimed within 1 µm of the target. Check the full beam and clearances."
            break
        else:
            raise SceneError("The full bench blocks or changes this path before the target. Check the intervening optics.")
    with doc.lock:
        doc._check_disk(doc.path, version)
    return {"changes": changes, "message": message}
