"""Suggest catalog mount stacks for an optical bench without tracing or moving its optics.

The height screening follows optics_lab's automatic support selection. Final checks
use the same stack placement and primitive geometry as the OptoMech mechanical report.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from typing import TYPE_CHECKING

from ..parts import catalog
from ..parts.interfaces import adapter_threads, carrier_thread, post_thread, support_error
from . import build, objectives
from .primitives import off_table, optic_envelope, primitive_collisions, prism_footprint
from .shapes import _corners, upright
from .stacks import (
    MOUNT_KEYS,
    _check_optic_mount,
    _height_range,
    _self_mounting,
    cell_lens,
    clamp_extent,
    retention_warning,
)

if TYPE_CHECKING:
    from ..scene import Element, Scene


_ADJUSTMENT_MARGIN_MM = 0.1
_ALTERNATIVES = 3
_UNKNOWN_THREAD = "Verify the post-to-carrier thread and attachment hardware."


@dataclass
class _Candidate:
    mount: dict[str, str]
    height_range: tuple[float, float]
    warnings: list[str]
    rank: tuple


def _choose_board(scene: Scene, vendor: str) -> dict | None:
    # Leave room for support footprints around the optics and any laser housing.
    footprints = [(e.position[0], e.position[1]) for e in scene.elements if e.type != "monitor"]
    footprints.extend(s.position[:2] for s in scene.sources)
    shapes = build(scene)["shapes"] + [optic_envelope(e) for e in scene.elements if e.type != "monitor"]
    footprints.extend(point for s in shapes if s is not None and s.role != "obstacle" for point in _corners(upright(s)))
    if not footprints:
        return None
    xs, ys = zip(*footprints)
    span = (max(xs) - min(xs) + 100, max(ys) - min(ys) + 100)
    boards = sorted(catalog.list_parts("breadboard", vendor), key=lambda b: (
        math.prod(b["mechanical"]["size"]), b["part_number"]))
    for board in boards:
        size = board["mechanical"]["size"]
        if all(a <= b for a, b in zip(span, size)):
            corner = [(min(xs) + max(xs) - size[0]) / 2, (min(ys) + max(ys) - size[1]) / 2]
            return {"part": board["part_number"], "corner": corner}
    return None


def _role_options(role: str, parts: dict[str, list[dict]], locks: dict[str, str | None],
                  *, omit: bool = False) -> list[dict | None]:
    from ..scene import SceneError

    options = parts[role]
    if role not in locks:
        return [*options, None] if omit else list(options)
    number = locks[role]
    if number is None and omit:
        return [None]
    for rec in options:
        if rec["part_number"].casefold() == (number or "").casefold():
            return [rec]
    raise SceneError(f"Locked {role.replace('_', ' ')} {number!r} is unavailable for this bench.")


def _height_and_preference(el: Element, carrier: dict) -> tuple[float, bool]:
    m = carrier["mechanical"]
    adjust = m.get("adjust_range_deg", 0.0)
    if m.get("style") == "clamp":
        _, up = clamp_extent(el, carrier["part_number"], m, f"element '{el.name}'")
        return float(m["base_height"] + up / 2), True
    if el.type == "prism" and m.get("style") == "platform":
        _, lowest = prism_footprint(el)
        return float(m["height"] + el.position[2] - lowest), True
    preferred = (adjust > 0) if el.type == "mirror" else not adjust
    if el.type == "lens" and "seat_depth" in m:
        preferred = False
    return float(m["axis_height"]), preferred


def _thread_options(carrier: dict, post: dict, adapters: list[dict | None]) -> list[tuple[dict | None, list[str]]]:
    """Use the thread interfaces identified by the catalog, flagging incomplete attachment data."""
    attach, stud = carrier_thread(carrier), post_thread(post)
    options = []
    for rec in adapters:
        if attach is None or stud is None:
            # An explicit adapter may need review. Automatic selection will never guess one.
            if rec is None or None not in adapters:
                options.append((rec, [_UNKNOWN_THREAD]))
            continue
        top, bottom = attach, stud
        if rec is None and top == bottom:
            options.append((None, []))
        if rec is not None and adapter_threads(rec) == (bottom, top):
            options.append((rec, ["Verify adapter length, available thread depth and fastener engagement."]))
    return options


def _candidates(el: Element, options: dict[str, list[dict]], locks: dict[str, str | None],
                reuse: Counter[str], board: dict, preferred_vendor: str) -> tuple[list[_Candidate], str | None]:
    from ..scene import SceneError

    # Settings refer to the installed carrier's travel, pivot and seat.
    # Swapping that part can invalidate a setting or shift the optical pose.
    if el.adjustment and el.mount:
        current = el.mount.get("optic_mount")
        if (locks.get("optic_mount", current) or "").casefold() != (current or "").casefold():
            return [], f"Reset the mount adjustments on '{el.name}' before changing its carrier."
        locks = {**locks, "optic_mount": current}
    carriers = _role_options("optic_mount", options, locks, omit=True)
    posts = _role_options("post", options, locks)
    holders = _role_options("post_holder", options, locks)
    bases = _role_options("base", options, locks, omit=True)
    adapters = _role_options("adapter", options, locks, omit=True)
    # Vertical carriage travel changes the beam height independently of the post.
    z = el.position[2] - el.adjustment.get("y_mm", 0.)
    tilt = math.degrees(math.asin(min(1.0, abs(el.axis[2]))))
    reachable: list[_Candidate] = []
    carrier_errors: list[str] = []
    nearest: tuple[float, float, float] | None = None
    interfaces = False
    issue = None
    cell = cell_lens(el)
    if cell:
        assert el.part is not None
        geometry = catalog.load_part(el.part)["mechanical"].get("cell", {})
        if not geometry or abs(geometry["step_major"] - geometry["thread_diameter"]) > .001:
            return [], "Verify the cell major diameter against the supplier drawing before selecting its carrier."
    role = "cell_adapter" if cell else "objective_adapter"
    sleeves = (_role_options(role, options, locks, omit=cell) if cell or objectives.is_objective(el) else [None])
    for rec, sleeve in product(carriers, sleeves):
        if rec is None:
            if not _self_mounting(el):
                continue
            assert el.part is not None
            carrier = catalog.load_part(el.part)
        else:
            carrier = rec
        m = carrier["mechanical"]
        try:
            if rec is not None:
                trial = replace(el, mount={role: sleeve["part_number"]} if sleeve else {})
                _check_optic_mount(trial, carrier["part_number"], m, f"element '{el.name}'")
        except SceneError as exc:
            carrier_errors.append(str(exc))
            continue
        if tilt > float(m.get("adjust_range_deg", 0.0)) + 1e-6:
            carrier_errors.append(f"{carrier['part_number']} cannot hold the {tilt:g}° tilt.")
            continue
        axis_height, preferred = _height_and_preference(el, carrier)
        carrier_warnings = []
        opening = m.get("clear_aperture")
        if cell:
            from .cells import fit

            opening = fit(trial, m)["clear_aperture_mm"]
            carrier_warnings.append("Remove the carrier retaining ring and check thread engagement.")
        if el.type == "lens" and opening and el.clear_aperture and opening < el.clear_aperture:
            carrier_warnings.append(f"{carrier['part_number']} limits the {el.clear_aperture:g} mm lens aperture "
                                    f"to {opening:g} mm. Check beam clearance.")
        retention = retention_warning(el, m)
        if not retention and el.type == "lens" and "seat_depth" in m and "ring_thickness" not in m:
            carrier_warnings.append("Verify the set screw contacts the lens rim and retains it concentrically.")
        if "#8 (M4) counterbore" in carrier["description"]:
            carrier_warnings.append("Verify the through screw and remove the post stud for the counterbore.")
        for post in posts:
            assert post is not None
            threads = _thread_options(carrier, post, adapters)
            for holder, base in product(holders, bases):
                assert holder is not None
                if base is None and el.base_deg is not None:
                    continue
                h, p = holder["mechanical"], post["mechanical"]
                bore = h.get("bore_diameter")
                if not threads:
                    issue = "No compatible post-to-carrier thread or adapter."
                    continue
                mismatch = support_error(post, holder, base, board)
                if mismatch:
                    issue = mismatch
                    continue
                interfaces = True
                thickness = base["mechanical"]["thickness"] if base is not None else 0.0
                lo, hi = _height_range(0.0, thickness, h, p, axis_height)
                if lo > hi:
                    continue
                margin = min(z - lo, hi - z)
                if margin < -1e-6:
                    closest = (-margin, lo, hi)
                    nearest = closest if nearest is None else min(nearest, closest)
                    continue
                for adapter, thread_warnings in threads:
                    pieces = zip(MOUNT_KEYS, (rec, post, holder, base, adapter, None if cell else sleeve,
                                             sleeve if cell else None), strict=True)
                    records = {role: part for role, part in pieces if part is not None}
                    mount = {role: part["part_number"] for role, part in records.items()}
                    warnings = thread_warnings + carrier_warnings
                    if bore is None and "post_diameter" not in h:
                        warnings.append("Verify the holder bore fits the post.")
                    if margin < _ADJUSTMENT_MARGIN_MM:
                        warnings.append("The post is within 0.1 mm of an adjustment limit.")
                    prices: list[float | None] = [
                        (part.get("commercial") or {}).get("price_usd") for part in records.values()]
                    # An unknown price is not reported or compared as a free part.
                    cost = math.inf if None in prices else sum(price for price in prices if price is not None)
                    keep = mount == el.mount and margin >= _ADJUSTMENT_MARGIN_MM
                    keep_carrier = bool(el.mount) and mount.get("optic_mount") == (el.mount or {}).get("optic_mount")
                    other = sum(r["vendor"].casefold() != preferred_vendor.casefold() for r in records.values())
                    rank = (not keep, bool(retention), _UNKNOWN_THREAD in warnings, margin < _ADJUSTMENT_MARGIN_MM,
                            not keep_carrier, bool(cell and sleeve), not preferred, other, -round(margin, 5),
                            -sum(bool(reuse[pn]) for pn in mount.values()), cost, tuple(sorted(mount.items())))
                    reachable.append(_Candidate(mount, (lo, hi), warnings, rank))
    if reachable:
        return sorted(reachable, key=lambda c: c.rank), None
    if nearest is not None:
        return [], f"No compatible stack reaches {z:g} mm. The nearest range is {nearest[1]:g} to {nearest[2]:g} mm."
    if not interfaces and issue:
        return [], issue
    if not interfaces and carrier_errors and "optic_mount" in locks:
        return [], carrier_errors[0]
    if carrier_errors and all("tilt" in why for why in carrier_errors):
        return [], carrier_errors[0]
    return [], "No compatible catalog support stack was found. Review the optic, mounting interface and part locks."


def _scene_with_mounts(scene: Scene, table: dict, mounts: dict[str, dict[str, str]]) -> Scene:
    return replace(scene, table=table, nominal=None, elements=[
        replace(el, mount=mounts[el.name]) if el.name in mounts else el for el in scene.elements])


def _without_invalid_carriers(scene: Scene, names: set[str]) -> Scene:
    """A draft pose can invalidate a clamp before automatic support selection runs."""
    from ..scene import SceneError

    elements = []
    for el in scene.elements:
        number = (el.mount or {}).get("optic_mount")
        if number and el.name in names:
            try:
                _check_optic_mount(el, number, catalog.load_part(number)["mechanical"], f"element '{el.name}'")
            except SceneError:
                el = replace(el, mount=None)
        elements.append(el)
    return replace(scene, elements=elements, nominal=None)


def installed_scene(scene: Scene, plan: dict) -> Scene:
    """Return a copy with the chosen catalog hardware installed for inspection."""
    mounts = {item["name"]: item["mount"] for item in plan["items"] if item["mount"] is not None}
    checked = _without_invalid_carriers(scene, {item["name"] for item in plan["items"]})
    return _scene_with_mounts(checked, plan["table"], mounts) if mounts else checked


def _assess(scene: Scene, names: set[str], prior_collisions: set[str]) -> tuple[dict, list[str]]:
    built = build(scene)
    affected = {name: built["assemblies"][name] for name in names}
    errors = []
    for name, assembly in affected.items():
        why = [d for d in built["diagnostics"] if repr(name) in d]
        if assembly["bolt_hole_mm"] is None or not assembly["reachable"]:
            errors.extend(why or [f"'{name}' has no reachable breadboard attachment."])
        # _placement may return its least obstructed hole, even when none is clear.
        errors.extend(d for d in why if "base slot keeps the base clear" in d or "reaches past the edge" in d or
                      "reaches into" in d)
    for contention in built["hole_contentions"]:
        if names.intersection(contention["elements"]):
            errors.append(f"A table hole is shared by {', '.join(contention['elements'])}.")
    errors.extend(f"Part of '{name}' extends off the breadboard." for name in off_table(scene, built) if name in names)
    if not errors:
        errors.extend(c["message"] for c in primitive_collisions(scene, built)["collisions"]
                      if c["message"] not in prior_collisions)
    return built, list(dict.fromkeys(errors))


def _verified(scene: Scene, table: dict, name: str, candidates: list[_Candidate], mounts: dict,
              prior: set[str], *, limit: int = _ALTERNATIVES + 1) -> tuple[list[dict], str | None]:
    found: list[dict] = []
    error = None
    blocked: set[tuple] = set()
    for choice in candidates:
        # With the same diameter a reachable post length changes only how much
        # sits inside its holder. Adapters inside the tap have no collision body.
        mount = choice.mount
        post = catalog.load_part(mount["post"])["mechanical"]
        footprint = (mount.get("optic_mount"), mount.get("base"), mount["post_holder"], post["diameter"])
        if footprint in blocked:
            continue
        trial = _scene_with_mounts(scene, table, {**mounts, name: choice.mount})
        built, issues = _assess(trial, set(mounts) | {name}, prior)
        if issues:
            if error is None:
                error = issues[0]
            blocked.add(footprint)
            continue
        warnings = choice.warnings + [d for d in built["diagnostics"] if repr(name) in d]
        found.append({"mount": choice.mount, "height_range_mm": list(choice.height_range),
                      "assembly": built["assemblies"][name], "warnings": warnings})
        if len(found) == limit:
            break
    return found, error


def _recover_shared_layout(scene: Scene, table: dict, candidates: dict[str, list[_Candidate]],
                           items: dict[str, dict], mounts: dict[str, dict[str, str]], prior: set[str]) -> None:
    """Try swapping one earlier choice when several stacks compete for the same space."""
    for name in sorted(candidates.keys() - mounts.keys()):
        found = False
        for peer in list(mounts):
            for alt in items[peer]["alternatives"]:
                trial_mounts = {**mounts, peer: alt["mount"]}
                choices, _ = _verified(scene, table, name, candidates[name], trial_mounts, prior, limit=1)
                if choices:
                    mounts[peer], mounts[name] = alt["mount"], choices[0]["mount"]
                    items[name].pop("error", None)
                    found = True
                    break
            if found:
                break


def _validate_request(names: list[str] | None, locks: dict[str, dict[str, str | None]] | None,
                      vendor: str | None, table: dict | None) -> None:
    from ..scene import SceneError

    if names is not None and (not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names)):
        raise SceneError("Mount suggestions require a list of element names.")
    if vendor is not None and (not isinstance(vendor, str) or vendor.casefold() not in {
            known.casefold() for known in catalog.vendors()}):
        raise SceneError("Choose a vendor from the catalog for mount suggestions.")
    if table is not None:
        if (not isinstance(table, dict) or table.keys() - {"part", "corner"} or
                not isinstance(table.get("part"), str) or not table["part"].strip()):
            raise SceneError("Give a breadboard part and optional corner for mount suggestions.")
        corner = table.get("corner", (0, 0))
        try:
            valid_corner = isinstance(corner, (tuple, list)) and len(corner) == 2 and all(
                type(v) in (float, int) and math.isfinite(v) for v in corner)
        except OverflowError:
            valid_corner = False
        if not valid_corner:
            raise SceneError("The breadboard corner must contain two finite coordinates.")
        try:
            catalog.load_part(table["part"], "breadboard")
        except catalog.CatalogError as exc:
            raise SceneError(str(exc)) from exc
    if locks is not None and (not isinstance(locks, dict) or any(
            not isinstance(name, str) or not name.strip() or not isinstance(roles, dict)
            or roles.keys() - MOUNT_KEYS.keys()
            or any(number is not None and (not isinstance(number, str) or not number.strip()) for number in roles.values())
            for name, roles in locks.items())):
        raise SceneError("Mount locks must map element names to mount roles and catalog part numbers or null.")


def suggest_mounts(scene: Scene, names: list[str] | None = None, *,
                   locks: dict[str, dict[str, str | None]] | None = None,
                   vendor: str | None = None, table: dict | None = None) -> dict:
    """Rank mechanically viable mount stacks. Explicit names allow replacing existing stacks.

    Pass a null value for an optional role to lock its omission. Untouched, mounted
    optics stay on the bench while suggestions are checked. Resolved hardware is
    proposed without changing the input scene.
    """
    from ..scene import SceneError

    _validate_request(names, locks, vendor, table)
    by_name = {el.name: el for el in scene.elements}
    if locks and locks.keys() - by_name.keys():
        raise SceneError(f"Unknown element in mount locks: {', '.join(sorted(locks.keys() - by_name.keys()))}.")
    caged = {name for members in scene.cages.values() for name in members}
    names = list(dict.fromkeys(names)) if names is not None else [
        el.name for el in scene.elements if el.mount is None and el.type != "monitor" and el.name not in caged]
    table = scene.table if scene.table is not None else table
    if table is not None:
        board_vendor = catalog.load_part(table["part"], "breadboard")["vendor"]
        if vendor and (vendor.casefold() == "generic") != (board_vendor == "Generic"):
            raise SceneError("Keep generated and commercial hardware separate.")
        vendor = vendor or board_vendor
    if vendor is None:
        optic_parts = [by_name[n].part for n in names if n in by_name]
        vendor = next((catalog.load_part(part)["vendor"] for part in optic_parts if part is not None), "Thorlabs")
    assert vendor is not None
    table = _choose_board(scene, vendor) if table is None and names else table
    synthetic = vendor.casefold() == "generic"
    if table is None and names and not synthetic and vendor.casefold() != "thorlabs":
        table = _choose_board(scene, "Thorlabs")
    parts = {role: [r for r in catalog.list_parts(kind) if bool(r["source"].get("synthetic")) == synthetic]
             for role, kind in MOUNT_KEYS.items()}
    reuse = Counter(pn for el in scene.elements for pn in (el.mount or {}).values())
    items: dict[str, dict] = {}
    candidates: dict[str, list[_Candidate]] = {}
    for name in names:
        el = by_name.get(name)
        item: dict = {"name": name, "mount": None, "height_range_mm": None, "warnings": [], "alternatives": []}
        items[name] = item
        if el is None or el.type == "monitor" or name in caged:
            item["error"] = f"'{name}' cannot use an individual mount. Choose a physical element outside a cage."
        elif el.part and catalog.is_synthetic(el.part) != synthetic:
            item["error"] = f"{el.part} is from a different vendor than the {vendor} hardware."
        elif table is None:
            item["error"] = f"No {vendor} breadboard fits the bench with room for hardware."
        else:
            saved_locks = {role: (el.mount or {}).get(role) for role in getattr(el, "mount_locks", None) or ()}
            try:
                options, error = _candidates(el, parts, (locks or {}).get(name, saved_locks), reuse,
                                             catalog.load_part(table["part"]), vendor)
            except SceneError as exc:
                options, error = [], str(exc)
            if error is not None:
                item["error"] = error
            if options:
                candidates[name] = options
    warnings = ["Clearance checks use primitive bodies. Verify final fits with solid models and vendor specifications."]
    if vendor.casefold() == "generic":
        warnings.append("Generic parts are simulated and cannot be ordered.")
    if not candidates or table is None:
        return {"table": table, "items": list(items.values()), "warnings": warnings}
    scene = _without_invalid_carriers(scene, set(candidates))
    # Existing optic-to-optic intersections are common in designs with ideal
    # surfaces. Existing collisions of a stack under consideration still need
    # to be corrected before that stack can be recommended.
    prior = {c["message"] for c in primitive_collisions(scene)["collisions"]
             if all(side["element"] not in candidates or side["role"] == "optic" for side in (c["a"], c["b"]))}
    mounts: dict[str, dict[str, str]] = {}
    for name in sorted(candidates, key=lambda key: (len(candidates[key]), key)):
        choices, error = _verified(scene, table, name, candidates[name], mounts, prior)
        if choices:
            best, *alternatives = choices
            mounts[name] = best["mount"]
            items[name].update(best, alternatives=alternatives)
        else:
            items[name]["error"] = error or "No reachable attachment was found."
    if len(mounts) < len(candidates):
        _recover_shared_layout(scene, table, candidates, items, mounts, prior)
    # Recheck alternatives against the final shared layout and report the actual final bolt positions.
    for name in mounts:
        chosen = mounts[name]
        peers = {key: mount for key, mount in mounts.items() if key != name}
        ranked = sorted(candidates[name], key=lambda choice: choice.mount != chosen)
        choices, _ = _verified(scene, table, name, ranked, peers, prior)
        if not choices:
            # The adopted plan was checked jointly above. This guards against
            # a catalog or geometry change during recommendation generation.
            raise SceneError("The mount recommendations changed during the fit check. Try again.")
        best, *alternatives = choices
        items[name].update(best, alternatives=alternatives)
    return {"table": table, "items": list(items.values()), "warnings": warnings}
