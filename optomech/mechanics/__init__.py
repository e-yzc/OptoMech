"""Optomechanics: breadboard, mount stacks, reachability, collisions and the parts list.

A mounted element is a stack on the table: (base) -> post holder -> post -> optic mount.
The post slides in the holder, which is what sets the beam height. Hardware is modelled
as boxes for collision checks; this is coarse on purpose until STEP bodies are imported.

The stack is vertical and the table top is z = 0. An element axis may tilt out of the table
plane only as far as its mount's `adjust_range_deg`; turning about the post is free. A kinematic
mount (one with `adjust_range_deg` and `front_plate_thickness`) holding a tilted optic is two
boxes: the back plate stays upright on the post, the front plate turns with the optic about its
centre. A post adjustment raises or turns the carrier on its installed support. On a
translation mount only the carriage (plus the guide on an XYZ slide) follows stage travel.

The package is split by responsibility; this module is its entry point and re-exports every name of the parts:
- `shapes`: `Shape`, the table's holes, and the geometry of boxes (overlap, segment hits, penetration depth);
- `stacks`: mount entries checked against the catalog, post reach, mount offsets, clamp holders, kinematic plates,
  laser boxes;
- `placement`: the hole and direction of each mounting base (`_placement`);
- `articulation`: the installed reference and motion of individual mounted bodies;
- `primitives`: the primitive collision check, optic envelopes, off-table bodies, blocked chief rays;
- here: `build` (every stack resolved), `blockers`, the placement cache (`_place_bases`) and the parts list.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from .._native import native
from ..geometry import Frame
from ..parts import catalog
from . import cells, objectives
from .articulation import installed, moving_body
from .placement import _angle_deg as _angle_deg
from .placement import _base_shape as _base_shape
from .placement import _overrun as _overrun
from .placement import _placement as _placement
from .placement import _post_axis as _post_axis
from .primitives import _MIRROR_THICKNESS as _MIRROR_THICKNESS
from .primitives import _THIN as _THIN
from .primitives import CENTRED as CENTRED
from .primitives import HOUSED as HOUSED
from .primitives import MATED as MATED
from .primitives import PLATES as PLATES
from .primitives import POLARIZATION_BODIES as POLARIZATION_BODIES
from .primitives import _checked as _checked
from .primitives import _keepout_shapes as _keepout_shapes
from .primitives import blocked_chief_rays as blocked_chief_rays
from .primitives import body_depth as body_depth
from .primitives import off_table as off_table
from .primitives import optic_envelope as optic_envelope
from .primitives import optic_thickness as optic_thickness
from .primitives import primitive_bodies as primitive_bodies
from .primitives import primitive_collisions as primitive_collisions
from .primitives import prism_footprint as prism_footprint
from .primitives import reflecting_plate as reflecting_plate
from .primitives import table_slab as table_slab
from .shapes import _ROLE_WORDS as _ROLE_WORDS
from .shapes import _TOL as _TOL
from .shapes import TOUCH_MM as TOUCH_MM
from .shapes import ConvexShape as ConvexShape
from .shapes import PartRef as PartRef
from .shapes import PlacedShape as PlacedShape
from .shapes import Shape as Shape
from .shapes import _collide as _collide
from .shapes import _corners as _corners
from .shapes import _holes as _holes
from .shapes import _segment_hits as _segment_hits
from .shapes import box_from_frame as box_from_frame
from .shapes import convex_blocker as convex_blocker
from .shapes import describe as describe
from .shapes import frame as frame
from .shapes import instance as instance
from .shapes import number_instances as number_instances
from .shapes import penetration as penetration
from .shapes import rear_box as rear_box
from .shapes import table_geometry as table_geometry
from .shapes import upright as upright
from .stacks import _REQUIRED_MOUNT_KEYS as _REQUIRED_MOUNT_KEYS
from .stacks import HELD_FLAT as HELD_FLAT
from .stacks import MIN_ENGAGEMENT_MM as MIN_ENGAGEMENT_MM
from .stacks import MOUNT_KEYS as MOUNT_KEYS
from .stacks import _alternatives as _alternatives
from .stacks import _check_fit as _check_fit
from .stacks import _clamp_shapes as _clamp_shapes
from .stacks import _height_range as _height_range
from .stacks import _kinematic_plates as _kinematic_plates
from .stacks import _laser_boxes as _laser_boxes
from .stacks import _mount_offsets as _mount_offsets
from .stacks import _self_mounting as _self_mounting
from .stacks import clamp_extent as clamp_extent
from .stacks import contact_thickness
from .stacks import cube_side as cube_side
from .stacks import held_thickness as held_thickness
from .stacks import holders as holders
from .stacks import lens_contacts as lens_contacts
from .stacks import placeholder as placeholder
from .stacks import placeholder_holder as placeholder_holder
from .stacks import retention_warning as retention_warning
from .stacks import validate as validate


def blockers(scene) -> list[Shape]:
    """Everything that stops a traced ray: the hardware shapes and the breadboard.
    A thread adapter is left out because it sits inside the part it joins."""
    if scene.trace_blockers is not None:
        return scene.trace_blockers
    reference = getattr(scene, "hardware_reference", None)
    built = build(reference if reference is not None and not scene.extra_blockers else scene)
    out = [s for s in built["shapes"] if s.role != "adapter"]
    out.extend(_mirror_backing(el) for el in scene.elements if el.footprint is not None)
    slab = table_slab(built)
    if slab is not None:
        out.append(slab)
    return out


def _mirror_backing(el) -> PlacedShape:
    face = el.surfaces[0]
    return rear_box(el.name, Frame.from_surface(face), el.footprint, optic_thickness(el, _MIRROR_THICKNESS), role="optic",
                    front_surface=face.name)


# Placements of the bases (`_place_bases`) by their inputs, most recently used last: the optimizer and the tolerance
# analysis build the same stacks again and again. Bounded; emptied when the catalog is loaded anew.
_PLACEMENTS: dict = {}
_PLACEMENTS_MAX = 4096
_placements_catalog: tuple = ()


def _placement_key(scene, table: dict, fixed: list[Shape]):
    """Everything a placement depends on besides the catalog: each mounted element's name, part, mount stack,
    position, axis and `base_deg`, the table, and the fixed shapes. None where something is not hashable."""
    els = tuple((el.name, el.part, tuple(sorted(el.mount.items())), _post_axis(el), tuple(el.axis), el.base_deg)
                for el in scene.elements if el.mount is not None)
    key = (els, tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in table.items())),
           tuple(tuple(s.__dict__.values()) for s in fixed))
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _place_bases(scene, table: dict, fixed: list[Shape], diagnostics: list[str]) -> dict:
    """The table hole and the direction of each mounting base, by element name: {name: (hole or None, radians)}.
    See `_placement`. The result is cached on its inputs (`_placement_key`), so a stack placed before is not judged
    again; a cached result is the uncached one, diagnostics included, and a copy of it."""
    global _placements_catalog
    stamp = (catalog._records(), catalog.load_part)
    if len(_placements_catalog) != 2 or any(a is not b for a, b in zip(stamp, _placements_catalog)):
        _PLACEMENTS.clear()
        _placements_catalog = stamp
    key = _placement_key(scene, table, fixed)
    hit = _PLACEMENTS.pop(key, None) if key is not None else None
    if hit is None:
        said: list[str] = []
        hit = (_placement(scene, table, fixed, said), said)
    if key is not None:
        _PLACEMENTS[key] = hit  # last: the most recently used
        while len(_PLACEMENTS) > _PLACEMENTS_MAX:
            del _PLACEMENTS[next(iter(_PLACEMENTS))]
    out, said = hit
    diagnostics += said
    return {name: (None if hole is None else list(hole), direction) for name, (hole, direction) in out.items()}


def build(scene, *, frozen_bases: dict | None = None, assembly_hardware: bool = False) -> dict:
    """Resolve mount stacks. Installed-build callers can supply frozen hole positions and directions."""
    if (reference := getattr(scene, "hardware_reference", None)) is not None:
        from .articulation import installation_report

        result = build(reference, frozen_bases=frozen_bases, assembly_hardware=assembly_hardware)
        # A support added to a trial must obstruct rays and appear in CAD
        # without moving any of the already installed bases.
        if scene.extra_blockers:
            result["shapes"].extend(replace(s) for s in scene.extra_blockers)
            number_instances(result["shapes"])
        installation_report(scene, reference, result["assemblies"])
        return result
    from ..scene.fiber_ports import hardware_scene

    scene = hardware_scene(scene)
    table = table_geometry(scene)
    out: dict[str, Any] = {"table": table, "assemblies": {}, "shapes": [], "rings": {}, "diagnostics": [],
           "unmounted": [el.name for el in scene.elements if el.mount is None and el.type != "monitor"],
           "hole_contentions": [], "stacks": {}}
    for o in getattr(scene, "obstacles", None) or []:
        if "convex" in o:
            out["shapes"].append(replace(o["convex"]))
        elif "axes" in o:
            out["shapes"].append(box_from_frame(o["name"], Frame(o["center"], o["axes"]), o["size"]))
        else:
            out["shapes"].append(Shape(o["name"], "obstacle", None, o["center"], o["size"], math.radians(o["yaw_deg"]),
                                      anchor=(o["center"][0], o["center"][1], o["center"][2] - o["size"][2] / 2)))
    out["shapes"].extend(replace(s) for s in scene.extra_blockers)
    for el in scene.elements:
        if el.type == "lens" and el.part and "lens_check" in catalog.load_part(el.part):
            lens = catalog.load_part(el.part)
            if cell := lens["mechanical"].get("cell"):
                from .cells import shapes as cell_shapes

                out["shapes"].extend(cell_shapes(el, cell))
                if (el.mount or {}).get("cell_adapter"):
                    out["shapes"].append(cells.adapter_shape(el, cell))
                if note := lens["source"].get("cell_review"):
                    out["diagnostics"].append(f"'{el.name}': {el.part} cell review: {note}.")
                continue
            if "published_bfl" in lens["source"]:
                out["diagnostics"].append(f"'{el.name}': {el.part} published BFL conflicts with EFL. "
                                          "Check focus using the traced prescription.")
            lens_warning = ("models glass only. The threaded cell, its clipping and its clearances are omitted."
                       if "cell_thread" in lens["mechanical"] else
                       "has no verified STEP geometry. Check rim dimensions and retention before assembly.")
            out["diagnostics"].append(f"'{el.name}': {el.part} {lens_warning}")
            if "geometry_from" in lens["source"]:
                out["diagnostics"].append(f"'{el.name}': prescription inferred from related SKUs. Check the target drawing.")
        if el.type == "ideal_lens" and el.part:
            out["diagnostics"].append(f"'{el.name}': ideal objective pupil. Position is the thin lens plane. "
                                      "Aberrations and internal barrel clipping are omitted.")
            if el.mount:
                out["shapes"].append(objectives.adapter_shape(el))
            for pn in [el.part, (el.mount or {}).get("objective_adapter"), (el.mount or {}).get("optic_mount")]:
                if pn and (note := catalog.load_part(pn)["mechanical"].get("fit_note")):
                    out["diagnostics"].append(f"'{el.name}': {note}")
        if el.fiber_port and el.fiber_port.cable:
            from .fiber import port_shapes

            out["shapes"].extend(port_shapes(el.name, el.fiber_port))
            cable = catalog.load_part(el.fiber_port.cable["part"])
            if note := cable["mechanical"].get("fit_note"):
                out["diagnostics"].append(f"'{el.name}': {note}")
    # A source's laser box is there with or without a table (its stand only with one).
    lasers: dict[str, list] = {"shapes": [], "diagnostics": []}
    _laser_boxes(scene, table, lasers)
    if table is None:  # mounts and cages need a table (scene validation), so nothing else is left out here
        out["shapes"] += lasers["shapes"]
        out["diagnostics"] += lasers["diagnostics"]
        number_instances(out["shapes"])
        return out
    z0 = table["top_z"]

    shapes: list[Shape] = out["shapes"]
    claimed: dict[tuple[float, float], list[str]] = {}  # each tapped hole and the elements bolted into it
    if scene.cages:
        from .cages import add_cages

        add_cages(scene, out, claimed, frozen_bases)
    # Placement belongs to the installation, not to the current optical
    # settings. Even a change in yaw alone can change which hole wins.
    installation = scene
    if any(getattr(el, "adjustment", None) for el in scene.elements):
        installation = replace(scene, elements=[installed(el) for el in scene.elements])
    bases = (_place_bases(installation, table, list(shapes) + lasers["shapes"], out["diagnostics"])
             if frozen_bases is None else frozen_bases)

    for el, actual in zip(installation.elements, scene.elements):
        if el.mount is None:
            continue
        first_body = len(shapes)
        adjustments = getattr(actual, "adjustment", None)
        if adjustments and (dz := adjustments.get("height_mm")):
            el = replace(el, position=(*el.position[:2], el.position[2] + dz))
        rec = {key: catalog.load_part(pn) for key, pn in el.mount.items()}
        post, holder = (rec[k]["mechanical"] for k in ("post", "post_holder"))
        vendors = {r["vendor"] for r in rec.values()} | {catalog.load_part(table["part"])["vendor"]}
        if el.part:
            vendors.add(catalog.load_part(el.part)["vendor"])
        if len(vendors) > 1:
            out["diagnostics"].append(f"'{el.name}': mixed hardware ({', '.join(sorted(vendors))}). "
                                      "Verify seating, threads and fastener engagement before assembly.")
        if "bore_diameter" in holder and post["diameter"] >= holder["bore_diameter"]:
            out["diagnostics"].append(f"'{el.name}': no positive nominal post clearance. "
                                      "Measure the bore and post before assembly.")
        # What the post screws into: the optic mount, the element's own body when it has a tap, or a placeholder
        # holder under a part that no mount of its vendor holds.
        held_by_placeholder = placeholder(el)
        if held_by_placeholder:
            mount_pn, role, mount = "", "placeholder", placeholder_holder(el)
        else:
            mount_pn, role = (el.mount["optic_mount"], "mount") if "optic_mount" in rec else (el.part, "camera")
            mount = catalog.load_part(mount_pn)["mechanical"]
        platform = mount.get("style") == "platform"
        clamp = mount.get("style") == "clamp"
        if clamp:  # the arms open to the optic, so the axis height follows from its outline
            across, up = clamp_extent(el, mount_pn, mount, f"element '{el.name}' mount")
            mount = {**mount, "axis_height": mount["base_height"] + up / 2}
        base = rec["base"]["mechanical"] if "base" in rec else None
        base_t = base["thickness"] if base else 0.0
        z_axis = el.position[2]
        body_off, post_off = _mount_offsets(el, mount)
        yaw, (x, y), (bx, by) = native.mount_pose(el.position, el.axis, body_off, post_off)
        socket = mount.get("cell_socket") if el.type == "lens" and el.part and "cell" in catalog.load_part(el.part)["mechanical"] else None
        if socket:
            if not el.lens_flipped:
                yaw = math.atan2(-el.axis[1], -el.axis[0])
            mount = dict(mount, clear_aperture=socket["aperture"])
        # A cube's faces, and so its platform, sit at 45 deg to the normal of the splitting plane.
        mount_yaw = yaw + math.pi / 4 if platform and el.type == "beamsplitter" else yaw
        if el.type == "prism" and platform:  # the prism stands on the table, which sits under the middle of its outline
            (x, y), lowest = prism_footprint(el)
            bx, by = x, y
            mount = {**mount, "axis_height": mount["height"] + z_axis - lowest}
        if clamp:
            clamp_parts, (x, y) = _clamp_shapes(el, mount_pn, mount, across, up, z_axis - mount["axis_height"])

        tilt = math.degrees(math.asin(min(1.0, abs(actual.axis[2]))))
        adjust = float(mount.get("adjust_range_deg", 0.0))
        if tilt > adjust + 1e-6:
            pn = mount_pn or "its placeholder holder"
            why = f"{pn} adjusts only +/-{adjust:g} deg" if adjust else f"{pn} is a fixed mount"
            fix = f"Keep the tilt within {adjust:g} deg or use another mount." if adjust else "Set the tilt to 0 or use a kinematic mount."
            out["diagnostics"].append(f"'{el.name}': its axis is tilted {tilt:.2f} deg out of the table plane, but {why}. {fix}")

        if warning := retention_warning(el, mount):
            out["diagnostics"].append(f"'{el.name}': {mount_pn}. {warning}")
        limit = mount.get("max_optic_thickness")
        if not socket and not objectives.is_objective(el) and "min_optic_thickness" in mount and contact_thickness(el) is None:
            out["diagnostics"].append(f"'{el.name}': verify at least {mount['min_optic_thickness']:g} mm "
                                      f"of material at the contact points of {mount_pn}.")
        if limit is not None and el.type in HELD_FLAT and held_thickness(el, mount) is None:
            fix = (f"Use a catalog part with a 'thickness' at most {limit:g} mm." if el.type in HOUSED else
                   f"Use a catalog part, or give '{el.name}' a 'thickness' (mm, its body along the axis), at most "
                   f"{limit:g} mm.")
            out["diagnostics"].append(
                f"'{el.name}': {mount_pn} takes optics up to {limit:g} mm thick, and the thickness of '{el.name}' is not "
                f"known, so its fit is not checked. {fix}")

        holder_top = z0 + base_t + holder["height"]
        mount_bottom = z_axis - mount["axis_height"]
        inserted = holder_top - (mount_bottom - post["length"])
        lo, hi = _height_range(z0, base_t, holder, post, mount["axis_height"])
        reachable = lo - 1e-6 <= z_axis <= hi + 1e-6
        alt: list[str] = []
        if not reachable:
            msg = (f"'{el.name}': beam height {z_axis:g} mm is out of reach for {el.mount['post_holder']} with "
                   f"{el.mount['post']} (range {lo:.1f} to {hi:.1f} mm).")
            alt = _alternatives(z_axis, z0, base_t, mount["axis_height"], rec)
            out["diagnostics"].append(msg + (f" These reach it: {'; '.join(alt)}." if alt else " No catalog combination reaches it.")
                                      + " The stack's own overlaps (post, holder, base, mount) follow from this.")
        # The numbers a blocked-ray line gives (blocked_advice): the top of each piece of the stack, the beam height,
        # the reach and what reaches it.
        out["stacks"][el.name] = {"top_mm": {"base": z0 + base_t, "post_holder": holder_top, "post": mount_bottom},
                                  "beam_height_mm": z_axis, "reachable": reachable, "range_mm": (lo, hi),
                                  "post_holder": el.mount["post_holder"], "post": el.mount["post"], "alternatives": alt}

        sx, sy = table["size"]
        if not (table["corner"][0] <= x <= table["corner"][0] + sx and table["corner"][1] <= y <= table["corner"][1] + sy):
            out["diagnostics"].append(f"'{el.name}': its post at [{x:.4g}, {y:.4g}] is off the table.")

        bolt = None
        if base is None and frozen_bases is not None:
            bolt, _ = frozen_bases[el.name]
        elif base is None:
            hx, hy = native.nearest_hole(table, (x, y))
            off = math.dist((hx, hy), (x, y))
            if off > _TOL:
                out["diagnostics"].append(
                    f"'{el.name}': its post holder is {off:.2f} mm from the nearest table hole at [{hx:g}, {hy:g}]. "
                    f"Move '{el.name}' by [{hx - x:.4g}, {hy - y:.4g}] mm in x and y to put it there, or add a base.")
            else:
                bolt = [hx, hy]
        else:
            bolt, direction = bases[el.name]
            shapes.append(_base_shape(el.name, el.mount["base"], base, x, y, z0, direction))
        if bolt is not None:
            claimed.setdefault(tuple(bolt), []).append(el.name)

        sleeve, stem = native.support_bodies((x, y), z0 + base_t, yaw, mount_bottom, holder["diameter"],
                                             holder["height"], post["diameter"], post["length"])
        shapes.append(Shape(el.name, "post_holder", el.mount["post_holder"], *sleeve))
        shapes.append(Shape(el.name, "post", el.mount["post"], *stem))
        if "adapter" in rec:  # a threaded sleeve inside the tap; it adds no height
            a = rec["adapter"]["mechanical"]
            shapes.append(Shape(el.name, "adapter", el.mount["adapter"], (x, y, mount_bottom + a["length"] / 2),
                                (a.get("diameter", 6.0), a.get("diameter", 6.0), a["length"]), 0.0, round=True,
                                anchor=(x, y, mount_bottom)))
        if clamp:
            shapes += clamp_parts
        elif held_by_placeholder:  # a plain block under the body: not a part
            shapes.append(Shape(el.name, role, None, (bx, by, mount_bottom + mount["height"] / 2),
                                (mount["thickness"], mount["width"], mount["height"]), mount["yaw"],
                                anchor=(x, y, mount_bottom)))
            along, across, up = mount["body_mm"]
            out["diagnostics"].append(
                f"'{el.name}': no {catalog.load_part(el.part)['vendor']} mount holds {el.part} (its body is {along:g} mm "
                f"along the beam, {across:g} mm across and {up:g} mm tall), so it stands on a placeholder holder, a "
                f"{mount['height']:g} mm block under it that is not a catalog part. Choose a holder for it; the parts "
                "list names it under not_in_catalog.")
        else:
            geometry = native.mount_body((mount["thickness"], mount["width"], mount.get("height", 0.)),
                                         mount["axis_height"], mount.get("clear_aperture", mount.get("optic_diameter", 0.)),
                                         role == "camera", platform, el.position, (bx, by), mount_yaw, body_off)
            whole = Shape(el.name, role, mount_pn, *geometry)
            if platform or role == "camera":
                shapes.append(whole)
            else:
                body_h = whole.size[2]
                pitch = math.asin(max(-1.0, min(1.0, actual.axis[2] / math.sqrt(sum(a * a for a in actual.axis)))))
                if "xy_travel" in mount:
                    from .xy import bodies as xy_bodies

                    shapes += xy_bodies(whole, mount)
                elif rail := mount.get("axial_travel"):
                    # The slide supports the full ring footprint even at either end stop.
                    h = rail["rail_height_mm"]
                    shapes.append(Shape(el.name, "axial_rail", mount_pn, (bx, by, mount_bottom + h/2),
                                        (whole.size[0] + 2*rail["axial_mm"], whole.size[1], h), yaw))
                    shapes.append(Shape(el.name, "axial_carriage", mount_pn, (bx, by, mount_bottom + (body_h+h)/2),
                                        (*whole.size[:2], body_h-h), yaw, anchor=whole.anchor, bore_radius=whole.bore_radius))
                elif adjust and "front_plate_thickness" in mount and (assembly_hardware or adjustments or abs(pitch) > 1e-12):
                    clearance = mount.get("gimbal_clearance_mm", 0.) if assembly_hardware else 0.
                    shapes += _kinematic_plates(whole, mount["front_plate_thickness"], pitch, el.position, clearance)
                else:
                    shapes.append(whole)
                out["rings"][el.name] = {"inner_radius": mount["optic_diameter"] / 2, "outer_radius": mount["width"] / 2,
                                         "thickness": mount["thickness"], "axis_height": mount["axis_height"],
                                         "style": "plate" if "seat_depth" in mount else "ring", "offset": body_off}
        out["assemblies"][el.name] = {
            **el.mount, "beam_height_mm": z_axis, "reachable": reachable,
            "post_inserted_mm": round(inserted, 3) if reachable else None,
            "height_range_mm": [round(lo, 2), round(hi, 2)], "bolt_hole_mm": bolt,
            "post_position_mm": [round(x, 3), round(y, 3)],
            "tilt_deg": round(tilt, 4), "adjust_range_deg": adjust,
        }
        if objectives.is_objective(el):
            out["assemblies"][el.name]["mount_offset_mm"] = body_off
            out["diagnostics"].append(f"'{el.name}': remove the retaining ring and verify both threaded seats.")
        if el.type == "detector" and el.part and catalog.load_part(el.part)["kind"] == "fiber_mount":
            out["assemblies"][el.name]["mount_offset_mm"] = body_off
            out["diagnostics"].append(f"'{el.name}': remove the retaining ring for {el.part}. "
                                      "Verify thread engagement, connector key and fibre tip position.")
        if socket:
            seat = cells.fit(el, mount)
            out["assemblies"][el.name].update(mount_offset_mm=body_off, cell_fit=seat)
            out["diagnostics"].append(f"'{el.name}': remove only the carrier retaining ring. Check thread engagement "
                                      f"({seat['cell_turns']:g} nominal turns at the cell) and shoulder seating.")
            c = catalog.load_part(el.part)["mechanical"]["cell"]
            if abs(c["step_major"]-c["thread_diameter"]) > .001:
                out["diagnostics"].append(f"'{el.name}': STEP major diameter conflicts with the SM1 drawing. Verify before use.")
        elif el.type == "lens" and "shoulder_x" in mount:
            assembly = out["assemblies"][el.name]
            assembly["mount_offset_mm"] = body_off
            if "ring_thickness" in mount:
                _, rear = lens_contacts(el, mount)
                assembly["ring_face_x_mm"] = rear - body_off
        if base is not None:  # the way the base points from the post, as 'base_deg' takes it
            out["assemblies"][el.name]["base_deg"] = _angle_deg(bases[el.name][1])
        if adjustments:
            shapes[first_body:] = [moving_body(s, (x, y), actual) for s in shapes[first_body:]]
            out["assemblies"][el.name].update(adjustment=dict(adjustments), carrier_height_mm=z_axis,
                                              beam_height_mm=actual.position[2])
            out["stacks"][el.name]["beam_height_mm"] = actual.position[2]
        if held_by_placeholder:  # no part number: the size of the block and of the body it carries
            out["assemblies"][el.name]["placeholder_holder"] = {
                "block_mm": [round(mount["thickness"], 3), round(mount["width"], 3), mount["height"]],
                "body_mm": mount["body_mm"]}

    for hole, names in claimed.items():
        if len(names) > 1:
            out["hole_contentions"].append({"hole_mm": [hole[0], hole[1]], "elements": list(names)})
            out["diagnostics"].append(
                f"{' and '.join(repr(n) for n in names)} are bolted into the same table hole at [{hole[0]:g}, {hole[1]:g}]. "
                "Move one of them so it reaches another hole.")
    out["shapes"] += lasers["shapes"]
    out["diagnostics"] += lasers["diagnostics"]
    number_instances(out["shapes"])  # each body its own identity (shapes.instance): a cage's four rods are four

    return out  # collisions between these shapes are decided on solid bodies, in cad.scene_collisions


# ---------------------------------------------------------------- what follows from a stack out of reach

_STACK_ROLES = ("base", "post_holder", "post", "adapter", "mount", "cell_adapter", "objective_adapter", "camera", "placeholder", "optic")


def follows_from_reach(collision: dict, built: dict) -> bool:
    """Whether a collision is between the parts of one element's own stack (or one of them and the breadboard) where
    that stack cannot reach its beam height: the post through the base and the breadboard, the holder into the mount
    and the optic all follow from that one cause, which the reach note gives."""
    own = [s for s in (collision["a"], collision["b"]) if s["role"] != "table"]
    names = {s["element"] for s in own}
    if len(names) != 1 or not all(s["role"] in _STACK_ROLES for s in own):
        return False
    stack = built.get("stacks", {}).get(names.pop())
    return stack is not None and not stack["reachable"]


def blocked_advice(blocker: dict, built: dict, ray_z: float | None = None) -> str:
    """What to change where a post holder, post or base stops rays (blocker: the trace's `blockers` entry; ray_z: the
    height the rays meet it at, None where not known), as a sentence to append to the blocked-ray line: for a stack
    that cannot reach its own beam height, its top against that beam, its reach and the posts and holders that reach
    it; for another stack, its top against the rays. Empty for any other blocker."""
    stack = built.get("stacks", {}).get(blocker["element"])
    role = blocker["role"]
    if stack is None or role not in ("post_holder", "post", "base"):
        return ""
    top = stack["top_mm"][role]
    name = blocker["element"]
    if not stack["reachable"]:
        beam = stack["beam_height_mm"]
        lo, hi = stack["range_mm"]
        side = "above" if top >= beam else "below"
        alts = stack["alternatives"]
        fix = f"{' or '.join(alts)} reach it." if alts else "no catalog combination reaches it."
        return (f" Its top is at {top:.1f} mm, {abs(top - beam):.1f} mm {side} the beam at {beam:g} mm: "
                f"{stack['post_holder']} with {stack['post']} reach {lo:.1f} to {hi:.1f} mm; {fix}")
    if role == "post":
        at = f" at {ray_z:.1f} mm" if ray_z is not None else ""
        return (f" They meet it{at}, between its holder's top at {stack['top_mm']['post_holder']:.1f} mm and its "
                f"mount at {top:.1f} mm: move '{name}' out of their path.")
    if ray_z is None or top <= ray_z:
        return f" Its top is at {top:.1f} mm: move '{name}' out of their path."
    what = "a shorter post holder" if role == "post_holder" else "no base"
    return (f" Its top is at {top:.1f} mm, {top - ray_z:.1f} mm above the rays it stops ({ray_z:.1f} mm high): lower "
            f"it by more than that ({what}) or move '{name}' out of their path.")


# ---------------------------------------------------------------- parts list


def parts_list(scene) -> dict:
    from ..scene.fiber_ports import hardware_scene

    scene = hardware_scene(scene)
    used: dict[str, list[str]] = {}
    unlisted = []
    for el in scene.elements:
        if el.type == "monitor":  # not hardware
            continue
        if el.part:
            used.setdefault(el.part.upper(), []).append(el.name)
        else:
            unlisted.append(el.name)
        for pn in (el.mount or {}).values():
            used.setdefault(pn.upper(), []).append(el.name)
        fiber = el.mode_field.fiber if el.mode_field is not None else None
        if el.fiber_port and el.fiber_port.cable:
            fiber = el.fiber_port.cable["part"]
        if fiber:  # a detector's catalog fibre: a line of its own, used by that detector
            used.setdefault(fiber.upper(), []).append(el.name)
    unlisted += [f"{src.name} (generic laser box)" for src in scene.sources if src.body]
    for name, members in scene.cages.items():
        unlisted.append(f"{name} (custom cage: 1 base, 4 rods, {2 * len(members)} clamps)")
    unlisted += [f"{el.name} (placeholder holder for {el.part}: no part number, no price; choose a holder)"
                 for el in scene.elements if placeholder(el)]
    if scene.table:
        used.setdefault(scene.table["part"].upper(), []).append("table")
    items = []
    for key, names in used.items():
        record = catalog.load_part(key)
        price = (record.get("commercial") or {}).get("price_usd")
        item = {
            "part_number": record["part_number"], "vendor": record["vendor"],
            "kind": record["kind"], "description": record["description"], "used_by": names,
            "orderable": not record["source"].get("synthetic", False),
            "price_usd": price,
        }
        items.append(item)
    return native.parts_bill(items, unlisted)


# Public layout queries for mount selectors and drawing extents.
height_range = _height_range
corners = _corners
