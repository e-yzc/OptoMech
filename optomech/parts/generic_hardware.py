"""Posts, holders, mounts and breadboards."""

from __future__ import annotations

from .generic_base import VERSION, _part

# ---------------------------------------------------------------- hardware


POST_LENGTHS = (25, 40, 60, 80, 100)
HOLDER_HEIGHTS = (25, 40, 60, 80)


def _clamps(seed: int) -> list[dict]:
    """A clamp holder for the rectangular lenses (the generated cylinders), on the same posts: two arms that close on
    the lens's top and bottom edges, two rods beside it, the post under the bottom arm at the rod end (part frame of
    audit.CLAMP_FRAME for `style: clamp`)."""
    return [_part(seed, "GCH-25", "mount",
        "Clamp holder for rectangular lenses up to 27 mm tall, M4 counterbore",
        mechanical={"style": "clamp", "max_optic_height": 27.0, "base_height": 9.0, "top_height": 6.0,
                    "seat_x": -3.5, "seat_y": 10.0, "body_x": [-10.0, 5.0], "body_y": [-10.0, 30.0],
                    "rods": {"x": [-9.0, -3.0], "y": [-9.0, 9.0]}, "width": 40.0, "thickness": 15.0},
        price=48.0,
        note="The lens rests on the bottom arm 9 mm above the post's top with its near side 10 mm "
             "from the post axis, its mid-plane 3.5 mm behind it; the top arm closes on it. A fixed "
             "holder: no tilt adjustment.")]


def _hardware(seed: int) -> list[dict]:
    def part(pn, description, kind, mechanical, price, note):
        return _part(seed, pn, kind, description, mechanical=mechanical, price=price, note=note)

    out = [part(f"GP-{length}", f"Optical post, 12.7 mm diameter, {length} mm long, M4 stud and M6 tap", "post",
                {"length": float(length), "diameter": 12.7}, 4.4 + 0.03 * length, "A plain cylinder.") for length in POST_LENGTHS]
    out += [part(f"GH-{height}", f"Post holder for 12.7 mm posts, thumbscrew, L = {height} mm", "post_holder",
                 {"height": float(height), "bore_depth": float(height - 6), "diameter": 24.0, "bore_diameter": 12.8,
                  "direct_bolt_clearance_mm": 0.25}, 7.4 + 0.03 * height,
                 "The bore stops 6 mm above the bottom face. The direct M6 bolt has 0.25 mm radial clearance. "
                 "The thumbscrew is not modelled.")
            for height in HOLDER_HEIGHTS]
    out.append(part("GB-60", "Mounting base, 24 mm x 60 mm x 8 mm, slotted", "base",
                    {"thickness": 8.0, "width": 24.0, "length": 60.0, "hole_from_end": 12.0, "reach_min": 18.0, "reach_max": 42.0},
                    5.6, "The holder hole is 12 mm from the closed end; the slot takes an M6 bolt 18 to 42 mm from it."))
    # fixed ring mounts: the optic sits mid-body over the post
    out.append(part("GLM-25", "Lens mount with retaining ring for 25.4 mm optics, M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 21.0, "width": 32.0, "thickness": 12.0,
                     "max_optic_thickness": 10.0, "clear_aperture": 23.0}, 16.4, "A fixed mount: no tilt adjustment."))
    out.append(part("GLM-12", "Lens mount with retaining ring for 12.7 mm optics, M4 tap", "mount",
                    {"optic_diameter": 12.7, "axis_height": 15.0, "width": 19.0, "thickness": 9.0,
                     "max_optic_thickness": 7.0, "clear_aperture": 11.5}, 16.9, "A fixed mount: no tilt adjustment."))
    for label, diameter, height, width, thickness, optic_t, clear, price in (
        (12, 12.7, 18., 20., 8., 7., 11.5, 79.), (25, 25.4, 25., 34., 11., 10., 23., 92.),
    ):
        xy = {"style": "xy", "optic_diameter": diameter, "axis_height": height, "width": width,
              "thickness": thickness, "max_optic_thickness": optic_t, "clear_aperture": clear,
              "xy_travel": {"transverse_mm": .5, "vertical_mm": .5, "setting_error_mm": .005,
                            "back_thickness_mm": 3., "guide_land_mm": 2., "back_aperture_mm": clear+1.6,
                            "foot_height_mm": 3., "foot_clearance_mm": .75}}
        out.append(part(f"GXY-{label}", f"Transverse two-axis carrier for {diameter:g} mm optics, M4 tap", "mount",
                        xy, price,
                        "A retaining ring moves ±0.5 mm along the local transverse and vertical axes. "
                        "The rear guide and the M4 foot stay fixed. The adjustment repeatability half-width is 0.005 mm."))
        xyz = dict(xy, style="xyz",
                   axial_travel={"axial_mm": .5, "setting_error_mm": .005, "rail_height_mm": 3.})
        out.append(part(f"GXYZ-{label}", f"Three-axis translation carrier for {diameter:g} mm optics, M4 tap",
                        "mount", xyz, price+45.,
                        "The XY guide slides on a fixed axial rail. The ring travels ±0.5 mm on each local axis "
                        "with 0.005 mm setting error half-width. Positive axial_mm follows the optic axis."))
    out.append(part("GAX-12", "Axial translation carrier for 12.7 mm optics, M4 tap", "mount",
                    {"style": "axial", "optic_diameter": 12.7, "axis_height": 18., "width": 20.,
                     "thickness": 8., "max_optic_thickness": 7., "clear_aperture": 11.5,
                     "axial_travel": {"axial_mm": .5, "setting_error_mm": .005, "rail_height_mm": 3.}}, 65.,
                    "The retaining ring travels ±0.5 mm along the optic axis. Positive axial_mm follows the "
                    "element axis. The M4 rail stays fixed. Setting error half-width is 0.005 mm."))
    # kinematic mounts: front-loading, the front plate turns with the optic
    out.append(part("GKM-25", "Kinematic mirror mount for 25.4 mm optics, two adjusters", "mount",
                    {"optic_diameter": 25.4, "axis_height": 24.0, "width": 46.0, "thickness": 20.0, "seat_depth": 6.5,
                     "post_offset": 15.0, "adjust_range_deg": 3.5, "front_plate_thickness": 8.0,
                     "gimbal_clearance_mm": 3.2, "clear_aperture": 23.5,
                     "max_optic_thickness": 6.5},
                    41.5, "Adjusters give +/-3.5 degrees; their knobs are not modelled."))
    out.append(part("GKM-12", "Kinematic mirror mount for 12.7 mm optics, two adjusters", "mount",
                    {"optic_diameter": 12.7, "axis_height": 16.0, "width": 30.0, "thickness": 16.0, "seat_depth": 6.5,
                     "post_offset": 12.0, "adjust_range_deg": 3.5, "front_plate_thickness": 6.5,
                     "gimbal_clearance_mm": 2.2, "clear_aperture": 11.5,
                     "max_optic_thickness": 6.5},
                    39.5, "Adjusters give +/-3.5 degrees; their knobs are not modelled."))
    out.append(part("GCM-25", "Platform mount for 25.4 mm beamsplitter cubes, M4 tap", "mount",
                    {"style": "platform", "optic_diameter": 25.4, "axis_height": 20.0, "width": 36.0, "thickness": 36.0,
                     "height": 7.3}, 52.0, "The cube stands on the platform; axis_height is to the cube centre."))
    out.append(part("GCM-12", "Platform mount for 12.7 mm beamsplitter cubes, M4 tap", "mount",
                    {"style": "platform", "optic_diameter": 12.7, "axis_height": 12.35, "width": 24.0,
                     "thickness": 24.0, "height": 6.0}, 41.0,
                    "The cube stands on the platform; axis_height is to the cube centre."))
    # a rotation mount for polarizers and waveplates, and a clamp for a long cylindrical housing (a Faraday rotator)
    out.append(part("GRM-25", "Rotation mount for 25.4 mm optics, 360 degrees graduated in 2 degrees, retaining ring, "
                    "M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 25.0, "width": 40.0, "thickness": 14.0,
                     "max_optic_thickness": 6.0, "clear_aperture": 22.5, "rotates": True}, 58.0,
                    "The optic turns in it about its axis (a polarizer's transmission axis, a waveplate's fast axis); "
                    "the axis itself is fixed: no tilt adjustment."))
    out.append(part("GHC-25", "Housing clamp for 25.4 mm cylindrical housings up to 40 mm long, M4 tap", "mount",
                    {"optic_diameter": 25.4, "axis_height": 22.0, "width": 36.0, "thickness": 20.0,
                     "max_optic_thickness": 40.0, "clear_aperture": 23.0}, 26.0,
                    "A V-clamp: the housing lies in it, centred over the post. A fixed mount: no tilt adjustment."))
    for x, y in ((450, 300), (600, 450)):
        out.append(part(f"GT-{y // 10}{x // 10}", f"Aluminium breadboard, {y} mm x {x} mm x 12.7 mm, M6 taps", "breadboard",
                        {"size": [x, y], "thickness": 12.7, "pitch": 25.0, "hole_inset": 12.5}, 0.0017 * x * y,
                        "M6 holes on 25 mm centres, the first 12.5 mm from each edge."))
    return out


def _hardware2(seed: int) -> list[dict]:
    """The mounts the second series' optics need (a ring mount for 50.8 mm optics, a rotation mount for 12.7 mm
    polarization optics) and two more breadboards. No post, holder or base: the first series' stack serves."""
    v = VERSION
    out = [_part(seed, "GLM-50", "mount", "Lens mount with retaining ring for 50.8 mm optics, M4 tap",
                 mechanical={"optic_diameter": 50.8, "axis_height": 34.0, "width": 66.0, "thickness": 18.0,
                             "max_optic_thickness": 16.0, "clear_aperture": 47.0},
                 price=28.5,
                 note="A fixed mount: no tilt adjustment. The lowest beam height it reaches on the generic "
                      "posts is 73 mm.", version=v),
           _part(seed, "GRM-12", "mount", "Rotation mount for 12.7 mm optics, 360 degrees graduated in 2 degrees, "
                 "retaining ring, M4 tap",
                 mechanical={"optic_diameter": 12.7, "axis_height": 18.0, "width": 28.0, "thickness": 11.0,
                             "max_optic_thickness": 5.0, "clear_aperture": 11.0, "rotates": True},
                 price=49.0,
                 note="The optic turns in it about its axis (a polarizer's transmission axis, a waveplate's fast "
                      "axis); the axis itself is fixed: no tilt adjustment.", version=v)]
    for x, y in ((300, 300), (900, 600)):
        out.append(_part(seed, f"GT-{y // 10}{x // 10}", "breadboard",
                         f"Aluminium breadboard, {y} mm x {x} mm x 12.7 mm, M6 taps",
                         mechanical={"size": [x, y], "thickness": 12.7, "pitch": 25.0, "hole_inset": 12.5},
                         price=0.0017 * x * y, note="M6 holes on 25 mm centres, the first 12.5 mm from each edge.",
                         version=v))
    return out
