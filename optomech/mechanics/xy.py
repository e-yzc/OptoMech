"""Physical XY carriage with a fixed or axially translating guide."""

from dataclasses import replace
from math import cos, sin

from .shapes import Shape


def bodies(whole: Shape, mount: dict) -> list[Shape]:
    """Build the ring, rear guide and fixed foot at the neutral setting.

    The plate is tangent to the rear of the ring. Its larger bore clears the
    complete transverse travel. The foot is below the clear ring at all settings.
    """
    rail = mount["xy_travel"]
    thickness = float(rail["back_thickness_mm"])
    offset = (whole.size[0] + thickness)/2
    x, y, z = whole.center
    c, s = cos(whole.yaw), sin(whole.yaw)
    back = replace(whole, role="xy_back", center=(x-c*offset, y-s*offset, z),
                   size=(thickness, whole.size[1]+2*rail["guide_land_mm"], whole.size[2]),
                   bore_radius=rail["back_aperture_mm"]/2, piece="fixed backing")
    # The post seats under the fixed foot; the carriage starts over a vertical
    # gap equal to its one-sided travel plus the stated clearance.
    foot_h = float(rail["foot_height_mm"])
    foot_z = z - whole.size[2]/2 + foot_h/2
    foot = replace(whole, role="xy_foot", center=(x, y, foot_z),
                   size=(whole.size[0], whole.size[1], foot_h), bore_radius=0., piece="fixed foot")
    ring = replace(whole, role="xy_carriage", center=(x, y, z+(foot_h+rail["foot_clearance_mm"])/2),
                   size=(whole.size[0], whole.size[1], whole.size[2]-foot_h-rail["foot_clearance_mm"]),
                   piece="moving carriage")
    if slide := mount.get("axial_travel"):
        # The whole XY guide rides on the fixed foot. Extend the foot under
        # the backing for its full stroke and keep the bore at the optic height.
        h = slide["rail_height_mm"]
        back = replace(back, role="xyz_back", piece="sliding backing",
                       center=(*back.center[:2], z+h/2), size=(*back.size[:2], back.size[2]-h))
        foot = replace(foot, center=(x-c*thickness/2, y-s*thickness/2, foot_z),
                       size=(whole.size[0]+thickness+2*slide["axial_mm"], back.size[1], h))
    return [back, foot, ring]
