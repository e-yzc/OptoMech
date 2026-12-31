"""Write the lens and mount screening table to stdout. No vendor files or network required."""

import csv
import sys

from optomech.mechanics.stacks import held_thickness, holders, lens_contacts
from optomech.parts import catalog
from optomech.parts.interfaces import carrier_thread
from optomech.scene import _build_element


def rows():
    """Enumerate nominal fits involving Edmund optics or hardware, independent of beam height."""
    for lens in catalog.list_parts("lens"):
        if lens["vendor"] not in {"Edmund Optics", "Thorlabs"} or "diameter" not in lens["mechanical"]:
            continue
        pn = lens["part_number"]
        element = _build_element(dict(part=pn, name="L", position=[0, 0, 75], axis=[1, 0, 0]))
        for number in holders(element):
            mount = catalog.load_part(number)
            if "Edmund Optics" not in {mount["vendor"], lens["vendor"]}:
                continue
            m = mount["mechanical"]
            aperture = m.get("clear_aperture")
            ca = lens["optical"].get("clear_aperture")
            held = held_thickness(element, m)
            checks = []
            if aperture is None or ca is None:
                checks.append("Confirm aperture")
            elif aperture < ca:
                checks.append("Mount limits aperture")
            if "ring_thickness" in m and held and m["shoulder_x"] + held[0] + m["ring_thickness"] > m["thickness"]/2 + .001:
                checks.append("Ring projects beyond body. Verify engagement")
            if number in {"KS1", "KS1D"}:
                # STEP tip diameter 2.38125 mm, centre 2.667 mm ahead of the shoulder.
                rim = element.diameter - 2 * lens["mechanical"].get("flat_rim_width", 0.)
                left, right = lens_contacts(element, dict(m, shoulder_aperture=rim, ring_aperture=rim))
                screw = lens_contacts(element, m)[0] + 2.667
                margin = min(screw - left, right - screw)
                if margin < 0:
                    checks.append("Screw centre misses rim")
                elif margin < 2.38125 / 2:
                    checks.append("Partial screw tip coverage")
            if "seat_depth" in m:
                checks.append("Check seat and edge contact")
            if "min_optic_thickness" in m and "edge_thickness" not in lens["mechanical"]:
                checks.append("Confirm edge thickness")
            interface = carrier_thread(mount)
            if "#8 (M4) counterbore" in mount["description"]:
                interface = "#8 or M4 counterbore"
                checks.append("Verify through screw and remove stud")
            elif not interface:
                checks.append("Confirm thread")
            yield [lens["vendor"], pn, element.diameter, ca, mount["vendor"], number, interface,
                   aperture, round(held[0], 5) if held else None, m.get("max_optic_thickness"), ". ".join(checks)]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Lens vendor", "Lens", "Diameter mm", "Clear aperture mm", "Mount vendor", "Mount",
                     "Post interface", "Mount aperture mm", "Held span mm", "Maximum mm", "Review"])
    writer.writerows(rows())
