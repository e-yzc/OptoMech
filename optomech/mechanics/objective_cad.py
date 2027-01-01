"""Nominal thread envelopes for objectives and their carriers, +Z toward the specimen."""


def model_body(record: dict):
    """Revolve a barrel about its centre or an adapter about its carrier seat."""
    import build123d as bd

    m = record["mechanical"]
    outer = m["diameter"] / 2
    thread = m["thread_diameter"] / 2
    if record["kind"] == "objective":
        nose = (m["thread_length"] + m["shoulder_to_nose"]) / 2
        shoulder = m["thread_length"] - nose
        profile = [(0, -nose), (thread, -nose), (thread, shoulder)]
        if "barrel_profile" in m:
            profile.extend((diameter / 2, shoulder + z) for z, diameter in m["barrel_profile"])
        else:
            profile.extend([(outer, shoulder), (outer, nose)])
        profile.append((0, nose))
    else:
        rear, front = m["body_front_z"], m["shoulder_to_seat"]
        shank, bore = m["shank_diameter"] / 2, m["clear_aperture"] / 2
        profile = [(shank, rear), (shank, 0)] if rear < 0 else []
        profile.extend([(outer, 0), (outer, front), (thread, front)])
        if thread > bore:
            stop = front - m["thread_depth"]
            profile.extend([(thread, stop), (bore, stop)])
        profile.append((bore, rear))
    section = bd.Wire.make_polygon([(r, 0, z) for r, z in profile])
    return bd.Solid.revolve(section, 360, bd.Axis.Z)
