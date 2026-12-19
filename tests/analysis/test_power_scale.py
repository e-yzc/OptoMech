"""A report's normalized measures do not depend on the unit of power; its powers scale with it."""

import pytest
from physics_bench import LAM, _michelson_data

from optomech import scene_from_dict, summarize, trace

SCALES = (1.0, 1e-15, 1e6)
ABSOLUTE = {"power", "port_power", "coupled_power"}


def _flat(d, prefix=""):
    """Every number of a report block, by its key path (lists and nested blocks walked)."""
    out = {}
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
        key = f"{prefix}{k}"
        if isinstance(v, (dict, list)):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _same_but_scaled(reports):
    base = _flat(reports[0])
    for scale, rep in zip(SCALES[1:], reports[1:]):
        other = _flat(rep)
        assert other.keys() == base.keys()
        for key, v in base.items():
            if key.rsplit(".", 1)[-1] in ABSOLUTE:
                assert other[key] == pytest.approx(v * scale, rel=1e-5, abs=0), key
            elif isinstance(v, float):
                assert other[key] == pytest.approx(v, abs=2e-6), key
            else:
                assert other[key] == v, key


def _detector(data, name):
    scene = scene_from_dict(data)
    return summarize(scene, trace(scene))["detectors"][name]


def test_a_polarized_beam_reads_the_same_at_any_power():
    # A linearly polarized point source (dop 1, 30 deg) diverging 0.06 deg onto a detector 100 mm on: not collimated.
    reports = []
    for scale in SCALES:
        src = {"name": "s", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 0.06,
               "wavelength_nm": 633, "rays": 50, "power": scale, "polarization": {"linear_deg": 30}}
        det = {"name": "det", "type": "detector", "position": [100, 0, 0], "axis": [1, 0, 0], "diameter": 20}
        reports.append(_detector({"sources": [src], "elements": [det]}, "det"))
    assert reports[0]["polarization"]["dop"] == pytest.approx(1.0, abs=1e-6)
    assert reports[0]["polarization"]["pol_angle_deg"] == pytest.approx(30.0, abs=1e-3)
    assert reports[0]["collimated"] is False
    _same_but_scaled(reports)


def test_a_fibre_at_an_interferometer_port_reads_the_same_at_any_power():
    # The Michelson's output, 0.1 wave off its bright fringe, focused onto a fibre: coupling, visibility, beam sizes.
    reports = []
    for scale in SCALES:
        data = _michelson_data(d1=0.1 * LAM, w0=0.5, rays=200, back=False, power=scale)
        out = data["elements"].pop()
        data["elements"] += [{"name": "L", "type": "ideal_lens", "position": [50, -30, 0], "axis": [0, -1, 0],
                              "focal_length": 20, "diameter": 20}, {**out, "mode_field_diameter": 0.0159}]
        reports.append(_detector(data, "out"))
    assert reports[0]["wave"]["port_power"] > 0.5 and reports[0]["wave"]["visibility"] > 0.99
    _same_but_scaled(reports)
