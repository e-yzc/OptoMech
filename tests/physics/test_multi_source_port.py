"""Two mutually incoherent sources on one fibre face, one of them through a Michelson: each weighs by the power its
field puts on the face (port power), so coupling x port_power is coupled_power and the field's Stokes values follow
the port powers; light of a source none of whose rays keeps a beamlet still counts in the port power."""

import math

import pytest
from physics_bench import FIBRE, LAM, _michelson_data, fibre_pair, gaussian

from optomech import scene_from_dict, summarize, trace, wave


def _overlap(w0, d, w=0.0159 / 2, f=20.0):
    """The coupling into a mode of radius w at the focal plane of a lens f of a Gaussian beam of waist w0 a distance d
    before it: the lens forms a waist w1 = (lambda f / (pi w0)) / sqrt(1 + ((d - f) / zR)^2) a distance
    f^2 (d - f) / ((d - f)^2 + zR^2) beyond its focal plane, and two Gaussians of waists w1 and w that far apart
    overlap 4 / ((w1 / w + w / w1)^2 + (lambda dz / (pi w1 w))^2)."""
    zr = math.pi * w0**2 / LAM
    w1 = LAM * f / (math.pi * w0) / math.sqrt(1 + ((d - f) / zr) ** 2)
    dz = f**2 * (d - f) / ((d - f) ** 2 + zr**2)
    return 4 / ((w1 / w + w / w1) ** 2 + (LAM * dz / (math.pi * w1 * w)) ** 2)


MATCHED = _overlap(0.5, 180.0)  # the Michelson's beam: 180 mm from its waist to the lens along either arm (0.9958)
MISMATCHED = _overlap(0.25, 20.0)  # the side source's, 20 mm from the lens: a focus twice the mode (0.6295)


def _two_source_scene(frac, polarized=False, **line):
    """The Michelson of physics_bench, its output focused (f = 20 mm) onto a 15.9 um fibre mode matched to it, its
    first mirror moved by frac wavelengths (0: bright, 1/4: dark); and a second source of power 1, mismatched to the
    mode, straight down through the same lens. Polarized: the Michelson's light s (90 deg), the other's p (0 deg)."""
    data = _michelson_data(d1=frac * LAM, w0=0.5, rays=200, back=False, **line)
    out = data["elements"].pop()
    lens = {"name": "L", "type": "ideal_lens", "position": [50, -30, 0], "axis": [0, -1, 0], "focal_length": 20,
            "diameter": 20}
    data["elements"] += [lens, {**out, "mode_field_diameter": 0.0159}]
    side = {**gaussian(0.25, rays=200), "name": "side", "position": [50, -10, 0], "axis": [0, -1, 0]}
    if polarized:
        data["sources"][0]["polarization"] = {"linear_deg": 90}
        side["polarization"] = {"linear_deg": 0}
    data["sources"].append(side)
    return scene_from_dict(data)


def _two_sources(frac, polarized=False):
    scene = _two_source_scene(frac, polarized)
    return summarize(scene, trace(scene))["detectors"]["out"]


@pytest.mark.parametrize("frac, port", [(0.0, 2.0), (0.25, 1.0)])
def test_coupling_is_a_share_of_the_port_power(frac, port):
    # Bright: the Michelson puts its whole input (1) on the face, matched to the mode, beside the side source's 1;
    # dark: only the side source's light is there, so the coupling is its own mismatch (rays' power 1.5 either way).
    d = _two_sources(frac)
    w = d["wave"]
    assert d["power"] == pytest.approx(1.5, abs=1e-9)
    assert w["port_power"] == pytest.approx(port, abs=1e-5)
    assert w["coupled_power"] == pytest.approx(w["coupling"] * w["port_power"], abs=3e-5)
    expect = MISMATCHED if frac else (MATCHED + MISMATCHED) / 2
    assert w["coupling"] == pytest.approx(expect, abs=1e-3)


def test_field_stokes_follow_the_port_powers():
    # Orthogonal linear states of equal port power cancel (degree 0); at the dark fringe only the p light is there.
    bright = _two_sources(0.0, polarized=True)["polarization"]["field"]
    dark = _two_sources(0.25, polarized=True)["polarization"]["field"]
    assert bright["dop"] == pytest.approx(0, abs=1e-3)
    assert dark["dop"] == pytest.approx(1, abs=1e-4)
    assert dark["stokes_s1"] == pytest.approx(1, abs=1e-4)


def test_a_source_without_beamlets_counts_in_the_port_power():
    # Two sources on a fibre imaged onto it; every ray of the second loses its beamlet (beam_source -2): its light
    # (0.5) still arrives, so the port has 1.5 and the coupling is the first's over all of it.
    a = gaussian(FIBRE, wavelength_nm=780, rays=400)
    b = {**gaussian(FIBRE, wavelength_nm=780, rays=300, power=0.5), "name": "b", "position": [0, 0.004, 0]}
    hits = trace(scene_from_dict({"sources": [a, b], "elements": fibre_pair()})).detector_hits["fibre"]
    hits = {k: v for k, v in hits.items() if not k.startswith("chief_")}
    first = float(wave.total_coupling({k: v[hits["beam_owner"] == 0] for k, v in hits.items()})[0])
    hits["beam_source"][hits["beam_owner"] == 1] = -2
    assert len(wave.groups(hits)) == 1
    assert float(wave.port_power(hits)[0]) == pytest.approx(1.5, abs=1e-9)
    assert float((wave.port_residuals(hits) ** 2).sum()) == pytest.approx(1.5, abs=1e-9)
    assert float(wave.total_coupling(hits)[0]) == pytest.approx(first / 1.5, abs=1e-9)


def test_coherent_coupling_and_optimizer_weights_ignore_linewidth():
    # Move one mirror many full waves, leaving the coherent fringe bright but washing it out for a broad line.
    from optomech.wave.coupling import guided_power

    def measures(**line):
        scene = _two_source_scene(10_000, **line)
        hits = {k: v for k, v in trace(scene).detector_hits["out"].items() if not k.startswith("chief_")}
        gs = wave.groups(hits)
        eta = float(wave.total_coupling(hits, gs)[0])
        residuals, value = wave.coupling_residuals(hits, with_coupling=True, every=gs)
        assert value == pytest.approx(eta, abs=1e-12)
        assert float(residuals @ residuals) == pytest.approx(1 - eta, abs=1e-12)
        return eta, residuals, wave.port_power(hits, gs)[0], guided_power(hits, gs)[0]

    coherent = measures()
    broad = measures(linewidth_mhz=1e6)
    assert coherent[2] == pytest.approx(2, abs=1e-4)
    assert broad[2] == pytest.approx(1.5, abs=1e-6)
    assert broad[3] == pytest.approx(MISMATCHED + 0.5 * MATCHED, abs=1e-3)
    assert broad[0] == pytest.approx(coherent[0], abs=1e-12)
    assert broad[1] == pytest.approx(coherent[1], abs=1e-12)
