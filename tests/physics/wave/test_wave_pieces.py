"""Monitor edges, phase steps and split beamlets."""

import math

import numpy as np
import pytest
from physics_bench import FIBRE, LAM, fibre_pair, gaussian

from optomech import scene_from_dict, trace, wave


@pytest.mark.parametrize("rays", [250, 1000])
def test_a_monitor_edge_across_the_beam_leaves_the_field_as_it_was(rays):
    # A perfectly imaged fibre couples 1. A monitor whose edge runs through the beam axis, in the collimated beam or
    # in the diverging one, stops nothing. Its two sides share one optical path key even though their recorded
    # segments differ. Every ray keeps its beamlet (the axial ray too, whose neighbour traces straddle the edge),
    # nothing is taken for a cut edge, and the coupling is the one without the monitor, to the digit.
    from optomech import wave
    from optomech.analysis import report as analysis

    src = gaussian(FIBRE, wavelength_nm=780, rays=rays)
    plain = trace(scene_from_dict({"sources": [src], "elements": fibre_pair()})).detector_hits["fibre"]
    want = float(wave.total_coupling(plain)[0])
    assert want == pytest.approx(1, abs=2e-4)
    # The edge 0.2 um (0.1 um) off the axis: the axial ray passes it, the neighbour traces of its beamlet do not, and
    # the optical path key matches them across the monitor edge.
    for position, size in (([50, 0, 5 + 2e-7], [20, 10]), ([10, 0, 5 + 1e-7], [20, 10]), ([50, 5 + 2e-7, 0], [10, 20]),
                           ([50, 0, 4.9], [20, 10])):
        edge = {"name": "edge", "type": "monitor", "position": position, "axis": [1, 0, 0], "size": size}
        hits = trace(scene_from_dict({"sources": [src], "elements": [edge, *fibre_pair()]})).detector_hits["fibre"]
        assert len(np.unique(hits["path"])) == 2
        assert (hits["beam_source"] == 0).all() and not hits["beam_edge"].any()
        assert len(np.unique(hits["beam_piece"])) == 1
        (b,) = wave.groups(hits)
        assert wave.edge_power(b) == 0.0 and len(wave.paths(b)) == 1
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(want, abs=1e-9), position
        # one beam, not two that interfere: no port of an interferometer (it read 1.21 and a visibility of 0.21)
        assert float(analysis.measure(hits, "port_power")[0]) == pytest.approx(1.0, abs=1e-12)
        assert float(analysis.measure(hits, "visibility")[0]) == 0.0


@pytest.mark.usefixtures("field_coupling")
def test_a_phase_step_across_half_the_beam_couples_as_its_closed_form():
    # A phase plate over half of a collimated Gaussian beam adds a constant phase c there, and a perfect lens focuses
    # it on the fibre matched to the whole beam: the overlap is (1 + e^ic) / 2, the coupling cos^2(c / 2). The ray
    # map is continuous across the plate's edge, but the optical path steps by c / k: for c a whole number of waves
    # the step is no edge at all (one field across the seam, wave._arrivals), otherwise it diffracts as an edge does,
    # and each side is a piece of the beam cut there. The pieces are judged apart (wave._copies): what each lacks
    # at its blurred edge (edge_power) does not hang on how they interfere at the fibre, which moves light between
    # the fibre and the rest of the plane (taking them as one field gave an edge share of 0.35 at c = pi, twice
    # that at pi / 2). The pieces are disjoint at launch, so the light's own cross term between them integrates to 0;
    # the beamlets' (their blurred edges overlapping, edge_power cos c) is left out of the power the coupling is
    # normalised to (wave.held_power): with it the coupling was 0.690 at c = pi / 3 and 0.274 at 2 pi / 3.
    from optomech import wave
    from optomech.wave.coupling import guided_power

    w, f = 1.0, 100.0
    wf = LAM * f / (math.pi * w)
    shares = {}
    for c in (math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi, 2 * math.pi):
        els = [{"name": "P", "type": "phase_plate", "position": [20, 0, 0], "axis": [1, 0, 0], "reflects": False,
                "aperture": {"polygon": [[0, -20], [20, -20], [20, 20], [0, 20]]}, "phase": {"polynomial": [[0, 0, c]]}},
               {"name": "L", "type": "ideal_lens", "position": [50, 0, 0], "axis": [1, 0, 0], "focal_length": f,
                "diameter": 20},
               {"name": "fibre", "type": "detector", "position": [50 + f, 0, 0], "axis": [1, 0, 0], "diameter": 2,
                "mode_field_diameter": 2 * wf}]
        hits = trace(scene_from_dict({"sources": [gaussian(w)], "elements": els})).detector_hits["fibre"]
        (b,) = wave.groups(hits)
        # Two optical paths, by the plate or by its side, each with two polarization copies. The field calculation
        # joins the sides of a whole-wave step after the ray trace has already chosen those copies.
        assert b.copy is not None and len(np.unique(b.path)) == 4
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(math.cos(c / 2) ** 2, abs=1e-4)
        assert float(wave.port_power(hits)[0]) == pytest.approx(1.0, abs=1e-10)
        assert float(wave.visibility(hits)[0]) == 0.0
        assert float((wave.port_residuals(hits) ** 2).sum()) == pytest.approx(1.0, abs=1e-10)
        assert float(guided_power(hits)[0]) == pytest.approx(math.cos(c / 2) ** 2, abs=1e-4)
        shares[c] = wave.edge_share(b)
        assert len(wave.paths(b)) == len(wave._copies(b)) == (1 if c > 6 else 2)
        if c < 6:  # nothing is lost: what the field holds and what its edges lack is the light that passed
            _, M = wave.path_products(b)
            passed = float(b.share.sum())
            assert 2 * float(M[0, 1].real) == pytest.approx(wave.edge_power(b) * math.cos(c), abs=1e-4 * passed)
            assert wave.held_power(b) + wave.edge_power(b) == pytest.approx(passed, rel=3e-4)
    assert shares[2 * math.pi] == 0.0
    assert 0.1 < shares[math.pi / 2] < 0.25 and shares[math.pi] == pytest.approx(shares[math.pi / 2], rel=1e-3)
    assert shares[math.pi / 3] == pytest.approx(shares[math.pi / 2], rel=1e-3)


@pytest.mark.usefixtures("field_coupling")
def test_half_waveplate_over_half_the_pupil():
    # The fast component is unchanged. The slow component changes sign across
    # the pupil and has zero overlap with a centred Gaussian mode.
    plate = {"name": "P", "type": "waveplate", "position": [1, 0, 0], "axis": [1, 0, 0],
             "aperture": {"polygon": [[0, -5], [5, -5], [5, 5], [0, 5]]},
             "retardance": "half", "fast_axis_deg": 0}
    face = {"name": "fibre", "type": "detector", "position": [2, 0, 0], "axis": [1, 0, 0],
            "diameter": 10, "mode_field_diameter": 1}
    for pol, eta in (({"linear_deg": 0}, 1), ({"linear_deg": 45}, 0.5), ("unpolarized", 0.5)):
        src = gaussian(0.5, polarization=pol)
        hits = trace(scene_from_dict({"sources": [src], "elements": [plate, face]})).detector_hits["fibre"]
        assert len(np.unique(hits["beam_piece"])) == (1 if eta == 1 else 2)
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(eta, abs=1e-4)


def test_half_a_beam_folded_onto_the_other_is_two_pieces():
    # Lloyd's mirror: a mirror at grazing incidence folds part of a beam (tilted 1 mrad onto it) back across the
    # part that passes its end, and both reach the detector, ray-disjoint. The fold turns the light 2 mrad at the
    # mirror's end, many beamlet widths in angle, so that edge is a cut (wave._arrivals), and the two pieces are
    # judged apart (wave._copies): each lacks what its own blurred edge diffracts (in the launch plane: Beamlets.kept,
    # which is what the field of each piece here lacks, the beamlets being exact on this bench). Their cross term,
    # which the beamlets put at 2 Re <E1|E2>, about 4% of the power here, integrates to 0 for the light, the pieces
    # being disjoint at launch: it is neither light lost at an edge nor power the coupling is normalised to
    # (wave.held_power), and the lossless mirror brings all the light that passed. That is of s light (along z, across
    # the plane of the fold); unpolarized light (the scene naming none: trace.paths_meet traces it so) adds p light's
    # fringe, the complement of s light's at one reflection more on one piece, and its cross term sums to 0, with the
    # same edge power.
    from optomech import wave

    alpha, w, end, at = 0.001, 0.5, 480.0, 700.0
    els = [{"name": "M", "type": "mirror", "position": [(end - 20) / 2, 0, 0], "axis": [0, 1, 0],
            "aperture": {"rectangle": [end + 20, 20]}},
           {"name": "det", "type": "detector", "position": [at, 0, 0], "axis": [1, 0, 0], "diameter": 20}]

    def beamlets(polarization):
        src = gaussian(w, rays=1000, position=[-20, 0, 0], axis=[1, -alpha, 0])
        if polarization is not None:
            src["polarization"] = polarization
        (out,) = wave.groups(trace(scene_from_dict({"sources": [src], "elements": els})).detector_hits["det"])
        return out

    b = beamlets({"linear_deg": 90})
    parts = wave._copies(b)
    assert len(wave.paths(b)) == 2 and len(parts) == 2
    assert not np.isin(b.ray[parts[0]], b.ray[parts[1]]).any()  # the old rule joined pieces that share no rays
    _, M = wave.path_products(b)
    each = [float(b.share[m].sum()) - float(wave.field_power(wave.subset(b, m))) for m in parts]
    assert wave.edge_power(b) == pytest.approx(sum(float((b.share - b.kept)[m].sum()) for m in parts), rel=1e-12)
    assert wave.edge_power(b) == pytest.approx(sum(each), rel=1e-8)
    assert 2 * float(M[0, 1].real) > 0.03 * float(b.share.sum())
    assert wave.held_power(b) == pytest.approx(float(np.diagonal(M).real.sum()), rel=1e-9)
    assert wave.held_power(b) + wave.edge_power(b) == pytest.approx(float(b.share.sum()), rel=1e-6)
    u = beamlets(None)
    assert u.copy is not None and len(wave._copies(u)) == 2
    _, Mu = wave.path_products(u)
    assert abs(float(Mu[0, 1].real)) < 1e-9 * float(u.share.sum())
    assert wave.edge_power(u) == pytest.approx(wave.edge_power(b), rel=1e-9)
    assert wave.held_power(u) + wave.edge_power(u) == pytest.approx(float(u.share.sum()), rel=1e-6)
