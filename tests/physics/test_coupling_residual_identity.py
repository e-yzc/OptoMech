"""The optimizer's coupling residuals against the reported coupling: their squares sum to 1 - total_coupling, light
that arrives without a beamlet (field model) or without a chief beam (paraxial model) counted as not coupled."""

import numpy as np
import pytest
from physics_bench import FIBRE, fibre_pair, gaussian

from optomech import scene_from_dict, trace, wave


def _hits(two_sources: bool):
    # A fibre imaged 3 um off the second one's core (a coupling below 1), and a second, weaker source 4 um off axis.
    a = gaussian(FIBRE, wavelength_nm=780, rays=1000)
    b = {**gaussian(FIBRE, wavelength_nm=780, rays=600, power=0.5), "name": "b", "position": [0, 0.004, 0]}
    scene = scene_from_dict({"sources": [a, b] if two_sources else [a], "elements": fibre_pair(dx=0.003)})
    return trace(scene).detector_hits["fibre"]


@pytest.mark.parametrize("two_sources", [False, True])
@pytest.mark.parametrize("model", ["field", "paraxial"])
def test_residuals_square_to_the_light_the_report_counts_as_lost(model, two_sources):
    hits = _hits(two_sources)
    drop = np.arange(hits["x"].shape[0]) % 10 == 3
    if model == "field":  # every tenth ray's light arrives without its beamlet
        hits["beam_source"][drop] = -2
        for key in [k for k in hits if k.startswith("chief_")]:
            hits.pop(key)
        assert sum(b.missing for b in wave.groups(hits)) > 0.05 * float(hits["power"].sum())
    else:  # every tenth ray's light arrives without a chief beam
        hits["chief_ok"][drop] = False
    reported = float(wave.total_coupling(hits)[0])
    assert reported < 0.95
    r, coupled = wave.coupling_residuals(hits, with_coupling=True)
    assert coupled == pytest.approx(reported, abs=1e-12)
    assert float((r * r).sum()) == pytest.approx(1 - reported, abs=1e-12)
