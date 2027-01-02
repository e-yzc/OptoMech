"""Independent angular-spectrum benchmark for a reflecting objective with an annular pupil.

An on-axis ideal mirror alone makes no leakage in the recollimated beam, even at high NA.
A plane window inside the cone distinguishes radial and azimuthal polarization. For one
annulus all rays have the same phase and the receiving Gaussian has constant amplitude.
The azimuthal integral of their vector overlap then has a closed form. This checks the
polarization and coherent projection separately from radial sampling or beamlet fits.
"""

import math

import numpy as np
import pytest
from physics_bench import ideal, monitor, window

from optomech import scene_from_dict
from optomech.analysis.jones import jones_pupil
from optomech.analysis.reciprocal import reciprocal_overlap


def _annulus(na, phi, plate):
    """The radius f tan(theta) images the annulus onto the plane mirror at the common focus."""
    n, f = 1.5, 24
    ci, ct = np.sqrt(1 - na**2), np.sqrt(1 - (na / n)**2)
    radius = f * na / ci
    # The plate shifts the intersection by t(1 - tan(theta_t) / tan(theta_i)).
    focus = 40 + f + (10 * (1 - ci / (n * ct)) if plate else 0)
    launch = [{"offset": [radius * np.cos(a), radius * np.sin(a), 0], "direction": [0, 0, 1]} for a in phi]
    src = dict(name="src", type="rays", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=780, launch=launch)
    elements = [monitor(30, diameter=80), ideal(40, f, diameter=80)]
    if plate:
        elements.append({**window(n), "diameter": 80})
    elements.append(dict(name="M", type="mirror", position=[focus, 0, 0], axis=[1, 0, 0], diameter=10))
    return scene_from_dict(dict(sources=[src], elements=elements))


def _amplitudes(na, plate):
    # Four air/glass crossings, no ghosts. Each pair transmits field amplitude 1 - R.
    if not plate:
        return 1., 1.
    n = 1.5
    ci, ct = math.sqrt(1 - na**2), math.sqrt(1 - (na/n)**2)
    rs = (ci - n*ct) / (ci + n*ct)
    rp = (n*ci - ct) / (n*ci + ct)
    return (1 - rp**2)**2, (1 - rs**2)**2


def _bessel(order, x):
    """J_order(x) at small x from the converged power series."""
    return math.fsum((-1)**m * (x / 2)**(2*m + order) / (math.factorial(m) * math.factorial(m + order))
                     for m in range(16))


@pytest.mark.parametrize("na,plate", [(0.8, False), (0.05, True), (0.45, True), (0.8, True)])
def test_annular_return_and_reciprocal_projection(na, plate):
    # Midpoint samples avoid cardinal angles and resolve the harmonics through order two.
    phi = (np.arange(64) + 0.5) * (2 * np.pi / 64)
    pupil = jones_pupil(_annulus(na, phi, plate), "src", "back", direction="backward")
    assert pupil.valid.all() and len(pupil.matrix) == len(phi)
    assert np.ptp(pupil.opl_mm) < 1e-10
    # Mirror tangential E reverses, then local y reverses to give the backward right-handed frame.
    parity = np.diag([-1., 1.])
    p, s = _amplitudes(na, plate)
    mean, diff = (p + s) / 2, (p - s) / 2
    radial = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    expected = parity @ (s * np.eye(2) + (p - s) * radial[:, :, None] * radial[:, None, :])
    np.testing.assert_allclose(pupil.matrix, expected, rtol=0, atol=1e-12)

    # A displacement of the receiving mode at a Fourier focus multiplies its reciprocal
    # field on this annulus by exp(i beta cos(phi-alpha)). The m=2 leakage harmonic then
    # survives with amplitude i^2 J_2(beta), while m=0 is scaled by J_0(beta).
    alpha = 0.31
    for hand in (0, -1, 1):
        if hand:
            incident = np.array([1, hand*1j]) / math.sqrt(2)
            rejected = incident.conj()
            harmonic = np.exp(2j * hand * alpha)
        else:
            incident, rejected = np.eye(2)
            harmonic = np.sin(2 * alpha)
        returned = pupil.matrix @ incident
        co, cross = parity @ incident, parity @ rejected
        # Geometric leakage is nonzero before coherent projection with the window.
        leak = np.mean(np.abs(returned @ cross.conj())**2)
        assert leak == pytest.approx(diff**2 * (1 if hand else 0.5), rel=1e-10, abs=1e-24)
        for beta in (0., 1.2):
            phase = np.exp(1j * beta * np.cos(phi - alpha))[:, None]
            coupled = reciprocal_overlap(returned, phase * co.conj(), 1 / len(phi))
            leakage = reciprocal_overlap(returned, phase * cross.conj(), 1 / len(phi))
            # Linear co-polarization also contains diff*cos(2 phi), absent for circular incidence.
            expected_co = mean * _bessel(0, beta) - (0 if hand else diff * np.cos(2 * alpha) * _bessel(2, beta))
            assert coupled == pytest.approx(expected_co, rel=0, abs=1e-12)
            assert leakage == pytest.approx(-diff * harmonic * _bessel(2, beta), rel=0, abs=1e-12)
