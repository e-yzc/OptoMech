"""Vector diffraction of a reflected pupil, independent of the beamlet solver.

The angular spectrum uses the actual tangent mapping of ideal_lens. The
Richards–Wolf sum here is a test reference, not a production high-NA solver.
"""

import math

import numpy as np
import pytest
from physics_bench import ideal, monitor

from optomech import extinction, jones_pupil, reciprocal_overlap, scene_from_dict

F = 24.0
C_MIN = 0.6  # marginal cos(theta), NA = 0.8 in air


def _reflected_pupil(p, s):
    # Midpoint azimuths and Gauss-Legendre in u = cos(theta). Avoid u=1
    # where the s,p basis of a differential test coating is undefined.
    nodes, weights = np.polynomial.legendre.leggauss(18)
    angles = 32
    u = np.repeat(C_MIN + (1 - C_MIN) * (nodes + 1) / 2, angles)
    phi = (np.arange(len(u)) % angles + 0.5) * (2 * np.pi / angles)
    radius = F * np.sqrt(1 - u**2) / u
    launch = [dict(offset=[r * np.cos(a), r * np.sin(a), 0], direction=[0, 0, 1])
              for r, a in zip(radius, phi)]
    src = dict(name="source", type="rays", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=780, launch=launch)
    mirror = dict(name="M", type="mirror", position=[40 + F, 0, 0], axis=[1, 0, 0], diameter=10,
                  reflectance=dict(s=s**2, p=abs(p)**2), sp_phase_deg=math.degrees(np.angle(p)))
    elements = [monitor(30, diameter=80), ideal(40, F, diameter=80), mirror]
    scene = scene_from_dict(dict(sources=[src], elements=elements))
    pupil = jones_pupil(scene, "source", "back", direction="backward")
    assert pupil.present.all()
    assert np.ptp(pupil.opl_mm) < 1e-10
    # dOmega / solid angle. The tangent lens has dA/dOmega = F²/u³.
    # Choose incident amplitude proportional to u^(3/2) on the flat pupil
    # so the uncoated reference sphere has uniform amplitude.
    return pupil, np.repeat(weights / (2 * angles), angles)


def _focus(pupil, weights, incident, point):
    """Refocus on the return side. Distances use 1/k, omitting the common Debye prefactor."""
    # Monitor coordinates keep the original y, Jones output reverses it.
    xy = pupil.xy_mm * [1, -1]
    directions = np.column_stack((-xy, np.full(len(xy), F)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    # Shortest rotation from axial z to each direction. Its first two
    # columns rotate the transverse field onto the reference sphere.
    turn = np.eye(3, 2) - ((directions + [0, 0, 1]) / (1 + directions[:, 2:3]))[:, :, None] * directions[:, None, :2]
    field = pupil.matrix @ incident
    phase = np.exp(1j * (directions @ point))
    # Project against each Cartesian point receiver's reciprocal pupil.
    return np.array([reciprocal_overlap(field, phase[:, None] * turn[:, j], weights) for j in range(3)])


def _bessel(n, x):
    """J_n for |x| < 2 from its absolutely convergent series."""
    return sum((-1)**m * (x / 2)**(2*m + n) / (math.factorial(m) * math.factorial(m + n)) for m in range(14))


def _richards_wolf(p, s, incident, point):
    """Independent 1-D integrals after analytical integration over azimuth."""
    x, y, z = point
    alpha = math.atan2(y, x)
    radial = np.array([math.cos(alpha), math.sin(alpha)])
    # Mirror inversion and backward right-handed axes, in one operation.
    a = incident * [-1, 1]
    # Project the meridional electric vector onto the focal x,y plane
    # (factor u) and z (factor sin theta). The m=0,1,2 harmonics acquire
    # (-i)^m J_m because k points inward at the converging pupil.
    nodes, weights = np.polynomial.legendre.leggauss(42)
    u = C_MIN + (1 - C_MIN) * (nodes + 1) / 2
    sine = np.sqrt(1 - u*u)
    q = math.hypot(x, y) * sine
    w = weights * np.exp(1j * z * u) / 2
    mean = w @ ((p * u + s) * _bessel(0, q)) / 2
    diff = -w @ ((p * u - s) * _bessel(2, q)) / 2
    longitudinal = -1j * (w @ (p * sine * _bessel(1, q)))
    along = radial @ a
    return np.r_[mean * a + diff * (2 * along * radial - a), longitudinal * along]


@pytest.mark.parametrize("p,s", [(1., 1.), (0.5 * np.exp(1j * np.pi / 6), 0.9)])
def test_vectorial_focus_of_reflected_pupil(p, s):
    pupil, weights = _reflected_pupil(p, s)
    for hand in (0, -1, 1):
        incident = np.array([1, 1j * hand]) / math.sqrt(1 + hand**2)
        # At focus J0(0)=1, J1(0)=J2(0)=0 and mean(u)=(1+C_MIN)/2.
        expected = (p * (1 + C_MIN) / 2 + s) / 2
        centre = _focus(pupil, weights, incident, [0, 0, 0])
        np.testing.assert_allclose(centre, expected * np.r_[incident * [-1, 1], 0], atol=2e-13, rtol=0)
        point = [1.6, -0.7, 0.9]
        off_axis = _focus(pupil, weights, incident, point)
        np.testing.assert_allclose(off_axis, _richards_wolf(p, s, incident, point), atol=2e-13, rtol=0)
        assert abs(off_axis[2]) > 0.03
        assert abs(off_axis[:2] @ [incident[1], incident[0]]) > 0.001


def test_spatially_selected_gaussian_extinction():
    """A half-wave plate covers the Gaussian tail beyond one standard deviation.

    The analyzer passes either the unmodified core or the rotated tail. In
    the collimated limit, overlap amplitude with the original Gaussian equals
    the selected intensity fraction. The fibre therefore doubles ER in dB.
    """
    axis = [1, 0, 0]
    src = dict(name="beam", type="gaussian", position=[0, 0, 0], axis=axis, waist_diameter=1,
               rays=1000, wavelength_nm=780, polarization=dict(linear_deg=0), polarization_basis="lp01")
    # 1/e² radius 0.5 mm gives sigma = 0.25 mm. The other three edges
    # are at least eight sigma away. Total travel is 0.004 Rayleigh ranges.
    elements = [
        dict(name="edge", type="waveplate", position=[1, 2.25, 0], axis=axis, size=[4, 4],
             retardance="half", fast_axis_deg=45),
        dict(name="P", type="polarizer", position=[2, 0, 0], axis=axis, diameter=8, transmission_axis_deg=0),
        monitor(3, diameter=8),
        dict(name="out", type="detector", position=[4, 0, 0], axis=axis, diameter=8, mode_field_diameter=1),
    ]
    scene = scene_from_dict(dict(sources=[src], elements=elements))
    result = extinction(scene, "beam", "P", "back", "out", width_mm=4, samples=80)
    tail = math.erfc(1 / math.sqrt(2)) / 2
    for channel, expected in (("desired", 1 - tail), ("leakage", tail)):
        row = result[channel]
        # The sharp edge is discretized. Check sampling against the exact
        # Gaussian integral, then projection against the sampled fraction.
        assert row["pupil_power"] == pytest.approx(expected, abs=0.005)
        for key in ("coupled_power", "reciprocal_coupled_power"):
            assert row[key] == pytest.approx(row["pupil_power"]**2, abs=0.001)
    assert result["enhancement_db"] == pytest.approx(10 * math.log10((1-tail) / tail), abs=0.15)
