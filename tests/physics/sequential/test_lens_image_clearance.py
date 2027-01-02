"""A narrow illuminated pupil cannot certify physical detector clearance."""

import math

import pytest

from optomech.sequential.design import PreparedPrescription
from optomech.view.lens import calculate, system


@pytest.fixture
def meniscus():
    return dict(
        name="Meniscus", N=2, pupil=2, stop=1, rays=32,
        R1=25, T1=4, M1="N-BK7", D1=20, K1=0,
        R2=50, T2=3, M2="Air", D2=20, K2=0,
        spec=dict(fields=[[2, 0]], waves=[587.6], ww=[1], fw=[1], primary=1),
    )


@pytest.mark.parametrize("strategy", ["active-set", "projected", "poll"])
@pytest.mark.parametrize("custom", [True, False])
def test_solver_stops_before_unilluminated_edge(meniscus, strategy, custom):
    # Both the image gap and the off-axis centroid decrease towards the glass.
    result = calculate("solve", dict(
        p=meniscus, strategy=strategy, optimization=32, verification=53,
        bounds={"T2": [.1, 4]}, custom=custom, formula="T2",
        goals=[dict(measure="centroid_x_mm", target=0, weight=1)],
    ))
    sag = 50 - math.sqrt(50**2 - 10**2)
    assert sag < result["design"]["p"]["T2"] < sag + .001
    assert result["run"]["pupil"]["ok"]


def test_verification_checks_glass_beyond_free_stop(meniscus):
    sag = 50 - math.sqrt(50**2 - 10**2)
    p = dict(meniscus, N=3, T2=.4, R3=None, T3=sag - .4, M3="Air", D3=4, K3=0)
    # General prescriptions can still trace a mathematical image plane.
    assert PreparedPrescription(system(p), rays=32).trace()["by_source"]
    with pytest.raises(ValueError, match="image plane intersects S2"):
        calculate("trace", dict(p=p, verify=True))
    p["T3"] += .01
    assert calculate("trace", dict(p=p, verify=True))["pupil"]["ok"]


def test_verification_checks_interior_asphere_peak(meniscus):
    # z = .04 r² - .0004 r⁴ vanishes at the edge and peaks at 1 mm at r²=50.
    p = dict(meniscus, R2=None, A2=[.04, -.0004], T2=.9)
    with pytest.raises(ValueError, match="image plane intersects S2"):
        calculate("trace", dict(p=p, verify=True))
    assert calculate("trace", dict(p=dict(p, T2=1.1), verify=True))["pupil"]["ok"]


def test_joint_solver_clears_cold_detector(meniscus):
    env = dict(
        reference=20, aggregation="mean", glassCTE=0, spacerCTE=0, detectorCTE=100, dnDT=0,
        cases=[dict(name="Cold", temperature=-80, weight=1, optimize=True, verify=True)],
    )
    result = calculate("solve", dict(
        p=meniscus, environment=env, optimization=32, verification=53,
        bounds={"T2": [.1, 4]}, custom=False,
        goals=[dict(measure="centroid_x_mm", target=0, weight=1)],
    ))
    sag = 50 - math.sqrt(50**2 - 10**2)
    assert sag < .99 * result["design"]["p"]["T2"] < sag + .001
    assert result["run"]["verificationConditions"][0]["ok"]
