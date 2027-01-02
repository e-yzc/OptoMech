"""The placement optimizer on tiny scenes whose solution is closed form: foci, collimation, mirror turns, fibre
alignment, limits, sensitivity, errors, and the file it writes."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, EXAMPLE, FIBRE, HYPERBOLA, det, fibre_pair, gaussian, ideal, solve

from optomech import SceneError, scene_from_dict


def by_name(solved):
    return {e["name"]: e for e in [*solved["sources"], *solved["elements"]]}


@pytest.mark.parametrize("target", [
    {"measure": "rms_radius_mm"},
    {"measure": "wavefront_rms_waves", "reference": "focus"},
], ids=["spot", "wavefront"])
def test_optimizer_finds_the_focus_of_a_stigmatic_lens(target):
    r, n, t, x0 = HYPERBOLA["r"], HYPERBOLA["n"], HYPERBOLA["t"], 20.0
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": math.inf, "r2": -r, "conic2": -n * n}
    focus = x0 + t / 2 + r / (n - 1)
    result, solved = solve([lens, det(focus - 3.7)], [{"of": "det", "vary": "x", "range": 10}], [{"at": "det", **target}])
    assert result["converged"] and result["all_targets_met"] and result["diagnostics"] == []
    assert by_name(solved)["det"]["position"][0] == pytest.approx(focus, abs=2e-6)  # written to 1 nm
    assert result["variables"][0]["value"] == by_name(solved)["det"]["position"][0]
    assert result["targets"][0]["value"] == pytest.approx(0, abs=1e-6) and result["targets"][0]["start"] > 0.1


@pytest.mark.parametrize("target", [
    {"measure": "divergence_rms_mrad"},
    {"measure": "wavefront_rms_waves", "reference": "plane"},
], ids=["divergence", "wavefront"])
def test_optimizer_collimates_a_point_source(target):
    # The same lens the other way round: light from the focus of the hyperbolic face leaves the flat face collimated.
    r, n, t = HYPERBOLA["r"], HYPERBOLA["n"], HYPERBOLA["t"]
    src = {"name": "src", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 8,
           "wavelength_nm": 780, "rays": 300}
    right = r / (n - 1) + t / 2
    lens = {"name": "L", "type": "lens", "position": [right + 1.3, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": r, "conic1": -n * n, "r2": math.inf}
    result, solved = solve([lens, det(200, diameter=40)], [{"of": "L", "vary": "along_axis", "range": 5}],
                           [{"at": "det", **target}], source=src)
    assert result["all_targets_met"]
    assert by_name(solved)["L"]["position"][0] == pytest.approx(right, abs=2e-6)
    assert result["variables"][0]["change"] == pytest.approx(-1.3, abs=2e-6)


def test_optimizer_turns_a_mirror_onto_a_detector():
    # A mirror whose normal is at angle p sends a +x ray out at 2 p + 180 degrees. The detector is at 10, 50 from it.
    mirror = {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4}
    result, solved = solve([mirror, det(110, 50, axis=(0, 1, 0), diameter=40)], [{"of": "M", "vary": "yaw_deg", "min": 120, "max": 140}],
                           [{"at": "det", "measure": "centroid_mm"}], source=CHIEF_ONLY)
    assert result["all_targets_met"]
    assert by_name(solved)["M"]["yaw_deg"] == pytest.approx((math.degrees(math.atan2(50, 10)) + 180) / 2, abs=2e-6)


def test_optimizer_targets_the_light_of_one_source():
    # Two beams through one lens land f tan(angle) apart in its focal plane. The detector is moved onto the tilted one.
    f, angle = 50.0, math.radians(1.0)
    sources = [{**CHIEF_ONLY, "name": "on_axis", "diameter": 4, "rays": 60},
               {**CHIEF_ONLY, "name": "tilted", "axis": [math.cos(angle), math.sin(angle), 0], "diameter": 4, "rays": 60}]
    result, solved = solve([ideal(10, f, diameter=20), det(10 + f, diameter=10)], [{"of": "det", "vary": "y", "range": 3}],
                           [{"at": "det", "measure": "centroid_mm", "source": "tilted"}], sources=sources)
    assert result["all_targets_met"] and result["targets"][0]["source"] == "tilted"
    assert by_name(solved)["det"]["position"][1] == pytest.approx(f * math.tan(angle), abs=2e-6)


def test_optimizer_stops_at_a_limit_and_says_so():
    f = 100.0
    result, solved = solve([ideal(10, f, diameter=20), det(10 + f - 5)], [{"of": "det", "vary": "x", "range": 2}],
                           [{"at": "det", "measure": "rms_radius_mm"}])
    assert by_name(solved)["det"]["position"][0] == pytest.approx(10 + f - 3)
    assert result["variables"][0]["at_limit"] and not result["all_targets_met"]
    assert any("x of 'det' stopped at its limit of +2 mm" in d for d in result["diagnostics"])
    assert any("Target rms_radius_mm at 'det' is 0.1697" in d for d in result["diagnostics"])  # 8 mm beam radius x 3 / 100, / sqrt(2)


def test_optimizer_names_what_the_targets_cannot_decide():
    # In a collimated beam only the distance from lens to detector matters, and the detector's height not at all.
    f = 100.0
    variables = [{"of": "O", "vary": "x", "range": 5}, {"of": "det", "vary": "x", "range": 5}, {"of": "det", "vary": "z", "range": 1}]
    result, solved = solve([ideal(10, f, diameter=20), det(10 + f - 2)], variables, [{"at": "det", "measure": "rms_radius_mm"}])
    assert result["all_targets_met"]
    assert by_name(solved)["det"]["position"][0] - by_name(solved)["O"]["position"][0] == pytest.approx(f, abs=4e-6)
    together = [d for d in result["diagnostics"] if "do not separate" in d]
    assert len(together) == 1 and "x of 'O' by +1 mm" in together[0] and "x of 'det' by +1 mm" in together[0]
    assert any("z of 'det' has almost no effect" in d for d in result["diagnostics"])


def test_optimizer_changes_only_the_numbers_in_the_file():
    from optomech.optimize.solver import optimize

    text = """\
# my bench
sources:
  - {name: src, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 4, wavelength_nm: 633, rays: 100}
elements:
  - {name: O, type: ideal_lens, focal_length: 100, diameter: 10, position: [10, 0, 0], axis: [1, 0, 0]}
  - name: det # the camera
    type: detector
    diameter: 5
    position: [103.0, 0, 0] # sensor plane
    axis: [1, 0, 0]
optimize:
  variables:
    - {of: det, vary: x, range: 20} # focus
  targets:
    - {at: det, measure: rms_radius_mm}
"""
    result, solved = optimize(text, use_vendor=False)
    assert solved == text.replace("[103.0, 0, 0]", "[110, 0, 0]")
    again, unchanged = optimize(solved, use_vendor=False)  # solving the solved scene moves nothing
    assert unchanged == solved and again["variables"][0]["change"] == 0 and again["all_targets_met"]


@pytest.mark.parametrize("variables, targets, message", [
    ([{"of": "nobody", "vary": "x", "range": 1}], None, "not a source or element"),
    ([{"of": "det", "vary": "tilt", "range": 1}], None, "'vary' must be one of"),
    ([{"of": "det", "vary": "x"}], None, "give either 'range'"),
    ([{"of": "det", "vary": "x", "min": 200, "max": 300}], None, "is outside min 200 and max 300"),
    ([{"of": "det", "vary": "yaw_deg", "range": 1}], None, "give it as 'yaw_deg'"),
    ([{"of": ["O", "det"], "vary": "along_axis", "range": 1}], None, "can only move together in x, y or z"),
    ([{"of": "det", "vary": "x", "range": 1}, {"of": ["O", "det"], "vary": "x", "range": 1}], None, "varied by more than one variable"),
    (None, [{"at": "O", "measure": "rms_radius_mm"}], "'at' must name a detector"),
    (None, [{"at": "det", "measure": "sharpness"}], "'measure' must be one of"),
    (None, [{"at": "det", "measure": "wavefront_rms_waves"}], "needs 'reference: focus'"),
    (None, [{"at": "det", "measure": "power"}], "needs a 'target'"),
    (None, [{"at": "det", "measure": "centroid_mm", "target": 0}], "'target' must be [x, y]"),
])
def test_optimize_block_errors_say_what_to_change(variables, targets, message):
    with pytest.raises(SceneError) as e:
        solve([ideal(10, 100.0), det(110)], variables or [{"of": "det", "vary": "x", "range": 1}],
              targets or [{"at": "det", "measure": "rms_radius_mm"}])
    assert message in str(e.value)


def test_optimizer_needs_light_on_its_targets_and_a_block_to_solve():
    from optomech.optimize.solver import optimize

    with pytest.raises(SceneError, match="no light reaches it"):
        solve([ideal(10, 100.0), det(110, y=30, diameter=1)], [{"of": "det", "vary": "x", "range": 1}],
              [{"at": "det", "measure": "rms_radius_mm"}])
    with pytest.raises(SceneError, match="has no 'optimize' block"):
        optimize(EXAMPLE.read_text(), use_vendor=False)


def test_optimizer_finishes_the_confocal_draft():
    # The draft has its lenses a nominal 25 mm from the fibres and its cube 0.2 deg off; fiber_confocal.yaml is the same
    # bench placed by hand from the vendor's back focal length (22.354 mm from the flat face, to 1 um).
    import yaml

    from optomech.optimize.solver import optimize

    examples = EXAMPLE.parent
    result, solved = optimize((examples / "fiber_confocal_draft.yaml").read_text(), use_vendor=False)
    got, by_hand = by_name(yaml.safe_load(solved)), by_name(yaml.safe_load((examples / "fiber_confocal.yaml").read_text()))
    assert result["all_targets_met"] and result["traces"] < 60
    assert got["C_in"]["position"] == pytest.approx(by_hand["C_in"]["position"], abs=1e-3)
    assert got["fiber_out"]["position"] == pytest.approx(by_hand["fiber_out"]["position"], abs=1e-3)
    assert got["BS"]["yaw_deg"] == pytest.approx(45, abs=1e-5)
    assert [t["value"] for t in result["targets"][:2]] == pytest.approx([0, 0], abs=1e-4)  # waves


# ---------------------------------------------------------------- sensitivity


def test_sensitivity_of_a_centroid_is_its_slope_and_tolerance_window():
    # A detector moved along its local x (world y here) by d sees the beam move by -d: slope -1, and the
    # centroid leaves a tolerance tol after a move of tol either way. Targeted at a monitor in front of a detector.
    monitor = {"name": "mon", "type": "monitor", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": 20}
    result, _ = solve([monitor, det(80)], [{"of": "mon", "vary": "y", "range": 1}],
                      [{"at": "mon", "measure": "centroid_mm", "tolerance": 0.01}], source=CHIEF_ONLY)
    s = result["sensitivity"]["variables"][0]
    assert s["slopes_per_unit"]["centroid_mm at 'mon'"] == pytest.approx([-1, 0], abs=1e-9)
    assert s["holds_targets"] == pytest.approx([-0.01, 0.01], abs=1e-9)
    assert s["limited_by"] == ["centroid_mm at 'mon'"] * 2


def test_sensitivity_of_a_focus_is_its_depth_within_tolerance():
    # Behind a perfect lens a ray at height h has slope h / f, so at a defocus dz the RMS spot is dz * rms(h) / f,
    # with h taken from the centroid. The spot reaches tol at dz = tol f / rms(h); rms(h) is that of the sunflower
    # the source launches (a / sqrt(2) for a filled disc, less the square of its small centroid offset).
    f, a, tol = 50.0, 8.0, 1e-3
    i = np.arange(300, dtype=np.float64)
    rr, phi = a * np.sqrt(i / 299), i * math.pi * (3 - math.sqrt(5))
    hv = np.stack([rr * np.cos(phi), rr * np.sin(phi)], -1)
    rms_h = float(np.sqrt(((hv - hv.mean(0)) ** 2).sum(-1).mean()))
    lens = {"name": "L", "type": "ideal_lens", "position": [20, 0, 0], "axis": [1, 0, 0], "focal_length": f, "diameter": 25}
    result, _ = solve([lens, det(20 + f)], [{"of": "det", "vary": "x", "range": 1}],
                      [{"at": "det", "measure": "rms_radius_mm", "tolerance": tol}])
    s = result["sensitivity"]["variables"][0]
    depth = tol * f / rms_h
    assert s["holds_targets"] == pytest.approx([-depth, depth], rel=1e-6)
    assert s["slopes_per_unit"] == {}  # a spread at zero target has no first-order slope


def test_optimizer_aligns_a_fibre_and_reports_its_tolerances():
    # From 10 um high and 1 mm too far, the fibre is moved back onto the image of the first: coupling 1. The
    # coupling stays within 1% while the fibre moves w sqrt(0.01) sideways or 2 zR sqrt(1/0.99 - 1) along the axis.
    src = gaussian(FIBRE, wavelength_nm=780, rays=400)
    zr = math.pi * FIBRE**2 / 780e-6
    result, solved = solve(fibre_pair(dx=1.0, dy=0.01),
                           [{"of": "fibre", "vary": "x", "range": 3}, {"of": "fibre", "vary": "y", "range": 0.05}],
                           [{"at": "fibre", "measure": "coupling"}], source=src)
    assert result["targets"][0]["value"] == pytest.approx(1, abs=1e-4)
    assert by_name(solved)["fibre"]["position"][:2] == pytest.approx([100, 0], abs=2e-3)
    assert result["diagnostics"] == []
    x, y = result["sensitivity"]["variables"]
    side = FIBRE * math.sqrt(-math.log(0.99))
    assert y["holds_targets"] == pytest.approx([-side, side], rel=0.02)
    depth = 2 * zr * math.sqrt(1 / 0.99 - 1)
    assert x["holds_targets"] == pytest.approx([-depth, depth], rel=0.02)


def test_optimizer_couples_a_spot_ten_mode_radii_off_the_core():
    # A spot offset d from the mode couples exp(-d^2 / w^2): 4e-44 at 10 mode radii, where 1 - coupling is flat.
    # -ln of it is d^2 / w^2, whose residual is linear in the offset, so the search walks straight back.
    src = gaussian(FIBRE, wavelength_nm=780, rays=200)
    result, solved = solve(fibre_pair(dy=10 * FIBRE), [{"of": "fibre", "vary": "y", "range": 2}],
                           [{"at": "fibre", "measure": "coupling"}], source=src)
    assert result["status"] == "converged" and result["targets"][0]["start"] < 1e-40
    assert result["targets"][0]["value"] == pytest.approx(1, abs=2e-4)
    assert by_name(solved)["fibre"]["position"][1] == pytest.approx(0, abs=2e-4)


def test_optimizer_says_when_the_spot_is_too_far_for_any_slope():
    # At 40 mode radii the overlap is exp(-1600): nothing in float64. No variable changes the coupling, so the
    # search has no direction and says so, with the offset, rather than calling the start a minimum.
    src = gaussian(FIBRE, wavelength_nm=780, rays=200)
    result, _ = solve(fibre_pair(dy=40 * FIBRE), [{"of": "fibre", "vary": "y", "range": 2}],
                      [{"at": "fibre", "measure": "coupling"}], source=src)
    assert result["status"] == "no_slope" and not result["converged"] and result["iterations"] == 0
    blind = [d for d in result["diagnostics"] if "no variable changes it" in d]
    assert len(blind) == 1 and "(40 mode radii)" in blind[0] and "centroid_mm target at 'fibre'" in blind[0]
    assert not any("has almost no effect" in d for d in result["diagnostics"])


def test_optimizer_finds_the_compromise_between_two_couplings():
    # Two fibres at y = +-w image to -+w; one output fibre on its y. Coupling exp(-(y -+ w)^2 / w^2) each, so the sum
    # of the two shortfalls is lower with the fibre on one image (1 - e^-4 = 0.98) than between them (2 (1 - e^-1)
    # = 1.26), while -ln of the product, 2 (y^2 + w^2) / w^2, is least midway, at e^-1 each: both meet min 0.3.
    sources = [gaussian(FIBRE, wavelength_nm=780, rays=200, name=n, position=[0, y, 0]) for n, y in (("a", FIBRE), ("b", -FIBRE))]
    targets = [{"at": "fibre", "measure": "coupling", "source": n, "tolerance": 0.7} for n in ("a", "b")]
    # gain_stop 1e-7: to the digits, where the minimum is
    variables = [{"of": "fibre", "vary": "y", "range": 0.1}]
    result, solved = solve(fibre_pair(dy=-FIBRE), variables, targets, sources=sources, gain_stop=1e-7)
    assert [t["start"] for t in result["targets"]] == pytest.approx([1, math.exp(-4)], abs=2e-3)
    assert by_name(solved)["fibre"]["position"][1] == pytest.approx(0, abs=1e-4)
    assert [t["value"] for t in result["targets"]] == pytest.approx([math.exp(-1)] * 2, abs=2e-3)
    assert result["all_targets_met"]
    # At the default GAIN_STOP (1e-4) the search stops where the merit is within about 1e-4 of that: with a tolerance
    # of 0.7 that is y^2 / w^2 ~ 1e-4, about a hundredth of the mode radius.
    quick, solved = solve(fibre_pair(dy=-FIBRE), variables, targets, sources=sources)
    assert quick["all_targets_met"] and quick["iterations"] < result["iterations"]
    assert quick["merit"]["end"] == pytest.approx(result["merit"]["end"], rel=2e-4)
    assert by_name(solved)["fibre"]["position"][1] == pytest.approx(0, abs=0.02 * FIBRE)


def test_optimizer_keeps_a_lens_in_front_of_the_detector():
    # The lens collimates its source's light at x = 53, past the detector at 45. The search stops it where its flat
    # face is 0.1 mm before the detector plane (position 45 - 3 - 0.1), and says why.
    from optomech.optimize import solver as opt

    r, n, t = HYPERBOLA["r"], HYPERBOLA["n"], HYPERBOLA["t"]
    src = {"name": "src", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0], "half_angle_deg": 8,
           "wavelength_nm": 780, "rays": 100}
    lens = {"name": "L", "type": "lens", "position": [30, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": r, "conic1": -n * n, "r2": math.inf}
    result, solved = solve([lens, det(45, diameter=40)], [{"of": "L", "vary": "along_axis", "range": 30}],
                           [{"at": "det", "measure": "divergence_rms_mrad"}], source=src)
    assert by_name(solved)["L"]["position"][0] == pytest.approx(45 - t / 2 - 0.1, abs=1e-6)
    v = result["variables"][0]
    assert v["at_limit"] and v["stopped_by"] == "det"
    assert any("along_axis of 'L' stopped at +11.9 mm, where 'L' reaches the plane of detector 'det'" in d
               for d in result["diagnostics"])
    # Moved past it by several variables together, the result names it.
    import yaml

    text = yaml.safe_dump({"sources": [src], "elements": [lens, det(45, diameter=40)], "optimize": {
        "variables": [{"of": "L", "vary": "x", "range": 30}], "targets": [{"at": "det", "measure": "divergence_rms_mrad"}]}})
    problem = opt._Problem(text)
    past = scene_from_dict({"sources": [src], "elements": [{**lens, "position": [46, 0, 0]}, det(45, diameter=40)]})
    found = opt._crossings(problem, past)
    assert len(found) == 1 and "'L' ended 1 mm behind the plane of detector 'det' (it started 15 mm in front" in found[0]
    assert opt._crossings(problem, problem.scene) == []
