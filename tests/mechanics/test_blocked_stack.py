"""A post holder, post or base that stops a beam: the blocked-ray line says what to change (the stack's top against
the beam, and the posts and holders that reach it), and an out-of-reach stack's own collisions are one cause."""

from physics_bench import CHIEF_ONLY, STACK, TABLE

from optomech import scene_from_dict, summarize, trace

TALL = {**STACK, "post": "TR75/M", "post_holder": "PH75/M"}


def _report(elements, sources):
    scene = scene_from_dict({"table": TABLE, "sources": sources, "elements": elements})
    return summarize(scene, trace(scene), collisions="primitives")


def _blocked(report):
    return [d for d in report["diagnostics"] if "are stopped by" in d]


def test_an_out_of_reach_holder_that_blocks_its_own_beam_says_what_reaches():
    """TR75/M in PH75/M on BA1S/M at a 75 mm beam (the EDU-QE1 draft): the holder's top is 10 + 75 = 85 mm, 10 mm
    above the beam, and the stack reaches 113.9 to 172.1 mm; PH30/M with TR30/M reaches 75 mm."""
    lens = {"name": "lens", "part": "LA1509", "position": [50, 0, 75], "axis": [1, 0, 0], "mount": TALL}
    src = {**CHIEF_ONLY, "rays": 20, "diameter": 1.0, "position": [0, 0, 75], "wavelength_nm": 633}
    out = _report([lens], [src])
    line = _blocked(out)
    assert len(line) == 1 and "post holder of 'lens' (PH75/M)" in line[0], line
    assert "Its top is at 85.0 mm, 10.0 mm above the beam at 75 mm" in line[0], line
    # the stacks that reach it come from the catalog, nearest first (PH40/M with TR20/M and TR30/M reach it as well)
    assert "PH75/M with TR75/M reach 113.9 to 172.1 mm" in line[0] and "mm; PH30/M with TR30/M " in line[0] \
        and "reach it" in line[0], line
    # the stack's own collisions follow from that one cause: kept in 'collisions', left out of the diagnostics
    own = [c for c in out["collisions"] if c["a"]["element"] in ("lens", "table")
           and c["b"]["element"] in ("lens", "table")]
    assert own, out["collisions"]
    assert not any(c["message"] in out["diagnostics"] for c in own), out["diagnostics"]
    assert sum("out of reach" in d for d in out["diagnostics"]) == 1


def test_a_holder_that_blocks_another_beam_gives_its_top_against_the_rays():
    """A lens on PH30/M on BA1S/M (top 10 + 30 = 40 mm) stands in the path of a second beam at 30 mm: its top is
    10 mm above those rays."""
    lens = {"name": "L", "part": "LA1509", "position": [50, 0, 75], "axis": [1, 0, 0], "mount": STACK}
    hi = {**CHIEF_ONLY, "name": "hi", "position": [0, 0, 75], "wavelength_nm": 633}
    lo = {**CHIEF_ONLY, "name": "lo", "position": [0, 0, 30], "wavelength_nm": 633}
    line = _blocked(_report([lens], [hi, lo]))
    assert len(line) == 1 and "post holder of 'L' (PH30/M)" in line[0], line
    assert "Its top is at 40.0 mm, 10.0 mm above the rays it stops (30.0 mm high)" in line[0], line
    assert "move 'L' out of their path" in line[0], line
