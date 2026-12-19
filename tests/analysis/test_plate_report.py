"""A catalog plate's ignored substrate is explicit where light reaches it."""

from physics_bench import CHIEF_ONLY

from optomech import scene_from_dict, summarize, trace


def test_bsn11_substrate_warning():
    plate = dict(name="pickoff", part="BSN11", position=[50, 0, 0], yaw_deg=135)
    scene = scene_from_dict(dict(sources=[dict(CHIEF_ONLY, wavelength_nm=780)], elements=[plate]))
    report = summarize(scene, trace(scene), collisions="primitives")
    assert any("pickoff" in msg and "BSN11" in msg and "1.6 mm" in msg and "30 arcmin" in msg
               for msg in report["diagnostics"])
