"""wave.power.launch_shares: a beamlet's share of its uncut launch field, cached per launch."""

import numpy as np
from physics_bench import det, gaussian

from optomech.scene import scene_from_dict
from optomech.wave import power
from optomech.wave.launch import launch


def _launch():
    scene = scene_from_dict({"sources": [gaussian(0.5, rays=400)], "elements": [det(100.0)]})
    return launch(scene.sources[0], 100.0)


def test_the_shares_do_not_depend_on_which_rows_were_asked_before():
    """The cache once summed only the rows asked, over that call's candidate pairs, so a row's last bits depended on
    what the process had asked before (the golden traces' beam_share, run in another order)."""
    L, width = _launch(), 0.05
    few, every = np.arange(0, 400, 7), np.arange(400)
    power._LAUNCH_SHARES.clear()
    first_few = power.launch_shares(L, width, few)
    then_all = power.launch_shares(L, width, every)
    power._LAUNCH_SHARES.clear()
    all_first = power.launch_shares(L, width, every)
    assert then_all.tobytes() == all_first.tobytes()
    assert first_few.tobytes() == all_first[few].tobytes()
    power._LAUNCH_SHARES.clear()
