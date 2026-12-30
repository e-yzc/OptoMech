import math

import pytest
import yaml

from optomech.scene import SceneError
from optomech.view.documents import _SceneDoc

BENCH = """
table: {part: MB4560/M, corner: [-112.5, -137.5]}
sources:
  - {name: S, type: collimated, position: [0,0,75], axis: [1,0,0], diameter: 0.02, wavelength_nm: 633, rays: 1}
elements:
  - name: M
    part: BB1-E02
    position: [100, 0, 75]
    yaw_deg: 135
    mount: {optic_mount: KM100, post: TR30/M, post_holder: PH30/M, base: BA1S/M}
  - {name: cam, type: detector, position: [99,100,75], axis: [0,1,0], diameter: 50}
optimize:
  variables: [{of: M, vary: yaw_deg, range: 1}]
  targets: [{at: cam, measure: centroid_mm, target: [0, 0]}]
"""


def test_mounted_optimization_draft_save_and_undo(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_text(BENCH)
    doc = _SceneDoc(path, None, "cpu")
    saved = doc.current()
    version = saved["version"]
    lo, hi = saved["elements"][0]["adjustment_limits"]["adjust_yaw_deg"]
    variable = {"of": "M", "vary": "adjust_yaw_deg", "min": lo, "max": hi}
    with pytest.raises(SceneError, match="exceeds mount travel"):
        doc.optimize({"entries": [], "variables": [{**variable, "max": hi+1}]}, version)
    result = doc.optimize({"entries": [], "variables": [variable]}, version)
    assert result["converged"]
    change, = result["entries"]
    assert change["changes"] == {"adjust_yaw_deg": pytest.approx(math.degrees(math.atan(.01))/2, abs=1e-6)}
    assert path.read_text() == BENCH
    doc.edit({"op": "save", "entries": [change]}, version)
    expected = yaml.safe_load(BENCH)
    expected["elements"][0].update(change["changes"])
    assert yaml.safe_load(path.read_text()) == expected
    doc.edit({"op": "undo"}, doc.current()["version"])
    assert path.read_text() == BENCH
