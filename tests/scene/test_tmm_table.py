"""TMM scene validation and power tables across heterogeneous trace batches."""

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det

from optomech import SceneError, scene_from_dict, trace
from optomech.engine.kernels import pack_geometry
from optomech.engine.trace import trace_many


def _data(wavelengths=(500, 600)):
    # An unpolarized beam with equal initial s and p power. The second wavelength has a
    # different transmitted fraction. All four coefficients are in tangential convention.
    rows = [[[0, 0, 0, 0, 0.3, 0, 0.4 + 0.1 * i, 0]] * 3 for i in range(len(wavelengths))]
    plate = dict(name="film", type="beamsplitter", position=[30, 0, 0], yaw_deg=180, diameter=25,
                 thickness=5, substrate=1.5, tmm=dict(wavelengths_nm=list(wavelengths),
                 substrate_indices=[1.5] * len(wavelengths), front=rows, back=rows))
    sources = [dict(CHIEF_ONLY, name=f"s{i}", wavelength_nm=nm) for i, nm in enumerate(wavelengths)]
    return dict(sources=sources, elements=[plate, det(60)])


def test_batch_uses_each_table_wavelength_and_both_polarizations():
    data = _data()
    # The other scene's 450 nm source lies outside this scene's coating spectrum.
    data["elements"].insert(0, dict(det(10), type="filter", name="F",
                                   transmittance=dict(wavelengths_nm=[500, 600], values=[1., 1.])))
    scenes = [scene_from_dict(data), scene_from_dict(_data((450,)))]
    # Two filter samples and 3 angles per side per wavelength. Bare surfaces take no columns.
    assert pack_geometry(scenes[0].traced_surfaces, [])[-1].shape == (8, 2 + 3 * 2 * 2)
    for scene, result in zip(scenes, trace_many(scenes)):
        hits = result.detector_hits["det"]
        alone = trace(scene).detector_hits["det"]
        np.testing.assert_array_equal(hits["power"], alone["power"])
        for i, src in enumerate(scene.sources):
            mask = hits["wavelength_nm"] == src.wavelength_nm
            assert hits["power"][mask].sum() == pytest.approx((0.3**2 + (0.4 + 0.1 * i)**2) / 2)


@pytest.mark.parametrize("change", [
    {"substrate_indices": [1.4, 1.4]}, {"substrate_indices": [1.5]},
    {"wavelengths_nm": [600, 500]}, {"front": []}, {"back": [[None]]},
])
def test_invalid_table(change):
    data = _data()
    data["elements"][0]["tmm"].update(change)
    with pytest.raises(SceneError, match="tmm"):
        scene_from_dict(data)


@pytest.mark.parametrize("setting", ["phase_deg", "reflectance", "sp_phase_deg", "transmittance"])
def test_film_owns_power_and_phase(setting):
    data = _data()
    data["elements"][0][setting] = 0.5
    with pytest.raises(SceneError, match="tmm"):
        scene_from_dict(data)
