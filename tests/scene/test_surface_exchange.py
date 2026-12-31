"""Extended surface exchange for folded, tilted, coated and synthetic prescriptions."""

import math

import numpy as np
import pytest
import yaml

from optomech.scene import SceneError
from optomech.sequential.exchange import (
    Face,
    System,
    convert,
    from_optiland,
    read_system,
    system_from_dict,
    to_optiland,
)


def _system(*faces):
    return System(
        "Fold",
        4.0,
        [486.1, 587.5618, 656.3],
        [Face(thickness=math.inf), Face(stop=True, thickness=5.0), *faces, Face()],
    )


def _write(tmp_path, system, suffix):
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(system.data()))
    path = tmp_path / ("test" + suffix)
    convert(source, path, strict=True)
    return path


@pytest.mark.parametrize("suffix", [".zmx", ".seq", ".json"])
def test_model_and_fold(tmp_path, suffix):
    original = _system(
        Face(radius=25, material=1.54, abbe=64.0, thickness=2.0),
        Face(thickness=10.0),
        Face(radius=-60, mirror=True, thickness=-5.0),
    )
    saved = _write(tmp_path, original, suffix)
    recovered = read_system(saved, [])
    assert recovered == original
    assert recovered.surfaces[2].index(587.5618) == pytest.approx(1.54, abs=1e-14)
    with pytest.raises(SceneError, match="singlet YAML"):
        recovered.native()


@pytest.mark.parametrize("suffix", [".zmx", ".seq", ".json"])
@pytest.mark.parametrize("persist", [False, True])
def test_rotated_frames(tmp_path, suffix, persist):
    original = _system(
        Face(coordinate_break=persist, decenter_mm=[2.0, -3.0], tilt_deg=[5.0, -8.0, 12.0], thickness=20.0),
        Face(radius=80, mirror=True, thickness=-15.0),
    )
    recovered = read_system(_write(tmp_path, original, suffix), [])

    def optical_frames(system):
        return [
            (origin, rotation)
            for face, (origin, rotation) in zip(system.surfaces[1:], system.frames(), strict=True)
            if not face.coordinate_break
        ]

    for (o1, r1), (o2, r2) in zip(optical_frames(original), optical_frames(recovered), strict=True):
        np.testing.assert_allclose(o1, o2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(r1, r2, rtol=0, atol=1e-12)


def test_explicit_scbd_in_cm(tmp_path):
    path = tmp_path / "scbd.zmx"
    path.write_text("""MODE SEQ
UNIT CM
WAVM 1 0.5 1
ENPD 0.4
SURF 0
DISZ INFINITY
SURF 1
STOP
DISZ 1
SURF 2
SCBD 1 0 0 0.4 0 0 90 0
SCBD 2 0 0 0 0 0 -90 0
DISZ 2
SURF 3
""")
    loaded = read_system(path, [])
    assert loaded.surfaces[2].coordinate_break and loaded.surfaces[4].coordinate_break
    frames = list(loaded.frames())
    np.testing.assert_allclose(frames[-1][0], [4.0, 0.0, 30.0], atol=1e-13)
    np.testing.assert_allclose(frames[2][1][:, 2], [1.0, 0.0, 0.0], atol=1e-13)
    path.write_text(path.read_text().replace("SCBD 2 0 0", "SCBD 2 0 2"))
    with pytest.raises(SceneError, match="pickup"):
        read_system(path, [])


def test_fresnel_and_simple_coatings(tmp_path):
    original = _system(
        Face(material="N-BK7", coating="FRESNEL", thickness=3.0), Face(transmittance=0.6, reflectance=0.3, thickness=20)
    )
    assert from_optiland(to_optiland(original)) == original
    with pytest.raises(SceneError, match="coating"):
        _write(tmp_path, original, ".zmx")
    with pytest.raises(SceneError, match="transmittance"):
        original.configured({3: {"reflectance": 0.41}})


def test_checked_copy_and_overrides():
    data = _system(Face(thickness=4, material="N-BK7", asphere=[1e-9]), Face(thickness=2.0)).data()
    original = system_from_dict(data)
    assert data["kind"] == "sequential-surfaces"
    updated = original.configured({"2": {"thickness": 5.0}})
    updated.surfaces[2].asphere[0] = 0.0
    original.surfaces[2].asphere[0] = 1e-6
    assert data["surfaces"][2]["asphere"] == [1e-9]
    assert original.surfaces[2].thickness == 4.0
    assert updated.surfaces[2].thickness == 5.0
    assert updated.surfaces[2].asphere == [0.0]
    for bad in (
        {2: {"radius": 0}},
        {-1: {"thickness": 5}},
        {"1": {"stop": True}, 1: {"stop": False}},
        {2: {"unknown": 5}},
        {1: {"coordinate_break": True}},
        {4: {"stop": True}},
    ):
        with pytest.raises(SceneError):
            original.configured(bad)


def test_optiland_extended_json(tmp_path):
    io = pytest.importorskip("optiland.fileio")
    original = _system(
        Face(material=1.58, abbe=46.0, thickness=2.0, coating="FRESNEL"),
        Face(thickness=20.0, tilt_deg=[0.0, 3.0, 0.0], decenter_mm=[0.0, 1.0]),
        Face(radius=-80, mirror=True, thickness=-10.0, reflectance=0.83, transmittance=0.11),
    )
    optic = io.load_optiland_file(str(_write(tmp_path, original, ".json")))
    for wl in original.wavelengths_nm:
        index = float(np.asarray(optic.surfaces[2].material_post.n(wl / 1000)).item())
        assert original.surfaces[2].index(wl) == pytest.approx(index, abs=1e-14)
    path = tmp_path / "saved.json"
    io.save_optiland_file(optic, str(path))
    recovered = read_system(path, [])
    assert recovered.surfaces[4].mirror
    assert recovered.surfaces[4].reflectance == pytest.approx(0.83)
    assert recovered.surfaces[3].tilt_deg == pytest.approx([0.0, 3.0, 0.0])
    assert recovered.surfaces[2].coating == "FRESNEL"
