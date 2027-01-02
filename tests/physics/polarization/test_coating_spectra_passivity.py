"""A coating whose curves move with the angle of incidence (n_eff) is read off its design angle at lambda / s(theta),
held at each table's end values beyond it: reflectance + transmittance must stay at most 1 on those extended curves,
or a tilted splitter gives out more than it takes in."""

import numpy as np
import pytest

from optomech.scene import SceneError, scene_from_dict

R = {"wavelengths_nm": [500, 610], "values": [0.8, 0.8], "n_eff": 2.0, "aoi_deg": 0}
T = {"wavelengths_nm": [500, 610, 650], "values": [0.2, 0.2, 1.0], "n_eff": 2.0, "aoi_deg": 0}


def _splitter(**coating):
    src = {"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 2,
           "wavelength_nm": 600}
    bs = {"name": "BS", "type": "beamsplitter", "position": [50, 0, 0], "axis": [-1, 1, 0], "diameter": 25,
          **coating}
    return scene_from_dict({"sources": [src], "elements": [bs]})


def test_tables_of_different_ends_are_refused_where_the_shift_reads_past_one():
    """At 60 deg (n_eff 2) s = sqrt(1 - 0.75 / 4) = 0.901: 600 nm reads the curves at 665.6 nm, past the reflectance
    table's end (held at 0.8) and the transmittance's (1.0): 1.8 of the input. The sum on the extended curves is
    largest at 650 nm, the transmittance's last sample: 0.8 + 1.0."""
    with pytest.raises(SceneError, match=r"'BS'.*1\.8 on the design curve at 650 nm.*'reflectance' table"):
        _splitter(reflectance=R, transmittance=T)


def test_the_same_tables_with_common_ends_conserve_energy_at_every_angle():
    """Both tables to 650 nm: R 0.8 and T 0.2 at every wavelength of the design curve, so R + T = 1 at any angle."""
    surface = _splitter(reflectance={**R, "wavelengths_nm": [500, 650]}, transmittance={**T, "values": [0.2, 0.2, 0.2]},
                        ).elements[0].surfaces[0]
    theta = np.linspace(0, 89, 90)
    total = [surface.reflectance.at_angle(600, t)[0] + surface.transmittance.at_angle(600, t)[0] for t in theta]
    assert np.max(total) == pytest.approx(1.0, abs=1e-12)


def test_the_p_light_of_an_s_and_p_coating_is_held_to_the_same_bound():
    """The s light's curves conserve energy; the p light's are the tables above: refused, naming the p side."""
    s = {"wavelengths_nm": [500, 650], "values": [0.5, 0.5], "n_eff": 2.0, "aoi_deg": 0}
    with pytest.raises(SceneError, match=r"'BS': reflectance\.p \+ transmittance\.p is 1\.8 .* at 650 nm"):
        _splitter(reflectance={"s": s, "p": R}, transmittance={"s": s, "p": T})
