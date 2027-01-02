"""Functional catalog checks run on the proposed record before installation."""

import copy
import sys
from pathlib import Path

import pytest

from optomech.parts import catalog

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/catalog/shared"))
try:
    from specialized_parts import SPECIAL_KINDS, SPECIAL_STYLES, validate_specialized
finally:
    sys.path.pop(0)


def test_supported_thorlabs_models_before_install(monkeypatch):
    records = [r for r in catalog.list_parts(vendor="Thorlabs")
               if r["kind"] in SPECIAL_KINDS or r["mechanical"].get("style") in SPECIAL_STYLES]
    assert {r["kind"] for r in records} == SPECIAL_KINDS | {"mount"}
    assert {r["mechanical"]["style"] for r in records if r["kind"] == "mount"} == SPECIAL_STYLES
    monkeypatch.setattr(catalog, "load_part", lambda *args: pytest.fail("unexpected lookup of installed part"))
    for record in records:
        candidate = copy.deepcopy(record)
        assert not validate_specialized(candidate), record["part_number"]
        assert candidate == record


@pytest.mark.parametrize(("part", "section", "key", "value"), [
    ("1060XP", "mechanical", "cladding_diameter", 0.3),
    ("CS126MU", "optical", "pixel_um", 20_000),
    ("CS126MU", "mechanical", "tap_offset", -100),
    ("CS126MU", "mechanical", "body_offset", float("nan")),
    ("CS126MU", "optical", "part", "PBS121"),
    ("BS004", "optical", "reflectance", .9),
    ("PBS121", "optical", "extinction_ratio", .5),
    ("BSN11", "nominal", "substrate", "unknown glass"),
    ("FBH1550-12", "optical", "transmittance", {"wavelengths_nm": [1600, 1500], "values": [.1, .9]}),
    ("GR25-0310", "optical", "lines_per_mm", -1),
    ("I1064R3", "nominal", "wavelength_nm", 800),
    ("ID12/M", "optical", "hole_range", [10, 1]),
    ("P1000K", "optical", "hole_diameter", 26),
    ("PS850", "mechanical", "size", [10, 9, 10]),
    ("WPH05M-1064", "optical", "retardance", "invalid"),
    ("CH1A", "mechanical", "seat_x", 12),
    ("CH2B", "mechanical", "rods", {"x": [-25, -22], "y": [1, 2]}),
    ("BSH1/M", "mechanical", "axis_height", 1),
])
def test_invalid_staged_model(part, section, key, value):
    record = copy.deepcopy(catalog.load_part(part))
    record[section][key] = value
    with pytest.raises(ValueError):
        validate_specialized(record)


@pytest.mark.parametrize(("part", "key"), [
    ("PS850", "min_deviation_deg"),
    ("GR25-0310", "blaze_angle_deg"),
])
def test_independent_nominal_disagreement_needs_review(part, key):
    record = copy.deepcopy(catalog.load_part(part))
    record["nominal"][key] += 1
    assert validate_specialized(record)


def test_fitted_mode_must_match_fibre_data():
    record = copy.deepcopy(catalog.load_part("1060XP"))
    points = record["optical"]["mode_field_diameter_um"]
    points[1]["value"] *= 2
    assert "mode field diameter" in validate_specialized(record)[0]
    points[1]["wavelength_nm"] = points[0]["wavelength_nm"]
    with pytest.raises(ValueError, match="distinct wavelengths"):
        validate_specialized(record)
