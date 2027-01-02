"""The lens file readers (lensfile.py) against optiland's Zemax and CODE V readers, on the same files.

Our readers keep raw numbers and report what they cannot map; optiland's build a traceable system. Where both
read a surface, they must agree on its radius, conic, asphere terms and the distance to the next surface.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from optomech.parts import catalog, materials
from optomech.parts.lensfile import read_lens_file

sys.path.insert(0, str(Path(__file__).parent.parent))
from test_lensfile import FIXTURES, SINGLETS, codev_text, zemax_text  # noqa: E402

# optiland is imported where it is used, not at collection: it takes seconds to load (scipy, pandas).
if importlib.util.find_spec("optiland") is None:
    pytest.skip("could not import 'optiland': No module named 'optiland'", allow_module_level=True)


def _optiland(path):
    from optiland.fileio import load_codev_file, load_zemax_file

    optic = (load_zemax_file if path.suffix == ".zmx" else load_codev_file)(str(path))
    surfaces = list(optic.surfaces)
    z = [float(p) for p in optic.surfaces.positions.ravel()]
    rows = []
    for i, s in enumerate(surfaces):
        g = s.geometry
        coeffs = [float(c) for c in (getattr(g, "coefficients", None) or [])]
        if coeffs:
            # Optiland 0.7.1 indexes both formats from r². Our lens records start at r⁴.
            assert coeffs[0] == 0.0, path.name
            coeffs = coeffs[1:]
        while coeffs and coeffs[-1] == 0:
            coeffs.pop()
        thickness = z[i + 1] - z[i] if i + 1 < len(z) and math.isfinite(z[i]) else None
        rows.append((float(g.radius), float(getattr(g, "k", 0.0)), coeffs, thickness))
    return rows


def _ours(path):
    return [(s.radius, s.conic, s.asphere, s.thickness) for s in read_lens_file(path).surfaces]


def _files(tmp_path):
    yield FIXTURES / "al1225_synthetic.zmx"
    yield FIXTURES / "la1131_synthetic.seq"
    for pn in SINGLETS:  # the files written here hold two faces of revolution
        record = catalog.load_part(pn)
        opt, d = record["optical"], record["mechanical"]["diameter"]
        name = pn.replace("/", "_")
        # This check compares geometry. Give Optiland 0.7.1 explicit catalogs
        # and a dispersion model for silica, which has no entry in either.
        zmx = zemax_text(opt, d).replace("ENPD 5", "GCAT SCHOTT OHARA\nENPD 5")
        seq = codev_text(opt, d)
        glass = opt["material"].replace(" ", "_")
        if glass.upper() == "FUSED_SILICA":
            nd, nf, nc = (float(materials.refractive_index("fused silica", wl)) for wl in (0.5876, 0.4861, 0.6563))
            vd = (nd - 1) / (nf - nc)
            zmx = zmx.replace(f"GLAS {glass} 0 0 1.5168 64.17", f"GLAS ___BLANK 1 0 {nd} {vd}")
            seq = seq.replace(f"'{glass}'", f"{nd}:{vd}")
        (tmp_path / f"{name}.zmx").write_text(zmx)
        (tmp_path / f"{name}.seq").write_text(seq)
        yield tmp_path / f"{name}.zmx"
        yield tmp_path / f"{name}.seq"


def test_surfaces_match_optilands_readers(tmp_path, record):
    for path in _files(tmp_path):
        ours, theirs = _ours(path), _optiland(path)
        assert len(ours) == len(theirs), path.name
        for i, (a, b) in enumerate(zip(ours, theirs)):
            if i == 0 or i == len(ours) - 1:
                continue  # object and image: distances to infinity
            label = f"{path.name} surface {i}"
            curv = [0.0 if math.isinf(x[0]) else 1 / x[0] for x in (a, b)]
            record(f"{label} curvature", curv[0], curv[1], 1e-12, "optiland file reader")
            record(f"{label} conic", a[1], b[1], 1e-12, "optiland file reader")
            assert len(a[2]) == len(b[2]), f"{label}: asphere terms {a[2]} vs {b[2]}"
            if a[2]:
                record(f"{label} asphere", a[2], b[2], 1e-25, "optiland file reader")
            if b[3] is not None and i + 1 < len(ours) - 1:
                record(f"{label} thickness", a[3], b[3], 1e-9, "optiland file reader")
