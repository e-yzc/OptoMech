"""Vendor STEP bodies: records against bodies, the part frame, fetch politeness, mesh cache. Most need the vendor cache."""


import pytest
from physics_bench import STACK, lens, mirror, mounted_scene

# ---------------------------------------------------------------- vendor bodies (need `optomech fetch`)


def cached_parts():
    from optomech.parts import catalog, vendor

    return [r for r in catalog.list_parts() if vendor.has_body(r)]


needs_vendor_files = pytest.mark.skipif(not cached_parts(), reason="no vendor STEP files cached; run: optomech fetch")


def needs_cached(*parts):
    """Skip unless every one of these parts has its vendor STEP file cached (one cached file is not all of them)."""
    have = {r["part_number"] for r in cached_parts()}
    missing = [p for p in parts if p not in have]
    return pytest.mark.skipif(bool(missing), reason=f"not cached: {', '.join(missing)}; run: optomech fetch {' '.join(missing)}")


@needs_vendor_files
def test_records_agree_with_vendor_bodies(pytestconfig):
    """Each record against its cached vendor body. A plain run takes the stored audit where it agrees, is not stale
    and was taken on this very file (its SHA-256). With --slow every body is
    measured again, which can take several minutes for a full cache and checks vendor.compare against the stored verdicts."""
    import os

    from optomech.parts import audit, vendor

    every = pytestconfig.getoption("--slow") or bool(os.environ.get("OPTOMECH_SLOW"))
    for record in cached_parts():
        stored = audit.recorded(record)
        if not every and stored and not stored["stale"] and stored.get("status") == "agrees" \
                and stored.get("sha256") == vendor.file_sha256(vendor.step_path(record)):
            continue
        rows = vendor.compare(record)
        differing = [c for c in rows if c["agrees"] is not True]  # out of tolerance, or a field not read off the body
        assert rows and not differing, (record["part_number"], differing or "nothing measured")


@needs_vendor_files
def test_vendor_body_sits_in_the_part_frame():
    from optomech.mechanics.cad import _overlap, model_body
    from optomech.parts import catalog, vendor

    for pn, least in [("LA1131", 0.999), ("BS013", 0.999), ("TR30/M", 0.98), ("BA1S/M", 0.99), ("LMR1/M", 0.8), ("KM100", 0.8)]:
        record = catalog.load_part(pn)
        if not vendor.has_body(record):
            continue
        body = vendor.load_body(record)
        # a wrong origin or axis in the record's `step` block would move the body out of the engine's own model
        assert _overlap(body, model_body(record))[0] / sum(s.volume for s in body.solids()) > least, pn


@needs_cached("BA1S/M", "PH30/M", "TR30/M", "LMR1/M")
def test_assembly_uses_vendor_bodies_for_hardware():
    from optomech.mechanics.cad import build_bodies

    bodies = build_bodies(mounted_scene([lens("A", 50)]), table_holes=False)
    assert {b.role: b.source for b in bodies if b.role != "table"} == {
        "optic": "model", "base": "vendor", "post_holder": "vendor", "post": "vendor", "mount": "vendor"}
    post = next(b for b in bodies if b.role == "post")
    box = post.solid.bounding_box()  # vendor post: bottom end 17.1 mm inside the 30 mm holder that sits on the 10 mm base
    assert box.min.Z == pytest.approx(10 + 30 - 17.1, abs=0.01)


def test_fetch_is_slow_narrow_and_says_what_it_is(tmp_path, monkeypatch):
    from optomech.parts import vendor

    requests, sleeps = [], []

    class Reply:
        def __init__(self, request):
            requests.append(request)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ISO-10303-21;\nHEADER;\nEND-ISO-10303-21;\n"

    monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path))
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Reply(request))
    monkeypatch.setattr(vendor.time, "sleep", sleeps.append)

    rows = vendor.fetch(["TR30/M", "TR50/M", "TR30/M", "TR75/M"])
    assert [r["status"] for r in rows] == ["downloaded"] * 3  # the repeated part is asked for once
    assert sleeps == [30.0, 30.0]  # a pause before every download except the first
    agent = requests[0].get_header("User-agent")
    assert agent.startswith("optomech") and "Mozilla" not in agent

    again = vendor.fetch(["TR30/M", "TR50/M"])
    assert [r["status"] for r in again] == ["cached", "cached"] and len(requests) == 3 and sleeps == [30.0, 30.0]


@needs_vendor_files
def test_vendor_mesh_is_cached_next_to_the_step_files(tmp_path, monkeypatch):
    import shutil

    from optomech.mechanics import cad
    from optomech.parts import catalog, vendor

    source = vendor.step_path(catalog.load_part("BA1S/M"))
    if not source.is_file():
        pytest.skip("BA1S/M is not cached")
    monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path))
    target = vendor.step_path(catalog.load_part("BA1S/M"))
    target.parent.mkdir(parents=True)
    shutil.copy(source, target)

    first = cad.vendor_mesh("BA1S/M")
    assert len(first["positions"]) % 3 == 0 and max(first["indices"]) < len(first["positions"]) // 3
    zs = first["positions"][2::3]  # part frame: the bottom face is z = 0 and the base is 10 mm thick
    assert min(zs) == pytest.approx(0.0, abs=0.01) and max(zs) == pytest.approx(10.0, abs=0.02)
    assert (tmp_path / "mesh" / "thorlabs" / "BA1S_M.json").is_file()
    monkeypatch.setattr(vendor, "load_body", lambda record: pytest.fail("the stored mesh should have been used"))
    assert cad.vendor_mesh("BA1S/M") == first


@needs_vendor_files
def test_vendor_bodies_catch_what_the_models_miss():
    from optomech.mechanics.cad import scene_collisions

    # A lens mount 32 mm behind a KM100 clears its plate, but not the adjuster knobs that only the vendor body has.
    behind = {"name": "B", "part": "LA1509", "position": [132, 19, 75], "axis": [1, 0, 0], "mount": STACK}
    scene = mounted_scene([{**mirror(), "position": [100, 0, 75]}, behind])

    def mounts(use_vendor):
        return [c for c in scene_collisions(scene, use_vendor)["collisions"] if (c["a"]["role"], c["b"]["role"]) == ("mount", "mount")]

    vendor_mounts = mounts(True)
    assert vendor_mounts and vendor_mounts[0]["overlap_mm3"] > 100
    assert mounts(False) == []
