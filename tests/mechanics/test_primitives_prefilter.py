"""primitive_collisions with its prefilter (primitives._near_pairs) against the plain pairwise loop it replaced:
the same result to the last digit, order and message, on the benches of the examples, on benches made to collide and
on jittered bodies."""

import dataclasses
import random
from pathlib import Path

import pytest
import yaml

from optomech import mechanics, scene_from_dict
from optomech.mechanics import primitives as P
from optomech.mechanics.shapes import TOUCH_MM, Shape, describe, penetration


def _pairwise(scene, built=None, keepouts=(), touch_mm=TOUCH_MM) -> dict:
    """primitive_collisions as it was before the prefilter: every pair tested in full."""
    built = mechanics.build(scene) if built is None else built
    bodies = P.primitive_bodies(scene, built, keepouts)
    found = []

    def entry(a, b, depth, text):
        return {"a": {"element": a.owner, "role": a.role, "part": a.part},
                "b": {"element": b.owner, "role": b.role, "part": b.part},
                "overlap": True, "depth_mm": round(depth, 3), "message": text}

    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            if a.role == "obstacle" and b.role == "obstacle":
                continue
            if not P._checked(a, b):
                continue
            depth = penetration(a, b)
            if depth > touch_mm:
                found.append(entry(a, b, depth, f"{describe(a)[0].upper()}{describe(a)[1:]} and {describe(b)} overlap, "
                                                f"{depth:.2f} mm deep. Move one of them by at least that much."))
    slab = P.table_slab(built)
    if slab is not None:
        top = slab.center[2] + slab.size[2] / 2
        for a in bodies:
            if a.role == "obstacle":
                continue
            depth = penetration(a, slab)
            if depth > touch_mm:
                low = top - (a.center[2] - a.size[2] / 2)
                found.append(entry(a, slab, depth, f"{describe(a)[0].upper()}{describe(a)[1:]} reaches {low:.2f} mm into "
                                                   f"the breadboard ({slab.part}). Raise it or lower what it stands on."))
    return {"collisions": found, "bodies": len(bodies),
            "max_depth_mm": round(max((c["depth_mm"] for c in found), default=0.0), 3)}


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
# Examples on a breadboard: posts on bases, cubes on platforms, cameras, a tilted kinematic mount, laser boxes, cages.
BENCHES = ("aom_double_pass", "beam_expander", "cage_stack", "clipped_beam", "example_confocal",
           "fiber_confocal_widefield", "isolator", "michelson", "prism_pair", "tilted_mount")
# Two keep-out boxes that reach into each other, beside the beam line of the examples (y = 0).
KEEPOUTS = ({"name": "enclosure", "center": [150, 60, 50], "size": [40, 20, 100]},
            {"name": "power_supply", "center": [160, 70, 25], "size": [30, 30, 50]})


def _benches():
    """(name, data, scene, built, keepouts) of each bench."""
    out = []
    for name in BENCHES:
        data = yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text())
        scene = scene_from_dict(data)
        out.append((name, data, scene, mechanics.build(scene), KEEPOUTS))
    return out


@pytest.fixture(scope="module")
def benches():
    return _benches()


def _same(scene, built, keepouts, touch_mm=TOUCH_MM):
    new = P.primitive_collisions(scene, built, keepouts, touch_mm)
    assert new == _pairwise(scene, built, keepouts, touch_mm)
    return new


def test_benches_as_built_and_moved_onto_each_other(benches):
    hits = 0
    for _, data, scene, built, keep in benches:
        _same(scene, built, keep)
        _same(scene, built, keep, touch_mm=-5.0)  # near misses count too: the prefilter keeps them
        # every second element moved onto its neighbour, and one into a keep-out on the first element
        moved = {**data, "elements": [dict(el) for el in data["elements"]]}
        els = moved["elements"]
        for k in range(1, len(els), 2):
            els[k]["position"] = [v + 3.0 for v in els[k - 1]["position"]]
        box = [{"name": "box", "center": list(els[0]["position"]), "size": [30, 30, 30]}]
        try:
            s2 = scene_from_dict(moved)
        except Exception:  # an element moved where the scene cannot hold it: nothing to compare
            continue
        b2 = mechanics.build(s2)
        hits += len(_same(s2, b2, [*keep, *box])["collisions"])
    assert hits > 50


def test_jittered_bodies_off_the_table_and_in_keepouts(benches, monkeypatch):
    """Bodies moved at random (onto each other, into the table, turned), with keep-outs among them: both loops see
    the same bodies through primitive_bodies."""
    rng = random.Random(7)
    real = P.primitive_bodies
    hits = 0
    for _, _, scene, built, keep in benches[::3]:
        base = real(scene, built, keep)
        for _ in range(4):
            bodies = []
            for s in base:
                c = s.center
                if rng.random() < 0.5:
                    other = rng.choice(base).center
                    c = tuple(o + rng.uniform(-15, 15) for o in other)
                bodies.append(dataclasses.replace(s, center=(c[0], c[1], c[2] - rng.choice((0.0, 0.0, 40.0, 80.0))),
                                                  yaw=s.yaw + rng.uniform(-0.5, 0.5)))
            bodies += [Shape(f"k{i}", "obstacle", None, tuple(rng.uniform(-100, 300) for _ in range(3)),
                             (rng.uniform(5, 60), rng.uniform(5, 60), rng.uniform(5, 60)), rng.uniform(0, 3))
                       for i in range(3)]
            monkeypatch.setattr(P, "primitive_bodies", lambda *a, b=bodies, **k: b)
            hits += len(_same(scene, built, keep)["collisions"])
            monkeypatch.setattr(P, "primitive_bodies", real)
    assert hits > 100


def test_the_prefilter_keeps_touching_faces_out_and_bounds_in():
    """Two 10 mm boxes: a pair whose heights overlap by less than touch_mm is dropped (penetration cannot exceed it),
    one whose bounding circles just meet is kept."""
    a = Shape("a", "post", None, (0.0, 0.0, 5.0), (10.0, 10.0, 10.0), 0.0)
    above = dataclasses.replace(a, owner="b", center=(0.0, 0.0, 15.0 - TOUCH_MM + 1e-3))
    diagonal = dataclasses.replace(a, owner="b", center=(10.0, 10.0, 5.0))  # corners meet: circles reach 14.14 each
    assert P._near_pairs([a, above], TOUCH_MM) == []
    assert P._near_pairs([a, diagonal], TOUCH_MM) == [(0, 1)]
