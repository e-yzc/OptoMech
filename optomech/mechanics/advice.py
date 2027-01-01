"""Explain the effects of unreachable stacks on collisions and ray blocking."""

_STACK_ROLES = ("base", "post_holder", "post", "adapter", "mount", "cell_adapter", "objective_adapter", "camera", "placeholder", "optic")


def follows_from_reach(collision: dict, built: dict) -> bool:
    """Whether a collision is between the parts of one element's own stack (or one of them and the breadboard) where
    that stack cannot reach its beam height: the post through the base and the breadboard, the holder into the mount
    and the optic all follow from that one cause, which the reach note gives."""
    own = [s for s in (collision["a"], collision["b"]) if s["role"] != "table"]
    names = {s["element"] for s in own}
    if len(names) != 1 or not all(s["role"] in _STACK_ROLES for s in own):
        return False
    stack = built.get("stacks", {}).get(names.pop())
    return stack is not None and not stack["reachable"]


def blocked_advice(blocker: dict, built: dict, ray_z: float | None = None) -> str:
    """What to change where a post holder, post or base stops rays (blocker: the trace's `blockers` entry; ray_z: the
    height the rays meet it at, None where not known), as a sentence to append to the blocked-ray line: for a stack
    that cannot reach its own beam height, its top against that beam, its reach and the posts and holders that reach
    it; for another stack, its top against the rays. Empty for any other blocker."""
    stack = built.get("stacks", {}).get(blocker["element"])
    role = blocker["role"]
    if stack is None or role not in ("post_holder", "post", "base"):
        return ""
    top = stack["top_mm"][role]
    name = blocker["element"]
    if not stack["reachable"]:
        beam = stack["beam_height_mm"]
        lo, hi = stack["range_mm"]
        side = "above" if top >= beam else "below"
        alts = stack["alternatives"]
        fix = f"{' or '.join(alts)} reach it." if alts else "no catalog combination reaches it."
        return (f" Its top is at {top:.1f} mm, {abs(top - beam):.1f} mm {side} the beam at {beam:g} mm: "
                f"{stack['post_holder']} with {stack['post']} reach {lo:.1f} to {hi:.1f} mm; {fix}")
    if role == "post":
        at = f" at {ray_z:.1f} mm" if ray_z is not None else ""
        return (f" They meet it{at}, between its holder's top at {stack['top_mm']['post_holder']:.1f} mm and its "
                f"mount at {top:.1f} mm: move '{name}' out of their path.")
    if ray_z is None or top <= ray_z:
        return f" Its top is at {top:.1f} mm: move '{name}' out of their path."
    what = "a shorter post holder" if role == "post_holder" else "no base"
    return (f" Its top is at {top:.1f} mm, {top - ray_z:.1f} mm above the rays it stops ({ray_z:.1f} mm high): lower "
            f"it by more than that ({what}) or move '{name}' out of their path.")
