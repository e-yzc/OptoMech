"""Looking at a bench: the 3D inspector's server (server.py) and what it draws (payload.py),
static PNGs (render.py), notes for agents (notes.py), and the pages (static/)."""


def field_query(field_quality: str | None) -> str:
    """Select an initial profile quality per browser tab, including on a shared server."""
    if field_quality is None:
        return ""
    from ..analysis.field_quality import check_field_quality

    return "/?field_quality=" + check_field_quality(field_quality)
