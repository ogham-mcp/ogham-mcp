from __future__ import annotations

from typing import Any

from ogham.okf.viewer.concepts import ViewerConcept

_TYPE_PALETTE = {
    "Decision": "#D4A843",
    "Memory": "#4ADE80",
    "Pattern": "#60A5FA",
    "Gotcha": "#F87171",
    "Reference": "#A78BFA",
    "Topic Summary": "#FB923C",
}
_DEFAULT_COLOR = "#94a3b8"
_MIN_SIZE = 30
_MAX_SIZE_BONUS = 60
_BODY_DIVISOR = 200


def build_graph(concepts: list[ViewerConcept]) -> dict[str, list[dict[str, Any]]]:
    """force-graph data for a bundle: ``{"nodes": [...], "links": [...]}``.

    Links are kept only when both ends are concepts in the bundle, once per
    target, and never from a concept to itself.
    """
    ids = {c.id for c in concepts}
    nodes = [
        {
            "id": c.id,
            "label": c.title or c.id,
            "type": c.type,
            "tags": list(c.tags),
            "body": c.body,
            "color": _TYPE_PALETTE.get(c.type, _DEFAULT_COLOR),
            "size": _MIN_SIZE + min(_MAX_SIZE_BONUS, len(c.body) // _BODY_DIVISOR),
        }
        for c in concepts
    ]
    links: list[dict[str, Any]] = []
    for c in concepts:
        seen: set[str] = set()
        for target in c.links_to:
            if target == c.id or target in seen or target not in ids:
                continue
            seen.add(target)
            links.append({"source": c.id, "target": target})
    return {"nodes": nodes, "links": links}
