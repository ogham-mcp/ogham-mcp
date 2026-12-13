"""Knowledge-graph page of the dashboard: memories as nodes, relationships as links.

The page is drawn in the browser with force-graph, which ships inside the
package (``assets/force-graph.min.js``, MIT) so the dashboard makes no
third-party request and works offline.

Nothing here touches the database at import time; the dashboard imports this
module lazily from its graph routes.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from ogham.database import get_all_memories_full, list_profiles, list_relationships

# Upper bound on nodes sent to the browser. force-graph stays responsive for a
# few thousand nodes on a canvas; above the cap the best-connected memories
# are kept and the payload says how many were left out.
DEFAULT_MAX_NODES = 2000
MAX_NODES_LIMIT = 10000

LABEL_LENGTH = 80

_ASSET_NAMES = frozenset({"force-graph.min.js", "graph.css", "graph.js"})

_HTML_TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ogham Dashboard -- {title}</title>
<style>
{css}
</style>
</head>
<body class="loading">
<p id="loading" role="status">Loading dashboard...</p>
<div id="graph" aria-label="Graph of memories and their connections"></div>

<header id="bar">
  <h1>Ogham Dashboard</h1>
  <p id="summary" aria-live="polite">Loading memories</p>
</header>

<div id="left">
<section class="box" aria-label="Graph controls">
  <label class="field" for="search">Search memories</label>
  <input id="search" type="search" placeholder="Text or tag" autocomplete="off" />
  <p id="search-count" class="hint" aria-live="polite"></p>

  <label class="field" for="strength">
    Minimum connection strength: <output id="strength-value">0.00</output>
  </label>
  <input id="strength" type="range" min="0" max="1" step="0.01" value="0" />

  <label class="check" id="freeze-row">
    <input id="freeze" type="checkbox" /> Freeze Graph
  </label>
</section>
<section class="box" aria-label="Profiles">
  <div id="profile-ring" class="ring"></div>
  <h2>Profiles</h2>
  <ul id="profiles" class="profile-list"></ul>
  <button id="profiles-more" class="more" type="button" hidden>Show all</button>
</section>
</div>

<dialog id="profiles-dialog" aria-labelledby="profiles-dialog-title">
  <button class="close" type="button">Close</button>
  <h2 id="profiles-dialog-title">Profiles</h2>
  <label class="check"><input id="profiles-every" type="checkbox" /> Select all</label>
  <ul id="profiles-all" class="profile-list"></ul>
</dialog>

<div id="tip" hidden></div>
<p id="notice" hidden></p>

<script>
{force_graph}
</script>
<script>
{graph_js}
</script>
</body>
</html>
"""


def load_asset(name: str) -> str:
    if name not in _ASSET_NAMES:
        raise FileNotFoundError(f"Unknown graph asset: {name}")
    return (files("ogham.dashboard_graph.assets") / name).read_text(encoding="utf-8")


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def render_page(profile: str) -> str:
    """HTML of the dashboard for ``profile``: the graph, with its controls over it."""
    return _HTML_TEMPLATE.format(
        title=_escape_html(profile),
        css=load_asset("graph.css"),
        force_graph=load_asset("force-graph.min.js"),
        graph_js=load_asset("graph.js"),
    )


def _label(content: str) -> str:
    """First non-empty line of a memory, cut to a short node label."""
    for line in content.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            if len(line) > LABEL_LENGTH:
                return line[: LABEL_LENGTH - 1].rstrip() + "…"
            return line
    return "(empty)"


def profile_choices(bound_profile: str) -> list[dict[str, Any]]:
    """Profiles the page can show: the dashboard's own first, then by name.

    The order is what the page assigns colours by, so it must not depend on
    which profiles are currently shown.
    """
    counts = {str(row["profile"]): int(row.get("count") or 0) for row in list_profiles()}
    counts.setdefault(bound_profile, 0)
    names = [bound_profile] + sorted(name for name in counts if name != bound_profile)
    return [{"name": name, "count": counts[name]} for name in names]


def build_graph(profiles: list[str], max_nodes: int = DEFAULT_MAX_NODES) -> dict[str, Any]:
    """Nodes and links of the given profiles, sized for the browser.

    Nodes carry a short label, never the full text. Links are kept only when
    both ends are among the nodes, and a pair linked in both directions with
    the same type is sent once.
    """
    nodes: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        for memory in get_all_memories_full(profile):
            memory_id = str(memory["id"])
            nodes[memory_id] = {
                "id": memory_id,
                "profile": profile,
                "label": _label(str(memory.get("content") or "")),
                "tags": list(memory.get("tags") or []),
                "degree": 0,
            }

    links: dict[tuple[str, str, str], dict[str, Any]] = {}
    for profile in profiles:
        for row in list_relationships(profile):
            source, target = str(row["source_id"]), str(row["target_id"])
            if source == target or source not in nodes or target not in nodes:
                continue
            kind = str(row["relationship"])
            strength = float(row.get("strength") or 0.0)
            key = (min(source, target), max(source, target), kind)
            known = links.get(key)
            if known is None:
                links[key] = {
                    "source": source,
                    "target": target,
                    "type": kind,
                    "strength": strength,
                }
            elif strength > known["strength"]:
                known["strength"] = strength

    for link in links.values():
        nodes[link["source"]]["degree"] += 1
        nodes[link["target"]]["degree"] += 1

    total_nodes, total_links = len(nodes), len(links)
    kept_links = list(links.values())
    if total_nodes > max_nodes:
        ranked = sorted(nodes.values(), key=lambda n: (-n["degree"], n["id"]))[:max_nodes]
        nodes = {n["id"]: n for n in ranked}
        kept_links = [
            link for link in kept_links if link["source"] in nodes and link["target"] in nodes
        ]

    return {
        "nodes": list(nodes.values()),
        "links": kept_links,
        "total_nodes": total_nodes,
        "total_links": total_links,
        "truncated": total_nodes > len(nodes),
    }
