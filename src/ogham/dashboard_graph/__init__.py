"""Knowledge-graph page of the dashboard: memories as nodes, relationships as links.

The page is drawn in the browser with force-graph, which ships inside the
package (``ogham/vendor/force-graph.min.js``, MIT) so the dashboard makes no
third-party request and works offline.

Nothing here touches the database at import time; the dashboard imports this
module lazily from its graph routes.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from ogham import database
from ogham.database import get_all_memories_full, list_profiles, list_relationships

# Upper bound on nodes sent to the browser. force-graph stays responsive for a
# few thousand nodes on a canvas; above the cap the best-connected memories
# are kept and the payload says how many were left out.
DEFAULT_MAX_NODES = 2000
MAX_NODES_LIMIT = 10000

LABEL_LENGTH = 80

# The entity layer shows the entities that tie memories together: those
# mentioned by at least two memories in the graph, best-connected first.
DEFAULT_MAX_ENTITIES = 150
MAX_ENTITIES_LIMIT = 1000
MIN_ENTITY_MENTIONS = 2

SEARCH_LIMIT = 20
RECENT_BATCH = 50

_ASSET_NAMES = frozenset({"force-graph.min.js", "graph.css", "graph.js", "markdown.js"})
_VENDORED = frozenset({"force-graph.min.js"})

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
<div id="loading">
  <p role="status">Loading dashboard...</p>
  <div id="loading-bar" role="progressbar" aria-label="Loading" aria-valuemin="0"
    aria-valuemax="100" aria-valuenow="0"><span id="loading-fill"></span></div>
  <p id="loading-tip"></p>
</div>
<div id="graph" aria-label="Graph of memories and their connections"></div>

<header id="bar">
  <h1>Ogham Dashboard</h1>
  <p id="summary" aria-live="polite">Loading memories</p>
</header>

<div id="left">
<section id="controls" class="box" aria-label="Graph controls">
  <label class="field" for="search">Search memories</label>
  <input id="search" type="search" placeholder="Text or tag" autocomplete="off" />
  <p id="search-count" class="hint" aria-live="polite"></p>
  <label class="check"><input id="hybrid" type="checkbox" checked /> Hybrid search</label>

  <span class="field" id="colour-label">Colour by</span>
  <button id="colour-more" class="choice" type="button" aria-describedby="colour-label">
    Profile
  </button>

  <label class="field" for="strength">
    Minimum connection strength: <output id="strength-value">0.00</output>
  </label>
  <input id="strength" type="range" min="0" max="1" step="0.01" value="0" />

  <label class="field" for="until">Memories up to: <output id="until-value"></output></label>
  <div class="with-button">
    <input id="until" type="range" min="0" max="0" step="1" value="0" />
    <button id="play" type="button">Play</button>
  </div>

  <label class="check">
    <input id="entities" type="checkbox" checked /> Show entities
  </label>
  <p id="entities-count" class="hint" hidden></p>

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
<section class="box" aria-label="Sources">
  <div id="sources-ring" class="ring"></div>
  <h2>Sources</h2>
  <div id="sources"></div>
  <button id="sources-more" class="more" type="button" hidden>Show all</button>
</section>
</div>

<section id="finder" class="window" aria-labelledby="finder-title">
  <h2 id="finder-title">Hybrid search</h2>
  <form id="hybrid-form">
    <input id="hybrid-query" type="text" placeholder="Ask a question"
      aria-labelledby="finder-title" autocomplete="off" />
    <button id="hybrid-go" type="submit" aria-label="Ask">
      <svg class="ask" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M2 8h12M9 3l5 5-5 5" />
      </svg>
      <svg class="clear" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" />
      </svg>
    </button>
  </form>
  <p id="search-status" class="hint" aria-live="polite"></p>
  <ol id="search-results" class="rows"></ol>
</section>

<section id="side" aria-label="Recent memories and activity of the profile {title}">
  <div class="window">
    <h2>Recent memories</h2>
    <ul id="recent" class="rows"></ul>
  </div>
  <div class="window">
    <h2>Activity</h2>
    <ul id="activity" class="rows"></ul>
  </div>
</section>

<div id="local" hidden>
  <span id="local-text"></span>
  <button id="local-exit" type="button">Show the whole graph</button>
</div>

<dialog id="profiles-dialog" aria-labelledby="profiles-dialog-title">
  <button class="close" type="button">Close</button>
  <h2 id="profiles-dialog-title">Profiles</h2>
  <label class="check"><input id="profiles-every" type="checkbox" /> Select all</label>
  <ul id="profiles-all" class="profile-list"></ul>
</dialog>
<dialog id="colour-dialog" aria-labelledby="colour-dialog-title">
  <button class="close" type="button">Close</button>
  <h2 id="colour-dialog-title">Colour by</h2>
  <ul id="colour-options" class="options">
    <li><button type="button" data-colour="profile">Profile</button></li>
    <li><button type="button" data-colour="confidence">Confidence</button></li>
    <li><button type="button" data-colour="importance">Importance</button></li>
  </ul>
</dialog>
<dialog id="sources-dialog" aria-labelledby="sources-dialog-title">
  <button class="close" type="button">Close</button>
  <h2 id="sources-dialog-title">Sources</h2>
  <div id="sources-all"></div>
</dialog>

<div id="tip" hidden></div>
<p id="notice" hidden></p>

<aside id="panel" hidden aria-label="Selected memory">
  <button id="panel-close" type="button" aria-label="Close">Close</button>
  <p id="panel-meta"></p>
  <div id="panel-tags"></div>
  <div id="panel-actions">
    <span>Show only this memory and its connections, out to</span>
    <span id="depth" role="group" aria-label="Number of hops">
      <button type="button" data-depth="1">1 hop</button>
      <button type="button" data-depth="2">2 hops</button>
      <button type="button" data-depth="3">3 hops</button>
    </span>
  </div>
  <div id="panel-content" class="markdown"></div>
  <div id="panel-summaries"></div>
  <h2 id="panel-links-title"></h2>
  <ul id="panel-links"></ul>
</aside>

<script>
{force_graph}
</script>
<script>
{markdown_js}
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
    if name in _VENDORED:
        from ogham import vendor

        return vendor.load(name)
    return (files("ogham.dashboard_graph.assets") / name).read_text(encoding="utf-8")


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def render_page(profile: str) -> str:
    """HTML of the dashboard for ``profile``: the graph, with windows over it."""
    return _HTML_TEMPLATE.format(
        title=_escape_html(profile),
        css=load_asset("graph.css"),
        force_graph=load_asset("force-graph.min.js"),
        markdown_js=load_asset("markdown.js"),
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

    Nodes carry a short label, never the full text; the page fetches the text
    of one memory when it is selected. Links are kept only when both ends are
    among the nodes, and a pair linked in both directions with the same type
    is sent once.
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
                "created": str(memory.get("created_at") or "")[:10],
                "confidence": memory.get("confidence"),
                "importance": memory.get("importance"),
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


def build_entities(
    profiles: list[str],
    memory_ids: set[str] | None = None,
    max_entities: int = DEFAULT_MAX_ENTITIES,
) -> dict[str, Any]:
    """Entities of the given profiles and the memories that mention them.

    Entity ids are global, so an entity mentioned in two profiles is one node.
    ``memory_ids`` limits mentions to memories that are in the graph. Typed
    edges between two kept entities are returned as well.
    """
    graph, _ = database.get_entity_graph_and_vocab()
    backend = database.get_backend()

    known: dict[int, Any] = {}
    mentions: dict[int, list[str]] = {}
    edges: dict[tuple[int, int, str], dict[str, Any]] = {}
    for profile in profiles:
        for entity in graph.list_entities(profile):
            known[entity.id] = entity
        for memory_id, entity_ids in backend.get_memory_entities(profile).items():
            if memory_ids is not None and memory_id not in memory_ids:
                continue
            for entity_id in entity_ids:
                mentions.setdefault(entity_id, []).append(memory_id)
        for edge in graph.list_edges(profile):
            key = (edge.subject_id, edge.object_id, str(edge.predicate))
            edges[key] = {
                "source": f"entity:{edge.subject_id}",
                "target": f"entity:{edge.object_id}",
                "type": str(edge.predicate),
            }

    shared = [
        entity_id
        for entity_id, ids in mentions.items()
        if entity_id in known and len(ids) >= MIN_ENTITY_MENTIONS
    ]
    shared.sort(key=lambda entity_id: (-len(mentions[entity_id]), entity_id))
    kept = shared[:max_entities]
    kept_ids = {f"entity:{entity_id}" for entity_id in kept}
    return {
        "entities": [
            {
                "id": f"entity:{entity_id}",
                "name": known[entity_id].canonical_name,
                "type": known[entity_id].entity_type,
                "memories": mentions[entity_id],
            }
            for entity_id in kept
        ],
        "edges": [
            edge
            for edge in edges.values()
            if edge["source"] in kept_ids and edge["target"] in kept_ids
        ],
        "total": len(shared),
        "truncated": len(shared) > len(kept),
    }


def recent_memories(profile: str, offset: int = 0, limit: int = RECENT_BATCH) -> dict[str, Any]:
    """One batch of ``profile``'s memories, newest first, starting at ``offset``.

    One query per batch: the backend pages with an offset, so "load more" does
    not read the whole profile each time.
    """
    rows = database.list_recent_memories(profile=profile, limit=limit, offset=offset)
    total = int(database.get_memory_stats(profile).get("total") or 0)
    return {
        "total": total,
        "memories": [
            {
                "id": str(row["id"]),
                "label": _label(str(row.get("content") or "")),
                "created_at": str(row.get("created_at") or ""),
                "source": row.get("source"),
            }
            for row in rows
        ],
    }


def search_graph(
    query: str, profile: str, profiles: list[str], limit: int = SEARCH_LIMIT
) -> list[dict[str, Any]]:
    """Hybrid search (meaning and keywords) over ``profiles``, best match first.

    Read-only, like ``ogham search``: it embeds the query with the configured
    provider and runs the hybrid search function, and nothing else. It records
    no access, opens no editing window, strengthens no link and writes no
    audit event, so looking at the dashboard does not change what it shows.
    The MCP ``hybrid_search`` tool does all of those and may rerank, so its
    order can differ.
    """
    from ogham.database import hybrid_search_memories
    from ogham.embeddings import generate_embedding
    from ogham.service import demote_superseded

    results = hybrid_search_memories(
        query_text=query,
        query_embedding=generate_embedding(query),
        profile=profile,
        limit=limit,
        profiles=profiles or None,
    )
    # A memory contradicted by a newer one goes to the bottom, as in the CLI.
    # The lookup is per profile and reads only.
    for name in dict.fromkeys(str(row.get("profile") or profile) for row in results):
        results = demote_superseded(results, name)
    return [
        {
            "id": str(row["id"]),
            "profile": row.get("profile"),
            "label": _label(str(row.get("content") or "")),
        }
        for row in results
        if row.get("id")
    ]


def memory_summaries(memory_id: str) -> list[dict[str, Any]]:
    """Compiled topic summaries that cite a memory, freshest first."""
    from ogham.topic_summaries import get_affected_summaries_by_memory_id

    rows = get_affected_summaries_by_memory_id(memory_id)
    rows.sort(key=lambda row: str(row.get("updated_at") or ""), reverse=True)
    return [
        {
            "topic": row.get("topic_key"),
            "content": row.get("content") or "",
            "status": row.get("status"),
            "updated": str(row.get("updated_at") or "")[:10],
            "sources": row.get("source_count"),
        }
        for row in rows
    ]
