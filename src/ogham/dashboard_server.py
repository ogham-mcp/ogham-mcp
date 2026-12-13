"""Standalone Prefab dashboard served via FastAPI.

Start with: ogham dashboard --port 3113
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from ogham.database import (
    get_all_memories_full,
    get_memory_by_id,
    get_memory_stats,
    list_recent_memories,
    query_audit_log,
)


class GraphSearchRequest(BaseModel):
    """Body of POST /api/graph/search."""

    q: str = Field(min_length=1, max_length=500)
    profiles: list[str] | None = None
    limit: int = Field(default=20, ge=1, le=50)


class GraphEntitiesRequest(BaseModel):
    """Body of POST /api/graph/entities: the memories the page is showing."""

    profiles: list[str] | None = None
    memory_ids: list[str] = Field(default_factory=list, max_length=10000)
    max_entities: int | None = Field(default=None, ge=1)


def _split(names: str | None) -> list[str] | None:
    """Comma-separated profile names of a query string, or None when absent."""
    return None if names is None else names.split(",")


def create_app(profile: str = "default") -> FastAPI:
    app = FastAPI(title="Ogham Dashboard", docs_url=None, redoc_url=None)

    @app.get("/api/stats")
    def api_stats() -> Any:
        return get_memory_stats(profile)

    @app.get("/api/memories")
    def api_memories(limit: int = Query(default=50, le=200)) -> Any:
        return JSONResponse(
            json.loads(json.dumps(list_recent_memories(profile=profile, limit=limit), default=str))
        )

    @app.get("/api/audit")
    def api_audit(
        limit: int = Query(default=50, le=200),
        operation: str | None = Query(default=None),
    ) -> Any:
        return JSONResponse(
            json.loads(
                json.dumps(
                    query_audit_log(profile=profile, limit=limit, operation=operation), default=str
                )
            )
        )

    @app.get("/api/decay")
    def api_decay() -> Any:
        return JSONResponse(
            json.loads(json.dumps(get_all_memories_full(profile=profile), default=str))
        )

    def _graph_profiles(requested: list[str] | None) -> tuple[list[dict[str, Any]], list[str]]:
        """Profiles the graph may show, and the ones asked for.

        Only the dashboard's own profile is shown unless the request names the
        ones it wants, which must exist. Reading every profile by default is
        too slow on a database with many of them.
        """
        from ogham.dashboard_graph import profile_choices

        choices = profile_choices(profile)
        if requested is None:
            return choices, [profile]
        known = [choice["name"] for choice in choices]
        wanted = [name for name in dict.fromkeys(requested) if name]
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise HTTPException(status_code=404, detail=f"Unknown profile: {unknown[0]}")
        return choices, wanted

    @app.get("/api/graph")
    def api_graph(
        profiles: str | None = Query(default=None, description="Comma-separated profile names"),
        max_nodes: int | None = Query(default=None, ge=1),
    ) -> Any:
        from ogham.dashboard_graph import DEFAULT_MAX_NODES, MAX_NODES_LIMIT, build_graph

        choices, wanted = _graph_profiles(_split(profiles))
        graph = build_graph(wanted, min(max_nodes or DEFAULT_MAX_NODES, MAX_NODES_LIMIT))
        graph["profiles"] = choices
        graph["shown"] = wanted
        return JSONResponse(graph)

    @app.get("/api/graph/recent")
    def api_graph_recent(
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Any:
        from ogham.dashboard_graph import recent_memories

        return JSONResponse(recent_memories(profile, offset, limit))

    # Search and entities are POST with a JSON body. Search embeds the query,
    # which costs a provider request, so it must not be something another web
    # page open in the same browser can fire: a cross-site form or image
    # cannot send application/json. Entities is POST because the ids of the
    # memories on the page do not fit in a URL. Neither route writes anything.
    @app.post("/api/graph/search")
    def api_graph_search(body: GraphSearchRequest) -> Any:
        from ogham.dashboard_graph import search_graph

        _, wanted = _graph_profiles(body.profiles)
        if not wanted:
            return JSONResponse([])
        return JSONResponse(search_graph(body.q, profile, wanted, body.limit))

    @app.post("/api/graph/entities")
    def api_graph_entities(body: GraphEntitiesRequest) -> Any:
        from ogham.dashboard_graph import DEFAULT_MAX_ENTITIES, MAX_ENTITIES_LIMIT, build_entities

        _, wanted = _graph_profiles(body.profiles)
        # Mentions are kept only for the memories the page shows, which it
        # names itself, so the graph is not built a second time here.
        return JSONResponse(
            build_entities(
                wanted,
                set(body.memory_ids),
                min(body.max_entities or DEFAULT_MAX_ENTITIES, MAX_ENTITIES_LIMIT),
            )
        )

    @app.get("/api/graph/memory/{memory_id}/summaries")
    def api_graph_memory_summaries(
        memory_id: str,
        memory_profile: str | None = Query(default=None, alias="profile"),
    ) -> Any:
        from ogham.dashboard_graph import memory_summaries

        _, wanted = _graph_profiles(_split(memory_profile))
        if not wanted or get_memory_by_id(memory_id, wanted[0]) is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return JSONResponse(memory_summaries(memory_id))

    @app.get("/api/graph/memory/{memory_id}")
    def api_graph_memory(
        memory_id: str,
        memory_profile: str | None = Query(default=None, alias="profile"),
    ) -> Any:
        _, wanted = _graph_profiles(_split(memory_profile))
        memory = get_memory_by_id(memory_id, wanted[0]) if wanted else None
        if memory is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        keys = ("id", "content", "tags", "source", "profile", "created_at", "updated_at")
        return JSONResponse(
            json.loads(json.dumps({key: memory.get(key) for key in keys}, default=str))
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        from ogham.dashboard_graph import render_page

        return HTMLResponse(render_page(profile))

    @app.get("/overview", response_class=HTMLResponse)
    def overview() -> HTMLResponse:
        from prefab_ui.app import PrefabApp
        from prefab_ui.components import (
            Card,
            CardContent,
            CardHeader,
            CardTitle,
            Column,
            Dashboard,
            DashboardItem,
            DataTable,
            Link,
            Muted,
            Row,
            Text,
        )
        from prefab_ui.components.charts import PieChart
        from prefab_ui.components.data_table import DataTableColumn
        from prefab_ui.components.metric import Metric
        from prefab_ui.themes import Theme

        stats = get_memory_stats(profile)
        total = stats.get("total", 0)
        orphans = stats.get("relationships", {}).get("orphan_count", 0)
        sources = stats.get("sources", {})
        tags_count = stats.get("tagging", {}).get("distinct_tag_count", 0)
        decay_eligible = stats.get("decay", {}).get("eligible_count", 0)
        decay_floor = stats.get("decay", {}).get("floor_count", 0)
        connected_pct = int((total - orphans) / total * 100) if total > 0 else 0

        source_data = [
            {"source": k, "count": v} for k, v in sorted(sources.items(), key=lambda x: -x[1])[:8]
        ]

        from prefab_ui.components import Badge, Code, Separator
        from prefab_ui.components import Column as Col
        from prefab_ui.components.data_table import ExpandableRow

        memories = list_recent_memories(profile=profile, limit=100)
        mem_rows = []
        for m in memories:
            all_tags = m.get("tags", [])
            full_content = m.get("content", "")
            with Col(gap=3) as detail:
                Code(full_content, language="text")
                if all_tags:
                    Separator()
                    with Row(gap=1, css_class="flex-wrap"):
                        for t in all_tags[:10]:
                            Badge(t, variant="secondary")

            mem_rows.append(
                ExpandableRow(
                    {
                        "created_at": str(m.get("created_at", ""))[:19],
                        "content": full_content[:120],
                        "tags": ", ".join(all_tags[:3]),
                        "source": m.get("source", ""),
                    },
                    detail=detail,
                )
            )

        ogham_theme = Theme(
            mode="dark",
            accent="#c8a84e",
            css="body { background: #0d1117; color: #c9d1d9; }",
        )

        with PrefabApp(
            title=f"Ogham -- {profile}",
            state={"profile": profile},
            css_class="p-6 max-w-6xl mx-auto dark",
            theme=ogham_theme,
        ) as prefab_app:
            with Column(gap=6):
                with Row(align="center", css_class="justify-between"):
                    Text(
                        f"Ogham -- {profile}",
                        css_class="text-2xl font-bold",
                    )
                    with Row(gap=4, align="center"):
                        Link("Graph", href="/")
                        Muted(f"{total:,} memories")

                with Dashboard(columns=12, row_height="auto", gap=4):
                    with DashboardItem(col=1, row=1, col_span=3):
                        with Card():
                            with CardContent():
                                Metric(
                                    label="Memories",
                                    value=f"{total:,}",
                                )

                    with DashboardItem(col=4, row=1, col_span=3):
                        with Card():
                            with CardContent():
                                Metric(
                                    label="Connected",
                                    value=f"{connected_pct}%",
                                    delta=f"{orphans} orphans",
                                    trend="up" if connected_pct > 50 else "down",
                                    trend_sentiment="positive"
                                    if connected_pct > 50
                                    else "negative",
                                )

                    with DashboardItem(col=7, row=1, col_span=3):
                        with Card():
                            with CardContent():
                                Metric(
                                    label="Tags",
                                    value=f"{tags_count:,}",
                                )

                    with DashboardItem(col=10, row=1, col_span=3):
                        with Card():
                            with CardContent():
                                Metric(
                                    label="Decay",
                                    value=str(decay_eligible),
                                    delta=f"{decay_floor} at floor",
                                    trend="down" if decay_eligible > total // 2 else "up",
                                    trend_sentiment="negative"
                                    if decay_eligible > total // 2
                                    else "positive",
                                )

                    if source_data:
                        with DashboardItem(col=1, row=2, col_span=5):
                            with Card(css_class="h-full"):
                                with CardHeader():
                                    CardTitle("Sources")
                                with CardContent():
                                    PieChart(
                                        data=source_data,
                                        data_key="count",
                                        name_key="source",
                                        inner_radius=50,
                                        show_legend=True,
                                        height=250,
                                    )

                    with DashboardItem(col=1, row=3, col_span=12):
                        with Card():
                            with CardHeader():
                                CardTitle("Recent Memories")
                            with CardContent():
                                DataTable(
                                    rows=mem_rows,
                                    columns=[
                                        DataTableColumn(
                                            key="created_at",
                                            header="Time",
                                            sortable=True,
                                        ),
                                        DataTableColumn(
                                            key="content",
                                            header="Content",
                                        ),
                                        DataTableColumn(
                                            key="tags",
                                            header="Tags",
                                        ),
                                        DataTableColumn(
                                            key="source",
                                            header="Source",
                                            sortable=True,
                                        ),
                                    ],
                                    search=True,
                                    paginated=True,
                                    page_size=10,
                                )

        return HTMLResponse(prefab_app.html())

    return app
