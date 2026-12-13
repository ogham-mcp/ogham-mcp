"""Tests for the dashboard's knowledge-graph page: payload, routes, backends."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ogham import database as db
from ogham.backends.supabase import SupabaseBackend

A, B, C, D = "aaaa", "bbbb", "cccc", "dddd"

MEMORIES: dict[str, list[dict[str, Any]]] = {
    "archive": [],
    "work": [
        {"id": A, "content": "# Use UUID keys\nBecause regions.", "tags": ["type:decision"]},
        {"id": B, "content": "\n  second memory  ", "tags": None},
        {"id": C, "content": "x" * 200, "tags": []},
    ],
    "home": [{"id": D, "content": "", "tags": []}],
}

RELATIONSHIPS = {
    "work": [
        {"id": 1, "source_id": A, "target_id": B, "relationship": "similar", "strength": 0.4},
        {"id": 2, "source_id": B, "target_id": A, "relationship": "similar", "strength": 0.9},
        {"id": 3, "source_id": A, "target_id": B, "relationship": "contradicts", "strength": 1.0},
        {"id": 4, "source_id": A, "target_id": D, "relationship": "related", "strength": 0.5},
        {"id": 5, "source_id": C, "target_id": "gone", "relationship": "related", "strength": 0.5},
    ],
    "home": [],
    "archive": [],
}


@pytest.fixture
def backend():
    with patch("ogham.database.get_backend") as mock:
        fake = mock.return_value
        fake.get_all_memories_full.side_effect = lambda profile: MEMORIES[profile]
        fake.list_relationships.side_effect = lambda profile: RELATIONSHIPS[profile]
        fake.list_profiles.return_value = [
            {"profile": "home", "count": 1},
            {"profile": "work", "count": 3},
            {"profile": "archive", "count": 7},
        ]
        fake.get_memory_by_id.side_effect = lambda memory_id, profile: next(
            (dict(m, profile=profile) for m in MEMORIES[profile] if m["id"] == memory_id), None
        )
        yield fake


# ── Payload ───────────────────────────────────────────────────────────


def test_nodes_carry_a_short_label_not_the_text(backend):
    from ogham.dashboard_graph import LABEL_LENGTH, build_graph

    nodes = {n["id"]: n for n in build_graph(["work"])["nodes"]}

    assert nodes[A]["label"] == "Use UUID keys"
    assert nodes[B]["label"] == "second memory"
    assert len(nodes[C]["label"]) == LABEL_LENGTH
    assert nodes[B]["tags"] == []
    assert all("content" not in n for n in nodes.values())


def test_links_need_both_ends_and_reverse_pairs_merge(backend):
    from ogham.dashboard_graph import build_graph

    graph = build_graph(["work"])
    links = {(link["type"]): link for link in graph["links"]}

    # A->B and B->A "similar" are one link at the stronger strength; the
    # link to another profile and the dangling one are dropped.
    assert set(links) == {"similar", "contradicts"}
    assert links["similar"]["strength"] == 0.9
    assert {n["id"]: n["degree"] for n in graph["nodes"]} == {A: 2, B: 2, C: 0}


def test_a_second_profile_brings_in_its_cross_profile_links(backend):
    from ogham.dashboard_graph import build_graph

    graph = build_graph(["work", "home"])

    assert {n["profile"] for n in graph["nodes"]} == {"work", "home"}
    assert any(link["target"] == D for link in graph["links"])
    assert next(n for n in graph["nodes"] if n["id"] == D)["label"] == "(empty)"


def test_over_the_cap_the_best_connected_memories_stay(backend):
    from ogham.dashboard_graph import build_graph

    graph = build_graph(["work"], max_nodes=2)

    assert {n["id"] for n in graph["nodes"]} == {A, B}
    assert graph["truncated"] is True
    assert graph["total_nodes"] == 3
    assert len(graph["links"]) == 2


def test_profile_choices_put_the_dashboard_profile_first(backend):
    from ogham.dashboard_graph import profile_choices

    assert [c["name"] for c in profile_choices("work")] == ["work", "archive", "home"]
    # A profile with no memories yet is still offered.
    assert profile_choices("new")[0] == {"name": "new", "count": 0}


def test_unknown_asset_is_refused():
    from ogham.dashboard_graph import load_asset

    with pytest.raises(FileNotFoundError):
        load_asset("../__init__.py")


# ── Routes ────────────────────────────────────────────────────────────


@pytest.fixture
def client(backend):
    pytest.importorskip("fastapi", reason="dashboard tests require the [dashboard] extra")
    from starlette.testclient import TestClient

    from ogham.dashboard_server import create_app

    return TestClient(create_app(profile="work"))


def test_graph_api_shows_only_the_dashboard_profile_by_default(client, backend):
    data = client.get("/api/graph").json()

    assert data["shown"] == ["work"]
    assert {n["profile"] for n in data["nodes"]} == {"work"}
    assert len(data["nodes"]) == 3
    # The other profiles are offered, the dashboard's own first, but not read.
    assert [p["name"] for p in data["profiles"]] == ["work", "archive", "home"]
    backend.get_all_memories_full.assert_called_once_with("work")
    backend.list_relationships.assert_called_once_with("work")


def test_graph_api_shows_other_profiles_when_named(client):
    data = client.get("/api/graph", params={"profiles": "work,home,archive"}).json()

    assert data["shown"] == ["work", "home", "archive"]
    assert len(data["nodes"]) == 4


def test_graph_api_shows_only_the_profiles_named(client, backend):
    data = client.get("/api/graph", params={"profiles": "work"}).json()

    assert data["shown"] == ["work"]
    assert len(data["nodes"]) == 3
    backend.get_all_memories_full.assert_called_once_with("work")
    assert client.get("/api/graph", params={"profiles": ""}).json()["nodes"] == []
    assert client.get("/api/graph", params={"profiles": "work,nope"}).status_code == 404


def test_graph_memory_api_returns_the_text(client):
    resp = client.get(f"/api/graph/memory/{A}", params={"profile": "work"})

    assert resp.status_code == 200
    assert resp.json()["content"].startswith("# Use UUID keys")
    assert client.get(f"/api/graph/memory/{A}").status_code == 200
    assert client.get(f"/api/graph/memory/{A}", params={"profile": "home"}).status_code == 404
    assert client.get(f"/api/graph/memory/{A}", params={"profile": "nope"}).status_code == 404


def test_nodes_carry_what_colour_by_and_the_timeline_need(backend):
    from ogham.dashboard_graph import build_graph

    backend.get_all_memories_full.side_effect = lambda profile: [
        {
            "id": A,
            "content": "x",
            "created_at": "2026-04-16T10:00:00+00:00",
            "confidence": 0.7,
            "importance": 0.4,
        }
    ]
    node = build_graph(["work"])["nodes"][0]

    assert (node["created"], node["confidence"], node["importance"]) == ("2026-04-16", 0.7, 0.4)


class _Entity:
    def __init__(self, entity_id: int, name: str, entity_type: str = "tool"):
        self.id, self.canonical_name, self.entity_type = entity_id, name, entity_type


class _Edge:
    def __init__(self, subject_id: int, object_id: int, predicate: str):
        self.subject_id, self.object_id, self.predicate = subject_id, object_id, predicate


@pytest.fixture
def entity_graph(backend):
    graph = MagicMock()
    graph.list_entities.return_value = [
        _Entity(1, "Postgres"),
        _Entity(2, "Redis"),
        _Entity(3, "Once"),
    ]
    graph.list_edges.return_value = [_Edge(1, 2, "uses"), _Edge(1, 3, "uses")]
    backend.get_memory_entities.return_value = {A: [1, 2, 3], B: [1, 2], C: [1], "gone": [3]}
    with patch("ogham.database.get_entity_graph_and_vocab", return_value=(graph, frozenset())):
        yield graph


def test_entities_are_the_ones_two_memories_share(entity_graph):
    from ogham.dashboard_graph import build_entities

    data = build_entities(["work"], {A, B, C})

    # "Once" is mentioned by one memory in the graph, so it and its edge go.
    assert [(e["id"], e["name"], len(e["memories"])) for e in data["entities"]] == [
        ("entity:1", "Postgres", 3),
        ("entity:2", "Redis", 2),
    ]
    assert data["edges"] == [{"source": "entity:1", "target": "entity:2", "type": "uses"}]
    assert (data["total"], data["truncated"]) == (2, False)


def test_entities_over_the_cap_keep_the_most_mentioned(entity_graph):
    from ogham.dashboard_graph import build_entities

    data = build_entities(["work"], {A, B, C}, max_entities=1)

    assert [e["name"] for e in data["entities"]] == ["Postgres"]
    assert (data["total"], data["truncated"], data["edges"]) == (2, True, [])


def test_entities_api_limits_mentions_to_the_memories_the_page_names(client, entity_graph):
    body = {"profiles": ["work"], "memory_ids": [A, B, C]}
    data = client.post("/api/graph/entities", json=body).json()

    assert {e["name"] for e in data["entities"]} == {"Postgres", "Redis"}
    assert all("gone" not in e["memories"] for e in data["entities"])

    # Only A and B are on the page: Postgres and Redis are still shared, but
    # the mention by C is not counted.
    fewer = client.post("/api/graph/entities", json=dict(body, memory_ids=[A, B])).json()
    assert {e["name"]: len(e["memories"]) for e in fewer["entities"]} == {"Postgres": 2, "Redis": 2}
    assert client.post("/api/graph/entities", json={"profiles": ["nope"]}).status_code == 404
    assert client.get("/api/graph/entities").status_code == 405


def test_a_page_load_with_entities_builds_the_graph_once(client, backend, entity_graph):
    import ogham.dashboard_graph as graph_module

    with patch.object(graph_module, "build_graph", wraps=graph_module.build_graph) as build:
        shown = client.get("/api/graph").json()
        ids = [node["id"] for node in shown["nodes"]]
        resp = client.post("/api/graph/entities", json={"profiles": ["work"], "memory_ids": ids})

    assert resp.status_code == 200
    assert build.call_count == 1
    backend.get_all_memories_full.assert_called_once_with("work")
    backend.list_relationships.assert_called_once_with("work")


HITS = [
    {"id": B, "profile": "work", "content": "# Second\nbody"},
    {"id": A, "content": "first"},
]

# Everything the search route may call on the backend. All of it reads.
SEARCH_READS = {
    "list_profiles",
    "hybrid_search_memories",
    "in_result_contradictions",
    "gap_out_of_result_contradictions",
    "get_memory_by_id",
}


@pytest.fixture
def searchable(backend):
    backend.hybrid_search_memories.return_value = [dict(hit) for hit in HITS]
    backend.in_result_contradictions.return_value = []
    backend.gap_out_of_result_contradictions.return_value = {"pairs": []}
    with patch("ogham.embeddings.generate_embedding", return_value=[0.1, 0.2]) as embed:
        yield embed


def test_search_api_runs_hybrid_search_over_the_named_profiles(client, backend, searchable):
    resp = client.post("/api/graph/search", json={"q": "why uuid", "profiles": ["work", "home"]})

    assert resp.json() == [
        {"id": B, "profile": "work", "label": "Second"},
        {"id": A, "profile": None, "label": "first"},
    ]
    searchable.assert_called_once_with("why uuid")
    args, kwargs = backend.hybrid_search_memories.call_args
    # query_text, query_embedding, profile, limit, tags, source, profiles
    assert args == ("why uuid", [0.1, 0.2], "work", 20, None, None, ["work", "home"])
    assert client.post("/api/graph/search", json={"q": ""}).status_code == 422
    unknown = client.post("/api/graph/search", json={"q": "x", "profiles": ["nope"]})
    assert unknown.status_code == 404


def test_search_api_defaults_to_the_dashboard_profile(client, backend, searchable):
    client.post("/api/graph/search", json={"q": "x"})

    assert backend.hybrid_search_memories.call_args.args[6] == ["work"]


def test_search_records_no_access_and_changes_no_relationship(client, backend, searchable):
    writers = (
        "ogham.service.record_access",
        "ogham.service.emit_audit_event",
        "ogham.service.search_memories_enriched",
        "ogham.database.record_access",
        "ogham.database.emit_audit_event",
    )
    patches = [patch(target) for target in writers]
    mocks = [p.start() for p in patches]
    try:
        resp = client.post("/api/graph/search", json={"q": "why uuid", "profiles": ["work"]})
    finally:
        for p in patches:
            p.stop()

    assert resp.status_code == 200 and len(resp.json()) == 2
    for mock in mocks:
        mock.assert_not_called()
    # The backend is asked only to read: no access is recorded, no editing
    # window is opened, and no relationship is created or strengthened.
    called = {call[0].split(".")[0] for call in backend.method_calls}
    assert called <= SEARCH_READS, called - SEARCH_READS


def test_search_puts_a_superseded_memory_last(client, backend, searchable):
    backend.in_result_contradictions.return_value = [
        {"stale_id": B, "newer_id": A, "strength": 1.0}
    ]
    backend.hybrid_search_memories.return_value = [
        {"id": B, "profile": "work", "content": "old", "created_at": "2026-01-01T00:00:00"},
        {"id": A, "profile": "work", "content": "new", "created_at": "2026-02-01T00:00:00"},
    ]

    resp = client.post("/api/graph/search", json={"q": "x"})

    assert [hit["id"] for hit in resp.json()] == [A, B]


def test_search_cannot_be_fired_by_another_web_page(client, backend, searchable):
    # An image tag or a link sends a GET; an HTML form sends a POST, but never
    # as application/json. None of them may reach the embedding provider.
    assert client.get("/api/graph/search", params={"q": "x"}).status_code == 405
    assert client.post("/api/graph/search", params={"q": "x"}).status_code == 422
    assert client.post("/api/graph/search", data={"q": "x"}).status_code == 422
    as_text = client.post(
        "/api/graph/search", content='{"q": "x"}', headers={"Content-Type": "text/plain"}
    )
    assert as_text.status_code == 422
    # fetch() with mode "no-cors" and an untyped Blob body sends no
    # Content-Type at all. FastAPI parses that as JSON up to 0.131, which is
    # why the dashboard extra requires fastapi>=0.132.
    untyped = client.post("/api/graph/search", content='{"q": "x"}')
    assert "content-type" not in {k.lower() for k in untyped.request.headers}
    assert untyped.status_code == 422
    searchable.assert_not_called()
    backend.hybrid_search_memories.assert_not_called()


def test_summaries_api_lists_the_summaries_that_cite_a_memory(client):
    rows = [
        {
            "topic_key": "old",
            "content": "a",
            "status": "stale",
            "updated_at": "2026-01-01T00:00:00",
        },
        {
            "topic_key": "new",
            "content": "b",
            "status": "fresh",
            "updated_at": "2026-02-01T00:00:00",
        },
    ]
    target = "ogham.topic_summaries.get_affected_summaries_by_memory_id"
    with patch(target, return_value=rows) as affected:
        resp = client.get(f"/api/graph/memory/{A}/summaries", params={"profile": "work"})
        missing = client.get("/api/graph/memory/nope/summaries", params={"profile": "work"})

    assert [(s["topic"], s["status"], s["updated"]) for s in resp.json()] == [
        ("new", "fresh", "2026-02-01"),
        ("old", "stale", "2026-01-01"),
    ]
    affected.assert_called_once_with(A)
    assert missing.status_code == 404


def test_recent_api_pages_through_the_bound_profile_newest_first(client, backend):
    rows = [
        {"id": C, "content": "Newest", "created_at": "2026-03-01T00:00:00", "source": "cli"},
        {"id": B, "content": "Middle", "created_at": "2026-02-01T00:00:00", "source": None},
        {"id": A, "content": "# Oldest", "created_at": "2026-01-01T00:00:00", "source": "cli"},
    ]
    backend.list_recent_memories.side_effect = (
        lambda profile, limit, source=None, tags=None, offset=0: rows[offset : offset + limit]
    )
    backend.get_memory_stats.return_value = {"total": 3}

    first = client.get("/api/graph/recent", params={"limit": 2}).json()
    rest = client.get("/api/graph/recent", params={"offset": 2, "limit": 2}).json()

    assert first["total"] == 3
    assert [m["label"] for m in first["memories"]] == ["Newest", "Middle"]
    assert rest["memories"] == [
        {"id": A, "label": "Oldest", "created_at": "2026-01-01T00:00:00", "source": "cli"}
    ]
    # Each batch is one query with an offset, not a read of the whole profile.
    backend.get_all_memories_full.assert_not_called()
    assert backend.list_recent_memories.call_args.args[-1] == 2


def test_graph_page_is_self_contained(client):
    resp = client.get("/")

    assert resp.status_code == 200
    assert "ForceGraph" in resp.text
    assert "renderMarkdown" in resp.text
    # No CDN: the library ships inside the package.
    assert "<script src=" not in resp.text
    assert 'href="http' not in resp.text


def test_the_graph_is_the_dashboard_and_the_old_page_moves(client, backend):
    backend.get_memory_stats.return_value = {"total": 4}
    backend.list_recent_memories.return_value = []

    home = client.get("/").text
    assert "Ogham Dashboard" in home
    assert 'id="graph"' in home
    assert all(f'id="{window}"' in home for window in ("sources", "recent"))
    assert client.get("/overview").status_code == 200


def test_graph_page_escapes_the_profile_name(backend):
    pytest.importorskip("fastapi", reason="dashboard tests require the [dashboard] extra")
    from starlette.testclient import TestClient

    from ogham.dashboard_server import create_app

    resp = TestClient(create_app(profile="<script>x")).get("/")
    assert "<script>x" not in resp.text
    assert "&lt;script&gt;x" in resp.text


def test_the_profiles_window_can_select_every_profile(client):
    # The box asks for the profiles by name, so the default stays the
    # dashboard's own profile.
    assert 'id="profiles-every"' in client.get("/").text
    data = client.get("/api/graph", params={"profiles": "work,archive,home"}).json()
    assert data["shown"] == [p["name"] for p in data["profiles"]]
    assert client.get("/api/graph").json()["shown"] == ["work"]


# ── Backends ──────────────────────────────────────────────────────────


def test_facade_delegates_list_relationships():
    mock = MagicMock()
    db._backend = mock
    try:
        db.list_relationships("work")
    finally:
        db._backend = None
    mock.list_relationships.assert_called_once_with("work")


def _rows(first: int, count: int) -> list[dict[str, Any]]:
    return [
        {"id": i, "source_id": A, "target_id": B, "relationship": "related", "strength": 0.5}
        for i in range(first, first + count)
    ]


class _Query:
    """Fluent PostgREST double that records one request."""

    def __init__(self, log: list[dict[str, Any]], pages: list[list[dict[str, Any]]]):
        self._log, self._pages = log, pages
        self._call: dict[str, Any] = {}

    def from_(self, table: str):
        self._call = {"table": table}
        return self

    def select(self, columns: str):
        self._call["select"] = columns
        return self

    def eq(self, column: str, value: Any):
        self._call["eq"] = (column, value)
        return self

    def gt(self, column: str, value: Any):
        self._call["gt"] = (column, value)
        return self

    def order(self, column: str):
        self._call["order"] = column
        return self

    def limit(self, count: int):
        self._call["limit"] = count
        return self

    def execute(self):
        self._log.append(self._call)
        return MagicMock(data=self._pages.pop(0))


def test_supabase_list_relationships_filters_on_the_source_profile_and_pages():
    log: list[dict[str, Any]] = []
    pages = [[dict(r, src={"profile": "work"}) for r in _rows(1, 1000)], _rows(1001, 2), []]
    backend = SupabaseBackend()
    with patch.object(backend, "_get_client", return_value=_Query(log, pages)):
        rows = backend.list_relationships("work")

    assert len(rows) == 1002
    # A short page does not end the paging; only an empty one does.
    assert len(log) == 3
    assert log[2]["gt"] == ("id", 1002)
    assert "src" not in rows[0]
    assert log[0]["table"] == "memory_relationships"
    assert "memories!source_id!inner(profile)" in log[0]["select"]
    assert log[0]["eq"] == ("src.profile", "work")
    assert "gt" not in log[0]
    assert log[1]["gt"] == ("id", 1000)


class _CappedQuery(_Query):
    """PostgREST double over a table, never returning more than ``cap`` rows.

    This is what a project's max-rows setting does to every response.
    """

    def __init__(self, log: list[dict[str, Any]], table: list[dict[str, Any]], cap: int):
        super().__init__(log, [])
        self._table, self._cap = table, cap

    def execute(self):
        self._log.append(self._call)
        after = self._call.get("gt", ("id", 0))[1]
        count = min(self._call["limit"], self._cap)
        page = [dict(row) for row in self._table if row["id"] > after][:count]
        return MagicMock(data=page)


def test_supabase_list_relationships_survives_a_row_cap_below_the_batch():
    log: list[dict[str, Any]] = []
    backend = SupabaseBackend()
    with patch.object(backend, "_get_client", return_value=_CappedQuery(log, _rows(1, 2500), 400)):
        rows = backend.list_relationships("work")

    # Stopping on the first short page would return 400.
    assert [row["id"] for row in rows] == list(range(1, 2501))
    assert len(log) == 8


def test_postgres_list_relationships_joins_on_the_source_profile_and_pages():
    pytest.importorskip("psycopg", reason="postgres tests require the [postgres] extra")
    from ogham.backends.postgres import PostgresBackend

    calls: list[tuple[str, dict[str, Any]]] = []
    pages = [_rows(1, 1000), _rows(1001, 2), []]

    def execute(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        calls.append((sql, dict(params)))
        return pages.pop(0)

    backend = PostgresBackend()
    with patch.object(backend, "_execute", side_effect=execute):
        rows = backend.list_relationships("work")

    assert len(rows) == 1002
    sql = calls[0][0]
    assert "JOIN memories m ON m.id = r.source_id" in sql
    assert "m.profile = %(profile)s" in sql
    assert [params["last_id"] for _, params in calls] == [0, 1000, 1002]
    assert all(params["profile"] == "work" for _, params in calls)


def test_postgres_list_relationships_stops_on_an_empty_page_not_a_short_one():
    pytest.importorskip("psycopg", reason="postgres tests require the [postgres] extra")
    from ogham.backends.postgres import PostgresBackend

    table = _rows(1, 2500)

    def execute(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        # A server that never returns more than 400 rows, whatever the LIMIT.
        return [row for row in table if row["id"] > params["last_id"]][:400]

    backend = PostgresBackend()
    with patch.object(backend, "_execute", side_effect=execute):
        rows = backend.list_relationships("work")

    assert [row["id"] for row in rows] == list(range(1, 2501))
