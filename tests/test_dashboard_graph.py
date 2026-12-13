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


def test_graph_page_is_self_contained(client):
    resp = client.get("/")

    assert resp.status_code == 200
    assert "ForceGraph" in resp.text
    # No CDN: the library ships inside the package.
    assert "<script src=" not in resp.text
    assert 'href="http' not in resp.text


def test_the_graph_is_the_dashboard_and_the_old_page_moves(client, backend):
    backend.get_memory_stats.return_value = {"total": 4}
    backend.list_recent_memories.return_value = []

    home = client.get("/").text
    assert "Ogham Dashboard" in home
    assert 'id="graph"' in home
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
