"""Supabase enumerations must return every row, not the first page (TBU-332).

PostgREST caps a response at the project's max-rows setting and drops the
rest without an error. A read that calls ``.execute()`` once therefore
returns a silently truncated result past that cap. These tests drive each
enumeration through a fake client that enforces a cap, so a read that
forgets to page loses rows here.

The cap is enforced *below* the client's own page size in some cases: a
project can set max-rows lower than the size we ask for, and a loop that
stops on ``len(page) < page_size`` would quit after the first short page.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from postgrest import SyncPostgrestClient

from ogham.backends.supabase import SupabaseBackend
from ogham.supabase.entity_graph import SupabaseEntityGraph
from ogham.supabase.paging import IN_CHUNK, PAGE_SIZE, select_all


class _Result:
    def __init__(self, data: Any):
        self.data = data


class _Builder:
    def __init__(self, client: "_CappedClient", table: str):
        self._client = client
        self._table = table
        self._eq: dict[str, Any] = {}
        self._in: tuple[str, set[Any]] | None = None
        self._null: list[str] = []
        self._order: list[str] = []
        self._range: tuple[int, int] | None = None
        self._gt: tuple[str, Any] | None = None

    def select(self, _columns: str) -> "_Builder":
        return self

    def eq(self, col: str, val: Any) -> "_Builder":
        self._eq[col] = val
        return self

    def in_(self, col: str, vals: list[Any]) -> "_Builder":
        self._in = (col, set(vals))
        return self

    def is_(self, col: str, _val: str) -> "_Builder":
        self._null.append(col)
        return self

    def order(self, col: str, **_kw: Any) -> "_Builder":
        self._order.append(col)
        return self

    def gt(self, col: str, val: Any) -> "_Builder":
        self._gt = (col, val)
        return self

    def limit(self, n: int) -> "_Builder":
        self._range = (0, n - 1)
        return self

    def range(self, start: int, end: int) -> "_Builder":
        self._range = (start, end)
        return self

    def execute(self) -> _Result:
        rows = [
            r
            for r in self._client.tables[self._table]
            if all(r.get(k) == v for k, v in self._eq.items())
            and all(r.get(c) is None for c in self._null)
            and (self._in is None or r.get(self._in[0]) in self._in[1])
            and (self._gt is None or r[self._gt[0]] > self._gt[1])
        ]
        for col in reversed(self._order):
            rows.sort(key=lambda r, c=col: r[c])
        self._client.calls.append((self._table, bool(self._order), self._range))
        if self._in is not None:
            self._client.in_sizes.append(len(self._in[1]))
        start, end = self._range if self._range else (0, len(rows) - 1)
        page = rows[start : end + 1]
        return _Result(page[: self._client.max_rows])


class _CappedClient:
    """Fake PostgREST client that, like the real one, never returns more
    than ``max_rows`` rows in one response."""

    def __init__(self, tables: dict[str, list[dict[str, Any]]], max_rows: int):
        self.tables = tables
        self.max_rows = max_rows
        self.calls: list[tuple[str, bool, tuple[int, int] | None]] = []
        self.in_sizes: list[int] = []

    def table(self, name: str) -> _Builder:
        return _Builder(self, name)

    from_ = table


N = 2_500  # more than one page, and not a multiple of either cap
CAPS = [PAGE_SIZE, 400]  # the server's cap at, and below, our page size


def _tables() -> dict[str, list[dict[str, Any]]]:
    mentions = [{"memory_id": f"m{i // 3:05d}", "entity_id": i, "profile": "p"} for i in range(N)]
    edges = [
        {
            "id": i,
            "subject_id": i,
            "object_id": i + 1,
            "predicate": "related_to",
            "profile": "p",
            "fact_id": None,
            "strength": 1.0,
            "metadata": {},
            "derived_from": [],
            "valid_from": None,
            "valid_to": None,
        }
        for i in range(N)
    ]
    entities = [
        {"id": i, "canonical_name": f"e{i}", "entity_type": "concept"} for i in range(N + 1)
    ]
    aliases = [{"entity_id": i // 2, "alias": f"a{i:05d}", "profile": "p"} for i in range(N)]
    memories = [{"id": f"{i:08d}", "content": f"m{i}", "profile": "p"} for i in range(N)]
    topics = [{"topic_key": f"t{i:05d}", "profile_id": "p"} for i in range(N)]
    return {
        "memory_entities": mentions,
        "entity_edges": edges,
        "entities": entities,
        "entity_aliases": aliases,
        "topic_summaries": topics,
        "memories": memories,
    }


def _backend(client: _CappedClient) -> SupabaseBackend:
    backend = SupabaseBackend()
    backend._client = cast(SyncPostgrestClient, client)
    return backend


def _graph(client: _CappedClient) -> SupabaseEntityGraph:
    return SupabaseEntityGraph(cast(SyncPostgrestClient, client), allowed_predicates=[])


@pytest.mark.parametrize("cap", CAPS)
def test_select_all_returns_every_row(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    rows = select_all(lambda: client.table("topic_summaries").select("*").order("topic_key"))
    assert [r["topic_key"] for r in rows] == [f"t{i:05d}" for i in range(N)]


def test_select_all_on_empty_table() -> None:
    client = _CappedClient({"topic_summaries": []}, max_rows=PAGE_SIZE)
    assert select_all(lambda: client.table("topic_summaries").select("*").order("topic_key")) == []


@pytest.mark.parametrize("cap", CAPS)
def test_get_memory_entities_is_complete(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    out = _backend(client).get_memory_entities("p")
    assert sum(len(ids) for ids in out.values()) == N
    assert all(ordered for _, ordered, _ in client.calls)


@pytest.mark.parametrize("cap", CAPS)
def test_wiki_topic_list_all_is_complete(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    assert len(_backend(client).wiki_topic_list_all("p")) == N


@pytest.mark.parametrize("cap", CAPS)
def test_list_entities_is_complete_and_chunks_the_id_list(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    entities = _graph(client).list_entities("p")
    # memory links cover 0..N-1, edge objects add N
    assert [e.id for e in entities] == list(range(N + 1))
    assert client.in_sizes and max(client.in_sizes) <= IN_CHUNK


@pytest.mark.parametrize("cap", CAPS)
def test_list_edges_is_complete(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    assert len(_graph(client).list_edges("p")) == N


@pytest.mark.parametrize("cap", CAPS)
def test_list_aliases_is_complete(cap: int) -> None:
    client = _CappedClient(_tables(), max_rows=cap)
    out = _graph(client).list_aliases("p")
    assert sum(len(a) for a in out.values()) == N
    assert out[0] == ["a00000", "a00001"]


@pytest.mark.parametrize("cap", [400])
def test_keyset_loop_does_not_stop_on_a_short_page(cap: int) -> None:
    """A max-rows cap below the loop's batch size makes every page short."""
    client = _CappedClient(_tables(), max_rows=cap)
    assert len(_backend(client).get_all_memories_content("p")) == N
