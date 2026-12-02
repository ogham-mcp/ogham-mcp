"""Migration 051 -- ON CONFLICT ON CONSTRAINT <name> in the base upserts (TBU-308).

Pins:

(a) after 051, link_memory_entities and wiki_topic_upsert name the constraint,
    keep their SECURITY / SET clauses, and still upsert (mention_count bumps);
(b) a key created under another name is renamed to the one ON CONSTRAINT
    expects, and a second run changes nothing;
(c) an install with no such constraint stops with an error rather than
    leaving every upsert to fail at runtime.

Everything runs inside a transaction that is rolled back.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
MIG = (REPO / "sql/migrations/051_on_conflict_on_constraint.sql").read_text()
ENT_KEY = "entities_canonical_name_entity_type_key"

# Puts link_memory_entities back to the pre-051 column-list target.
REVERT_LINK = (
    "DO $$ DECLARE d text; BEGIN "
    "d := pg_get_functiondef('link_memory_entities(uuid,text,text[])'::regprocedure); "
    "EXECUTE replace(d, 'ON CONFLICT ON CONSTRAINT " + ENT_KEY + "', "
    "'ON CONFLICT (canonical_name, entity_type)'); END $$"
)


def _can_connect() -> bool:
    try:
        from ogham.config import settings

        if settings.database_backend != "postgres":
            return False
        from ogham.backends.postgres import PostgresBackend

        PostgresBackend()._execute("SELECT 1", fetch="scalar")
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.postgres_integration,
    pytest.mark.skipif(not _can_connect(), reason="Postgres backend not configured or unreachable"),
]


@pytest.fixture
def conn():
    import psycopg

    from ogham.config import settings

    with psycopg.connect(settings.database_url) as c:
        with c.transaction(force_rollback=True):
            yield c


def _fn(conn, name: str):
    return conn.execute(
        "SELECT prosrc, prosecdef, coalesce(proconfig, '{}') FROM pg_proc "
        "WHERE pronamespace = 'public'::regnamespace AND proname = %s",
        (name,),
    ).fetchone()


def _ent_key_names(conn) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            "SELECT conname FROM pg_constraint WHERE conrelid = 'public.entities'::regclass "
            "AND contype = 'u' ORDER BY 1"
        ).fetchall()
    ]


def test_rewrites_column_list_targets_and_keeps_the_rest(conn):
    conn.execute(REVERT_LINK)
    before = _fn(conn, "link_memory_entities")
    assert "ON CONFLICT (canonical_name, entity_type)" in before[0], "instrument: revert failed"

    conn.execute(MIG)

    src, secdef, cfg = _fn(conn, "link_memory_entities")
    assert f"ON CONFLICT ON CONSTRAINT {ENT_KEY}" in src
    assert "ON CONFLICT (canonical_name" not in src
    assert (secdef, cfg) == (before[1], before[2])
    assert (
        "ON CONFLICT ON CONSTRAINT topic_summaries_profile_topic_unique"
        in _fn(conn, "wiki_topic_upsert")[0]
    )

    # Still an upsert: the second call bumps mention_count instead of erroring.
    name = f"tbu308-{uuid.uuid4().hex[:8]}"
    mids = [
        conn.execute(
            "INSERT INTO memories (content, profile, source) VALUES (%s, 'tbu308', 'test') "
            "RETURNING id",
            (f"m{i}",),
        ).fetchone()[0]
        for i in range(2)
    ]
    for m in mids:
        conn.execute("SELECT link_memory_entities(%s, 'tbu308', ARRAY[%s])", (m, f"entity:{name}"))
    count = conn.execute(
        "SELECT mention_count FROM entities WHERE canonical_name = %s", (name,)
    ).fetchone()[0]
    assert count == 2


def test_renames_a_differently_named_key_and_is_idempotent(conn):
    conn.execute(f"ALTER TABLE entities RENAME CONSTRAINT {ENT_KEY} TO entities_odd_name")
    conn.execute(MIG)
    assert ENT_KEY in _ent_key_names(conn)
    assert "entities_odd_name" not in _ent_key_names(conn)

    src_before = _fn(conn, "link_memory_entities")[0]
    conn.execute(MIG)
    assert _fn(conn, "link_memory_entities")[0] == src_before
    assert ENT_KEY in _ent_key_names(conn)


def test_stops_when_the_key_is_missing(conn):
    import psycopg

    conn.execute(f"ALTER TABLE entities DROP CONSTRAINT {ENT_KEY} CASCADE")
    with pytest.raises(psycopg.errors.RaiseException, match="no UNIQUE constraint"):
        with conn.transaction():
            conn.execute(MIG)
