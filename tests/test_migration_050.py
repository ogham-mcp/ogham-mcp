"""Migration 050 -- iterative HNSW scans for filtered vector search (TBU-306).

Pins three things:

(a) every schema file applies the setting AFTER the last definition of each
    vector-search function -- CREATE OR REPLACE FUNCTION resets proconfig, so a
    function redefined below the block silently loses it;
(b) on a fresh install the three distance-ordered functions actually carry
    ``hnsw.iterative_scan=relaxed_order`` in pg_proc.proconfig;
(c) the behaviour: with the planner forced onto the HNSW path, a small profile
    gets ALL its rows back. Break-the-fix: with the setting RESET on the
    function, the same call returns fewer -- the defect this exists to stop.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
SCHEMAS = ["sql/schema_postgres.sql", "sql/schema.sql", "sql/schema_selfhost_supabase.sql"]
# Only functions that ORDER BY distance under a LIMIT can be served by HNSW.
FUNCS = ["hybrid_search_memories", "auto_link_memory", "wiki_topic_search"]
SETTING = "hnsw.iterative_scan=relaxed_order"


@pytest.mark.parametrize("schema", SCHEMAS)
def test_setting_block_follows_every_function_definition(schema):
    text = (REPO / schema).read_text()
    block_at = text.find("050_hnsw_iterative_scan")
    assert block_at > 0, f"{schema} is missing the migration-050 block"
    assert "ALTER FUNCTION %s SET hnsw.iterative_scan" in text[block_at:]
    for fn in FUNCS:
        pattern = rf"(?i)create\s+(or\s+replace\s+)?function\s+(public\.)?{fn}\s*\("
        defs = [m.start() for m in re.finditer(pattern, text)]
        assert defs, f"{fn} not defined in {schema}"
        assert max(defs) < block_at, (
            f"{fn} is (re)defined after the 050 block in {schema}; the setting would be lost"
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


def _pgvector_at_least_08(be) -> bool:
    v = be._execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'", fetch="scalar")
    major, minor = (int(x) for x in str(v).split("-")[0].split(".")[:2])
    return (major, minor) >= (0, 8)


@pytest.fixture
def be():
    from ogham.backends.postgres import PostgresBackend

    backend = PostgresBackend()
    if not _pgvector_at_least_08(backend):
        pytest.skip("pgvector < 0.8: iterative scans unavailable, migration is a no-op")
    # Re-apply so the assertion holds even on a scratch DB installed before 050.
    mig = (REPO / "sql/migrations/050_hnsw_iterative_scan.sql").read_text()
    backend._execute(mig, fetch="none")
    return backend


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _can_connect(), reason="Postgres backend not configured or unreachable")
def test_functions_carry_iterative_scan(be):
    rows = be._execute(
        "SELECT p.proname, coalesce(p.proconfig, '{}') AS cfg FROM pg_proc p "
        "JOIN pg_namespace n ON n.oid = p.pronamespace "
        "WHERE n.nspname = 'public' AND p.proname = ANY(%(f)s)",
        {"f": FUNCS},
        fetch="all",
    )
    seen = {r["proname"] for r in rows}
    assert seen == set(FUNCS)
    missing = [r["proname"] for r in rows if SETTING not in r["cfg"]]
    assert not missing, f"no {SETTING} on: {missing}"


SMALL, BIG = "tbu306-small", "tbu306-big"
# Pin the pre-fix behaviour explicitly. RESET used to be enough, but pgvector
# 1.0.0 changed the server default of hnsw.iterative_scan from off to
# strict_order, so a RESET function fell back to a default that already
# fixes the under-return and the break-the-fix step proved nothing.
RESET_HYBRID = (
    "DO $$ DECLARE f regprocedure; BEGIN "
    "FOR f IN SELECT oid::regprocedure FROM pg_proc "
    "WHERE proname = 'hybrid_search_memories' "
    "LOOP EXECUTE format('ALTER FUNCTION %s SET hnsw.iterative_scan = off', f); "
    "END LOOP; END $$"
)
N_SMALL, N_BIG, K = 15, 600, 10


def _forced_hnsw_count(conn, dim: int, query: str) -> int:
    """hybrid_search_memories for the small profile, every non-HNSW path removed.

    The query text matches nothing, so the keyword side is empty and the row
    count is exactly what the semantic CTE produced.

    Runs inside the caller's transaction, which is rolled back: the btree that
    normally serves small profiles is dropped transactionally and seqscan is
    disabled, so the only remaining plan is the HNSW index with a post-filter.
    """
    conn.execute("DROP INDEX IF EXISTS memories_profile_created_at_idx")
    conn.execute("SET LOCAL enable_seqscan = off")
    conn.execute("SET LOCAL enable_bitmapscan = off")
    return conn.execute(
        "SELECT count(*) FROM hybrid_search_memories("
        "query_text => 'zqxjv', query_embedding => %s::vector, "
        "match_count => %s, filter_profile => %s)",
        (query, K, SMALL),
    ).fetchone()[0]


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _can_connect(), reason="Postgres backend not configured or unreachable")
def test_small_profile_gets_all_rows_on_hnsw_path(be):
    import psycopg

    from ogham.config import settings

    dim = settings.embedding_dim
    rnd = random.Random(306)

    def vec() -> str:
        return "[" + ",".join(f"{rnd.uniform(-1, 1):.4f}" for _ in range(dim)) + "]"

    with psycopg.connect(settings.database_url) as conn:
        try:
            conn.execute("DELETE FROM memories WHERE profile = ANY(%s)", ([SMALL, BIG],))
            for profile, n in ((BIG, N_BIG), (SMALL, N_SMALL)):
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO memories (content, profile, source, embedding) "
                        "VALUES (%s, %s, 'tbu306', %s::vector)",
                        [(f"{profile}-{i}", profile, vec()) for i in range(n)],
                    )
            conn.execute("ANALYZE memories")
            conn.commit()
            query = vec()

            # With the fix: every one of K rows comes back.
            with conn.transaction(force_rollback=True):
                assert _forced_hnsw_count(conn, dim, query) == K

            # Break the fix: same call, setting removed from the function.
            with conn.transaction(force_rollback=True):
                conn.execute(RESET_HYBRID)
                assert _forced_hnsw_count(conn, dim, query) < K, (
                    "without iterative_scan the HNSW post-filter should under-return; "
                    "if it does not, this test no longer proves the fix"
                )
        finally:
            conn.rollback()
            conn.execute("DELETE FROM memories WHERE profile = ANY(%s)", ([SMALL, BIG],))
            conn.commit()


# ── TBU-311: a non-superuser owner must be able to apply it ─────────────────

_PRELOAD_MARKER = "EXECUTE format('SELECT %L::%I.vector'"


def _apply_as_non_superuser(migration_sql: str) -> list[str]:
    """Apply the migration in a FRESH session (pgvector not yet loaded) as a
    NOSUPERUSER role that owns the target functions, as on managed Postgres.
    Everything runs in one transaction that is rolled back. Returns the
    proconfig of hybrid_search_memories afterwards."""
    import uuid

    import psycopg
    from psycopg import sql

    from ogham.config import settings

    role = sql.Identifier(f"tbu311_{uuid.uuid4().hex[:8]}")
    with psycopg.connect(settings.database_url) as conn:
        try:
            with conn.transaction(force_rollback=True):
                conn.execute(sql.SQL("CREATE ROLE {} NOSUPERUSER NOLOGIN").format(role))
                funcs = conn.execute(
                    "SELECT oid::regprocedure::text FROM pg_proc "
                    "WHERE pronamespace = 'public'::regnamespace AND proname = ANY("
                    "ARRAY['hybrid_search_memories','auto_link_memory','wiki_topic_search'])"
                ).fetchall()
                for (sig,) in funcs:
                    alter = sql.SQL("ALTER FUNCTION {} OWNER TO {}")
                    conn.execute(alter.format(sql.SQL(sig), role))
                conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
                conn.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
                conn.execute(migration_sql.encode())
                row = conn.execute(
                    "SELECT coalesce(proconfig, '{}') FROM pg_proc "
                    "WHERE proname = 'hybrid_search_memories' LIMIT 1"
                ).fetchone()
                assert row is not None
                return list(row[0])
        finally:
            with psycopg.connect(settings.database_url, autocommit=True) as c:
                c.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(role))


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _can_connect(), reason="Postgres backend not configured or unreachable")
def test_non_superuser_owner_can_apply(be):
    mig = (REPO / "sql/migrations/050_hnsw_iterative_scan.sql").read_text()
    assert _PRELOAD_MARKER in mig
    assert SETTING in _apply_as_non_superuser(mig)


@pytest.mark.postgres_integration
@pytest.mark.skipif(not _can_connect(), reason="Postgres backend not configured or unreachable")
def test_break_without_the_preload_a_non_superuser_is_refused(be):
    import psycopg

    mig = (REPO / "sql/migrations/050_hnsw_iterative_scan.sql").read_text()
    start = mig.index("    EXECUTE format('SELECT %L::%I.vector'")
    end = mig.index("    FOR f IN", start)
    broken = mig[:start] + mig[end:]
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="hnsw.iterative_scan"):
        _apply_as_non_superuser(broken)


@pytest.mark.parametrize("schema", SCHEMAS)
def test_schema_blocks_carry_the_preload(schema):
    text = (REPO / schema).read_text()
    block = text[text.find("050_hnsw_iterative_scan") :]
    assert _PRELOAD_MARKER in block, f"{schema}: 050 block lacks the pgvector preload (TBU-311)"
