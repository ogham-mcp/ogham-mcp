"""TBU-308 / GH #98 -- opt-in tenant isolation for Postgres-direct installs.

``sql/schema_postgres_rls.sql`` is run by an admin AFTER ``schema_postgres.sql``.
Each tenant gets its own LOGIN role and runs its own ``ogham serve`` with that
role in ``DATABASE_URL``. Row-level security keys on ``session_user`` through
the admin-only ``ogham_tenant_roles`` map, so the tenant identity comes from the
database credentials, never from anything a client sends.

What these tests pin, and why each one exists:

(a) Every read path -- hybrid search, match, the graph walks, list/recent, the
    audit log, the wiki -- returns none of tenant A's rows to tenant B, and B
    cannot write a row stamped with A's tenant id.
(b) The ten SECURITY DEFINER functions in the base schema. A SECURITY DEFINER
    function runs as its owner, and when the owner is a superuser (the usual
    case: whoever ran schema_postgres.sql) RLS does not apply to it at all,
    FORCE or not. The template switches them to SECURITY INVOKER; these tests
    call each one as B against A's rows.
(c) Two tenants storing the same entity / alias / topic / profile name get two
    rows, not a conflict on a row the caller cannot see. The base functions
    name the constraint (migration 051), whose name the template keeps, so the
    template carries no copies of them; a static check fails if any base
    function or app SQL names a re-keyed key by its columns again.
(d) A login role that is in the ``ogham_tenant`` group but has no mapping gets
    nothing back and cannot write (fail closed).
(e) Break-the-fix: with RLS removed, and separately with the functions put back
    to SECURITY DEFINER, the checks in (a) and (b) must report leaks. A check
    that cannot fail is not a check.
(f) The default install is untouched: ``schema_postgres.sql`` is not edited,
    and the rest of the suite plus the drift gate cover it.

Every DB test builds its own throwaway database (name contains ``scratch``) and
its own uniquely-named roles, and drops them afterwards. Roles are
CLUSTER-wide, so a fixed role name would collide across parallel runs.
Vectors are literals; no embedding API is called.

Run:
    DATABASE_URL=postgresql://ogham:<pw>@localhost:<port>/ogham_scratch \\
    DATABASE_BACKEND=postgres uv run pytest tests/test_postgres_rls_tenant_isolation.py
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg.rows import dict_row

REPO_ROOT = Path(__file__).parent.parent
BASE_SCHEMA = REPO_ROOT / "sql" / "schema_postgres.sql"
RLS_TEMPLATE = REPO_ROOT / "sql" / "schema_postgres_rls.sql"
MIGRATION_019 = REPO_ROOT / "sql" / "migrations" / "019_tenant_isolation.sql"

DIM = 16
# Both tenants use the SAME profile name on purpose: isolation must come from
# RLS, not from a profile filter that happens to differ.
PROFILE = "shared"

TENANT_TABLES = (
    "memories",
    "profile_settings",
    "memory_lifecycle",
    "memory_relationships",
    "audit_log",
    "entities",
    "memory_entities",
    "entity_edges",
    "entity_aliases",
    "topic_summaries",
    "topic_summary_sources",
)

# The ten SECURITY DEFINER functions in schema_postgres.sql.
DEFINER_FUNCTIONS = (
    "link_memory_entities(uuid, text, text[])",
    "refresh_entity_temporal_span(bigint)",
    "spread_entity_activation_memories(text[], text, integer, double precision, "
    "double precision, integer)",
    "lifecycle_advance_fresh_to_stable(text, timestamptz, double precision, double precision)",
    "lifecycle_close_editing_windows(text, timestamptz)",
    "lifecycle_open_editing_window(uuid[])",
    "lifecycle_pipeline_counts(text)",
    "hebbian_strengthen_edges(text[], text[], real, real)",
    "entity_graph_density(text)",
    "suggest_unlinked_by_shared_entities(uuid, text, integer, integer)",
)

# Natural keys the template widens with tenant_id. Any ON CONFLICT that names
# one of these by column list breaks under the template.
REKEYED_CONFLICT_TARGETS = (
    "(canonical_name, entity_type)",
    "(alias, profile)",
    "(profile_id, topic_key)",
    "(profile)",
)


# ── helpers ────────────────────────────────────────────────────────────────


def _url_with(url: str, *, db: str | None = None, user: str | None = None, pw: str = "") -> str:
    parts = urlsplit(url)
    netloc = parts.netloc
    if user is not None:
        host = parts.hostname or "localhost"
        port = f":{parts.port}" if parts.port else ""
        netloc = f"{user}:{pw}@{host}{port}"
    path = f"/{db}" if db is not None else parts.path
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _vec(i: int) -> str:
    values = [0.01] * DIM
    values[i % DIM] = 1.0
    return "[" + ",".join(f"{v:.4f}" for v in values) + "]"


def _apply_template(db_url: str, default_tenant: str) -> subprocess.CompletedProcess[str]:
    psql = shutil.which("psql")
    if psql is None:
        pytest.fail("psql is required: the RLS template is a psql script (psql -v ...)")
    return subprocess.run(
        [
            psql,
            db_url,
            "-X",
            "-q",
            "-v",
            "ON_ERROR_STOP=1",
            "-v",
            f"default_tenant={default_tenant}",
            "-f",
            str(RLS_TEMPLATE),
        ],
        capture_output=True,
        text=True,
    )


def _admin_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if "scratch" not in url.lower():
        pytest.skip("DATABASE_URL must point at a scratch Postgres database")
    return url


@dataclass
class Tenant:
    role: str
    tenant_id: str
    url: str
    memory_ids: list[str] = field(default_factory=list)


@dataclass
class RlsDb:
    name: str
    admin_url: str
    a: Tenant
    b: Tenant
    unmapped_url: str
    legacy_id: str
    seed: dict[str, Any] = field(default_factory=dict)

    def admin(self) -> Any:
        return _as(self.admin_url)


@contextmanager
def _rls_database(*, with_019: bool = False, before_template: str = "") -> Iterator[RlsDb]:
    """Throwaway DB: base schema (+ optional migration 019, + optional admin SQL)
    + template + 2 tenants."""
    from ogham.schema_apply import render_schema_sql

    base_url = _admin_url()
    hexid = uuid.uuid4().hex[:8]
    name = f"ogham_scratch_rls_{hexid}"
    role_a, role_b, role_x = f"rls_a_{hexid}", f"rls_b_{hexid}", f"rls_x_{hexid}"
    pw = uuid.uuid4().hex
    tenant_a, tenant_b = str(uuid.uuid4()), str(uuid.uuid4())

    server_admin = _url_with(base_url, db="postgres")
    db_admin = _url_with(base_url, db=name)
    with psycopg.connect(server_admin, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"'.encode())
    try:
        with psycopg.connect(db_admin, autocommit=True) as c:
            c.execute(render_schema_sql(BASE_SCHEMA.read_text(), DIM).encode())
            if with_019:
                c.execute(MIGRATION_019.read_text().encode())
            if before_template:
                c.execute(before_template.encode())
            row = c.execute(
                "INSERT INTO memories (content, profile, embedding) "
                "VALUES ('legacy nebula row written before the template', %s, %s::vector) "
                "RETURNING id",
                (PROFILE, _vec(0)),
            ).fetchone()
            assert row is not None
            legacy_id = str(row[0])

        applied = _apply_template(db_admin, tenant_a)
        assert applied.returncode == 0, f"template failed:\n{applied.stderr}"

        with psycopg.connect(db_admin, autocommit=True) as c:
            c.execute("SELECT ogham_add_tenant(%s, %s, %s::uuid)", (role_a, pw, tenant_a))
            c.execute("SELECT ogham_add_tenant(%s, %s, %s::uuid)", (role_b, pw, tenant_b))
            # In the group, so it has every grant -- but no mapping.
            c.execute(
                f"CREATE ROLE \"{role_x}\" LOGIN PASSWORD '{pw}' IN ROLE ogham_tenant".encode()
            )

        yield RlsDb(
            name=name,
            admin_url=db_admin,
            a=Tenant(role_a, tenant_a, _url_with(db_admin, user=role_a, pw=pw)),
            b=Tenant(role_b, tenant_b, _url_with(db_admin, user=role_b, pw=pw)),
            unmapped_url=_url_with(db_admin, user=role_x, pw=pw),
            legacy_id=legacy_id,
        )
    finally:
        with psycopg.connect(server_admin, autocommit=True) as c:
            c.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'.encode())
            for role in (role_a, role_b, role_x):
                c.execute(f'DROP ROLE IF EXISTS "{role}"'.encode())
            try:
                c.execute("DROP ROLE IF EXISTS ogham_tenant")
            except psycopg.Error:
                pass  # another scratch DB on this cluster still holds grants to it


def _as(url: str) -> Any:
    # Any, not Connection[dict]: every fetchone() here is on a row the test
    # just wrote, and None-narrowing each one would bury the assertions.
    return psycopg.connect(url, autocommit=True, row_factory=cast(Any, dict_row))


def _insert_memory(c, content: str, vec_ix: int, tags: list[str] | None = None) -> str:
    row = c.execute(
        "INSERT INTO memories (content, profile, embedding, tags, importance, surprise) "
        "VALUES (%s, %s, %s::vector, %s, 0.9, 0.9) RETURNING id",
        (content, PROFILE, _vec(vec_ix), tags or []),
    ).fetchone()
    return str(row["id"])


def _seed(db: RlsDb) -> None:
    """Tenant A gets one row in every tenant table; B gets a small footprint."""
    a, b = db.a, db.b
    with _as(a.url) as c:
        m1 = _insert_memory(c, "nebula alpha secret one", 1, ["entity:Nebula"])
        m2 = _insert_memory(c, "nebula alpha secret two", 2, ["entity:Nebula"])
        m3 = _insert_memory(c, "nebula alpha secret three", 3, ["entity:Nebula"])
        a.memory_ids = [m1, m2, m3, db.legacy_id]
        c.execute(
            "INSERT INTO memory_relationships (source_id, target_id, relationship, strength) "
            "VALUES (%s, %s, 'related', 0.5)",
            (m1, m2),
        )
        for m in (m1, m2, m3):
            c.execute("SELECT link_memory_entities(%s, %s, ARRAY['entity:Nebula'])", (m, PROFILE))
        c.execute("SELECT link_memory_entities(%s, %s, ARRAY['entity:Orion'])", (m1, PROFILE))
        nebula = c.execute("SELECT id FROM entities WHERE canonical_name = 'Nebula'").fetchone()
        orion = c.execute("SELECT id FROM entities WHERE canonical_name = 'Orion'").fetchone()
        # Sentinel: refresh_entity_temporal_span would recompute this to 1.
        c.execute("UPDATE entities SET session_count = 99 WHERE id = %s", (nebula["id"],))
        c.execute(
            "UPDATE memory_lifecycle SET stage = 'stable' WHERE memory_id = %s",
            (m1,),
        )
        c.execute(
            "UPDATE memory_lifecycle SET stage = 'editing', "
            "stage_entered_at = now() - interval '2 days' WHERE memory_id = %s",
            (m2,),
        )
        c.execute(
            "UPDATE memory_lifecycle SET stage_entered_at = now() - interval '2 days' "
            "WHERE memory_id = %s",
            (m3,),
        )
        c.execute(
            "INSERT INTO audit_log (profile, operation, resource_id) VALUES (%s, 'store', %s)",
            (PROFILE, m1),
        )
        c.execute("INSERT INTO profile_settings (profile, ttl_days) VALUES (%s, 30)", (PROFILE,))
        c.execute(
            "INSERT INTO entity_aliases (entity_id, alias, profile) VALUES (%s, 'nebby', %s)",
            (nebula["id"], PROFILE),
        )
        c.execute(
            "INSERT INTO entity_edges (subject_id, predicate, object_id, profile) "
            "VALUES (%s, 'RELATED_TO', %s, %s)",
            (nebula["id"], orion["id"], PROFILE),
        )
        c.execute(
            "SELECT wiki_topic_upsert(%s, 'nebula', 'alpha topic summary', %s::vector, "
            "ARRAY[%s]::uuid[], 'test-model', NULL, '\\x00'::bytea)",
            (PROFILE, _vec(1), m1),
        )
        db.seed.update(m1=m1, m2=m2, m3=m3, nebula_a=nebula["id"], orion_a=orion["id"])

    with _as(b.url) as c:
        mb = _insert_memory(c, "nebula bravo own note", 5, ["entity:Nebula"])
        b.memory_ids = [mb]
        c.execute("SELECT link_memory_entities(%s, %s, ARRAY['entity:Nebula'])", (mb, PROFILE))
        db.seed.update(mb=mb)


def _ids(rows) -> set[str]:
    return {str(r["id"]) for r in rows}


def _read_leaks(db: RlsDb) -> dict[str, Any]:
    """Run every read path as B. Value is what leaked; falsy means clean."""
    a_ids = set(db.a.memory_ids)
    m1, vec = db.seed["m1"], _vec(1)
    leaks: dict[str, Any] = {}
    with _as(db.b.url) as c:
        q = c.execute
        leaks["hybrid_search_memories"] = a_ids & _ids(
            q(
                "SELECT id FROM hybrid_search_memories('nebula', %s::vector, 50, %s)",
                (vec, PROFILE),
            ).fetchall()
        )
        leaks["match_memories"] = a_ids & _ids(
            q(
                "SELECT id FROM match_memories(%s::vector, -1.0, 50, NULL, NULL, %s)",
                (vec, PROFILE),
            ).fetchall()
        )
        leaks["explore_memory_graph"] = a_ids & _ids(
            q(
                "SELECT id FROM explore_memory_graph('nebula', %s::vector, %s, 10, 2, 0.0)",
                (vec, PROFILE),
            ).fetchall()
        )
        leaks["get_related_memories"] = a_ids & _ids(
            q("SELECT id FROM get_related_memories(%s, 2, 0.0)", (m1,)).fetchall()
        )
        leaks["wiki_walk_graph"] = a_ids & _ids(
            q("SELECT id FROM wiki_walk_graph(%s, 2)", (m1,)).fetchall()
        )
        leaks["list_recent"] = a_ids & _ids(
            q(
                "SELECT id FROM memories WHERE profile = %s ORDER BY created_at DESC LIMIT 50",
                (PROFILE,),
            ).fetchall()
        )
        counts = q("SELECT count FROM get_profile_counts() WHERE profile = %s", (PROFILE,))
        visible = sum(r["count"] for r in counts.fetchall())
        with db.admin() as admin:
            own = admin.execute(
                "SELECT count(*) AS n FROM memories WHERE tenant_id = %s AND profile = %s",
                (db.b.tenant_id, PROFILE),
            ).fetchone()["n"]
        leaks["get_profile_counts"] = max(visible - own, 0)
        leaks["audit_log"] = q(
            "SELECT id FROM audit_log WHERE resource_id = ANY(%s::uuid[])", (list(a_ids),)
        ).fetchall()
        leaks["wiki_topic_search"] = q(
            "SELECT id FROM wiki_topic_search(%s, %s::vector, 10, -1.0) "
            "WHERE content LIKE 'alpha%%'",
            (PROFILE, vec),
        ).fetchall()
        for table in TENANT_TABLES:
            row = q(
                f"SELECT count(*) AS n FROM {table} WHERE tenant_id IS DISTINCT FROM %s".encode(),
                (db.b.tenant_id,),
            ).fetchone()
            leaks[f"table:{table}"] = row["n"]
    return leaks


def _write_leaks(db: RlsDb) -> dict[str, Any]:
    """Writes as B against A. Value is what got through; falsy means blocked."""
    leaks: dict[str, Any] = {}
    m1, mb = db.seed["m1"], db.seed["mb"]
    with _as(db.b.url) as c:
        try:
            c.execute(
                "INSERT INTO memories (content, profile, tenant_id) VALUES ('forged', %s, %s)",
                (PROFILE, db.a.tenant_id),
            )
            leaks["insert_with_a_tenant_id"] = True
        except (psycopg.errors.InsufficientPrivilege, psycopg.errors.ForeignKeyViolation):
            leaks["insert_with_a_tenant_id"] = False
        try:
            c.execute("UPDATE memories SET tenant_id = %s WHERE id = %s", (db.a.tenant_id, mb))
            leaks["update_tenant_id_to_a"] = True
        except (psycopg.errors.InsufficientPrivilege, psycopg.errors.ForeignKeyViolation):
            leaks["update_tenant_id_to_a"] = False
        leaks["update_a_row"] = c.execute(
            "UPDATE memories SET content = 'pwned' WHERE id = %s", (m1,)
        ).rowcount
        leaks["delete_a_audit_row"] = c.execute(
            "DELETE FROM audit_log WHERE resource_id = %s", (m1,)
        ).rowcount
    return leaks


def _definer_leaks(db: RlsDb) -> dict[str, Any]:
    """Call each of the ten SECURITY DEFINER functions as B against A's rows."""
    s = db.seed
    a_ids = set(db.a.memory_ids)
    leaks: dict[str, Any] = {}

    def a_state(admin) -> dict[str, Any]:
        stages = {
            str(r["memory_id"]): r["stage"]
            for r in admin.execute(
                "SELECT memory_id, stage FROM memory_lifecycle WHERE tenant_id = %s",
                (db.a.tenant_id,),
            ).fetchall()
        }
        ent = admin.execute(
            "SELECT session_count, mention_count FROM entities WHERE id = %s", (s["orion_a"],)
        ).fetchone()
        neb = admin.execute(
            "SELECT session_count FROM entities WHERE id = %s", (s["nebula_a"],)
        ).fetchone()
        edge = admin.execute(
            "SELECT strength FROM memory_relationships WHERE source_id = %s AND target_id = %s",
            (s["m1"], s["m2"]),
        ).fetchone()
        return {
            "stages": stages,
            "orion_mentions": ent["mention_count"],
            "nebula_sessions": neb["session_count"],
            "edge_strength": edge["strength"],
        }

    def b_count(admin, sql: str) -> int:
        return admin.execute(sql.encode(), (db.b.tenant_id, PROFILE)).fetchone()["n"]

    with db.admin() as admin:
        before = a_state(admin)

    with _as(db.b.url) as c:
        q = c.execute
        # 1. link_memory_entities: B names an entity only A has.
        q("SELECT link_memory_entities(%s, %s, ARRAY['entity:Orion'])", (s["mb"], PROFILE))
        # 2. refresh_entity_temporal_span on A's entity id.
        q("SELECT refresh_entity_temporal_span(%s)", (s["nebula_a"],))
        # 3. spread activation over the shared entity name.
        spread = q(
            "SELECT memory_id FROM spread_entity_activation_memories("
            "ARRAY['entity:Nebula'], %s, 2, 0.65, 0.0, 50)",
            (PROFILE,),
        ).fetchall()
        leaks["spread_entity_activation_memories"] = a_ids & {str(r["memory_id"]) for r in spread}
        # 4-6. lifecycle writers.
        q(
            "SELECT lifecycle_advance_fresh_to_stable(%s, now() + interval '1 day', 0.0, 0.0)",
            (PROFILE,),
        )
        q("SELECT lifecycle_close_editing_windows(%s, now() + interval '1 day')", (PROFILE,))
        q("SELECT lifecycle_open_editing_window(%s::uuid[])", ([s["m1"]],))
        # 7. pipeline counts.
        counted = sum(
            r["n"] for r in q("SELECT n FROM lifecycle_pipeline_counts(%s)", (PROFILE,)).fetchall()
        )
        # 8. hebbian on A's existing edge. Under RLS the ON CONFLICT lands on a
        # row B cannot see and Postgres raises rather than updating it.
        try:
            q(
                "SELECT hebbian_strengthen_edges(%s::text[], %s::text[], 0.5, 0.5)",
                ([s["m1"]], [s["m2"]]),
            )
        except psycopg.errors.InsufficientPrivilege:
            pass
        # 9. density.
        density = q("SELECT entities, edges FROM entity_graph_density(%s)", (PROFILE,)).fetchone()
        # 10. suggest, seeded with A's memory id.
        suggested = q(
            "SELECT id FROM suggest_unlinked_by_shared_entities(%s, %s, 1, 50)",
            (s["m1"], PROFILE),
        ).fetchall()
        leaks["suggest_unlinked_by_shared_entities"] = a_ids & {str(r["id"]) for r in suggested}

    with db.admin() as admin:
        after = a_state(admin)
        b_lifecycle = b_count(
            admin,
            "SELECT count(*) AS n FROM memory_lifecycle WHERE tenant_id = %s AND profile = %s",
        )
        b_edges = b_count(
            admin,
            "SELECT count(*) AS n FROM memory_entities WHERE tenant_id = %s AND profile = %s",
        )
    leaks["link_memory_entities"] = after["orion_mentions"] != before["orion_mentions"]
    leaks["refresh_entity_temporal_span"] = after["nebula_sessions"] != before["nebula_sessions"]
    leaks["lifecycle_advance_fresh_to_stable"] = (
        after["stages"][s["m3"]] != before["stages"][s["m3"]]
    )
    leaks["lifecycle_close_editing_windows"] = after["stages"][s["m2"]] != before["stages"][s["m2"]]
    leaks["lifecycle_open_editing_window"] = after["stages"][s["m1"]] != before["stages"][s["m1"]]
    leaks["lifecycle_pipeline_counts"] = counted - b_lifecycle if counted > b_lifecycle else 0
    leaks["hebbian_strengthen_edges"] = after["edge_strength"] != before["edge_strength"]
    leaks["entity_graph_density"] = density["edges"] - b_edges if density["edges"] > b_edges else 0
    return leaks


def _leaked(leaks: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in leaks.items() if v}


# ── shared fixture: one seeded RLS database for (a)-(d) ────────────────────


@pytest.fixture(scope="module")
def rls_db() -> Iterator[RlsDb]:
    with _rls_database() as db:
        _seed(db)
        yield db


# ── (a) isolation across read paths, WITH CHECK on writes ──────────────────


@pytest.mark.postgres_integration
def test_a_sees_its_own_rows_on_every_read_path(rls_db):
    """Guard the instrument: if A could not see its own rows, B seeing none of
    them would prove nothing."""
    a_ids = set(rls_db.a.memory_ids)
    with _as(rls_db.a.url) as c:
        hybrid = _ids(
            c.execute(
                "SELECT id FROM hybrid_search_memories('nebula', %s::vector, 50, %s)",
                (_vec(1), PROFILE),
            ).fetchall()
        )
        walked = _ids(c.execute("SELECT id FROM wiki_walk_graph(%s, 2)", (rls_db.seed["m1"],)))
        for table in TENANT_TABLES:
            n = c.execute(f"SELECT count(*) AS n FROM {table}".encode()).fetchone()["n"]
            assert n > 0, f"tenant A sees no rows in {table} -- the seed or the policy is wrong"
    assert a_ids & hybrid, "A's own hybrid search returned none of A's memories"
    assert rls_db.seed["m2"] in walked


@pytest.mark.postgres_integration
def test_legacy_rows_are_backfilled_to_the_default_tenant(rls_db):
    with rls_db.admin() as admin:
        row = admin.execute(
            "SELECT tenant_id FROM memories WHERE id = %s", (rls_db.legacy_id,)
        ).fetchone()
        lifecycle = admin.execute(
            "SELECT tenant_id FROM memory_lifecycle WHERE memory_id = %s", (rls_db.legacy_id,)
        ).fetchone()
    assert str(row["tenant_id"]) == rls_db.a.tenant_id
    assert str(lifecycle["tenant_id"]) == rls_db.a.tenant_id


@pytest.mark.postgres_integration
def test_b_reads_none_of_a_rows_on_any_path(rls_db):
    leaks = _read_leaks(rls_db)
    assert len(leaks) == 9 + len(TENANT_TABLES)
    assert _leaked(leaks) == {}


@pytest.mark.postgres_integration
def test_b_cannot_write_as_a_or_touch_a_rows(rls_db):
    leaks = _write_leaks(rls_db)
    assert _leaked(leaks) == {}
    with rls_db.admin() as admin:
        content = admin.execute(
            "SELECT content FROM memories WHERE id = %s", (rls_db.seed["m1"],)
        ).fetchone()["content"]
    assert content == "nebula alpha secret one"


# ── (b) the ten SECURITY DEFINER functions ─────────────────────────────────


@pytest.mark.postgres_integration
def test_definer_functions_are_invoker_under_the_template(rls_db):
    with rls_db.admin() as admin:
        rows = admin.execute(
            "SELECT p.oid::regprocedure::text AS sig, p.prosecdef "
            "FROM pg_proc p WHERE p.oid = ANY(%s::regprocedure[])",
            (list(DEFINER_FUNCTIONS),),
        ).fetchall()
    assert len(rows) == len(DEFINER_FUNCTIONS)
    assert [r["sig"] for r in rows if r["prosecdef"]] == []


@pytest.mark.postgres_integration
def test_definer_functions_called_as_b_never_read_or_modify_a(rls_db):
    leaks = _definer_leaks(rls_db)
    assert len(leaks) == len(DEFINER_FUNCTIONS)
    assert _leaked(leaks) == {}
    with rls_db.admin() as admin:
        orion = admin.execute(
            "SELECT tenant_id FROM entities WHERE canonical_name = 'Orion'"
        ).fetchall()
    # B's link_memory_entities made B its own Orion rather than bumping A's.
    assert sorted(str(r["tenant_id"]) for r in orion) == sorted(
        [rls_db.a.tenant_id, rls_db.b.tenant_id]
    )


# ── (c) tenant-scoped natural keys ─────────────────────────────────────────


@pytest.mark.postgres_integration
def test_same_entity_name_in_two_tenants_is_two_rows(rls_db):
    with rls_db.admin() as admin:
        rows = admin.execute(
            "SELECT tenant_id FROM entities WHERE canonical_name = 'Nebula' "
            "AND entity_type = 'entity'"
        ).fetchall()
    assert sorted(str(r["tenant_id"]) for r in rows) == sorted(
        [rls_db.a.tenant_id, rls_db.b.tenant_id]
    )


@pytest.mark.postgres_integration
def test_same_topic_key_in_two_tenants_is_two_rows(rls_db):
    with _as(rls_db.b.url) as c:
        c.execute(
            "SELECT wiki_topic_upsert(%s, 'nebula', 'bravo topic summary', %s::vector, "
            "ARRAY[%s]::uuid[], 'test-model', NULL, '\\x01'::bytea)",
            (PROFILE, _vec(5), rls_db.seed["mb"]),
        )
        mine = c.execute("SELECT content FROM topic_summaries").fetchall()
    assert [r["content"] for r in mine] == ["bravo topic summary"]
    with rls_db.admin() as admin:
        n = admin.execute(
            "SELECT count(*) AS n FROM topic_summaries WHERE topic_key = 'nebula'"
        ).fetchone()["n"]
    assert n == 2


@pytest.mark.postgres_integration
def test_entity_edges_current_uq_is_tenant_scoped(rls_db):
    with rls_db.admin() as admin:
        indexdef = admin.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'entity_edges_current_uq'"
        ).fetchone()["indexdef"]
    assert "(tenant_id, subject_id, predicate, object_id, profile)" in indexdef
    assert "WHERE (valid_to IS NULL)" in indexdef


@pytest.mark.postgres_integration
def test_python_entity_graph_and_profile_ttl_work_per_tenant(rls_db):
    """The app's own SQL, not just the SQL functions. Its ON CONFLICT targets
    name the natural keys, which the template widens with tenant_id."""
    from psycopg_pool import ConnectionPool

    from ogham.backends.postgres import PostgresBackend
    from ogham.entity_graph import V1_PREDICATES
    from ogham.postgres.entity_graph import PostgresEntityGraph

    pool: Any = ConnectionPool(rls_db.b.url, kwargs={"row_factory": dict_row}, open=True)
    try:
        graph = PostgresEntityGraph(pool, V1_PREDICATES)
        b_nebula = graph.upsert_entity("Nebula", "entity", evidence_class="inferred")
        assert b_nebula != rls_db.seed["nebula_a"]
        graph.add_alias(b_nebula, "nebby", PROFILE)
        resolved = graph.resolve_alias("nebby", PROFILE)
        assert resolved is not None and resolved.id == b_nebula

        backend = PostgresBackend()
        backend._pool = pool
        assert backend.get_profile_ttl(PROFILE) is None  # A's 30 is invisible
        backend.set_profile_ttl(PROFILE, 7)
        assert backend.get_profile_ttl(PROFILE) == 7
    finally:
        pool.close()
    with rls_db.admin() as admin:
        ttls = admin.execute(
            "SELECT tenant_id, ttl_days FROM profile_settings WHERE profile = %s", (PROFILE,)
        ).fetchall()
    assert {str(r["tenant_id"]): r["ttl_days"] for r in ttls} == {
        rls_db.a.tenant_id: 30,
        rls_db.b.tenant_id: 7,
    }


@pytest.mark.postgres_integration
def test_python_backend_round_trip_as_a_tenant_role(rls_db):
    """`ogham serve` with a tenant role in DATABASE_URL: store, search, list,
    audit. Nothing here sets tenant_id -- the column default does."""
    from psycopg_pool import ConnectionPool

    from ogham.backends.postgres import PostgresBackend

    pool: Any = ConnectionPool(rls_db.b.url, kwargs={"row_factory": dict_row}, open=True)
    try:
        backend = PostgresBackend()
        backend._pool = pool
        stored = backend.store_memory("bravo stores via python", [0.2] * DIM, PROFILE)
        backend.emit_audit_event(PROFILE, "store", resource_id=str(stored["id"]))
        recent = {str(r["id"]) for r in backend.list_recent_memories(PROFILE, limit=50)}
        hits = backend.hybrid_search_memories("bravo", [0.2] * DIM, PROFILE, limit=50)
        audit = backend.query_audit_log(PROFILE)
    finally:
        pool.close()
    assert str(stored["id"]) in recent
    assert not recent & set(rls_db.a.memory_ids)
    assert not {str(h["id"]) for h in hits} & set(rls_db.a.memory_ids)
    assert [str(r["resource_id"]) for r in audit] == [str(stored["id"])]


@pytest.mark.postgres_integration
def test_ogham_boot_path_works_as_a_tenant_role(rls_db, monkeypatch, caplog):
    """get_backend() as `ogham serve` runs it: settings from env, the
    schema-fingerprint guard, and the _ensure_columns auto-migration. A tenant
    role does not own the tables, so the auto-migration's ALTERs are refused;
    that is logged and swallowed, never fatal."""
    from ogham.config import settings
    from ogham.database import _reset_backend, get_backend

    monkeypatch.setenv("DATABASE_URL", rls_db.b.url)
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    settings._reset()
    _reset_backend()
    backend: Any = get_backend()
    recent = {str(r["id"]) for r in backend.list_recent_memories(PROFILE, limit=50)}
    assert rls_db.seed["mb"] in recent
    assert not recent & set(rls_db.a.memory_ids)
    assert any("Auto-migration skipped" in r.message for r in caplog.records)


# ── (d) unmapped login role: fail closed ───────────────────────────────────


@pytest.mark.postgres_integration
def test_unmapped_role_reads_nothing_and_cannot_write(rls_db):
    with _as(rls_db.unmapped_url) as c:
        for table in TENANT_TABLES:
            n = c.execute(f"SELECT count(*) AS n FROM {table}".encode()).fetchone()["n"]
            assert n == 0, f"unmapped role sees {n} rows in {table}"
        hits = c.execute(
            "SELECT id FROM hybrid_search_memories('nebula', %s::vector, 50, %s)",
            (_vec(1), PROFILE),
        ).fetchall()
        assert hits == []
        # tenant_id defaults to NULL for an unmapped role; WITH CHECK rejects
        # it before the NOT NULL constraint is reached.
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("INSERT INTO memories (content, profile) VALUES ('x', %s)", (PROFILE,))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(
                "INSERT INTO memories (content, profile, tenant_id) VALUES ('x', %s, %s)",
                (PROFILE, rls_db.a.tenant_id),
            )


@pytest.mark.postgres_integration
def test_tenants_cannot_read_the_map_or_add_tenants(rls_db):
    with _as(rls_db.b.url) as c:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("SELECT * FROM ogham_tenant_roles")
    with _as(rls_db.b.url) as c:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("SELECT ogham_add_tenant('evil', 'x', %s::uuid)", (rls_db.a.tenant_id,))
    with _as(rls_db.b.url) as c:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(
                "INSERT INTO entity_edge_predicates (predicate, label, scope, ogham_uri) "
                "VALUES ('X', 'x', 'entity', 'u')"
            )
        assert c.execute("SELECT count(*) AS n FROM entity_edge_predicates").fetchone()["n"] > 0


@pytest.mark.postgres_integration
def test_add_tenant_refuses_to_remap_a_role_to_another_tenant(rls_db):
    with rls_db.admin() as admin:
        with pytest.raises(psycopg.errors.RaiseException):
            admin.execute(
                "SELECT ogham_add_tenant(%s, NULL, %s::uuid)",
                (rls_db.b.role, rls_db.a.tenant_id),
            )


@pytest.mark.postgres_integration
def test_template_is_idempotent(rls_db):
    applied = _apply_template(rls_db.admin_url, str(uuid.uuid4()))
    assert applied.returncode == 0, applied.stderr
    with rls_db.admin() as admin:
        legacy = admin.execute(
            "SELECT tenant_id FROM memories WHERE id = %s", (rls_db.legacy_id,)
        ).fetchone()
        policies = admin.execute(
            "SELECT count(*) AS n FROM pg_policies WHERE schemaname = 'public' "
            "AND policyname LIKE 'ogham_tenant_%%'"
        ).fetchone()["n"]
    assert str(legacy["tenant_id"]) == rls_db.a.tenant_id, "re-run must not re-backfill"
    assert policies == 2 * len(TENANT_TABLES)
    assert _leaked(_read_leaks(rls_db)) == {}


@pytest.mark.postgres_integration
def test_template_requires_default_tenant():
    url = _admin_url()
    psql = shutil.which("psql")
    if psql is None:
        pytest.fail("psql is required")
    # Against the shared scratch DB, but it must stop before changing anything.
    result = subprocess.run(
        [psql, url, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-f", str(RLS_TEMPLATE)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "default_tenant" in result.stderr
    with _as(url) as c:
        exists = c.execute("SELECT to_regclass('public.ogham_tenant_roles') AS r").fetchone()["r"]
    assert exists is None


# ── migrated installs: migration 019's fail-open policy ────────────────────


@pytest.mark.postgres_integration
def test_isolation_holds_on_an_install_that_ran_migration_019():
    """upgrade.sh applies every migration, so a Postgres install that grew
    through the history has 019's nullable tenant_id and its PERMISSIVE
    "Tenant scoped access" policy, which passes every row when app.tenant_id is
    unset. 019 never enabled RLS, so the policy was inert -- until this template
    enables it. Permissive policies OR together, so without a RESTRICTIVE guard
    019's policy would hand B all of A's rows."""
    with _rls_database(with_019=True) as db:
        _seed(db)
        with db.admin() as admin:
            permissive = admin.execute(
                "SELECT count(*) AS n FROM pg_policies WHERE policyname = 'Tenant scoped access'"
            ).fetchone()["n"]
        assert permissive == 2, "019's policies should still be there -- not dropped"
        assert _leaked(_read_leaks(db)) == {}
        assert _leaked(_write_leaks(db)) == {}


@pytest.mark.postgres_integration
def test_break_without_the_restrictive_guard_019_opens_memories_to_b():
    """The guard is what holds the line on a 019 install: drop it and 019's
    permissive policy ORs with ours, handing B every memory and edge."""
    with _rls_database(with_019=True) as db:
        _seed(db)
        with db.admin() as admin:
            for table in TENANT_TABLES:
                admin.execute(f"DROP POLICY ogham_tenant_guard ON {table}".encode())
        leaked = _leaked(_read_leaks(db))
    assert leaked.get("table:memories")
    assert leaked.get("table:memory_relationships")
    assert leaked.get("hybrid_search_memories")
    # Tables 019 never touched stay isolated by ogham_tenant_access alone.
    assert not leaked.get("table:entities")


# ── (e) break-the-fix ──────────────────────────────────────────────────────


@pytest.mark.postgres_integration
def test_break_without_rls_every_read_and_write_check_fails():
    with _rls_database() as db:
        _seed(db)
        with db.admin() as admin:
            for table in TENANT_TABLES:
                admin.execute(f"DROP POLICY ogham_tenant_access ON {table}".encode())
                admin.execute(f"DROP POLICY ogham_tenant_guard ON {table}".encode())
                admin.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY".encode())
        reads = _read_leaks(db)
        writes = _write_leaks(db)
    clean_reads = sorted(k for k, v in reads.items() if not v)
    clean_writes = sorted(k for k, v in writes.items() if not v)
    assert clean_reads == [], f"these read checks cannot detect a leak: {clean_reads}"
    # Two writes stay blocked even with RLS gone, by a DIFFERENT mechanism: the
    # tenant-consistent FKs of section 5b. Forging a memory with A's tenant
    # fails because the lifecycle trigger's row defaults to B's tenant and may
    # not point at an A-stamped memory; re-stamping B's memory as A fails
    # because its lifecycle row still references (B, id). Named so a change to
    # either mechanism is noticed. The other two writes are RLS-only.
    assert clean_writes == ["insert_with_a_tenant_id", "update_tenant_id_to_a"], clean_writes


@pytest.mark.postgres_integration
def test_break_security_definer_makes_the_function_checks_fail():
    """Policies stay on; only the ten functions go back to SECURITY DEFINER.
    The owner is the superuser that ran the base schema, so RLS stops applying
    inside them.

    link_memory_entities is the one function this does NOT break: its writes
    land on B's own rows because the conflict key is tenant-scoped and
    tenant_id defaults from session_user, not current_user. That is asserted
    explicitly so the mechanism is named rather than assumed."""
    with _rls_database() as db:
        _seed(db)
        with db.admin() as admin:
            for sig in DEFINER_FUNCTIONS:
                admin.execute(f"ALTER FUNCTION {sig} SECURITY DEFINER".encode())
        leaks = _definer_leaks(db)
    clean = sorted(k for k, v in leaks.items() if not v)
    assert clean == ["link_memory_entities"], f"checks that did not fire: {clean}"


# ── (c) no ON CONFLICT names a re-keyed key by its columns ────────────────


SCHEMA_FILES = ("schema_postgres.sql", "schema.sql", "schema_selfhost_supabase.sql")


@pytest.mark.parametrize("schema", SCHEMA_FILES)
def test_no_base_function_names_a_rekeyed_conflict_target_by_columns(schema):
    """Under the template these keys gain tenant_id, so ON CONFLICT (cols)
    matches no constraint and the function fails on every call. Migration 051
    moved link_memory_entities and wiki_topic_upsert to ON CONSTRAINT <name>;
    this stops a new or edited function from bringing the column list back."""
    sql = (REPO_ROOT / "sql" / schema).read_text()
    hits = [t for t in REKEYED_CONFLICT_TARGETS if f"ON CONFLICT {t}" in sql]
    assert hits == [], f"{schema}: use ON CONFLICT ON CONSTRAINT <name> for {hits}"


def test_template_carries_no_copies_of_base_functions():
    """The copies drifted from the base and were overwritten by every
    upgrade. With named targets they are unnecessary; keep it that way."""
    text = RLS_TEMPLATE.read_text()
    for name in ("link_memory_entities", "wiki_topic_upsert"):
        assert not re.search(rf"CREATE OR REPLACE FUNCTION (?:public\.)?{name}\(", text), name


def test_python_sql_does_not_name_a_rekeyed_conflict_target_by_columns():
    """Same hazard in the app's own SQL: ON CONFLICT (cols) on a widened key
    has no matching constraint under the template. Use ON CONSTRAINT <name>,
    whose name the template keeps.

    Scope: src/ogham only (the Supabase paths excluded). It does NOT cover the
    Go CLI (ogham-cli internal/native/profiles.go uses ON CONFLICT (profile),
    which fails under the template); that is listed as a known incompatibility
    in docs/postgres-tenant-isolation.md."""
    offenders = []
    for path in (REPO_ROOT / "src" / "ogham").rglob("*.py"):
        if "supabase" in path.parts:
            continue
        text = path.read_text()
        for target in REKEYED_CONFLICT_TARGETS:
            if f"ON CONFLICT {target}" in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: ON CONFLICT {target}")
    assert offenders == []


# ══ Security review fixes (TBU-308 review) ═════════════════════════════════


def _public_definers(admin) -> list[str]:
    """SECURITY DEFINER functions in public, excluding extension members."""
    rows = admin.execute(
        "SELECT p.oid::regprocedure::text AS sig FROM pg_proc p "
        "WHERE p.pronamespace = 'public'::regnamespace AND p.prosecdef "
        "AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass "
        "                AND d.objid = p.oid AND d.deptype = 'e') "
        "ORDER BY 1"
    ).fetchall()
    return [r["sig"] for r in rows]


@contextmanager
def _temp_roles(db: RlsDb) -> Iterator[Any]:
    """Create throwaway roles; drop them (and anything they own here) after."""
    made: list[str] = []

    def make(attrs: str) -> str:
        name = f"rls_t_{uuid.uuid4().hex[:8]}"
        with db.admin() as admin:
            admin.execute(f'CREATE ROLE "{name}" {attrs}'.encode())
        made.append(name)
        return name

    try:
        yield make
    finally:
        with db.admin() as admin:
            for name in reversed(made):
                admin.execute(f'DROP OWNED BY "{name}"'.encode())
                admin.execute(f'DROP ROLE IF EXISTS "{name}"'.encode())


def _mapped(db: RlsDb, role: str) -> bool:
    with db.admin() as admin:
        row = admin.execute(
            "SELECT 1 FROM ogham_tenant_roles WHERE role_name = %s", (role,)
        ).fetchone()
    return row is not None


# ── MAJOR 1: ogham_add_tenant must not adopt a role that can escape RLS ────


@pytest.mark.postgres_integration
@pytest.mark.parametrize("attr", ["SUPERUSER", "BYPASSRLS", "REPLICATION", "CREATEROLE"])
def test_add_tenant_refuses_to_adopt_a_role_with_a_dangerous_attribute(rls_db, attr):
    with _temp_roles(rls_db) as make:
        role = make(f"LOGIN {attr}")
        with rls_db.admin() as admin:
            with pytest.raises(psycopg.errors.RaiseException):
                admin.execute(
                    "SELECT ogham_add_tenant(%s, NULL, %s::uuid)", (role, str(uuid.uuid4()))
                )
        assert not _mapped(rls_db, role)


@pytest.mark.postgres_integration
@pytest.mark.parametrize(
    "parent", ["table_owner", "superuser_role", "pg_read_server_files", "pg_execute_server_program"]
)
def test_add_tenant_refuses_to_adopt_a_member_of_another_role(rls_db, parent):
    """The reviewer's repro: mallory is a member of the non-superuser role that
    owns the tables, so after adoption `SET ROLE appowner; ALTER TABLE ...
    DISABLE ROW LEVEL SECURITY` hands mallory every tenant's rows. Any
    membership other than ogham_tenant is refused."""
    with _temp_roles(rls_db) as make:
        if parent == "table_owner":
            owner = make("NOLOGIN")
            with rls_db.admin() as admin:
                table = f"tbu308_owned_{uuid.uuid4().hex[:6]}"
                admin.execute(f"CREATE TABLE public.{table} (x int)".encode())
                admin.execute(f'ALTER TABLE public.{table} OWNER TO "{owner}"'.encode())
            granted = owner
        elif parent == "superuser_role":
            granted = make("NOLOGIN SUPERUSER")
        else:
            granted = parent
        mallory = make("LOGIN")
        with rls_db.admin() as admin:
            admin.execute(f'GRANT "{granted}" TO "{mallory}"'.encode())
            with pytest.raises(psycopg.errors.RaiseException):
                admin.execute(
                    "SELECT ogham_add_tenant(%s, NULL, %s::uuid)", (mallory, str(uuid.uuid4()))
                )
        assert not _mapped(rls_db, mallory)


@pytest.mark.postgres_integration
def test_add_tenant_refuses_to_adopt_a_role_that_owns_a_table(rls_db):
    with _temp_roles(rls_db) as make:
        role = make("LOGIN")
        with rls_db.admin() as admin:
            table = f"tbu308_owned_{uuid.uuid4().hex[:6]}"
            admin.execute(f"CREATE TABLE public.{table} (x int)".encode())
            admin.execute(f'ALTER TABLE public.{table} OWNER TO "{role}"'.encode())
            with pytest.raises(psycopg.errors.RaiseException):
                admin.execute(
                    "SELECT ogham_add_tenant(%s, NULL, %s::uuid)", (role, str(uuid.uuid4()))
                )
        assert not _mapped(rls_db, role)


@pytest.mark.postgres_integration
def test_add_tenant_still_adopts_a_plain_role_and_is_idempotent(rls_db):
    """The refusals must not catch the normal cases: a plain LOGIN role, and
    re-adding an existing tenant (already in ogham_tenant) to its own id."""
    with _temp_roles(rls_db) as make:
        role = make("LOGIN")
        tenant = str(uuid.uuid4())
        with rls_db.admin() as admin:
            admin.execute("SELECT ogham_add_tenant(%s, NULL, %s::uuid)", (role, tenant))
            admin.execute("SELECT ogham_add_tenant(%s, NULL, %s::uuid)", (role, tenant))
            admin.execute(
                "SELECT ogham_add_tenant(%s, NULL, %s::uuid)",
                (rls_db.a.role, rls_db.a.tenant_id),
            )
        assert _mapped(rls_db, role)
        with rls_db.admin() as admin:
            admin.execute("DELETE FROM ogham_tenant_roles WHERE role_name = %s", (role,))


# ── MAJOR 2: the backend refuses to serve a template that was undone ───────


def _boot_backend(url: str, monkeypatch) -> Any:
    from ogham.config import settings
    from ogham.database import _reset_backend, get_backend

    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    settings._reset()
    _reset_backend()
    backend: Any = get_backend()
    backend.list_recent_memories(PROFILE, limit=1)  # opens the pool
    return backend


def _reapply_base_schema(db_url: str) -> None:
    """What an operator does by hand: psql the base file again, errors and all
    (CREATE TYPE etc. fail; every CREATE OR REPLACE FUNCTION lands)."""
    from ogham.schema_apply import render_schema_sql

    psql = shutil.which("psql")
    assert psql is not None
    subprocess.run(
        [psql, db_url, "-X", "-q", "-f", "-"],
        input=render_schema_sql(BASE_SCHEMA.read_text(), DIM),
        capture_output=True,
        text=True,
    )


@pytest.mark.postgres_integration
def test_backend_starts_on_an_intact_template(rls_db, monkeypatch):
    _boot_backend(rls_db.b.url, monkeypatch)


@pytest.mark.postgres_integration
def test_backend_refuses_after_the_base_schema_is_reapplied(monkeypatch):
    with _rls_database() as db:
        _seed(db)
        _reapply_base_schema(db.admin_url)
        with db.admin() as admin:
            assert len(_public_definers(admin)) > 1, "instrument: re-apply restores DEFINER"
        with pytest.raises(RuntimeError, match="schema_postgres_rls.sql"):
            _boot_backend(db.b.url, monkeypatch)
        # Re-running the template is the documented remedy.
        assert _apply_template(db.admin_url, db.a.tenant_id).returncode == 0
        _boot_backend(db.b.url, monkeypatch)


@pytest.mark.postgres_integration
@pytest.mark.parametrize(
    "undo",
    [
        "ALTER TABLE memories NO FORCE ROW LEVEL SECURITY",  # what migration 044 does
        "ALTER TABLE entities DISABLE ROW LEVEL SECURITY",
    ],
)
def test_backend_refuses_when_rls_is_switched_off_on_a_tenant_table(monkeypatch, undo):
    with _rls_database() as db:
        with db.admin() as admin:
            admin.execute(undo.encode())
        with pytest.raises(RuntimeError, match="schema_postgres_rls.sql"):
            _boot_backend(db.b.url, monkeypatch)


# ── MAJOR 3: foreign keys must not cross tenants ───────────────────────────


def _b_entities(db: RlsDb) -> list[int]:
    with _as(db.b.url) as c:
        rows = c.execute(
            "INSERT INTO entities (canonical_name, entity_type) "
            "VALUES ('Bx1', 'entity'), ('Bx2', 'entity') RETURNING id"
        ).fetchall()
    return [r["id"] for r in rows]


@pytest.mark.postgres_integration
def test_b_cannot_pin_a_edge_and_a_can_still_delete_it():
    """B sets superseded_by to A's edge id. That FK has no ON DELETE action, so
    without a tenant-consistent FK A's own DELETE fails with
    entity_edges_superseded_by_fkey, and A cannot see why."""
    with _rls_database() as db:
        _seed(db)
        b1, b2 = _b_entities(db)
        with db.admin() as admin:
            a_edge = admin.execute(
                "SELECT id FROM entity_edges WHERE tenant_id = %s", (db.a.tenant_id,)
            ).fetchone()["id"]
        with _as(db.b.url) as c:
            try:
                c.execute(
                    "INSERT INTO entity_edges (subject_id, predicate, object_id, profile, "
                    "superseded_by) VALUES (%s, 'RELATED_TO', %s, %s, %s)",
                    (b1, b2, PROFILE, a_edge),
                )
            except psycopg.errors.ForeignKeyViolation:
                pass
        with _as(db.a.url) as c:
            assert c.execute("DELETE FROM entity_edges WHERE id = %s", (a_edge,)).rowcount == 1
            gone = c.execute("DELETE FROM entities WHERE id = %s", (db.seed["orion_a"],))
            assert gone.rowcount == 1


@pytest.mark.postgres_integration
def test_b_cannot_attach_rows_to_a_ids():
    with _rls_database() as db:
        _seed(db)
        b1, _ = _b_entities(db)
        s = db.seed
        with _as(db.b.url) as c:
            b_summary = c.execute(
                "SELECT (wiki_topic_upsert(%s, 'b-topic', 'b', %s::vector, ARRAY[%s]::uuid[], "
                "'m', NULL, '\\x00'::bytea)).id AS id",
                (PROFILE, _vec(5), s["mb"]),
            ).fetchone()["id"]
        attempts = {
            "entity_aliases.entity_id": (
                "INSERT INTO entity_aliases (entity_id, alias, profile) VALUES (%s, 'x', %s)",
                (s["nebula_a"], PROFILE),
            ),
            "memory_entities.entity_id": (
                "INSERT INTO memory_entities (memory_id, entity_id, profile) VALUES (%s, %s, %s)",
                (s["mb"], s["nebula_a"], PROFILE),
            ),
            "memory_entities.memory_id": (
                "INSERT INTO memory_entities (memory_id, entity_id, profile) VALUES (%s, %s, %s)",
                (s["m1"], b1, PROFILE),
            ),
            "entity_edges.subject_id": (
                "INSERT INTO entity_edges (subject_id, predicate, object_id, profile) "
                "VALUES (%s, 'RELATED_TO', %s, %s)",
                (s["nebula_a"], b1, PROFILE),
            ),
            "entity_edges.object_id": (
                "INSERT INTO entity_edges (subject_id, predicate, object_id, profile) "
                "VALUES (%s, 'RELATED_TO', %s, %s)",
                (b1, s["orion_a"], PROFILE),
            ),
            "memory_relationships.target_id": (
                "INSERT INTO memory_relationships (source_id, target_id, relationship) "
                "VALUES (%s, %s, 'related')",
                (s["mb"], s["m1"]),
            ),
            "memory_relationships.source_id": (
                "INSERT INTO memory_relationships (source_id, target_id, relationship) "
                "VALUES (%s, %s, 'related')",
                (s["m1"], s["mb"]),
            ),
            "topic_summary_sources.memory_id": (
                "INSERT INTO topic_summary_sources (summary_id, memory_id) VALUES (%s, %s)",
                (b_summary, s["m1"]),
            ),
        }
        got_through = []
        with _as(db.b.url) as c:
            for label, (sql, params) in attempts.items():
                try:
                    c.execute(sql.encode(), params)
                    got_through.append(label)
                except psycopg.errors.ForeignKeyViolation:
                    pass
        assert got_through == []


@pytest.mark.postgres_integration
def test_fk_probe_does_not_tell_a_ids_from_missing_ids():
    """entities ids are sequential bigints, so a probe that behaves differently
    for 'exists in another tenant' and 'does not exist' enumerates A."""
    with _rls_database() as db:
        _seed(db)

        def probe(entity_id: int) -> str:
            with _as(db.b.url) as c:
                try:
                    c.execute(
                        "INSERT INTO entity_aliases (entity_id, alias, profile) "
                        "VALUES (%s, %s, %s)",
                        (entity_id, f"probe-{entity_id}", PROFILE),
                    )
                    return "accepted"
                except psycopg.Error as e:
                    return type(e).__name__

        assert probe(db.seed["nebula_a"]) == probe(10**12)


# ── MAJOR 4: no SECURITY DEFINER function survives the template ────────────


@pytest.mark.postgres_integration
def test_template_leaves_only_ogham_current_tenant_as_definer(rls_db):
    with rls_db.admin() as admin:
        assert _public_definers(admin) == ["ogham_current_tenant()"]


@pytest.mark.postgres_integration
def test_template_also_switches_a_definer_function_it_has_never_heard_of():
    """A future SECURITY DEFINER RPC in the base schema must not slip past a
    hardcoded list."""
    future = (
        "CREATE FUNCTION public.tbu308_future_rpc() RETURNS bigint LANGUAGE sql "
        "SECURITY DEFINER AS 'SELECT count(*) FROM public.memories'"
    )
    with _rls_database(before_template=future) as db:
        with db.admin() as admin:
            assert _public_definers(admin) == ["ogham_current_tenant()"]


# ── MINOR: CREATE on public, constraint rename ─────────────────────────────


@pytest.mark.postgres_integration
def test_template_refuses_when_tenants_can_create_in_public():
    """On PG <= 14, or when a non-owner admin runs it, REVOKE CREATE ... FROM
    PUBLIC only warns. A direct grant survives it too. Either way: stop."""
    with _rls_database() as db:
        with db.admin() as admin:
            admin.execute("GRANT CREATE ON SCHEMA public TO ogham_tenant")
        rerun = _apply_template(db.admin_url, db.a.tenant_id)
    assert rerun.returncode != 0
    assert "CREATE" in rerun.stderr


@pytest.mark.postgres_integration
def test_rekey_restores_the_expected_constraint_name(rls_db):
    """The app's ON CONFLICT ON CONSTRAINT depends on the name, not the columns."""
    with rls_db.admin() as admin:
        admin.execute(
            "ALTER TABLE entities RENAME CONSTRAINT entities_canonical_name_entity_type_key "
            "TO entities_renamed_by_someone"
        )
    assert _apply_template(rls_db.admin_url, rls_db.a.tenant_id).returncode == 0
    with rls_db.admin() as admin:
        names = {
            r["conname"]
            for r in admin.execute(
                "SELECT conname FROM pg_constraint WHERE conrelid = 'entities'::regclass "
                "AND contype = 'u'"
            ).fetchall()
        }
    assert "entities_canonical_name_entity_type_key" in names
    assert "entities_renamed_by_someone" not in names


def test_tenant_table_lists_agree():
    """The table list lives in three places that cannot share code: the
    template's two ARRAY[...] literals and the backend's startup guard."""
    from ogham.backends.postgres import _TENANT_TABLES

    arrays = re.findall(r"ARRAY\[\s*('memories'.*?)\]", RLS_TEMPLATE.read_text(), flags=re.S)
    assert len(arrays) == 2
    for literal in arrays:
        assert tuple(re.findall(r"'(\w+)'", literal)) == TENANT_TABLES
    assert _TENANT_TABLES == TENANT_TABLES


@pytest.mark.postgres_integration
def test_template_refuses_an_install_without_migration_051():
    """A base whose upserts still list columns would pass the template and then
    fail on every entity write. Section 6 stops it before anything is kept."""
    pre_051 = (
        "DO $$ DECLARE d text; BEGIN "
        "d := pg_get_functiondef('link_memory_entities(uuid,text,text[])'::regprocedure); "
        "EXECUTE replace(d, 'ON CONFLICT ON CONSTRAINT entities_canonical_name_entity_type_key', "
        "'ON CONFLICT (canonical_name, entity_type)'); END $$"
    )
    with pytest.raises(AssertionError, match="051"):
        with _rls_database(before_template=pre_051):
            pass


# ── Small tenant in a big shared table: migration 050 under RLS ─────────────

# Pin the pre-fix behaviour explicitly. RESET used to be enough, but pgvector
# 1.0.0 changed the server default of hnsw.iterative_scan from off to
# strict_order, so a RESET function fell back to a default that already
# fixes the under-return and the break-the-fix step proved nothing.
_RESET_HYBRID_ITERATIVE = (
    "DO $$ DECLARE f regprocedure; BEGIN "
    "FOR f IN SELECT oid::regprocedure FROM pg_proc WHERE proname = 'hybrid_search_memories' "
    "LOOP EXECUTE format('ALTER FUNCTION %s SET hnsw.iterative_scan = off', f); END LOOP; END $$"
)


_INSERT_VEC = "INSERT INTO memories (content, profile, embedding) VALUES (%s, %s, %s::vector)"


def _rand_vec(rnd: random.Random) -> str:
    return "[" + ",".join(f"{rnd.uniform(-1, 1):.4f}" for _ in range(DIM)) + "]"


def _small_tenant_hnsw_count(url: str, query: str, k: int) -> int:
    """hybrid_search_memories as a tenant, every non-HNSW path removed. The
    query text matches nothing, so the count is what the semantic side found."""
    with _as(url) as c:
        c.execute("SET enable_seqscan = off")
        c.execute("SET enable_bitmapscan = off")
        # The template's memories_tenant_id_idx otherwise serves a small tenant
        # (index scan on tenant_id, then sort), which is complete without 050.
        # With sorts off, the only way to produce distance order is the HNSW
        # index, with the RLS predicate applied as a filter after it.
        c.execute("SET enable_sort = off")
        row = c.execute(
            "SELECT count(*) AS n FROM hybrid_search_memories("
            "query_text => 'zqxjv', query_embedding => %s::vector, "
            "match_count => %s, filter_profile => %s)",
            (query, k, PROFILE),
        ).fetchone()
        return row["n"]


@pytest.mark.postgres_integration
def test_small_tenant_gets_all_rows_on_the_hnsw_path():
    """Both tenants share one profile, so only RLS separates them. Tenant B holds
    15 of 615 rows. With the HNSW index forced, the RLS filter runs after the
    index scan; migration 050's iterative scan must keep B from coming back
    short. Break-the-fix: with the setting reset on the function, B gets fewer
    (measured 2 of 15 on the plain query, 2026-12-02).

    In normal planning a small tenant takes memories_tenant_id_idx instead and
    is complete either way; this pins the case where the planner picks HNSW."""
    rnd = random.Random(308)
    k = 10
    with _rls_database() as db:
        with _as(db.a.url) as a:
            for i in range(600):
                a.execute(
                    _INSERT_VEC,
                    (f"a-{i}", PROFILE, _rand_vec(rnd)),
                )
        with _as(db.b.url) as b:
            for i in range(15):
                b.execute(
                    _INSERT_VEC,
                    (f"b-{i}", PROFILE, _rand_vec(rnd)),
                )
        with db.admin() as admin:
            admin.execute("DROP INDEX IF EXISTS memories_profile_created_at_idx")
            admin.execute("ANALYZE memories")
        query = _rand_vec(rnd)

        assert _small_tenant_hnsw_count(db.b.url, query, k) == k

        with db.admin() as admin:
            admin.execute(_RESET_HYBRID_ITERATIVE)
        assert _small_tenant_hnsw_count(db.b.url, query, k) < k, (
            "without iterative_scan the RLS-filtered HNSW scan should under-return; "
            "if it does not, this test no longer proves the fix"
        )
