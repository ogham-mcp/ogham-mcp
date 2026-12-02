-- Ogham opt-in tenant isolation for Postgres-direct installs (TBU-308, GH #98)
--
-- OPTIONAL. A default install never runs this file and is unchanged by it.
--
-- Model: one database LOGIN role per tenant, one `ogham serve` per tenant role.
-- Row-level security keys on `session_user` through the admin-only map
-- `ogham_tenant_roles`, so the tenant identity comes from the database
-- credentials and never from anything a client sends. `ogham serve` has no
-- authentication, so a tenant id taken from a request would be client-chosen.
--
-- This is NOT a backport of migration 019 (the managed gateway's
-- `app.tenant_id` model, deliberately left out of schema_postgres.sql -- see
-- the note there). It is a separate opt-in layer, and it is written to stay
-- correct on an install that DID run 019 through upgrade.sh (see section 4).
--
-- Run as an admin (the role that owns the tables, or a superuser), AFTER
-- sql/schema_postgres.sql, with psql:
--
--   psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 \
--        -v default_tenant=<uuid> -f sql/schema_postgres_rls.sql
--
-- `default_tenant` is required. Rows that exist when the tenant_id column is
-- first added are assigned to it; map that uuid to a role with
-- ogham_add_tenant() to keep them reachable. Re-running is safe: rows that
-- already have a tenant keep it.
--
-- Needs migration 051 (named ON CONFLICT targets); section 6 refuses to run
-- without it.
--
-- RE-RUN THIS FILE after re-applying schema_postgres.sql or running
-- sql/upgrade.sh. Both put the ten functions in section 7 back to SECURITY
-- DEFINER, and migration 044 turns FORCE ROW LEVEL SECURITY off.
--
-- Then, per tenant:
--   SELECT ogham_add_tenant('tenant_a', '<password>', '<uuid>');
-- and run `ogham serve` with DATABASE_URL=postgresql://tenant_a:...@host/db.
--
-- psql-only (meta-commands and DO blocks). Not for the Supabase SQL editor;
-- the Supabase schemas use a different model.

\set ON_ERROR_STOP on

\if :{?default_tenant}
\else
DO $$ BEGIN
    RAISE EXCEPTION 'default_tenant is required: psql -v default_tenant=<uuid> -f sql/schema_postgres_rls.sql';
END $$;
\endif

-- psql does not interpolate variables inside dollar-quoted bodies, so hand the
-- value to the DO blocks below as a session setting. The ::uuid cast rejects
-- anything that is not a uuid before a single table is touched.
SELECT set_config('ogham.rls_default_tenant', (:'default_tenant')::uuid::text, false);

BEGIN;

-- ── 1. Role -> tenant map (admin only) ───────────────────────────────────
CREATE TABLE IF NOT EXISTS public.ogham_tenant_roles (
    role_name  text PRIMARY KEY,
    tenant_id  uuid NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
REVOKE ALL ON public.ogham_tenant_roles FROM PUBLIC;

-- ── 2. Current tenant ────────────────────────────────────────────────────
-- session_user, NOT current_user: inside a SECURITY DEFINER function
-- current_user is the function's owner, and SET ROLE changes current_user
-- too. session_user is the role that authenticated, and only a superuser can
-- change it. Unmapped role -> NULL -> every policy below matches nothing.
-- SECURITY DEFINER so tenants can resolve themselves without reading the map;
-- search_path pinned with pg_temp last, and the table schema-qualified.
CREATE OR REPLACE FUNCTION public.ogham_current_tenant()
RETURNS uuid
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT r.tenant_id FROM public.ogham_tenant_roles r WHERE r.role_name = session_user;
$$;
REVOKE ALL ON FUNCTION public.ogham_current_tenant() FROM PUBLIC;

-- Tenant roles must never own anything. On Postgres < 15 every role can
-- CREATE in schema public by default; 15+ already revokes it.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

-- ── 3-4. tenant_id column, backfill, RLS ─────────────────────────────────
-- Two policies per table with the same predicate:
--   ogham_tenant_access  PERMISSIVE  -- grants access to the caller's rows
--   ogham_tenant_guard   RESTRICTIVE -- ANDed with every other policy
-- The guard is not decoration. Permissive policies OR together, and an install
-- that grew through upgrade.sh carries migration 019's PERMISSIVE
-- "Tenant scoped access" policy on memories and memory_relationships, which
-- passes EVERY row when app.tenant_id is unset (always, for `ogham serve`).
-- 019 never enabled RLS, so that policy was inert; enabling RLS here wakes it
-- up. The restrictive guard keeps it from widening access, without dropping
-- anything an operator put there.
DO $rls$
DECLARE
    v_default uuid := current_setting('ogham.rls_default_tenant')::uuid;
    v_table   text;
    v_rel     regclass;
    v_nulls   boolean;
    v_trigger text;
    v_enabled text[];
    v_pred    constant text := 'tenant_id = (SELECT public.ogham_current_tenant())';
BEGIN
    FOREACH v_table IN ARRAY ARRAY[
        'memories', 'profile_settings', 'memory_lifecycle', 'memory_relationships',
        'audit_log', 'entities', 'memory_entities', 'entity_edges', 'entity_aliases',
        'topic_summaries', 'topic_summary_sources'
    ] LOOP
        v_rel := format('public.%I', v_table)::regclass;

        IF NOT EXISTS (
            SELECT 1 FROM pg_attribute
             WHERE attrelid = v_rel AND attname = 'tenant_id' AND NOT attisdropped
        ) THEN
            -- A constant default fills existing rows without an UPDATE, so no
            -- trigger fires and no updated_at moves.
            EXECUTE format(
                'ALTER TABLE %s ADD COLUMN tenant_id uuid NOT NULL DEFAULT %L',
                v_rel, v_default);
        ELSE
            -- Column already there (migration 019, or a re-run): backfill only
            -- the NULLs, with this table's enabled user triggers switched off
            -- so the backfill does not bump updated_at. Only the triggers that
            -- were enabled are re-enabled.
            EXECUTE format('SELECT EXISTS (SELECT 1 FROM %s WHERE tenant_id IS NULL)', v_rel)
               INTO v_nulls;
            IF v_nulls THEN
                SELECT coalesce(array_agg(tgname::text), '{}') INTO v_enabled
                  FROM pg_trigger
                 WHERE tgrelid = v_rel AND NOT tgisinternal AND tgenabled <> 'D';
                FOREACH v_trigger IN ARRAY v_enabled LOOP
                    EXECUTE format('ALTER TABLE %s DISABLE TRIGGER %I', v_rel, v_trigger);
                END LOOP;
                EXECUTE format('UPDATE %s SET tenant_id = $1 WHERE tenant_id IS NULL', v_rel)
                  USING v_default;
                FOREACH v_trigger IN ARRAY v_enabled LOOP
                    EXECUTE format('ALTER TABLE %s ENABLE TRIGGER %I', v_rel, v_trigger);
                END LOOP;
            END IF;
        END IF;

        EXECUTE format(
            'ALTER TABLE %s ALTER COLUMN tenant_id SET DEFAULT public.ogham_current_tenant()',
            v_rel);
        EXECUTE format('ALTER TABLE %s ALTER COLUMN tenant_id SET NOT NULL', v_rel);
        EXECUTE format('CREATE INDEX IF NOT EXISTS %I ON %s (tenant_id)',
                       v_table || '_tenant_id_idx', v_rel);

        EXECUTE format('ALTER TABLE %s ENABLE ROW LEVEL SECURITY', v_rel);
        EXECUTE format('ALTER TABLE %s FORCE ROW LEVEL SECURITY', v_rel);
        EXECUTE format('DROP POLICY IF EXISTS ogham_tenant_access ON %s', v_rel);
        EXECUTE format(
            'CREATE POLICY ogham_tenant_access ON %s AS PERMISSIVE FOR ALL TO PUBLIC '
            'USING (%s) WITH CHECK (%s)', v_rel, v_pred, v_pred);
        EXECUTE format('DROP POLICY IF EXISTS ogham_tenant_guard ON %s', v_rel);
        EXECUTE format(
            'CREATE POLICY ogham_tenant_guard ON %s AS RESTRICTIVE FOR ALL TO PUBLIC '
            'USING (%s) WITH CHECK (%s)', v_rel, v_pred, v_pred);
    END LOOP;
END
$rls$;

-- ── 5. Tenant-scoped natural keys ────────────────────────────────────────
-- Without tenant_id in these keys, two tenants collide on a shared name and
-- ON CONFLICT lands on a row the caller cannot see, which RLS turns into an
-- error. The new constraint KEEPS THE OLD NAME, so the app's
-- `ON CONFLICT ON CONSTRAINT <name>` works on both a default install and this
-- one. Found by columns rather than by name, so an install whose constraint
-- was named differently is still re-keyed. UUID-keyed constraints
-- (memory_relationships, memory_entities, memory_lifecycle,
-- topic_summary_sources) are left alone.
CREATE FUNCTION pg_temp.ogham_rls_rekey(p_table text, p_kind "char", p_cols text[], p_name text)
RETURNS void
LANGUAGE plpgsql
AS $fn$
DECLARE
    v_rel  regclass := format('public.%I', p_table)::regclass;
    v_want text[]   := (SELECT array_agg(c ORDER BY c) FROM unnest(array_append(p_cols, 'tenant_id')) c);
    v_old  text[]   := (SELECT array_agg(c ORDER BY c) FROM unnest(p_cols) c);
    v_con  record;
BEGIN
    FOR v_con IN
        SELECT con.conname,
               (SELECT array_agg(a.attname::text ORDER BY a.attname::text)
                  FROM pg_attribute a
                 WHERE a.attrelid = v_rel AND a.attnum = ANY (con.conkey)) AS cols
          FROM pg_constraint con
         WHERE con.conrelid = v_rel AND con.contype = p_kind
    LOOP
        IF v_con.cols = v_want THEN
            -- Already tenant-scoped. The app names the constraint in
            -- ON CONFLICT ON CONSTRAINT, so the NAME matters as much as the
            -- columns: put it back if someone renamed it.
            IF v_con.conname <> p_name THEN
                EXECUTE format('ALTER TABLE %s RENAME CONSTRAINT %I TO %I',
                               v_rel, v_con.conname, p_name);
            END IF;
            RETURN;
        END IF;
        IF v_con.cols = v_old THEN
            EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', v_rel, v_con.conname);
        END IF;
    END LOOP;
    EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I %s (%s)',
        v_rel, p_name,
        CASE p_kind WHEN 'p' THEN 'PRIMARY KEY' ELSE 'UNIQUE' END,
        (SELECT string_agg(quote_ident(c), ', ') FROM unnest(array_prepend('tenant_id', p_cols)) c));
END
$fn$;

SELECT pg_temp.ogham_rls_rekey('entities', 'u', ARRAY['canonical_name', 'entity_type'],
                               'entities_canonical_name_entity_type_key');
SELECT pg_temp.ogham_rls_rekey('entity_aliases', 'u', ARRAY['alias', 'profile'],
                               'entity_aliases_alias_profile_key');
SELECT pg_temp.ogham_rls_rekey('topic_summaries', 'u', ARRAY['profile_id', 'topic_key'],
                               'topic_summaries_profile_topic_unique');
SELECT pg_temp.ogham_rls_rekey('profile_settings', 'p', ARRAY['profile'],
                               'profile_settings_pkey');

-- entity_edges_current_uq is a partial unique INDEX, not a constraint.
DO $uq$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
         WHERE schemaname = 'public' AND indexname = 'entity_edges_current_uq'
           AND indexdef LIKE '%(tenant_id, subject_id, predicate, object_id, profile)%'
    ) THEN
        DROP INDEX IF EXISTS public.entity_edges_current_uq;
        CREATE UNIQUE INDEX entity_edges_current_uq
            ON public.entity_edges (tenant_id, subject_id, predicate, object_id, profile)
            WHERE valid_to IS NULL;
    END IF;
END
$uq$;

-- ── 5b. Tenant-consistent foreign keys ───────────────────────────────────
-- Foreign-key checks ignore RLS. With single-column FKs, B can:
--   * enumerate A's sequential bigint ids (entities, entity_edges): an insert
--     referencing A's id succeeds where a nonexistent id fails;
--   * attach its own rows to A's entities/memories (aliases, memory_entities,
--     edge subject/object, relationships, wiki sources);
--   * PIN A's rows: an entity_edges row of B's with superseded_by = A's edge
--     id (that FK has no ON DELETE action) makes A's own DELETE of the edge,
--     or of an entity that cascades to it, fail -- and A cannot see why.
-- Every single-column FK between two tenant tables becomes a composite
-- (tenant_id, col) -> parent (tenant_id, refcol), under the SAME name and with
-- the SAME ON DELETE / ON UPDATE action. A child row can then only reference a
-- parent in its own tenant, and a probe for A's id fails exactly like a probe
-- for an id that does not exist. The parents get UNIQUE (tenant_id, refcol) to
-- reference. Found from the catalog, not a list, so FKs added by migrations are
-- covered too; already-composite FKs are skipped, which makes re-runs no-ops.
-- Composite FKs are MATCH SIMPLE, so a NULL superseded_by is still unchecked.
DO $fk$
DECLARE
    v_tables constant text[] := ARRAY[
        'memories', 'profile_settings', 'memory_lifecycle', 'memory_relationships',
        'audit_log', 'entities', 'memory_entities', 'entity_edges', 'entity_aliases',
        'topic_summaries', 'topic_summary_sources'];
    v_fk     record;
    v_action text;
    v_upd    text;
BEGIN
    FOR v_fk IN
        SELECT con.conname, con.conrelid::regclass AS child, con.confrelid::regclass AS parent,
               ca.attname AS col, pa.attname AS refcol,
               con.confdeltype, con.confupdtype, con.condeferrable, con.condeferred
          FROM pg_constraint con
          JOIN pg_class cc ON cc.oid = con.conrelid
          JOIN pg_class pc ON pc.oid = con.confrelid
          JOIN pg_attribute ca ON ca.attrelid = con.conrelid AND ca.attnum = con.conkey[1]
          JOIN pg_attribute pa ON pa.attrelid = con.confrelid AND pa.attnum = con.confkey[1]
         WHERE con.contype = 'f'
           AND cardinality(con.conkey) = 1
           AND cc.relnamespace = 'public'::regnamespace AND cc.relname = ANY (v_tables)
           AND pc.relnamespace = 'public'::regnamespace AND pc.relname = ANY (v_tables)
         ORDER BY con.conname
    LOOP
        -- The parent key to reference.
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint u
             WHERE u.conrelid = v_fk.parent AND u.contype IN ('u', 'p')
               AND (SELECT array_agg(a.attname::text ORDER BY a.attname::text)
                      FROM pg_attribute a
                     WHERE a.attrelid = v_fk.parent AND a.attnum = ANY (u.conkey))
                   = (SELECT array_agg(x ORDER BY x)
                        FROM unnest(ARRAY['tenant_id', v_fk.refcol::text]) x)
        ) THEN
            EXECUTE format('ALTER TABLE %s ADD CONSTRAINT %I UNIQUE (tenant_id, %I)',
                           v_fk.parent,
                           (SELECT relname FROM pg_class WHERE oid = v_fk.parent)
                               || '_tenant_id_' || v_fk.refcol || '_key',
                           v_fk.refcol);
        END IF;

        v_action := CASE v_fk.confdeltype
            WHEN 'a' THEN 'NO ACTION'
            WHEN 'r' THEN 'RESTRICT'
            WHEN 'c' THEN 'CASCADE'
            -- SET NULL/DEFAULT must not touch tenant_id (NOT NULL): PG15+ column list.
            WHEN 'n' THEN format('SET NULL (%I)', v_fk.col)
            WHEN 'd' THEN format('SET DEFAULT (%I)', v_fk.col)
        END;
        v_upd := CASE v_fk.confupdtype
            WHEN 'a' THEN 'NO ACTION'
            WHEN 'r' THEN 'RESTRICT'
            WHEN 'c' THEN 'CASCADE'
            WHEN 'n' THEN 'SET NULL'
            WHEN 'd' THEN 'SET DEFAULT'
        END;

        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', v_fk.child, v_fk.conname);
        EXECUTE format(
            'ALTER TABLE %s ADD CONSTRAINT %I FOREIGN KEY (tenant_id, %I) '
            'REFERENCES %s (tenant_id, %I) ON DELETE %s ON UPDATE %s%s',
            v_fk.child, v_fk.conname, v_fk.col, v_fk.parent, v_fk.refcol, v_action, v_upd,
            CASE WHEN NOT v_fk.condeferrable THEN ''
                 WHEN v_fk.condeferred THEN ' DEFERRABLE INITIALLY DEFERRED'
                 ELSE ' DEFERRABLE' END);
    END LOOP;
END
$fk$;

-- ── 6. No upsert may name a re-keyed key by its columns ─────────────────
-- link_memory_entities and wiki_topic_upsert use ON CONFLICT ON CONSTRAINT
-- <name> since migration 051, and section 5 keeps those names, so they work
-- here unchanged. A function that still lists the columns -- an install that
-- has not run 051, or a function added later -- would match no constraint
-- after section 5 and fail on every call. Refuse to finish instead; the
-- transaction rolls back and nothing above is kept.
DO $guard$
DECLARE
    v_bad text;
BEGIN
    SELECT string_agg(p.oid::regprocedure::text, ', ' ORDER BY 1) INTO v_bad
      FROM pg_proc p
     WHERE p.pronamespace = 'public'::regnamespace
       AND p.prosrc ~* 'ON\s+CONFLICT\s*\(\s*(canonical_name\s*,\s*entity_type|alias\s*,\s*profile|profile_id\s*,\s*topic_key|profile)\s*\)';
    IF v_bad IS NOT NULL THEN
        RAISE EXCEPTION 'these functions name a tenant-scoped key by its columns in ON CONFLICT and would fail under tenant isolation: %. Run sql/migrations/051_on_conflict_on_constraint.sql (or sql/upgrade.sh) first.', v_bad;
    END IF;
END
$guard$;

-- ── 7. SECURITY DEFINER -> SECURITY INVOKER ──────────────────────────────
-- A SECURITY DEFINER function runs as its owner. When the owner is a
-- superuser -- the usual case, whoever ran schema_postgres.sql -- RLS does not
-- apply inside it at all, FORCE or not, so each of these would read or write
-- every tenant's rows. (A non-superuser owner is subject to FORCE, but the
-- template cannot assume one.) As INVOKER they run as the tenant role, which
-- section 8 grants exactly the table privileges they need, and RLS applies.
--
-- EVERY SECURITY DEFINER function in public is switched, read from the
-- catalog, not from a list: a definer RPC added to the base schema later
-- would otherwise bypass RLS while every test still passed. The one
-- exception is ogham_current_tenant(), which must read the admin-only map.
-- Extension members are left alone (they belong to the extension, and an
-- ALTER here would be undone by its next upgrade). PostgresBackend refuses to
-- start if any other definer function shows up later (see _check_tenant_isolation).
DO $invoker$
DECLARE
    v_fn regprocedure;
BEGIN
    FOR v_fn IN
        SELECT p.oid::regprocedure
          FROM pg_proc p
         WHERE p.pronamespace = 'public'::regnamespace
           AND p.prosecdef
           AND p.oid <> 'public.ogham_current_tenant()'::regprocedure
           AND NOT EXISTS (SELECT 1 FROM pg_depend d
                            WHERE d.classid = 'pg_proc'::regclass
                              AND d.objid = p.oid AND d.deptype = 'e')
    LOOP
        EXECUTE format('ALTER FUNCTION %s SECURITY INVOKER', v_fn);
    END LOOP;
END
$invoker$;

-- ── 8. The ogham_tenant group role and its grants ────────────────────────
-- Roles are CLUSTER-wide; grants are per database. So the role is created
-- once per cluster, but the grants below run unconditionally in every
-- database this file is applied to -- never gate them on pg_roles. A tenant
-- role mapped in one database and able to connect to another gets grants
-- there but no mapping, so it sees nothing (fail closed).
DO $role$
DECLARE
    r pg_roles%ROWTYPE;
BEGIN
    SELECT * INTO r FROM pg_roles WHERE rolname = 'ogham_tenant';
    IF NOT FOUND THEN
        CREATE ROLE ogham_tenant NOLOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
    ELSIF r.rolcanlogin OR r.rolsuper OR r.rolbypassrls OR r.rolcreaterole OR r.rolreplication THEN
        -- A non-superuser admin cannot ALTER these attributes, so refuse
        -- rather than try: every tenant inherits from this role.
        RAISE EXCEPTION 'role ogham_tenant exists with LOGIN/SUPERUSER/BYPASSRLS/CREATEROLE/REPLICATION; '
                        'fix it (ALTER ROLE ogham_tenant NOLOGIN NOSUPERUSER NOBYPASSRLS '
                        'NOCREATEROLE NOREPLICATION) and re-run';
    END IF;
    -- Every tenant inherits ogham_tenant's memberships, so it gets the same
    -- rule as ogham_add_tenant: no parents at all.
    IF EXISTS (SELECT 1 FROM pg_auth_members m
                WHERE m.member = 'ogham_tenant'::regrole) THEN
        RAISE EXCEPTION 'role ogham_tenant is a member of another role; revoke it and re-run';
    END IF;
END
$role$;

-- Section 2 revoked CREATE on public from PUBLIC, but on Postgres <= 14, or
-- when the admin running this does not own schema public, that REVOKE only
-- WARNS and changes nothing, and a direct grant to ogham_tenant survives it
-- either way. A tenant that can CREATE in public can own objects there, so
-- check the effective privilege instead of trusting the REVOKE.
DO $create$
BEGIN
    IF has_schema_privilege('ogham_tenant', 'public', 'CREATE') THEN
        RAISE EXCEPTION 'ogham_tenant can CREATE in schema public. As the owner of schema '
                        'public (or a superuser), run: REVOKE CREATE ON SCHEMA public FROM PUBLIC; '
                        'REVOKE CREATE ON SCHEMA public FROM ogham_tenant; then re-run this file';
    END IF;
END
$create$;

GRANT USAGE ON SCHEMA public TO ogham_tenant;

GRANT SELECT, INSERT, UPDATE, DELETE ON
    public.memories, public.profile_settings, public.memory_lifecycle,
    public.memory_relationships, public.audit_log, public.entities,
    public.memory_entities, public.entity_edges, public.entity_aliases,
    public.topic_summaries, public.topic_summary_sources
TO ogham_tenant;
-- No TRUNCATE: TRUNCATE ignores RLS.

-- Shared predicate vocabulary: readable by every tenant, written by the admin.
GRANT SELECT ON public.entity_edge_predicates TO ogham_tenant;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON public.entity_edge_predicates FROM ogham_tenant;
REVOKE ALL ON public.ogham_tenant_roles FROM ogham_tenant;

GRANT EXECUTE ON FUNCTION public.ogham_current_tenant() TO ogham_tenant;

-- The RPCs migration 037 revoked from PUBLIC (schema_postgres.sql revokes the
-- same twelve). Everything else keeps Postgres' default PUBLIC EXECUTE.
GRANT EXECUTE ON FUNCTION public.link_memory_entities(uuid, text, text[]) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.entity_evidence_class(text) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.entity_evidence_rank(text) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.refresh_entity_temporal_span(bigint) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.spread_entity_activation_memories(text[], text, integer, double precision, double precision, integer) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.lifecycle_advance_fresh_to_stable(text, timestamptz, double precision, double precision) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.lifecycle_close_editing_windows(text, timestamptz) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.lifecycle_open_editing_window(uuid[]) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.lifecycle_pipeline_counts(text) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.hebbian_strengthen_edges(text[], text[], real, real) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.entity_graph_density(text) TO ogham_tenant;
GRANT EXECUTE ON FUNCTION public.suggest_unlinked_by_shared_entities(uuid, text, integer, integer) TO ogham_tenant;

-- ── 9. ogham_add_tenant(role_name, password, tenant_id) ──────────────────
-- Creates (or adopts) a LOGIN role, makes it a member of ogham_tenant, maps it.
-- Runs as the caller (needs CREATEROLE or superuser) and is not executable by
-- PUBLIC. Refuses, rather than quietly fixing:
--   * a role mapped to a DIFFERENT tenant (remap by hand, deliberately);
--   * a role that is, or can become, superuser / BYPASSRLS (RLS would not apply);
--   * a role with REPLICATION or CREATEROLE;
--   * a role that is a member of ANY role other than ogham_tenant (covers the
--     table owner and pg_read_server_files / pg_execute_server_program);
--   * a role that owns tables in public (an owner is not a tenant).
-- The password travels as a function argument, so it can reach the server log
-- if log_statement is on. Pass NULL and set it with psql's \password to avoid
-- that.
CREATE OR REPLACE FUNCTION public.ogham_add_tenant(p_role_name text, p_password text, p_tenant_id uuid)
RETURNS void
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    v_mapped uuid;
    r        pg_roles%ROWTYPE;
BEGIN
    IF p_role_name IS NULL OR p_tenant_id IS NULL THEN
        RAISE EXCEPTION 'role name and tenant id are required';
    END IF;
    IF p_role_name = 'ogham_tenant' OR p_role_name LIKE 'pg\_%' THEN
        RAISE EXCEPTION 'role name % is reserved', p_role_name;
    END IF;

    SELECT tenant_id INTO v_mapped FROM public.ogham_tenant_roles WHERE role_name = p_role_name;
    IF v_mapped IS NOT NULL AND v_mapped <> p_tenant_id THEN
        RAISE EXCEPTION 'role % is already mapped to tenant %; change ogham_tenant_roles by hand if that is intended',
            p_role_name, v_mapped;
    END IF;

    SELECT * INTO r FROM pg_roles WHERE rolname = p_role_name;
    IF FOUND THEN
        IF EXISTS (
            SELECT 1 FROM pg_roles s
             WHERE (s.rolsuper OR s.rolbypassrls)
               AND pg_has_role(r.oid, s.oid, 'MEMBER')
        ) THEN
            RAISE EXCEPTION 'role % is, or is a member of, a SUPERUSER or BYPASSRLS role', p_role_name;
        END IF;
        IF r.rolreplication OR r.rolcreaterole THEN
            RAISE EXCEPTION 'role % has REPLICATION or CREATEROLE; a tenant role must have neither',
                p_role_name;
        END IF;
        -- Membership in ANY other role is refused. Membership in the table
        -- owner lets the role SET ROLE to it and DISABLE ROW LEVEL SECURITY,
        -- replace ogham_current_tenant(), or edit the map; pg_read_server_files
        -- and pg_execute_server_program read or run anything on the server.
        -- Rather than enumerate the dangerous parents, allow only ogham_tenant.
        IF EXISTS (
            SELECT 1 FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid
             WHERE m.member = r.oid AND g.rolname <> 'ogham_tenant'
        ) THEN
            RAISE EXCEPTION 'role % is a member of another role (%); a tenant role may only be a member of ogham_tenant',
                p_role_name,
                (SELECT string_agg(g.rolname, ', ') FROM pg_auth_members m
                   JOIN pg_roles g ON g.oid = m.roleid
                  WHERE m.member = r.oid AND g.rolname <> 'ogham_tenant');
        END IF;
        IF EXISTS (
            SELECT 1 FROM pg_class
             WHERE relowner = r.oid AND relnamespace = 'public'::regnamespace
        ) THEN
            RAISE EXCEPTION 'role % owns objects in schema public; a tenant role must not', p_role_name;
        END IF;
        IF p_password IS NOT NULL THEN
            EXECUTE format('ALTER ROLE %I WITH LOGIN PASSWORD %L', p_role_name, p_password);
        ELSE
            EXECUTE format('ALTER ROLE %I WITH LOGIN', p_role_name);
        END IF;
    ELSE
        EXECUTE format(
            'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE INHERIT PASSWORD %L',
            p_role_name, p_password);
    END IF;

    EXECUTE format('GRANT ogham_tenant TO %I', p_role_name);
    INSERT INTO public.ogham_tenant_roles (role_name, tenant_id)
    VALUES (p_role_name, p_tenant_id)
    ON CONFLICT (role_name) DO NOTHING;
END;
$$;
REVOKE ALL ON FUNCTION public.ogham_add_tenant(text, text, uuid) FROM PUBLIC;

COMMIT;
