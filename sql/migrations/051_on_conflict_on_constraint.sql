-- Name the unique constraint in ON CONFLICT instead of listing its columns (TBU-308).
--
-- link_memory_entities and wiki_topic_upsert upsert with
--   ON CONFLICT (canonical_name, entity_type)
--   ON CONFLICT (profile_id, topic_key)
-- The opt-in tenant-isolation template (sql/schema_postgres_rls.sql) widens
-- both keys with tenant_id and keeps the constraint NAMES. A column-list target
-- then matches no constraint and every call errors, so the template had to
-- carry its own copies of both functions -- copies that drift when the base
-- changes, and that re-applying the base schema or running upgrade.sh
-- silently replaced.
--
--   ON CONFLICT ON CONSTRAINT entities_canonical_name_entity_type_key
--   ON CONFLICT ON CONSTRAINT topic_summaries_profile_topic_unique
--
-- resolves on a default install and on a tenant-isolated one alike, which is
-- what the Python side (src/ogham/postgres/entity_graph.py) already does.
--
-- Behaviour on a default install is unchanged: the named constraint IS the
-- (canonical_name, entity_type) / (profile_id, topic_key) key.
--
-- How: each function's CURRENT definition is read from the catalog and only
-- the conflict target is rewritten, so whatever body an install runs (an
-- older or newer revision) is kept, SET clauses included. Every public
-- function whose body uses either target is covered, not a fixed list.
--
-- Step 1 makes sure the constraint carries the expected name. An install whose
-- key was created under another name has it renamed; an install with no such
-- constraint at all stops here, because ON CONSTRAINT would then fail on every
-- upsert at runtime instead.
--
-- Idempotent: a second run finds nothing to rename and nothing to rewrite.

DO $$
DECLARE
    v_key   record;
    v_con   name;
BEGIN
    FOR v_key IN
        SELECT * FROM (VALUES
            ('entities'::text,        ARRAY['canonical_name', 'entity_type']::text[], 'entities_canonical_name_entity_type_key'::name),
            ('topic_summaries'::text, ARRAY['profile_id', 'topic_key']::text[],       'topic_summaries_profile_topic_unique'::name)
        ) AS k(tbl, cols, want)
    LOOP
        IF to_regclass(format('public.%I', v_key.tbl)) IS NULL THEN
            CONTINUE;  -- table not installed: nothing upserts into it
        END IF;
        IF EXISTS (SELECT 1 FROM pg_constraint
                    WHERE conrelid = format('public.%I', v_key.tbl)::regclass
                      AND conname = v_key.want AND contype IN ('u', 'p')) THEN
            CONTINUE;
        END IF;
        -- Same columns (with or without the template's tenant_id), other name.
        SELECT con.conname INTO v_con
          FROM pg_constraint con
         WHERE con.conrelid = format('public.%I', v_key.tbl)::regclass
           AND con.contype = 'u'
           AND (SELECT array_agg(a.attname::text ORDER BY a.attname::text)
                  FROM pg_attribute a
                 WHERE a.attrelid = con.conrelid AND a.attnum = ANY (con.conkey))
               IN ((SELECT array_agg(c ORDER BY c) FROM unnest(v_key.cols) c),
                   (SELECT array_agg(c ORDER BY c) FROM unnest(array_append(v_key.cols, 'tenant_id')) c))
         LIMIT 1;
        IF v_con IS NULL THEN
            RAISE EXCEPTION 'public.% has no UNIQUE constraint on (%): ON CONFLICT ON CONSTRAINT % would fail on every upsert. Add it, then re-run this migration.',
                v_key.tbl, array_to_string(v_key.cols, ', '), v_key.want;
        END IF;
        EXECUTE format('ALTER TABLE public.%I RENAME CONSTRAINT %I TO %I', v_key.tbl, v_con, v_key.want);
        RAISE NOTICE 'renamed %.% to %', v_key.tbl, v_con, v_key.want;
    END LOOP;
END $$;

DO $$
DECLARE
    v_fn  regprocedure;
    v_def text;
    v_new text;
BEGIN
    FOR v_fn IN
        SELECT p.oid::regprocedure
          FROM pg_proc p
         WHERE p.pronamespace = 'public'::regnamespace
           AND p.prokind = 'f'
           AND p.prosrc ~* 'ON\s+CONFLICT\s*\((tenant_id\s*,\s*)?(canonical_name\s*,\s*entity_type|profile_id\s*,\s*topic_key)\s*\)'
           AND NOT EXISTS (SELECT 1 FROM pg_depend d
                            WHERE d.classid = 'pg_proc'::regclass
                              AND d.objid = p.oid AND d.deptype = 'e')
    LOOP
        v_def := pg_get_functiondef(v_fn);
        v_new := regexp_replace(v_def,
            'ON\s+CONFLICT\s*\((tenant_id\s*,\s*)?canonical_name\s*,\s*entity_type\s*\)',
            'ON CONFLICT ON CONSTRAINT entities_canonical_name_entity_type_key', 'gi');
        v_new := regexp_replace(v_new,
            'ON\s+CONFLICT\s*\((tenant_id\s*,\s*)?profile_id\s*,\s*topic_key\s*\)',
            'ON CONFLICT ON CONSTRAINT topic_summaries_profile_topic_unique', 'gi');
        EXECUTE v_new;
        RAISE NOTICE 'rewrote the ON CONFLICT target of %', v_fn;
    END LOOP;
END $$;
