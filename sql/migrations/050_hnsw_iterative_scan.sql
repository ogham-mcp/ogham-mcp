-- Filtered vector search must not silently return nothing (TBU-306).
--
-- The distance-ordered vector searches filter on profile and order by `<=>`
-- under a LIMIT. When the planner serves that from the HNSW index, pgvector walks
-- `hnsw.ef_search` candidates and applies the profile filter AFTERWARDS. For a
-- profile that is a small share of the table almost none of those candidates
-- survive, and the function returns fewer rows than asked for -- often zero --
-- with no error. hybrid_search_memories then fuses an empty semantic side and
-- leans on keyword rank alone.
--
-- Measured read-only on the maintainer's store, 2026-12-02 (pgvector 0.8.6,
-- 8,637 rows, the largest profile 98.7%): with the HNSW path forced, three
-- small profiles returned 0, 0-1 and 0 rows of the 30/21/13 they hold. With
-- `hnsw.iterative_scan = relaxed_order`: 30, 21, 13 on every run. The planner
-- happens to pick the profile btree for small profiles today, which is why it
-- has not bitten -- nothing guarantees that choice.
--
-- Exposed: the three functions that ORDER BY distance under a LIMIT, which is
-- the only shape the HNSW index can serve -- hybrid_search_memories (its
-- semantic CTE), auto_link_memory and wiki_topic_search. NOT included, because
-- the index cannot serve them: match_memories orders by a computed relevance,
-- and batch_check_duplicates is an EXISTS with no ordering.
--
-- pgvector 0.8 added iterative index scans: the scan keeps going until enough
-- rows pass the filter. `relaxed_order` may return rows slightly out of
-- distance order; each of these re-ranks or thresholds its output, so that is
-- immaterial.
--
-- ALTER FUNCTION ... SET, NOT CREATE OR REPLACE. The function bodies on live
-- databases differ from the schema files (TBU-229: four variants of
-- hybrid_search_memories). Re-creating them here would quietly pick a relevance
-- formula. Setting a per-function config touches no body, applies on entry and
-- is restored on exit, so it cannot leak into the caller's transaction.
--
-- CAVEAT for later migrations: CREATE OR REPLACE FUNCTION resets proconfig. Any
-- migration that redefines one of these functions must re-apply this setting.
-- tests/test_migration_050.py asserts it on a fresh install of every schema.
--
-- Skipped below pgvector 0.8: the parameter does not exist there, and pgvector
-- reserves the `hnsw.` prefix, so setting an unknown one is an error. Idempotent.

DO $$
DECLARE
    v text;
    f regprocedure;
BEGIN
    SELECT extversion INTO v FROM pg_extension WHERE extname = 'vector';
    IF v IS NULL OR string_to_array(split_part(v, '-', 1), '.')::int[] < ARRAY[0, 8] THEN
        RAISE NOTICE 'pgvector % < 0.8: hnsw.iterative_scan not available, skipping', v;
        RETURN;
    END IF;
    -- Load pgvector's library first (TBU-311). Until it is loaded in this
    -- session, hnsw.* is a placeholder parameter, and only a superuser may
    -- attach a placeholder to a function: a non-superuser owner (managed
    -- Postgres, Neon, Supabase) gets "permission denied to set parameter".
    -- Using any vector value loads it; the type's schema is looked up because
    -- it is not always on search_path.
    EXECUTE format('SELECT %L::%I.vector', '[1]',
        (SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
          WHERE e.extname = 'vector'));
    FOR f IN
        SELECT p.oid::regprocedure
        FROM pg_proc p
        JOIN pg_namespace n ON n.oid = p.pronamespace
        WHERE n.nspname = 'public'
          AND p.proname IN ('hybrid_search_memories', 'auto_link_memory', 'wiki_topic_search')
    LOOP
        EXECUTE format('ALTER FUNCTION %s SET hnsw.iterative_scan = %L', f, 'relaxed_order');
    END LOOP;
END
$$;
