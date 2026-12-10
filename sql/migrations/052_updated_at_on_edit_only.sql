-- memories.updated_at moves on an edit, not on a read (TBU-321).
--
-- memories_updated_at was BEFORE UPDATE FOR EACH ROW with no condition, and
-- record_access() runs
--   UPDATE memories SET access_count = access_count + 1, last_accessed_at = now()
-- on every row a search returns. So every search result got updated_at = now(),
-- and updated_at came to mean "last read". Measured on one live store on
-- 2026-12-10: 238 memories had updated_at within a second of last_accessed_at.
--
-- The trigger now fires only when a column a caller edits changes:
-- content, metadata, tags, source, profile, expires_at. Deliberately NOT in
-- the list, because they change without anyone editing the memory:
--   access_count, last_accessed_at  record_access, on every search
--   importance                      decay, on a schedule
--   confidence                      reinforce / contradict feedback
--   embedding                       re-embedding (batch_update_embeddings
--                                   still stamps explicitly, as before)
-- Any write path that sets updated_at itself is unaffected: the trigger only
-- ever assigns now(), so skipping it keeps the explicit value.
--
-- Already-stored updated_at values are left alone. Nothing records a memory's
-- real last-edit time, so they cannot be repaired.
--
-- Idempotent: drop-and-create.

drop trigger if exists memories_updated_at on memories;
create trigger memories_updated_at
    before update on memories
    for each row
    when ((old.content, old.metadata, old.tags, old.source, old.profile, old.expires_at)
          is distinct from
          (new.content, new.metadata, new.tags, new.source, new.profile, new.expires_at))
    execute function update_updated_at();
