"""Supabase backend — wraps PostgREST directly (no supabase SDK needed)."""

import logging
from collections.abc import Mapping
from typing import Any, cast

from postgrest import SyncPostgrestClient

from ogham.config import settings
from ogham.retry import with_retry
from ogham.supabase.paging import select_all

logger = logging.getLogger(__name__)


def _rows(data: Any) -> list[dict[str, Any]]:
    if data is None:
        return []
    if not isinstance(data, list):
        raise TypeError(f"Expected PostgREST list response, got {type(data).__name__}")
    return [_row(item) for item in data]


def _row(data: Any) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise TypeError(f"Expected PostgREST row response, got {type(data).__name__}")
    return {str(key): value for key, value in data.items()}


class SupabaseBackend:
    """DatabaseBackend implementation backed by Supabase/PostgREST.

    Uses postgrest-py directly instead of the supabase SDK to avoid
    heavy transitive dependencies (storage3, pyiceberg, pyroaring).
    """

    def __init__(self) -> None:
        self._client: SyncPostgrestClient | None = None

    def _get_client(self) -> SyncPostgrestClient:
        if self._client is None:
            if not settings.supabase_url:
                raise RuntimeError("SUPABASE_URL is required for SupabaseBackend")
            if not settings.supabase_key:
                raise RuntimeError("SUPABASE_KEY is required for SupabaseBackend")
            if settings.bare_postgrest:
                base_url = settings.supabase_url
            else:
                base_url = f"{settings.supabase_url}/rest/v1"

            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                self._client = SyncPostgrestClient(
                    base_url,
                    headers={
                        "apikey": settings.supabase_key,
                        "Authorization": f"Bearer {settings.supabase_key}",
                        # Do NOT set a global Prefer header here. The postgrest-py
                        # operation builders (pre_insert / pre_upsert / pre_update)
                        # construct the correct Prefer header per call -- including
                        # `resolution=merge-duplicates` for upserts. The client's
                        # `headers.update(self.headers)` then merges the global
                        # headers into the per-call headers, SILENTLY OVERWRITING
                        # the per-call Prefer with the global one. Setting a
                        # global "Prefer: return=representation" here caused
                        # upsert_memory to fall through to plain INSERT and fail
                        # with duplicate-key on the second import (v0.15.0 bug
                        # caught during the OKF demo). Each operation builds its
                        # own Prefer correctly -- leave it to them.
                    },
                    timeout=120,
                )
        return self._client

    def store_memory(
        self,
        content: str,
        embedding: list[float],
        profile: str,
        metadata: dict[str, Any] | None = None,
        source: str | None = None,
        tags: list[str] | None = None,
        expires_at: str | None = None,
        importance: float = 0.5,
        surprise: float = 0.5,
        recurrence_days: list[int] | None = None,
    ) -> dict[str, Any]:
        row = {
            "content": content,
            "embedding": str(embedding),
            "profile": profile,
            "metadata": metadata or {},
            "source": source,
            "tags": tags or [],
            "importance": importance,
            "surprise": surprise,
        }
        if expires_at is not None:
            row["expires_at"] = expires_at
        if recurrence_days is not None:
            row["recurrence_days"] = recurrence_days
        result = self._get_client().from_("memories").insert(row).execute()
        if not result.data:
            raise RuntimeError(
                "Insert returned no data — check Supabase connection and table permissions"
            )
        return _rows(result.data)[0]

    def store_memories_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        result = self._get_client().from_("memories").insert(rows).execute()
        if not result.data:
            raise RuntimeError(
                "Batch insert returned no data — check Supabase connection and table permissions"
            )
        return _rows(result.data)

    def _memory_exists(self, memory_id: str) -> bool:
        result = (
            self._get_client().from_("memories").select("id").eq("id", memory_id).limit(1).execute()
        )
        return bool(_rows(result.data))

    def upsert_memory(self, memory: dict[str, Any]) -> dict[str, Any]:
        """INSERT or UPDATE a memory keyed by ``id`` for OKF round-trip imports.

        Uses PostgREST upsert (POST with Prefer: resolution=merge-duplicates).
        Overwrites content, tags, metadata, embedding, source on conflict.
        access_count, last_accessed_at, created_at are preserved by the DB
        (only EXCLUDED columns are in the upsert payload; those columns have no
        EXCLUDED value so Postgres keeps the existing row values).
        """
        row = {
            "id": memory["id"],
            "content": memory.get("content", ""),
            "profile": memory.get("profile", "default"),
            "metadata": memory.get("metadata") or {},
            "source": memory.get("source"),
            "tags": memory.get("tags") or [],
        }
        # TBU-253: merge-duplicates overwrites every column in the payload, so
        # importance and surprise go in only when the record carries them, or
        # when the row is new. A record without them must not replace stored
        # values -- surprise used to be sent as 0.5 unconditionally, resetting
        # it on every re-import (the Postgres path never touched it).
        # PostgREST has no COALESCE-on-conflict, hence the existence check; a
        # race with a concurrent insert costs at most the column defaults.
        importance = memory.get("importance")
        surprise = memory.get("surprise")
        is_new: bool | None = None
        if importance is None or surprise is None:
            is_new = not self._memory_exists(memory["id"])
        if importance is None and is_new:
            importance = memory.get("importance_if_new", 0.5)
        if surprise is None and is_new:
            # Explicit default so a fresh INSERT satisfies NOT NULL DEFAULT 0.5
            # even if PostgREST does not apply column defaults for absent keys.
            surprise = 0.5
        if importance is not None:
            row["importance"] = importance
        if surprise is not None:
            row["surprise"] = surprise
        embedding = memory.get("embedding")
        if embedding is not None:
            row["embedding"] = str(embedding)
        # PostgREST upsert: Prefer header must include resolution=merge-duplicates
        # to trigger ON CONFLICT (id) DO UPDATE on the server side.
        import warnings

        from postgrest import ReturnMethod

        client = self._get_client()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = (
                client.from_("memories")
                .upsert(
                    row,
                    returning=ReturnMethod.representation,
                    on_conflict="id",
                )
                .execute()
            )
        if not result.data:
            raise RuntimeError(
                "Upsert returned no data — check Supabase connection and table permissions"
            )
        return _rows(result.data)[0]

    @with_retry(max_attempts=2, base_delay=0.3)
    def search_memories(
        self,
        query_embedding: list[float],
        profile: str,
        threshold: float | None = None,
        limit: int | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "query_embedding": str(query_embedding),
            "match_threshold": threshold or settings.default_match_threshold,
            "match_count": limit or settings.default_match_count,
            "filter_profile": profile,
        }
        if tags:
            params["filter_tags"] = tags
        if source:
            params["filter_source"] = source

        result = self._get_client().rpc("match_memories", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def batch_check_duplicates(
        self,
        query_embeddings: list[list[float]],
        profile: str,
        threshold: float = 0.8,
    ) -> list[bool]:
        if not query_embeddings:
            return []
        params = {
            "query_embeddings": [str(e) for e in query_embeddings],
            "match_threshold": threshold,
            "filter_profile": profile,
        }
        result = self._get_client().rpc("batch_check_duplicates", params).execute()
        return cast(list[bool], result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def hybrid_search_memories(
        self,
        query_text: str,
        query_embedding: list[float],
        profile: str,
        limit: int | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        profiles: list[str] | None = None,
        query_entity_tags: list[str] | None = None,
        recency_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        # query_entity_tags and recency_decay are accepted for API parity
        # with PostgresBackend but not yet implemented in the Supabase RPC.
        params: dict[str, Any] = {
            "query_text": query_text,
            "query_embedding": str(query_embedding),
            "match_count": limit or settings.default_match_count,
            "filter_profile": profile,
        }
        if tags:
            params["filter_tags"] = tags
        if source:
            params["filter_source"] = source
        if profiles:
            params["filter_profiles"] = profiles

        result = self._get_client().rpc("hybrid_search_memories", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def list_recent_memories(
        self,
        profile: str,
        limit: int = 10,
        source: str | None = None,
        tags: list[str] | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        query = (
            self._get_client()
            .from_("memories")
            .select(
                "id, content, metadata, source, profile, tags,"
                " created_at, updated_at, expires_at, access_count, last_accessed_at, confidence"
            )
        )
        query = query.eq("profile", profile)
        query = query.or_("expires_at.is.null,expires_at.gt.now()")
        if source:
            query = query.eq("source", source)
        if tags:
            query = query.overlaps("tags", tags)
        result = (
            query.order("created_at", desc=True)
            .order("id", desc=True)
            .range(offset, offset + limit - 1)
            .execute()
        )
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def get_memory_stats(self, profile: str) -> dict[str, Any]:
        result = (
            self._get_client().rpc("get_memory_stats_sql", {"filter_profile": profile}).execute()
        )
        if not result.data:
            return {"profile": profile, "total": 0, "sources": {}, "top_tags": []}
        if isinstance(result.data, dict):
            return _row(result.data)
        return _rows(result.data)[0]

    @with_retry(max_attempts=2, base_delay=0.3)
    def get_all_memories_full(self, profile: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        batch = 1000
        last_created_at: str | None = None
        last_id: str | None = None
        while True:
            query = (
                self._get_client()
                .from_("memories")
                .select(
                    "id, content, metadata, source, profile, tags,"
                    " created_at, updated_at, expires_at,"
                    " access_count, last_accessed_at, confidence, importance"
                )
            )
            query = query.eq("profile", profile)
            query = query.or_("expires_at.is.null,expires_at.gt.now()")
            if last_created_at is not None:
                query = query.or_(
                    f"created_at.gt.{last_created_at},"
                    f"and(created_at.eq.{last_created_at},id.gt.{last_id})"
                )
            result = query.order("created_at").order("id").limit(batch).execute()
            page = _rows(result.data)
            rows.extend(page)
            # Stop on an empty page, not a short one: a project can set
            # PostgREST max-rows below ``batch``, and then every page is
            # short (TBU-332).
            if not page:
                break
            last_row = page[-1]
            last_created_at = str(last_row["created_at"])
            last_id = str(last_row["id"])
        return rows

    @with_retry(max_attempts=2, base_delay=0.3)
    def get_all_memories_content(self, profile: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        batch = 1000
        last_id: str | None = None
        while True:
            query = self._get_client().from_("memories").select("id, content")
            if profile:
                query = query.eq("profile", profile)
            if last_id is not None:
                query = query.gt("id", last_id)
            result = query.order("id").limit(batch).execute()
            page = _rows(result.data)
            rows.extend(page)
            # Stop on an empty page, not a short one: a project can set
            # PostgREST max-rows below ``batch``, and then every page is
            # short (TBU-332).
            if not page:
                break
            last_id = str(page[-1]["id"])
        return rows

    @with_retry(max_attempts=2, base_delay=0.3)
    def list_profiles(self) -> list[dict[str, Any]]:
        result = self._get_client().rpc("get_profile_counts", {}).execute()
        return _rows(result.data)

    def batch_update_embeddings(self, ids: list[str], embeddings: list[list[float]]) -> int:
        params: dict[str, Any] = {
            "memory_ids": ids,
            "new_embeddings": [str(e) for e in embeddings],
        }
        result = self._get_client().rpc("batch_update_embeddings", params).execute()
        return result.data if isinstance(result.data, int) else 0

    def record_access(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        params: dict[str, Any] = {"memory_ids": memory_ids}
        self._get_client().rpc("record_access", params).execute()

    def update_confidence(self, memory_id: str, signal: float, profile: str) -> float:
        params: dict[str, Any] = {
            "memory_id": memory_id,
            "signal": signal,
            "memory_profile": profile,
        }
        result = self._get_client().rpc("update_confidence", params).execute()
        return result.data if isinstance(result.data, float) else 0.5

    def get_memory_by_id(self, memory_id: str, profile: str) -> dict[str, Any] | None:
        result = (
            self._get_client()
            .from_("memories")
            .select("*")
            .eq("id", memory_id)
            .eq("profile", profile)
            .execute()
        )
        if not result.data:
            return None
        row = _rows(result.data)[0]
        row.pop("embedding", None)
        row.pop("fts", None)
        return row

    def delete_memory(self, memory_id: str, profile: str) -> bool:
        result = (
            self._get_client()
            .from_("memories")
            .delete()
            .eq("id", memory_id)
            .eq("profile", profile)
            .execute()
        )
        return len(_rows(result.data)) > 0

    def find_memory_ids_by_prefix(self, prefix: str, profile: str, limit: int = 10) -> list[str]:
        """Not expressible over PostgREST.

        Prefix matching needs `id::text LIKE ...`, and PostgreSQL will not
        implicitly cast uuid to text for LIKE. PostgREST exposes no cast in its
        filter syntax, so supporting this would require a SQL function on the
        database (a migration). Until then, callers must supply a full UUID.
        """
        raise NotImplementedError(
            "prefix lookup is not supported on the Supabase backend; use a full memory ID"
        )

    def update_memory(
        self, memory_id: str, updates: dict[str, Any], profile: str
    ) -> dict[str, Any]:
        result = (
            self._get_client()
            .from_("memories")
            .update(updates)
            .eq("id", memory_id)
            .eq("profile", profile)
            .execute()
        )
        if not result.data:
            raise KeyError(f"Memory {memory_id!r} not found in profile {profile!r}")
        return _rows(result.data)[0]

    def get_profile_ttl(self, profile: str) -> int | None:
        result = (
            self._get_client()
            .from_("profile_settings")
            .select("ttl_days")
            .eq("profile", profile)
            .execute()
        )
        if not result.data:
            return None
        ttl_days = _rows(result.data)[0].get("ttl_days")
        return ttl_days if isinstance(ttl_days, int) else None

    def set_profile_ttl(self, profile: str, ttl_days: int | None) -> dict[str, Any]:
        row = {"profile": profile, "ttl_days": ttl_days}
        result = self._get_client().from_("profile_settings").upsert(row).execute()
        return _rows(result.data)[0]

    def cleanup_expired(self, profile: str) -> int:
        result = (
            self._get_client()
            .rpc("cleanup_expired_memories", {"target_profile": profile})
            .execute()
        )
        return result.data if isinstance(result.data, int) else 0

    def count_expired(self, profile: str) -> int:
        result = (
            self._get_client().rpc("count_expired_memories", {"target_profile": profile}).execute()
        )
        return result.data if isinstance(result.data, int) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def auto_link_memory(
        self,
        memory_id: str,
        embedding: list[float],
        profile: str,
        threshold: float = 0.85,
        max_links: int = 5,
    ) -> int:
        params: dict[str, Any] = {
            "new_memory_id": memory_id,
            "new_embedding": str(embedding),
            "link_threshold": threshold,
            "max_links": max_links,
            "filter_profile": profile,
        }
        result = self._get_client().rpc("auto_link_memory", params).execute()
        return result.data if isinstance(result.data, int) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def link_unlinked_memories(
        self,
        profile: str,
        threshold: float = 0.85,
        max_links: int = 5,
        batch_size: int = 100,
    ) -> int:
        params: dict[str, Any] = {
            "filter_profile": profile,
            "link_threshold": threshold,
            "max_links": max_links,
            "batch_size": batch_size,
        }
        result = self._get_client().rpc("link_unlinked_memories", params).execute()
        return result.data if isinstance(result.data, int) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def explore_memory_graph(
        self,
        query_text: str,
        query_embedding: list[float],
        profile: str,
        limit: int = 5,
        depth: int = 1,
        min_strength: float = 0.5,
        tags: list[str] | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "query_text": query_text,
            "query_embedding": str(query_embedding),
            "filter_profile": profile,
            "match_count": limit,
            "traversal_depth": depth,
            "min_strength": min_strength,
        }
        if tags:
            params["filter_tags"] = tags
        if source:
            params["filter_source"] = source

        result = self._get_client().rpc("explore_memory_graph", params).execute()
        return _rows(result.data)

    def create_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship: str,
        strength: float = 1.0,
        created_by: str = "user",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = {
            "source_id": source_id,
            "target_id": target_id,
            "relationship": relationship,
            "strength": strength,
            "created_by": created_by,
            "metadata": metadata or {},
        }
        result = self._get_client().from_("memory_relationships").insert(row).execute()
        if not result.data:
            raise RuntimeError("Insert returned no data for relationship")
        return _rows(result.data)[0]

    @with_retry(max_attempts=2, base_delay=0.3)
    def get_related_memories(
        self,
        memory_id: str,
        depth: int = 1,
        min_strength: float = 0.5,
        relationship_types: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "start_id": memory_id,
            "max_depth": depth,
            "min_strength": min_strength,
            "result_limit": limit,
        }
        if relationship_types:
            params["filter_types"] = relationship_types

        result = self._get_client().rpc("get_related_memories", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def list_relationships(self, profile: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        batch = 1000
        last_id: int | None = None
        while True:
            # memory_relationships has no profile column, so filter on the
            # source memory through an inner embed. The FK hint is needed
            # because the table references memories twice.
            query = (
                self._get_client()
                .from_("memory_relationships")
                .select(
                    "id, source_id, target_id, relationship, strength,"
                    " src:memories!source_id!inner(profile)"
                )
                .eq("src.profile", profile)
            )
            if last_id is not None:
                query = query.gt("id", last_id)
            result = query.order("id").limit(batch).execute()
            page = _rows(result.data)
            # Stop on an empty page, not a short one: PostgREST caps every
            # response at the project's max-rows setting, which may be below
            # the batch, and then every page is short.
            if not page:
                break
            for row in page:
                row.pop("src", None)
            rows.extend(page)
            last_id = page[-1]["id"]
        return rows

    def spread_entity_activation(
        self,
        entity_tags: list[str],
        profile: str,
        max_depth: int = 2,
        decay: float = 0.65,
        min_activation: float = 0.05,
        max_results: int = 50,
    ) -> list[dict[str, Any]]:
        return []

    def apply_hebbian_decay(self, profile: str, batch_size: int = 1000) -> int:
        return 0

    def count_decay_eligible(self, profile: str) -> int:
        return 0

    def emit_audit_event(self, *args: Any, **kwargs: Any) -> None:
        pass  # Supabase audit: add when RPC function exists

    def query_audit_log(
        self, profile: str, limit: int = 50, operation: str | None = None
    ) -> list[dict[str, Any]]:
        return []  # Supabase audit: add when RPC function exists

    # ========================================================================
    # Wiki Tier 1 (v0.12) — RPC-backed methods that mirror migration 031
    # functions. All dispatch through PostgREST rpc() against pre-registered
    # functions so PostgREST's no-arbitrary-SQL constraint is respected.
    # ========================================================================

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_search(
        self,
        profile: str,
        query_embedding: list[float],
        top_k: int = 3,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_query_embedding": query_embedding,
            "p_top_k": top_k,
            "p_min_similarity": min_similarity,
        }
        result = self._get_client().rpc("wiki_topic_search", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_upsert(
        self,
        profile: str,
        topic_key: str,
        content: str,
        embedding: list[float],
        source_memory_ids: list[str],
        model_used: str,
        source_cursor: str | None,
        source_hash: bytes,
        token_count: int | None = None,
        importance: float = 0.5,
        tldr_one_line: str | None = None,
        tldr_short: str | None = None,
    ) -> dict[str, Any]:
        # PostgREST returns bytea as a hex string by default; the migration's
        # function takes bytea. Pass as hex-encoded \x-prefixed string.
        # Migration 033 added p_tldr_one_line + p_tldr_short with DEFAULT NULL
        # at the tail of the signature; pre-033 deployments tolerate the new
        # named params being unset.
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_topic_key": topic_key,
            "p_content": content,
            "p_embedding": embedding,
            "p_source_memory_ids": source_memory_ids,
            "p_model_used": model_used,
            "p_source_cursor": source_cursor,
            "p_source_hash": "\\x" + source_hash.hex(),
            "p_token_count": token_count,
            "p_importance": importance,
            "p_tldr_one_line": tldr_one_line,
            "p_tldr_short": tldr_short,
        }
        result = self._get_client().rpc("wiki_topic_upsert", params).execute()
        # Function returns a single row (RETURNS topic_summaries).
        if isinstance(result.data, list):
            rows = _rows(result.data)
            return rows[0] if rows else {}
        return _row(result.data) if result.data else {}

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_get_by_key(self, profile: str, topic_key: str) -> dict[str, Any] | None:
        result = (
            self._get_client()
            .rpc(
                "wiki_topic_get_by_key",
                {"p_profile": profile, "p_topic_key": topic_key},
            )
            .execute()
        )
        if not result.data:
            return None
        if isinstance(result.data, list):
            rows = _rows(result.data)
            return rows[0] if rows else None
        return _row(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_get_affected(self, memory_id: str) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"p_memory_id": memory_id}
        result = self._get_client().rpc("wiki_topic_get_affected", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_mark_stale(self, summary_id: str, reason: str | None = None) -> None:
        params: dict[str, Any] = {"p_summary_id": summary_id, "p_reason": reason}
        self._get_client().rpc(
            "wiki_topic_mark_stale",
            params,
        ).execute()

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_sweep_stale(self, profile: str, older_than_days: int = 30) -> int:
        params: dict[str, Any] = {"p_profile": profile, "p_older_than_days": older_than_days}
        result = self._get_client().rpc("wiki_topic_sweep_stale", params).execute()
        data: Any = result.data
        if isinstance(data, list):
            if not data:
                return 0
            first: Any = data[0]
            return 0 if isinstance(first, Mapping) else int(first)
        return int(data) if data is not None else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_list_stale(
        self, profile: str | None = None, older_than_days: int | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"p_profile": profile, "p_older_than_days": older_than_days}
        result = self._get_client().rpc("wiki_topic_list_stale", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_list_fresh_for_drift(self, profile: str) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"p_profile": profile}
        result = self._get_client().rpc("wiki_topic_list_fresh_for_drift", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_topic_list_all(self, profile: str) -> list[dict[str, Any]]:
        # Direct PostgREST table read -- the exporter wants the full row,
        # which neither list_stale nor list_fresh_for_drift returns.
        # topic_key is unique per profile, so the order is total (TBU-332).
        return _rows(
            select_all(
                lambda: (
                    self._get_client()
                    .table("topic_summaries")
                    .select(
                        "id,profile_id,topic_key,content,source_count,model_used,"
                        "version,status,source_hash,updated_at"
                    )
                    .eq("profile_id", profile)
                    .order("topic_key")
                )
            )
        )

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_recompute_get_source_ids(self, profile: str, tag: str) -> list[str]:
        params: dict[str, Any] = {"p_profile": profile, "p_tag": tag}
        result = self._get_client().rpc("wiki_recompute_get_source_ids", params).execute()
        data: Any = result.data
        if not isinstance(data, list):
            return []
        ids: list[str] = []
        for item in data:
            source_id = item.get("id") if isinstance(item, Mapping) else item
            if source_id is not None:
                ids.append(str(source_id))
        return ids

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_recompute_get_source_content(self, memory_ids: list[str]) -> list[dict[str, Any]]:
        if not memory_ids:
            return []
        params: dict[str, Any] = {"p_memory_ids": memory_ids}
        result = self._get_client().rpc("wiki_recompute_get_source_content", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_walk_graph(
        self,
        start_id: str,
        max_depth: int = 1,
        direction: str = "both",
        min_strength: float = 0.0,
        relationship_types: list[str] | None = None,
        result_limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "p_start_id": start_id,
            "p_max_depth": max_depth,
            "p_direction": direction,
            "p_min_strength": min_strength,
            "p_relationship_types": relationship_types,
            "p_result_limit": result_limit,
        }
        result = self._get_client().rpc("wiki_walk_graph", params).execute()
        return _rows(result.data)

    def _split_count_sample(self, rows: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
        """Lint RPCs return total_count column on every row; split it out."""
        if not rows:
            return 0, []
        total = int(rows[0].get("total_count") or 0)
        sample = [{k: v for k, v in r.items() if k != "total_count"} for r in rows]
        return total, sample

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_lint_contradictions(self, profile: str, sample_size: int = 10) -> dict[str, Any]:
        params: dict[str, Any] = {"p_profile": profile, "p_sample_size": sample_size}
        result = self._get_client().rpc("wiki_lint_contradictions", params).execute()
        count, sample = self._split_count_sample(_rows(result.data))
        return {"count": count, "sample": sample}

    def in_result_contradictions(self, profile: str, memory_ids: list[str]) -> list[dict[str, Any]]:
        # PostgREST cannot express the both-endpoints-inside filter.
        # Supersession demotion degrades to out-of-result pairs only
        # rather than failing the search.
        return []

    def gap_out_of_result_contradictions(
        self, profile: str, memory_ids: list[str], *, sample_size: int = 10
    ) -> dict[str, Any]:
        """Contradiction edges with one endpoint in memory_ids, the other outside it.

        Returns {"count": int, "pairs": [{"in_result_id": .., "other_id": .., "strength": ..}]}.
        """
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_memory_ids": [str(m) for m in memory_ids],
            "p_sample_size": sample_size,
        }
        result = self._get_client().rpc("gap_contradictions_for_ids", params).execute()
        rows = _rows(result.data)
        return {
            "count": rows[0]["total_count"] if rows else 0,
            "pairs": [
                {
                    "in_result_id": r["in_result_id"],
                    "other_id": r["other_id"],
                    "strength": r["strength"],
                }
                for r in rows
            ],
        }

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_lint_orphans(
        self, profile: str, sample_size: int = 10, grace_minutes: int = 5
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_sample_size": sample_size,
            "p_grace_minutes": grace_minutes,
        }
        result = self._get_client().rpc("wiki_lint_orphans", params).execute()
        count, sample = self._split_count_sample(_rows(result.data))
        return {"count": count, "sample": sample}

    @with_retry(max_attempts=2, base_delay=0.3)
    def wiki_lint_stale_lifecycle(
        self,
        profile: str,
        older_than_days: int = 90,
        sample_size: int = 10,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_older_than_days": older_than_days,
            "p_sample_size": sample_size,
        }
        result = self._get_client().rpc("wiki_lint_stale_lifecycle", params).execute()
        count, sample = self._split_count_sample(_rows(result.data))
        return {"count": count, "sample": sample, "older_than_days": older_than_days}

    # ========================================================================
    # Lifecycle / Graph / Density (v0.13.1 — migration 035 RPC parity)
    #
    # Six call sites outside backends/ used to call backend._execute(...)
    # directly. SupabaseBackend has no _execute, so they raised
    # AttributeError on every Supabase deployment since v0.11 -- swallowed
    # silently in fire-and-forget bg tasks (lifecycle, graph) and in
    # caller-side try/except (density, suggest_connections).
    #
    # The seven RPC functions in migration 035 expose the same operations
    # via PostgREST. Each method below is a thin wrapper.
    # ========================================================================

    @with_retry(max_attempts=2, base_delay=0.3)
    def lifecycle_advance_stages(
        self,
        profile: str,
        cutoff_iso: str,
        surprise_gate: float,
        importance_gate: float,
    ) -> int:
        params: dict[str, Any] = {
            "p_profile": profile,
            "p_cutoff": cutoff_iso,
            "p_s_gate": surprise_gate,
            "p_i_gate": importance_gate,
        }
        result = self._get_client().rpc("lifecycle_advance_fresh_to_stable", params).execute()
        # PostgREST returns scalar RETURNS integer as a bare int in result.data.
        return int(result.data) if isinstance(result.data, int | float | str) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def lifecycle_close_editing_windows(
        self,
        profile: str,
        cutoff_iso: str,
    ) -> int:
        params: dict[str, Any] = {"p_profile": profile, "p_cutoff": cutoff_iso}
        result = self._get_client().rpc("lifecycle_close_editing_windows", params).execute()
        # PostgREST returns scalar RETURNS integer as a bare int in result.data.
        return int(result.data) if isinstance(result.data, int | float | str) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def lifecycle_open_editing_window(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        params: dict[str, Any] = {"p_ids": memory_ids}
        self._get_client().rpc("lifecycle_open_editing_window", params).execute()

    @with_retry(max_attempts=2, base_delay=0.3)
    def lifecycle_pipeline_counts(self, profile: str) -> dict[str, int]:
        params: dict[str, Any] = {"p_profile": profile}
        result = self._get_client().rpc("lifecycle_pipeline_counts", params).execute()
        out = {"fresh": 0, "stable": 0, "editing": 0}
        for row in _rows(result.data):
            stage = row.get("stage")
            n = row.get("n")
            if stage in out and n is not None:
                out[stage] = int(n)
        return out

    @with_retry(max_attempts=2, base_delay=0.3)
    def hebbian_strengthen_edges(
        self,
        sources: list[str],
        targets: list[str],
        bootstrap: float,
        rate: float,
    ) -> int:
        if not sources:
            return 0
        params: dict[str, Any] = {
            "p_sources": sources,
            "p_targets": targets,
            "p_bootstrap": bootstrap,
            "p_rate": rate,
        }
        result = self._get_client().rpc("hebbian_strengthen_edges", params).execute()
        # PostgREST returns scalar RETURNS integer as a bare int in result.data.
        return int(result.data) if isinstance(result.data, int | float | str) else 0

    @with_retry(max_attempts=2, base_delay=0.3)
    def entity_graph_density(self, profile: str) -> tuple[float, float]:
        params: dict[str, Any] = {"p_profile": profile}
        result = self._get_client().rpc("entity_graph_density", params).execute()
        rows = _rows(result.data)
        if not rows:
            return (0.0, 0.0)
        row = rows[0]
        return (float(row.get("entities") or 0.0), float(row.get("edges") or 0.0))

    @with_retry(max_attempts=2, base_delay=0.3)
    def suggest_unlinked_by_shared_entities(
        self,
        memory_id: str,
        profile: str,
        min_shared: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "p_memory_id": memory_id,
            "p_profile": profile,
            "p_min_shared": min_shared,
            "p_limit": limit,
        }
        result = self._get_client().rpc("suggest_unlinked_by_shared_entities", params).execute()
        return _rows(result.data)

    @with_retry(max_attempts=2, base_delay=0.3)
    def link_memory_entities(
        self,
        memory_id: str,
        profile: str,
        entity_tags: list[str],
    ) -> int:
        if not entity_tags:
            return 0
        params: dict[str, Any] = {
            "p_memory_id": memory_id,
            "p_profile": profile,
            "p_entity_tags": entity_tags,
        }
        result = self._get_client().rpc("link_memory_entities", params).execute()
        return int(result.data) if isinstance(result.data, int | float | str) else 0

    def get_memory_entities(self, profile: str) -> dict[str, list[int]]:
        """memory id -> linked entity ids, for OKF export's MENTIONS bridge.

        A plain table read rather than an RPC: no SQL function exists for it,
        and PostgREST can express the filter and both sort keys directly. The
        sort is load-bearing -- an unchanged profile must export byte-identical
        MENTIONS lists twice running.
        """
        # (memory_id, entity_id) is the primary key, so the order is total
        # and offset paging is safe (TBU-332).
        rows = select_all(
            lambda: (
                self._get_client()
                .table("memory_entities")
                .select("memory_id,entity_id")
                .eq("profile", profile)
                .order("memory_id")
                .order("entity_id")
            )
        )
        out: dict[str, list[int]] = {}
        for row in _rows(rows):
            out.setdefault(str(row["memory_id"]), []).append(int(row["entity_id"]))
        return out
