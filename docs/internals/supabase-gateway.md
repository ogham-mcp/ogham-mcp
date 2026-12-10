# Ogham MCP — Supabase Backend

## SupabaseBackend (`backends/supabase.py`)

The original backend, using Supabase's PostgREST client library. Calls the same PostgreSQL functions as PostgresBackend but via Supabase RPC.

### Connection

- Uses `supabase.create_client(url, key)` with `SUPABASE_URL` and `SUPABASE_KEY` env vars
- Lazy singleton client creation
- All operations go through `client.table("memories")` or `client.rpc("function_name", params)`

### Query Patterns

**CRUD operations** use the PostgREST query builder:

```python
client.table("memories").insert({...}).execute()
client.table("memories").update({...}).eq("id", id).execute()
client.table("memories").delete().eq("id", id).execute()
client.table("memories").select("*").eq("id", id).single().execute()
```

**Search operations** use RPC calls to the same PostgreSQL functions:

```python
client.rpc("match_memories", {"query_embedding": [...], "match_count": 10, ...}).execute()
client.rpc("hybrid_search_memories", {"query_embedding": [...], "query_text": "...", ...}).execute()
```

**Listing** uses PostgREST query builder with ordering and filtering:

```python
client.table("memories").select("*").eq("profile", profile).order("created_at", desc=True).limit(
    n
).execute()
```

### Differences from PostgresBackend

- No connection pool management (Supabase handles it)
- PostgREST handles JSON serialization/deserialization
- RLS (Row Level Security) can be applied at the Supabase layer
- Embedding vectors passed as JSON arrays (PostgREST serializes them)
- Error handling wraps Supabase client exceptions

### Limitations

- Batch operations may be less efficient (PostgREST overhead per request)
- No direct cursor-based pagination (uses offset/limit instead)
- Being superseded by PostgresBackend for self-hosted deployments

`DATABASE_BACKEND=gateway` was removed in v0.22.0: the managed gateway it
talked to is no longer running. Use `postgres` or `supabase`.
