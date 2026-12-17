# Ogham MCP — Health & HTTP Health

Two modules provide health checking at different layers.

## `health.py` — Dependency Health Check

Checks connectivity to both external dependencies:

### Database Check

- Calls `get_backend().get_memory_stats("default")`
- If it returns successfully, DB is healthy
- Captures any exception as the error message

### Embedding Check

- Calls `generate_embedding("health check probe")`
- Validates returned vector has correct dimensions (`settings.embedding_dim`)
- Reports: provider name, model, dimension, and whether it matches expected dim

### Return Format

```python
{
    "status": "healthy" | "degraded" | "unhealthy",
    "database": {"status": "ok" | "error", "error": "..."},
    "embeddings": {
        "status": "ok" | "error",
        "provider": "ollama",
        "model": "embeddinggemma",
        "dimension": 512,
        "dimension_match": True,
    },
}
```

- `healthy` = both OK
- `degraded` = one failed
- `unhealthy` = both failed

## `http_health.py` -- HTTP health endpoint

A small asyncio TCP server that runs next to the MCP server when the transport
is stdio and `ENABLE_HTTP_HEALTH=true`. `server.py` starts it in a daemon
thread, so it stops with the main process.

### Endpoint

`GET /health`. Every other path returns 404.

| Setting | Default | Meaning |
|---|---|---|
| `ENABLE_HTTP_HEALTH` | `false` | Start the endpoint |
| `HEALTH_PORT` | `8080` | Port to listen on |
| `HEALTH_HOST` | value of `OGHAM_HOST` (`127.0.0.1`) | Address to bind. Set `0.0.0.0` for probes from outside the host or container, such as Kubernetes |

### Response

- Runs `full_health_check()` from `health.py` on every request (no cache).
- Returns `503` if any check has status `error`, otherwise `200`. A `warning`
  (for example an unusual embedding dimension) still returns `200`.
- The body carries only `status`, `connected`, `backend` and `provider` for
  each check. Error messages, hints, URLs and config issues are written to the
  server log, never to the response: a failed database connection names the
  host, its IP, the port and the user.

```json
{"database": {"status": "error", "connected": false},
 "embedding": {"status": "ok", "provider": "gemini"},
 "config": {"status": "ok"}}
```

### Usage

For container health checks and monitoring that need an HTTP endpoint to poll.
A Docker `HEALTHCHECK` runs inside the container, so the `127.0.0.1` default
works there; a Kubernetes probe needs `HEALTH_HOST=0.0.0.0`.

On the HTTP transports (`OGHAM_TRANSPORT`), the MCP server serves its own
`GET /health` on `OGHAM_HOST:OGHAM_PORT` (`app.py`). It returns the same reduced
body, always with status `200`, and caches the result for 30 seconds.
