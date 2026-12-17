import json
import logging
import time

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

mcp = FastMCP("Ogham")

_health_cache: dict = {"result": None, "expires": 0.0}
HEALTH_CACHE_TTL = 30  # seconds


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    """Health check endpoint -- served on the SSE port in SSE mode.
    Cached for 30 seconds to avoid hitting the database on every call."""
    now = time.monotonic()
    if _health_cache["result"] and now < _health_cache["expires"]:
        return JSONResponse(_health_cache["result"])

    from ogham.health import full_health_check, public_health_view

    full = full_health_check()
    for name, check in full.items():
        if check.get("status") != "ok":
            logger.warning("Health check %s: %s", name, check)
    # Unauthenticated route on the MCP HTTP port, often bound to 0.0.0.0:
    # serve status fields only (public #103).
    result = json.loads(json.dumps(public_health_view(full), default=str))
    _health_cache["result"] = result
    _health_cache["expires"] = now + HEALTH_CACHE_TTL
    return JSONResponse(result)
