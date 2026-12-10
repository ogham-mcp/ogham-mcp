"""MCP contract tests: what a client sees when it talks MCP to Ogham (TBU-313).

Every other test calls tool functions directly, so a change in how FastMCP
registers, serialises or negotiates -- the upgrade risk in TBU-314 -- would
pass CI unnoticed. These tests speak MCP to the real server object:

- in process: every tool and prompt schema, the negotiated protocol version,
  representative tool calls with the data layer stubbed, error shapes, /health
- over stdio, in a subprocess, including older clients speaking raw JSON-RPC
- over streamable-http, in a subprocess

The snapshot is tests/fixtures/mcp_contract.json. An intended change (a new
tool, a reworded docstring, a FastMCP upgrade) is recorded with

    OGHAM_UPDATE_MCP_CONTRACT=1 uv run pytest tests/test_mcp_contract.py

and the diff of that file is the review. Nothing here opens a database
connection: the server is imported, never started through main(), so
validate_startup() does not run.

Why the negotiated version is pinned, not read from the SDK: if both the old
and the new FastMCP quietly negotiate the same old protocol, every other check
here passes on both for the wrong reason and the new code path never runs
(design council red team, 2026-12-02). A version change must fail this file
and be accepted on purpose.
"""

from __future__ import annotations

import asyncio
import json
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

# The protocol revision this FastMCP/mcp pair negotiates with a current client
# (FastMCP 4: stateless, `server/discover`, no initialize handshake).
EXPECTED_PROTOCOL = "2026-07-28"

# What a client still on the initialize handshake gets: anything not yet on
# 2026-07-28. (Claude Code 2.1.335 and go-sdk 1.9.0 already use server/discover.)
HANDSHAKE_PROTOCOL = "2025-11-25"

# Older revisions a deployed client may still ask for. Each must be answered
# with the revision it asked for.
LEGACY_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", HANDSHAKE_PROTOCOL)

SNAPSHOT = Path(__file__).parent / "fixtures" / "mcp_contract.json"
UPDATE = os.environ.get("OGHAM_UPDATE_MCP_CONTRACT", "").lower() in ("1", "true", "yes")

# Started in a subprocess: import the server module (registers every tool and
# prompt), then run the FastMCP app directly, skipping main()/validate_startup.
_SERVE = (
    "import sys, ogham.server; from ogham.app import mcp; "
    "t = sys.argv[1]; "
    "kw = {} if t == 'stdio' else {'host': '127.0.0.1', 'port': int(sys.argv[2])}; "
    "mcp.run(transport=t, show_banner=False, **kw)"
)


def _server():
    import ogham.server  # noqa: F401  -- registers tools and prompts
    from ogham.app import mcp

    return mcp


def _negotiated(client: Any) -> tuple[str, Any, Any]:
    # Era-neutral: a modern connection negotiates through server/discover and
    # has no initialize_result, so read what either handshake produced.
    version, info, caps = client.protocol_version, client.server_info, client.server_capabilities
    assert version and info and caps is not None, "client did not complete negotiation"
    return version, info, caps


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", by_alias=True, exclude_none=True)
    return obj


def _tool_record(tool: Any) -> dict[str, Any]:
    # The dashboard tools are MCP Apps. What FastMCP puts in `_meta.ui`
    # depends on the install, not on us: without the `dashboard` extra
    # (prefab-ui) it is `true`; with it, a `ui://prefab/renderer/<sha256>/`
    # URI whose hash covers the prefab-ui version. CI installs without the
    # extra, so a snapshot taken with it failed there, and any prefab-ui bump
    # would change the hash. Record only that the tool is an app.
    record = _dump(tool)
    meta = record.get("_meta") or {}
    if meta.get("ui"):
        uri = meta["ui"].get("resourceUri", "") if isinstance(meta["ui"], dict) else ""
        assert not uri or uri.startswith("ui://"), uri
        record["_meta"] = {**meta, "ui": "<mcp-app>"}
    return record


def _call_record(result: Any) -> dict[str, Any]:
    return {
        "is_error": result.is_error,
        "content": [_dump(c) for c in result.content],
        "structured_content": result.structured_content,
    }


# ── Stubbed data layer for representative calls ─────────────────────────────
# One call per area, each through the exact path a client takes. The values
# are fixed so the serialised result is part of the snapshot.

_STORED = {"id": "00000000-0000-0000-0000-000000000001", "profile": "default", "status": "stored"}
_SEARCH = [
    {
        "id": "00000000-0000-0000-0000-000000000002",
        "content": "contract test memory",
        "tags": ["type:fact"],
        "relevance": 0.9,
    }
]


@pytest.fixture
def stubbed(monkeypatch):
    import ogham.recompute_executor as recompute
    import ogham.service as service
    import ogham.tools.memory as memory
    import ogham.tools.wiki as wiki

    # The tools import these inside their bodies, so patch where they live.
    monkeypatch.setattr(memory, "get_active_profile", lambda: "default")
    monkeypatch.setattr(wiki, "get_active_profile", lambda: "default")
    monkeypatch.setattr(service, "store_memory_enriched", lambda **kw: dict(_STORED))
    monkeypatch.setattr(recompute, "enqueue_for_tags", lambda *a, **kw: None)
    monkeypatch.setattr(
        service, "search_memories_enriched", lambda **kw: [dict(r) for r in _SEARCH]
    )
    monkeypatch.setattr(service, "_wiki_injection_results", lambda *a, **kw: [])
    import ogham.embeddings as embeddings

    monkeypatch.setattr(embeddings, "generate_embedding", lambda text, **kw: [0.0] * 512)
    monkeypatch.setattr(memory, "db_list_profiles", lambda: [{"profile": "default", "count": 3}])
    monkeypatch.setattr(
        memory,
        "db_set_profile_ttl",
        lambda profile, ttl_days: {"profile": profile, "ttl_days": ttl_days},
    )
    monkeypatch.setattr(wiki, "get_summary_by_topic", lambda profile, topic: None)


_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("store_memory", {"content": "contract test memory", "tags": ["type:fact"]}),
    ("hybrid_search", {"query": "contract test", "limit": 1}),
    ("list_profiles", {}),
    ("set_profile_ttl", {"profile": "default", "ttl_days": 30}),
    ("query_topic_summary", {"topic": "nothing-here"}),
    # Errors: a tool raising, an argument the schema rejects, an unknown tool.
    ("export_profile", {"format": "bogus"}),
    ("store_memory", {"content": 123, "tags": "x"}),
    ("no_such_tool", {}),
]


async def _surface(mode: str = "auto") -> dict[str, Any]:
    from fastmcp import Client

    async with Client(_server(), mode=mode) as client:
        version, info, caps = _negotiated(client)
        tools = await client.list_tools()
        prompts = await client.list_prompts()
        calls = []
        for name, args in _CALLS:
            result = await client.call_tool(name, args, raise_on_error=False)
            record = _call_record(result)
            if name == "store_memory" and args["content"] == 123:
                # Validation text comes from pydantic, not from us or FastMCP.
                record["content"] = [{"type": c["type"]} for c in record["content"]]
            calls.append({"tool": name, "arguments": args, "result": record})
    return {
        "protocol_version": version,
        "server_name": info.name,
        "capabilities": sorted(_dump(caps).keys()),
        "tools": {t.name: _tool_record(t) for t in sorted(tools, key=lambda t: t.name)},
        "prompts": {p.name: _dump(p) for p in sorted(prompts, key=lambda p: p.name)},
        "calls": calls,
    }


@pytest.fixture
def legacy_surface(stubbed) -> dict[str, Any]:
    return asyncio.run(_surface(mode="legacy"))


@pytest.fixture
def surface(stubbed, legacy_surface) -> dict[str, Any]:
    modern = asyncio.run(_surface())
    # What a handshake client is told, recorded beside the modern answer. The
    # two differ: the SDK strips capabilities.extensions on pre-2026 eras, so
    # the MCP Apps UI extension is advertised only to modern clients.
    modern["handshake"] = {
        "protocol_version": legacy_surface["protocol_version"],
        "capabilities": legacy_surface["capabilities"],
    }
    return modern


@pytest.fixture
def snapshot(surface) -> dict[str, Any]:
    if UPDATE:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(surface, indent=2, sort_keys=True) + "\n")
    if not SNAPSHOT.exists():
        pytest.fail(f"{SNAPSHOT} missing -- record it with OGHAM_UPDATE_MCP_CONTRACT=1")
    return json.loads(SNAPSHOT.read_text())


# ── In process ──────────────────────────────────────────────────────────────


def test_negotiates_the_expected_protocol_version(surface):
    assert surface["protocol_version"] == EXPECTED_PROTOCOL


def test_a_handshake_client_sees_the_same_tools_prompts_and_results(legacy_surface, surface):
    # An un-upgraded client must see the same definitions and call results;
    # only the negotiated version and capabilities differ (both snapshotted).
    assert legacy_surface["protocol_version"] == HANDSHAKE_PROTOCOL
    for key in ("server_name", "tools", "prompts", "calls"):
        assert legacy_surface[key] == surface[key], key


def test_handshake_capabilities_match_the_snapshot(surface, snapshot):
    assert surface["handshake"] == snapshot["handshake"]


def test_tool_and_prompt_names_match_the_snapshot(surface, snapshot):
    assert sorted(surface["tools"]) == sorted(snapshot["tools"])
    assert sorted(surface["prompts"]) == sorted(snapshot["prompts"])


def test_every_tool_schema_matches_the_snapshot(surface, snapshot):
    changed = [
        name for name, tool in surface["tools"].items() if tool != snapshot["tools"].get(name)
    ]
    assert not changed, f"tool definitions changed: {changed}"


def test_every_prompt_matches_the_snapshot(surface, snapshot):
    changed = [name for name, p in surface["prompts"].items() if p != snapshot["prompts"].get(name)]
    assert not changed, f"prompt definitions changed: {changed}"


def test_server_identity_and_capabilities_match_the_snapshot(surface, snapshot):
    assert surface["server_name"] == snapshot["server_name"] == "Ogham"
    assert surface["capabilities"] == snapshot["capabilities"]


@pytest.mark.parametrize(
    "index", range(len(_CALLS)), ids=[f"{n}-{i}" for i, (n, _) in enumerate(_CALLS)]
)
def test_call_results_match_the_snapshot(surface, snapshot, index):
    assert surface["calls"][index] == snapshot["calls"][index]


def test_error_calls_are_errors_and_successes_are_not(surface):
    errors = {"export_profile", "no_such_tool"}
    for i, call in enumerate(surface["calls"]):
        expect_error = call["tool"] in errors or (
            call["tool"] == "store_memory" and _CALLS[i][1]["content"] == 123
        )
        assert call["result"]["is_error"] is expect_error, call["tool"]


def test_health_route_is_served_over_http(monkeypatch):
    import httpx

    import ogham.health

    monkeypatch.setattr(
        ogham.health, "full_health_check", lambda: {"database": {"connected": True}}
    )
    import ogham.app

    monkeypatch.setitem(ogham.app._health_cache, "result", None)
    monkeypatch.setitem(ogham.app._health_cache, "expires", 0.0)
    app = _server().http_app()

    async def get():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            return await c.get("/health")

    response = asyncio.run(get())
    assert response.status_code == 200
    assert response.json() == {"database": {"connected": True}}


# ── Over stdio, in a subprocess ─────────────────────────────────────────────


def _env() -> dict[str, str]:
    # The autouse fixture has already pointed the backend at a fake Supabase;
    # listing and negotiating never touch it.
    return {k: v for k, v in os.environ.items()}


def test_stdio_negotiates_and_lists_the_same_tools(surface):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    async def run():
        transport = StdioTransport(command=sys.executable, args=["-c", _SERVE, "stdio"], env=_env())
        async with Client(transport) as client:
            tools = await client.list_tools()
            return _negotiated(client)[0], sorted(t.name for t in tools)

    version, names = asyncio.run(run())
    assert version == EXPECTED_PROTOCOL
    assert names == sorted(surface["tools"])


def _raw_initialize(proc: subprocess.Popen, version: str) -> dict[str, Any]:
    assert proc.stdin and proc.stdout
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "raw", "version": "0"},
        },
    }
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 0.5)
        if ready:
            line = proc.stdout.readline()
            if not line:
                break
            message = json.loads(line)
            if message.get("id") == 1:
                return message
    raise AssertionError(f"no initialize response for {version}")


@pytest.mark.parametrize("version", LEGACY_PROTOCOLS)
def test_stdio_answers_an_older_client_in_its_own_version(version):
    proc = subprocess.Popen(
        [sys.executable, "-c", _SERVE, "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=_env(),
    )
    try:
        response = _raw_initialize(proc, version)
    finally:
        proc.kill()
        proc.wait(timeout=10)
    assert "error" not in response, response
    assert response["result"]["protocolVersion"] == version


# ── Over streamable-http, in a subprocess ───────────────────────────────────


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_streamable_http_negotiates_and_lists_the_same_tools(surface):
    from fastmcp import Client

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-c", _SERVE, "http", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_env(),
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        else:
            raise AssertionError("HTTP server did not start")

        async def run():
            async with Client(f"http://127.0.0.1:{port}/mcp") as client:
                tools = await client.list_tools()
                return _negotiated(client)[0], sorted(t.name for t in tools)

        version, names = asyncio.run(run())
    finally:
        proc.kill()
        proc.wait(timeout=10)
    assert version == EXPECTED_PROTOCOL
    assert names == sorted(surface["tools"])
