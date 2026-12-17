"""Public issues #101, #102, #103 (TBU-336), reported by @rahul05ranjan.

#101  `ogham use` wrote DEFAULT_PROFILE to ~/.ogham/.env, which nothing reads.
      It now writes ~/.ogham/active_profile, the file the MCP server and the Go
      CLI already read, and every CLI command resolves its default profile the
      same way the server does.
#102  `ogham init` saved a project .env at the umask default (0644) with keys
      inside. Both save paths now produce 0600.
#103  The HTTP health endpoint bound 0.0.0.0 and served raw exception strings.
      It now binds HEALTH_HOST (default: OGHAM_HOST, which defaults to
      127.0.0.1) and serves only status fields.
"""

import asyncio
import json
import os
import stat
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import ogham.tools.memory as mem

runner = CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OGHAM_PROFILE", raising=False)
    monkeypatch.setattr(mem, "_active_profile", None)
    monkeypatch.setattr("ogham.config.settings.default_profile", "default")
    return tmp_path


# --- #101 -------------------------------------------------------------------


def test_use_writes_the_file_the_server_reads(home):
    from ogham.cli import app

    result = runner.invoke(app, ["use", "second-profile"])

    assert result.exit_code == 0, result.output
    assert (home / ".ogham" / "active_profile").read_text().strip() == "second-profile"
    assert not (home / ".ogham" / ".env").exists()
    assert mem.get_active_profile() == "second-profile"


def test_cli_commands_follow_use(home):
    """The reporter's repro: `ogham use x` then `ogham stats` still showed 'default'."""
    from ogham.cli import app

    runner.invoke(app, ["use", "second-profile"])
    with patch("ogham.database.get_memory_stats") as stats:
        stats.return_value = {"total": 0, "sources": {}, "top_tags": []}
        result = runner.invoke(app, ["stats"])

    assert result.exit_code == 0, result.output
    assert stats.call_args.kwargs["profile"] == "second-profile"


def test_ogham_profile_env_still_beats_use(home, monkeypatch):
    from ogham.cli import app

    runner.invoke(app, ["use", "second-profile"])
    monkeypatch.setenv("OGHAM_PROFILE", "from-env")

    assert mem.get_active_profile() == "from-env"


def test_use_rejects_an_empty_name(home):
    from ogham.cli import app

    result = runner.invoke(app, ["use", "   "])

    assert result.exit_code != 0
    assert not (home / ".ogham" / "active_profile").exists()


# --- #102 -------------------------------------------------------------------


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.mark.parametrize("choice", ["global", "project"])
def test_init_env_file_is_owner_only(home, tmp_path, monkeypatch, choice):
    from ogham import init_wizard

    workdir = tmp_path / "proj"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(init_wizard.Prompt, "ask", lambda *a, **k: choice)

    init_wizard._write_env_file({"SUPABASE_KEY": "secret"})

    path = home / ".ogham" / "config.env" if choice == "global" else workdir / ".env"
    assert path.read_text() == "SUPABASE_KEY=secret\n"
    assert _mode(path) == 0o600


def test_init_tightens_an_existing_world_readable_env(home, tmp_path, monkeypatch):
    from ogham import init_wizard

    workdir = tmp_path / "proj"
    workdir.mkdir()
    (workdir / ".env").write_text("OLD=1\n")
    os.chmod(workdir / ".env", 0o644)
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(init_wizard.Prompt, "ask", lambda *a, **k: "project")

    init_wizard._write_env_file({"SUPABASE_KEY": "secret"})

    assert _mode(workdir / ".env") == 0o600


# --- #103 -------------------------------------------------------------------

_LEAKY = {
    "database": {
        "status": "error",
        "connected": False,
        "error": 'connection to server at "db.x.supabase.co" (10.1.2.3), port 5432 failed: '
        'FATAL: password authentication failed for user "ogham"',
        "hint": "Check DATABASE_URL",
    },
    "embedding": {
        "status": "error",
        "provider": "ollama",
        "url": "http://10.1.2.4:11434",
        "error": "refused",
    },
    "config": {"status": "warning", "issues": ["DATABASE_URL not set"]},
}


def test_health_body_carries_no_error_detail():
    from ogham.http_health import handle_health_request

    with patch("ogham.http_health.full_health_check", return_value=_LEAKY):
        status, body = asyncio.run(handle_health_request())

    assert status == 503
    for needle in ("supabase.co", "10.1.2.3", "10.1.2.4", 'ogham\\"', "password", "DATABASE_URL"):
        assert needle not in body, needle
    data = json.loads(body)
    assert data["database"] == {"status": "error", "connected": False}
    assert data["embedding"] == {"status": "error", "provider": "ollama"}
    assert data["config"] == {"status": "warning"}


def test_health_binds_loopback_by_default(monkeypatch):
    from ogham import http_health

    monkeypatch.setattr("ogham.config.settings.health_host", None)
    monkeypatch.setattr("ogham.config.settings.server_host", "127.0.0.1")
    assert http_health.health_bind_host() == "127.0.0.1"


def test_health_follows_ogham_host_then_health_host(monkeypatch):
    from ogham import http_health

    monkeypatch.setattr("ogham.config.settings.server_host", "0.0.0.0")
    monkeypatch.setattr("ogham.config.settings.health_host", None)
    assert http_health.health_bind_host() == "0.0.0.0"

    monkeypatch.setattr("ogham.config.settings.health_host", "10.0.0.5")
    assert http_health.health_bind_host() == "10.0.0.5"


def test_health_server_actually_listens_on_loopback(monkeypatch):
    from ogham import http_health

    monkeypatch.setattr("ogham.config.settings.health_host", None)
    monkeypatch.setattr("ogham.config.settings.server_host", "127.0.0.1")

    async def _go():
        server = await http_health.start_health_server(0)
        try:
            return server.sockets[0].getsockname()[0]
        finally:
            server.close()
            await server.wait_closed()

    assert asyncio.run(_go()) == "127.0.0.1"


def test_mcp_http_health_route_carries_no_error_detail(monkeypatch):
    """The MCP server's own /health route (HTTP transports) had the same leak."""
    from starlette.testclient import TestClient

    from ogham import app as app_mod

    monkeypatch.setitem(app_mod._health_cache, "result", None)
    monkeypatch.setitem(app_mod._health_cache, "expires", 0.0)
    with patch("ogham.health.full_health_check", return_value=_LEAKY):
        client = TestClient(app_mod.mcp.http_app())
        resp = client.get("/health")

    assert resp.status_code == 200
    for needle in ("supabase.co", "10.1.2.3", "10.1.2.4", "password", "DATABASE_URL"):
        assert needle not in resp.text, needle
    assert resp.json()["database"] == {"status": "error", "connected": False}
