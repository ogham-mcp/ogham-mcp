"""`uvx ogham-mcp` must start the server.

uvx runs the executable named after the package unless told otherwise, and
the init wizard's default (uvx) mode writes `"command": "uvx", "args":
["ogham-mcp"]` into the client's MCP config. The README and the docs say the
same. The `ogham-mcp` script was dropped from [project.scripts] in March as an
unmentioned side effect of an unrelated commit, and from v0.8.2 that config
could not start: uv refused with "An executable named `ogham-mcp` is not
provided by package `ogham-mcp`".

These tests read the installed distribution's entry points, which are what uv
resolves against, not pyproject.toml.
"""

from importlib.metadata import distribution

from ogham.init_wizard import _build_mcp_entry


def _console_scripts() -> dict[str, str]:
    return {
        ep.name: ep.value
        for ep in distribution("ogham-mcp").entry_points
        if ep.group == "console_scripts"
    }


def test_package_provides_an_executable_named_after_itself():
    assert "ogham-mcp" in _console_scripts()


def test_ogham_mcp_runs_the_cli_whose_bare_invocation_serves():
    # The CLI's callback starts the server when no subcommand is given, so the
    # bare `uvx ogham-mcp` the wizard writes is a server; `uvx ogham-mcp hooks
    # ...` in the docs is the CLI.
    assert _console_scripts()["ogham-mcp"] == "ogham.cli:main"


def test_wizard_uvx_config_names_an_executable_the_package_provides():
    entry = _build_mcp_entry({}, "uvx")
    assert entry["command"] == "uvx"
    # The executable is always the last argument; `--from <spec>` may precede it.
    assert entry["args"][-1] in _console_scripts()


# --- extras (TBU-339) ---------------------------------------------------------
#
# uvx installs a package's core dependencies only. psycopg (postgres backend)
# and google-genai / mistralai / voyageai / onnxruntime (embedding providers)
# are extras, so a bare `uvx ogham-mcp` with DATABASE_BACKEND=postgres died at
# startup with "No module named 'psycopg'" and the MCP client reported only a
# closed connection. Found 2026-12-14 wiring Ogham into Hermes Agent. TBU-326
# fixed the executable; this is what that executable can import.


def _extras_in(entry: dict) -> set[str]:
    args = entry["args"]
    if "--from" not in args:
        return set()
    spec = args[args.index("--from") + 1]
    assert spec.startswith("ogham-mcp[") and spec.endswith("]"), spec
    return set(spec[len("ogham-mcp[") : -1].split(","))


def _declared_extras() -> set[str]:
    return set(distribution("ogham-mcp").metadata.get_all("Provides-Extra") or [])


def test_core_only_choice_keeps_the_bare_form():
    # Supabase + Ollama/OpenAI need nothing beyond core: keep the short form.
    for provider in ("ollama", "openai"):
        env = {"DATABASE_BACKEND": "supabase", "EMBEDDING_PROVIDER": provider}
        assert _build_mcp_entry(env, "uvx")["args"] == ["ogham-mcp"]


def test_postgres_backend_pulls_the_postgres_extra():
    env = {"DATABASE_BACKEND": "postgres", "EMBEDDING_PROVIDER": "ollama"}
    entry = _build_mcp_entry(env, "uvx")
    assert entry["args"] == ["--from", "ogham-mcp[postgres]", "ogham-mcp"]


def test_each_non_core_embedder_pulls_its_extra():
    for provider in ("gemini", "mistral", "voyage", "onnx"):
        env = {"DATABASE_BACKEND": "supabase", "EMBEDDING_PROVIDER": provider}
        assert _extras_in(_build_mcp_entry(env, "uvx")) == {provider}


def test_backend_and_embedder_extras_combine():
    env = {"DATABASE_BACKEND": "postgres", "EMBEDDING_PROVIDER": "gemini"}
    assert _extras_in(_build_mcp_entry(env, "uvx")) == {"postgres", "gemini"}


def test_rerank_pulls_the_rerank_extra():
    env = {"DATABASE_BACKEND": "supabase", "RERANK_ENABLED": "true"}
    assert _extras_in(_build_mcp_entry(env, "uvx")) == {"rerank"}


def test_every_extra_the_wizard_can_name_is_declared_by_the_package():
    # A typo here would make uv warn and install nothing, the original failure.
    env = {
        "DATABASE_BACKEND": "postgres",
        "EMBEDDING_PROVIDER": "gemini",
        "RERANK_ENABLED": "true",
    }
    named = _extras_in(_build_mcp_entry(env, "uvx"))
    for provider in ("mistral", "voyage", "onnx"):
        named |= _extras_in(_build_mcp_entry({"EMBEDDING_PROVIDER": provider}, "uvx"))
    assert named <= _declared_extras(), named - _declared_extras()
