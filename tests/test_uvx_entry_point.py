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
    assert entry["args"][0] in _console_scripts()
