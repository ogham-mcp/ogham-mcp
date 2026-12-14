"""A missing package extra must say so at startup, not blame the .env (TBU-339).

Under a bare `uvx ogham-mcp`, DATABASE_BACKEND=postgres fails on `import psycopg`.
The server used to log "Check your database configuration in .env", sending the
user to the one file that was right.
"""

import logging
from unittest.mock import patch

import pytest


def _run_validate(db_result, caplog):
    from ogham.server import validate_startup

    with (
        patch("ogham.server.check_supabase", return_value=db_result),
        caplog.at_level(logging.ERROR, logger="ogham.server"),
        pytest.raises(SystemExit),
    ):
        validate_startup()
    return caplog.text


def test_missing_psycopg_names_the_postgres_extra(caplog):
    text = _run_validate({"connected": False, "error": "No module named 'psycopg'"}, caplog)
    assert "ogham-mcp[postgres]" in text
    assert "uvx --from" in text
    assert "Check your database configuration" not in text


def test_a_real_connection_error_still_points_at_the_config(caplog):
    text = _run_validate({"connected": False, "error": "connection refused"}, caplog)
    assert "Check your database configuration" in text
    assert "ogham-mcp[postgres]" not in text
