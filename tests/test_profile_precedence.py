"""Active-profile precedence (TBU-341).

An explicit ``switch_profile`` in the session wins over everything. It used to
rank below OGHAM_PROFILE and the Go CLI's ``~/.ogham/active_profile`` file, so
on any machine with that file the tool answered ``{"status": "switched"}`` and
the profile did not change. Found 2026-12-14 wiring Hermes Agent to Ogham.

Order now: switch_profile > OGHAM_PROFILE > ~/.ogham/active_profile > DEFAULT_PROFILE.
"""

import pytest

import ogham.tools.memory as mem


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("OGHAM_PROFILE", raising=False)
    monkeypatch.setattr(mem, "_read_active_profile_sentinel", lambda: None)
    monkeypatch.setattr("ogham.config.settings.default_profile", "default")
    monkeypatch.setattr(mem, "_active_profile", None)


def _switch(name):
    fn = getattr(mem.switch_profile, "fn", mem.switch_profile)
    return fn(name)


def test_switch_beats_the_sentinel_file(monkeypatch):
    monkeypatch.setattr(mem, "_read_active_profile_sentinel", lambda: "work")
    assert mem.get_active_profile() == "work"
    result = _switch("hermes-test")
    assert result == {"status": "switched", "from": "work", "to": "hermes-test"}
    assert mem.get_active_profile() == "hermes-test"


def test_switch_beats_ogham_profile(monkeypatch):
    monkeypatch.setenv("OGHAM_PROFILE", "from-env")
    _switch("session")
    assert mem.get_active_profile() == "session"


def test_without_a_switch_env_beats_sentinel_beats_default(monkeypatch):
    assert mem.get_active_profile() == "default"
    monkeypatch.setattr(mem, "_read_active_profile_sentinel", lambda: "work")
    assert mem.get_active_profile() == "work"
    monkeypatch.setenv("OGHAM_PROFILE", "from-env")
    assert mem.get_active_profile() == "from-env"


def test_switch_reports_what_actually_became_active(monkeypatch):
    monkeypatch.setattr(mem, "_read_active_profile_sentinel", lambda: "work")
    result = _switch("personal")
    assert result["to"] == mem.get_active_profile()
