"""Explicit supersede on store (TBU-305).

A caller that knows a new memory replaces an old one passes
``supersedes=[old_id]``. The store writes a ``contradicts`` edge new -> old
with ``created_by='caller'`` and ``reason='explicit_supersede'``; retrieval
already demotes the older end of any contradicts edge (TBU-207), so nothing
on the read side changes.

Invalid ids reject the whole store before anything is embedded or written:
a half-applied supersede (memory stored, link missing) would leave the old
memory ranking as if it were current, with no signal that it is not.
"""

from contextlib import ExitStack
from unittest.mock import patch

import pytest

FAKE_EMBEDDING = [0.1] * 1024
OLD_A = "11111111-1111-4111-8111-111111111111"
OLD_B = "22222222-2222-4222-8222-222222222222"
NEW_ID = "33333333-3333-4333-8333-333333333333"


@pytest.fixture(autouse=True)
def mock_settings(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "fake-key")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("DEFAULT_PROFILE", "default")

    from ogham.config import settings

    settings._reset()
    yield
    settings._reset()


def _store_patches(stack: ExitStack, *, existing_ids=(OLD_A, OLD_B), similar=None):
    """Patch the store pipeline; return the mocks a test asserts on."""
    rows = {i: {"id": i, "profile": "default"} for i in existing_ids}
    mocks = {}
    mocks["embed"] = stack.enter_context(
        patch("ogham.service.generate_embedding", return_value=FAKE_EMBEDDING)
    )
    stack.enter_context(patch("ogham.service.hybrid_search_memories", return_value=similar or []))
    stack.enter_context(patch("ogham.service.db_get_profile_ttl", return_value=None))
    mocks["store"] = stack.enter_context(
        patch(
            "ogham.service.db_store",
            return_value={"id": NEW_ID, "created_at": "2026-12-04T00:00:00Z"},
        )
    )
    stack.enter_context(patch("ogham.service.db_auto_link", return_value=0))
    mocks["rel"] = stack.enter_context(patch("ogham.service.create_relationship"))
    mocks["audit"] = stack.enter_context(patch("ogham.service.emit_audit_event"))
    mocks["lookup"] = stack.enter_context(
        patch(
            "ogham.service.db_get_memory_by_id",
            side_effect=lambda mid, profile: rows.get(mid) if profile == "default" else None,
        )
    )
    stack.enter_context(patch("ogham.service.extract_dates", return_value=[]))
    stack.enter_context(patch("ogham.service.extract_entities", return_value=[]))
    stack.enter_context(patch("ogham.service.extract_recurrence", return_value=[]))
    stack.enter_context(patch("ogham.service.compute_importance", return_value=0.5))
    stack.enter_context(patch("ogham.hooks._mask_secrets", side_effect=lambda t: t))
    return mocks


def _contradicts_calls(rel_mock):
    return [c.kwargs for c in rel_mock.call_args_list if c.kwargs["relationship"] == "contradicts"]


def test_supersedes_writes_caller_contradicts_edge():
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        response = store_memory_enriched(
            content="Deploys go through the GitHub OIDC workflow now",
            profile="default",
            supersedes=[OLD_A],
        )

    edges = _contradicts_calls(m["rel"])
    assert len(edges) == 1
    edge = edges[0]
    assert edge["source_id"] == NEW_ID
    assert edge["target_id"] == OLD_A
    assert edge["created_by"] == "caller"
    assert edge["metadata"]["reason"] == "explicit_supersede"
    assert response["supersedes"] == [OLD_A]
    assert "supersede_failed" not in response


def test_supersedes_many_and_duplicates_collapse():
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        response = store_memory_enriched(
            content="the replacement note",
            profile="default",
            supersedes=[OLD_A, OLD_B, OLD_A.upper()],
        )

    targets = [e["target_id"] for e in _contradicts_calls(m["rel"])]
    assert targets == [OLD_A, OLD_B]
    assert response["supersedes"] == [OLD_A, OLD_B]


def test_unknown_id_rejects_before_embedding_or_store():
    from ogham.service import store_memory_enriched

    missing = "44444444-4444-4444-8444-444444444444"
    with ExitStack() as stack:
        m = _store_patches(stack)
        with pytest.raises(ValueError, match=missing):
            store_memory_enriched(
                content="the replacement note", profile="default", supersedes=[OLD_A, missing]
            )

    m["embed"].assert_not_called()
    m["store"].assert_not_called()
    m["rel"].assert_not_called()


def test_id_in_another_profile_is_rejected():
    """A memory in a different profile is not visible here, so it cannot be superseded."""
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        with pytest.raises(ValueError, match=OLD_A):
            store_memory_enriched(
                content="the replacement note", profile="other", supersedes=[OLD_A]
            )

    m["store"].assert_not_called()


def test_malformed_id_rejected_without_a_lookup():
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        with pytest.raises(ValueError, match="not-a-uuid"):
            store_memory_enriched(
                content="the replacement note", profile="default", supersedes=["not-a-uuid"]
            )

    m["lookup"].assert_not_called()
    m["store"].assert_not_called()


def test_edge_failure_after_store_is_reported_not_raised():
    """The memory is already stored; raising would invite a retry that stores it twice."""
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        m["rel"].side_effect = RuntimeError("db down")
        response = store_memory_enriched(
            content="the replacement note", profile="default", supersedes=[OLD_A]
        )

    assert response["status"] == "stored"
    assert response["supersedes"] == []
    assert response["supersede_failed"] == [{"id": OLD_A, "error": "db down"}]


def test_auto_polarity_edge_skipped_for_an_explicitly_superseded_target():
    """One edge per pair: the caller's declaration wins over the heuristic."""
    from ogham.service import store_memory_enriched

    similar = [{"id": OLD_A, "content": "We deploy on Railway", "similarity": 0.9}]
    with ExitStack() as stack:
        m = _store_patches(stack, similar=similar)
        store_memory_enriched(
            content="We no longer deploy on Railway",
            profile="default",
            supersedes=[OLD_A],
        )

    edges = _contradicts_calls(m["rel"])
    assert len(edges) == 1
    assert edges[0]["metadata"]["reason"] == "explicit_supersede"


def test_no_supersedes_writes_no_caller_edge():
    """Break-the-fix baseline: without the argument nothing new is written."""
    from ogham.service import store_memory_enriched

    with ExitStack() as stack:
        m = _store_patches(stack)
        response = store_memory_enriched(content="the replacement note", profile="default")

    assert _contradicts_calls(m["rel"]) == []
    assert "supersedes" not in response
    m["lookup"].assert_not_called()


def test_mcp_tool_passes_supersedes_through():
    from ogham.tools import memory as tools

    with (
        patch("ogham.tools.memory.get_active_profile", return_value="default"),
        patch("ogham.service.store_memory_enriched", return_value={"id": NEW_ID}) as enriched,
        patch("ogham.recompute_executor.enqueue_for_tags"),
    ):
        tools.store_memory(content="the replacement note", supersedes=[OLD_A])

    assert enriched.call_args.kwargs["supersedes"] == [OLD_A]


def test_cli_store_splits_supersedes_and_exits_1_on_bad_id():
    from typer.testing import CliRunner

    from ogham.cli import app

    runner = CliRunner()
    with patch("ogham.service.store_memory_enriched", return_value={"id": NEW_ID}) as enriched:
        ok = runner.invoke(
            app, ["store", "the replacement note", "--supersedes", f"{OLD_A}, {OLD_B}", "--json"]
        )
    assert ok.exit_code == 0, ok.output
    assert enriched.call_args.kwargs["supersedes"] == [OLD_A, OLD_B]

    with patch(
        "ogham.service.store_memory_enriched", side_effect=ValueError("supersedes: no memory")
    ):
        bad = runner.invoke(app, ["store", "the replacement note", "--supersedes", OLD_A, "--json"])
    assert bad.exit_code == 1
    assert '"status": "error"' in bad.output


@pytest.mark.postgres_integration
@pytest.mark.parametrize("declare", [True, False], ids=["declared", "baseline"])
def test_search_demotes_the_superseded_memory(pg_test_profile, pg_client, declare):
    """Acceptance (TBU-305): store A, store B superseding A, search marks A.

    The baseline leg is the break-the-fix control: the same two memories
    without the declaration leave A unmarked, so the mark comes from the edge.
    Embeddings are a fixed non-zero vector, so no provider is needed and both
    memories match the query equally.
    """
    import uuid

    from ogham.service import search_memories_enriched, store_memory_enriched

    vec = [0.05] * 512
    old_id = str(uuid.uuid4())
    pg_client.execute(
        "INSERT INTO memories(id, content, embedding, profile, source, created_at) "
        "VALUES (%(id)s::uuid, %(c)s, %(e)s::vector, %(p)s, 'test', now() - interval '1 day')",
        {
            "id": old_id,
            "c": "Release builds publish from the laptop with a PyPI token",
            "e": "[" + ",".join(str(v) for v in vec) + "]",
            "p": pg_test_profile,
        },
    )

    stored = store_memory_enriched(
        content="Release builds publish from the GitHub OIDC workflow",
        profile=pg_test_profile,
        source="test",
        auto_link=False,
        embedding=vec,
        supersedes=[old_id] if declare else None,
    )
    new_id = str(stored["id"])

    results = search_memories_enriched(
        query="how are release builds published",
        profile=pg_test_profile,
        embedding=vec,
    )
    by_id = {str(r["id"]): r for r in results}
    assert {old_id, new_id} <= set(by_id), list(by_id)

    if declare:
        assert stored["supersedes"] == [old_id]
        assert by_id[old_id].get("superseded_by") == new_id
        assert [str(r["id"]) for r in results].index(new_id) < [
            str(r["id"]) for r in results
        ].index(old_id)
    else:
        assert "superseded_by" not in by_id[old_id]
