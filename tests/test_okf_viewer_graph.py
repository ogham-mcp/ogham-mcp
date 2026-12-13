from ogham.okf.viewer.concepts import ViewerConcept
from ogham.okf.viewer.graph import build_graph


def _concept(cid: str, **kw) -> ViewerConcept:
    return ViewerConcept(
        id=cid,
        type=kw.get("type", "Memory"),
        title=kw.get("title", cid),
        tags=kw.get("tags", []),
        body=kw.get("body", ""),
        links_to=kw.get("links_to", []),
    )


def test_nodes_use_palette_color() -> None:
    graph = build_graph([_concept("a", type="Decision"), _concept("b", type="Unknown Type")])
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["a"]["color"] == "#D4A843"
    assert by_id["b"]["color"] == "#94a3b8"


def test_node_size_grows_with_body_capped_at_90() -> None:
    short = _concept("s", body="x" * 100)  # 30 + 0 = 30
    medium = _concept("m", body="x" * 4000)  # 30 + 20 = 50
    huge = _concept("h", body="x" * 50000)  # 30 + capped 60 = 90
    graph = build_graph([short, medium, huge])
    assert {n["id"]: n["size"] for n in graph["nodes"]} == {"s": 30, "m": 50, "h": 90}


def test_links_only_between_existing_nodes() -> None:
    graph = build_graph([_concept("a", links_to=["b", "ghost"]), _concept("b")])
    assert graph["links"] == [{"source": "a", "target": "b"}]


def test_links_deduplicate_the_same_target_and_skip_self_links() -> None:
    graph = build_graph([_concept("a", links_to=["b", "b", "a"]), _concept("b")])
    assert graph["links"] == [{"source": "a", "target": "b"}]


def test_tags_passed_through() -> None:
    graph = build_graph([_concept("a", tags=["project:demo", "type:decision"])])
    assert graph["nodes"][0]["tags"] == ["project:demo", "type:decision"]


def test_body_is_carried_so_the_panel_can_show_it() -> None:
    graph = build_graph([_concept("a", body="The decision and why.")])
    assert graph["nodes"][0]["body"] == "The decision and why."
