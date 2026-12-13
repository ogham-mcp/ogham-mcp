"""Read every row of a PostgREST select, not just the first page (TBU-332).

PostgREST caps each response at the project's max-rows setting and drops
the rest without an error, so a select that calls ``.execute()`` once is
silently truncated past that cap.

``select_all`` pages with ``.range()`` and advances by the number of rows
that actually came back, stopping on an empty page. It does not stop on a
short page: a project can set max-rows below ``PAGE_SIZE``, and then every
page is short. The cost is one extra request at the end.

Offset paging needs a total order, so the query the caller builds must
``.order()`` on a unique key. Rows written while the read runs can be
skipped or repeated; these reads feed exports and the dashboard, where a
snapshot of one moment is not required.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PAGE_SIZE = 1000

# Ids per ``.in_()`` request. The filter travels in the URL, so a long id
# list makes a long URL; chunking keeps each request small.
IN_CHUNK = 200


def select_all(build: Callable[[], Any], page_size: int = PAGE_SIZE) -> list[Any]:
    """All rows of the query ``build()`` returns, in its order.

    ``build`` must return a fresh, ordered query builder each time it is
    called; one builder cannot be reused across pages.
    """
    rows: list[Any] = []
    start = 0
    while True:
        data = build().range(start, start + page_size - 1).execute().data
        if data is None:
            break
        if not isinstance(data, list):
            raise TypeError(f"Expected PostgREST list response, got {type(data).__name__}")
        if not data:
            break
        rows.extend(data)
        start += len(data)
    return rows


def chunks(values: list[Any], size: int = IN_CHUNK) -> list[list[Any]]:
    """``values`` split into lists of at most ``size``, in order."""
    return [values[i : i + size] for i in range(0, len(values), size)]
