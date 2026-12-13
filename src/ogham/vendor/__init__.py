"""Third-party browser libraries shipped inside the package, unmodified.

Only vendored files live here, so that any page can use them without importing
another feature's module. Today that is force-graph 1.52.1 (MIT, licence in
``force-graph.LICENSE.txt``), used by the dashboard graph and the OKF viewer.
Nothing here imports the rest of Ogham.
"""

from __future__ import annotations

from importlib.resources import files

_NAMES = frozenset({"force-graph.min.js"})


def load(name: str) -> str:
    """Text of a vendored file."""
    if name not in _NAMES:
        raise FileNotFoundError(f"Unknown vendored file: {name}")
    return (files("ogham.vendor") / name).read_text(encoding="utf-8")
