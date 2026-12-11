"""Synthetic signals to study the binning choices of pylibs-stats.

The public API is small. Everything else is internal.
"""

from __future__ import annotations

from importlib import metadata

from .reference import compute_reference
from .shapes import SHAPES, Draw, generate
from .studies import evaluate_range, load_config, run

try:
    __version__ = metadata.version("pylibs-stats-binning-study")
except metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"


def references(config: dict, shape: str) -> dict:
    """True mode, antimode, P1 and P99 of one shape of `config`.

    The antimode is None for a shape with one mode. The values come from the
    closed form where it exists and from one large seeded draw otherwise.
    """
    ref = compute_reference(config, shape)
    return {
        "mode": ref["mode"],
        "antimode": ref.get("antimode"),
        "p1": ref["p1"],
        "p99": ref["p99"],
    }


__all__ = [
    "SHAPES",
    "Draw",
    "evaluate_range",
    "generate",
    "load_config",
    "references",
    "run",
]
