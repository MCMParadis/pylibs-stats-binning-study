"""Every pylibs-stats import of the package, in one place.

The public façade `pylibs_stats.core.api` is used where it offers what is
needed: `compute_distribution` and `list_bin_range_methods`. The other names
come from a library module because the façade does not expose them. Each
import says why. No library code is copied here.
"""

from __future__ import annotations

import json
from importlib import metadata

import numpy as np
import pylibs_stats
from pylibs_stats.core import api

# The expression evaluator, used by a test of the +1 shift of the ratio shapes.
from pylibs_stats.core.features import expression as expression_module

# The registered range specs, the raw quantile skewness and medcouple, and the
# step that narrows a fence to the data. The façade gives none of them.
from pylibs_stats.core.pipeline.bin_range import (
    BinRangeSpec,
    get_bin_range_spec,
    medcouple,
    quantile_skewness,
    resolve_bin_range,
)

# The façade returns the metrics only and always fits a Gaussian. These are the
# functions it calls, and they also return the counts and the bin edges.
from pylibs_stats.core.pipeline.distributions import (
    compute_distribution_1d,
    compute_distribution_2d,
)

# The metric specs with their depends_on_bins and depends_on_range flags.
from pylibs_stats.core.pipeline.metrics import METRIC_SPECS

# The library provenance record for environment.json.
from pylibs_stats.core.provenance import environment_record

__all__ = [
    "BinRangeSpec",
    "METRIC_SPECS",
    "api",
    "bounds",
    "compute_distribution_1d",
    "compute_distribution_2d",
    "environment_record",
    "expression_module",
    "get_bin_range_spec",
    "medcouple",
    "quantile_skewness",
    "range_methods",
    "resolve_bin_range",
    "source_commit",
    "version",
]


def version() -> str:
    """Installed pylibs-stats version."""
    return pylibs_stats.__version__


def source_commit() -> str | None:
    """Commit pylibs-stats was installed from, when it came from a git URL."""
    try:
        text = metadata.distribution("pylibs-stats").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id")


def range_methods() -> list[dict]:
    """Every registered range method as a plain dict, from the façade."""
    return [m.model_dump() for m in api.list_bin_range_methods()]


def bounds(values: np.ndarray, method: str) -> tuple[float, float]:
    """The [l, u] range the library bins `values` over under `method`."""
    finite = values[np.isfinite(values)]
    return resolve_bin_range(finite, get_bin_range_spec(method))
