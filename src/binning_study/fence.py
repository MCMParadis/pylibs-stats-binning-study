"""The skewness adaptive fence with free coefficients.

The library registers one coefficient pair only. The coefficient sweep needs
the formula with any pair. With the quantile skewness sk, IQR = Q3 - Q1 and a
whisker of 1.5:

    sk >= 0:  l = Q1 - 1.5 exp(-a sk) IQR,  u = Q3 + 1.5 exp(b sk) IQR
    sk <  0:  l = Q1 - 1.5 exp(-b sk) IQR,  u = Q3 + 1.5 exp(a sk) IQR

The coefficient a shortens the fence on the short side and b lengthens it on
the long side. The pair (4, 3) gives the library skewness_adaptive method. The
library step that narrows the fence to the data is reused through
`resolve_bin_range`.
"""

from __future__ import annotations

import math

import numpy as np

from .library import BinRangeSpec, quantile_skewness, resolve_bin_range

WHISKER = 1.5


def raw_fence(
    values: np.ndarray, a: float, b: float, sk: float | None = None
) -> tuple[float, float]:
    """Fence with coefficients (a, b), before it is narrowed to the data."""
    if sk is None:
        sk = quantile_skewness(values)
    q1, q3 = np.percentile(values, [25.0, 75.0])
    iqr = q3 - q1
    if sk >= 0:
        return (
            float(q1 - WHISKER * math.exp(-a * sk) * iqr),
            float(q3 + WHISKER * math.exp(b * sk) * iqr),
        )
    return (
        float(q1 - WHISKER * math.exp(-b * sk) * iqr),
        float(q3 + WHISKER * math.exp(a * sk) * iqr),
    )


def fence_bounds(values: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """Fence with coefficients (a, b), narrowed to the data like the library does."""
    finite = values[np.isfinite(values)]
    spec = BinRangeSpec(
        name=f"fence_{a}_{b}",
        version=0,
        params={"a": a, "b": b},
        func=lambda v: raw_fence(v, a, b),
    )
    return resolve_bin_range(finite, spec)
