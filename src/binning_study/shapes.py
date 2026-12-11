"""Synthetic shapes and their seeded draws.

Each (shape, K, replicate) case draws from
`default_rng(SeedSequence([base_seed, shape_id, K, replicate]))`. The shape id
is a hash of the shape name. Adding a shape or a size never changes the draws
of an existing case.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

SHAPES = (
    "normal",
    "logn_low",
    "logn_mid",
    "logn_high",
    "left_mid",
    "left_high",
    "bimodal",
    "low_counts",
    "ratio_blowup",
    "ratio_bounded",
)

KINDS = ("normal", "lognormal", "mirrored_lognormal", "lognormal_mixture", "poisson", "ratio")

# Replicate slot of the one large reference draw of each shape.
REFERENCE_TAG = 2**31 - 1


def shape_id(name: str) -> int:
    """Stable 32 bit id of a shape name: the first 4 bytes of its SHA-256."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")


def rng_for(base_seed: int, shape: str, K: int, replicate: int) -> np.random.Generator:
    """Generator of one case, seeded from its content and not from its loop position."""
    return np.random.default_rng(np.random.SeedSequence([base_seed, shape_id(shape), K, replicate]))


@dataclass
class Draw:
    """One synthetic signal.

    `values` is the 1D signal. For a ratio shape, `numerator` and
    `denominator` hold the two raw terms the library bins in 2D, and `values`
    is their ratio as the library computes it. `num_expr` and `den_expr` are
    the matching library expressions.
    """

    values: np.ndarray
    numerator: np.ndarray | None = None
    denominator: np.ndarray | None = None
    num_expr: str | None = None
    den_expr: str | None = None

    @property
    def is_ratio(self) -> bool:
        return self.numerator is not None


def _redraw_negative(rng, sampler, K: int) -> np.ndarray:
    """Draw K values and redraw the rare negative ones, so that all are non-negative."""
    x = sampler(K)
    bad = x < 0
    while bad.any():
        x[bad] = sampler(int(bad.sum()))
        bad = x < 0
    return x


def _correlated_lognormal_pair(rng, K: int, median: float, log_sd: float, rho: float):
    z1 = rng.standard_normal(K)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(K)
    return median * np.exp(log_sd * z1), median * np.exp(log_sd * z2)


def mirror_constant(params: dict) -> float:
    """Constant c of a mirrored lognormal. The draw is c minus a lognormal value."""
    return params["median"] * float(np.exp(params["log_sd"] * params["c_z"]))


def generate_from(params: dict, rng: np.random.Generator, K: int) -> Draw:
    """Draw K values of the shape described by `params` with `rng`."""
    kind = params["kind"]
    if kind == "normal":
        values = _redraw_negative(rng, lambda n: rng.normal(params["mean"], params["sd"], n), K)
        return Draw(values)
    if kind == "lognormal":
        return Draw(params["median"] * np.exp(params["log_sd"] * rng.standard_normal(K)))
    if kind == "mirrored_lognormal":
        c = mirror_constant(params)

        def sampler(n):
            return c - params["median"] * np.exp(params["log_sd"] * rng.standard_normal(n))

        return Draw(_redraw_negative(rng, sampler, K))
    if kind == "lognormal_mixture":
        first = rng.random(K) < params["weights"][0]
        medians = np.where(first, params["medians"][0], params["medians"][1])
        return Draw(medians * np.exp(params["log_sd"] * rng.standard_normal(K)))
    if kind == "poisson":
        return Draw(rng.poisson(params["mean"], K).astype(np.float64))
    if kind == "ratio":
        a, b = _correlated_lognormal_pair(rng, K, params["median"], params["log_sd"], params["rho"])
        n_blow = int(round(params["blowup_fraction"] * K))
        if n_blow:
            # Near zero denominators: replace a random share of b with U(0, 1) values.
            idx = rng.choice(K, size=n_blow, replace=False)
            b[idx] = rng.uniform(0.0, 1.0, n_blow)
        if params["form"] == "plain":
            # The library evaluates "A1/B1" as (a + 1) / (b + 1).
            return Draw((a + 1) / (b + 1), a, b, "A1", "B1")
        if params["form"] == "bounded":
            # The library evaluates "A1/(A1+B1)" as (a + 1) / ((a + b) + 1).
            s = a + b
            return Draw((a + 1) / (s + 1), a, s, "A1", "(A1+B1)")
    raise ValueError(f"unknown shape kind {kind!r}")


def generate(config: dict, shape: str, K: int, replicate: int) -> Draw:
    """Draw of one case (shape, K, replicate) under `config`."""
    rng = rng_for(config["base_seed"], shape, K, replicate)
    return generate_from(config["shapes"][shape], rng, K)


def reference_draw(config: dict, shape: str) -> Draw:
    """The one large draw used for the reference quantities of a shape."""
    n = int(config["reference_draw_size"])
    rng = rng_for(config["base_seed"], shape, n, REFERENCE_TAG)
    return generate_from(config["shapes"][shape], rng, n)
