"""True reference quantities of each shape.

The quantities are the mode, P1 and P99 and, for the two component mixture,
the antimode between its two modes. They come from the closed form where the
distribution is known. The ratio shapes have no closed form for P1 and P99, so
these come from one seeded large draw. The draw values are also stored next
to the closed form values as a check.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from scipy.ndimage import gaussian_filter1d

from .shapes import mirror_constant, reference_draw


def _mixture_pdf(x, p):
    w, m, s = p["weights"], p["medians"], p["log_sd"]
    return sum(wi * stats.lognorm.pdf(x, s, scale=mi) for wi, mi in zip(w, m, strict=True))


def _mixture_cdf(x, p):
    w, m, s = p["weights"], p["medians"], p["log_sd"]
    return sum(wi * stats.lognorm.cdf(x, s, scale=mi) for wi, mi in zip(w, m, strict=True))


def _mixture_ppf(q, p):
    lo, hi = 1e-6, p["medians"][1] * np.exp(10 * p["log_sd"])
    return optimize.brentq(lambda x: _mixture_cdf(x, p) - q, lo, hi, xtol=1e-10)


def closed_form(p: dict) -> dict | None:
    """Mode, P1 and P99 from the closed form, or None for a ratio shape."""
    kind = p["kind"]
    if kind == "normal":
        # The redraw of negative values cuts the normal at 0. For the built in
        # shape this sits 10 sd below the mean and has no visible effect.
        d = stats.norm(p["mean"], p["sd"])
        return {"mode": p["mean"], "p1": d.ppf(0.01), "p99": d.ppf(0.99)}
    if kind == "lognormal":
        m, s = p["median"], p["log_sd"]
        return {
            "mode": m * np.exp(-(s**2)),
            "p1": m * np.exp(s * stats.norm.ppf(0.01)),
            "p99": m * np.exp(s * stats.norm.ppf(0.99)),
        }
    if kind == "mirrored_lognormal":
        m, s, c = p["median"], p["log_sd"], mirror_constant(p)
        return {
            "mode": c - m * np.exp(-(s**2)),
            "p1": c - m * np.exp(s * stats.norm.ppf(0.99)),
            "p99": c - m * np.exp(s * stats.norm.ppf(0.01)),
        }
    if kind == "lognormal_mixture":
        s = p["log_sd"]
        # Start from the mode of the first component, median * exp(-sigma^2).
        # Then refine it on the full mixture density.
        guess = p["medians"][0] * np.exp(-(s**2))
        mode = optimize.minimize_scalar(
            lambda x: -_mixture_pdf(x, p),
            bounds=(0.8 * guess, 1.2 * guess),
            method="bounded",
            options={"xatol": 1e-6},
        ).x
        second = p["medians"][1] * np.exp(-(s**2))
        antimode = optimize.minimize_scalar(
            lambda x: _mixture_pdf(x, p),
            bounds=(mode, second),
            method="bounded",
            options={"xatol": 1e-6},
        ).x
        return {
            "mode": float(mode),
            "mode_component": float(guess),
            "second_mode": float(second),
            "antimode": float(antimode),
            "p1": _mixture_ppf(0.01, p),
            "p99": _mixture_ppf(0.99, p),
        }
    if kind == "poisson":
        lam = p["mean"]
        return {
            "mode": float(np.floor(lam)),
            "p1": float(stats.poisson.ppf(0.01, lam)),
            "p99": float(stats.poisson.ppf(0.99, lam)),
        }
    return None


def ratio_mode(p: dict) -> float:
    """Mode of a ratio shape, with the +1 shift neglected.

    The two terms are about 10^3, so the shift moves the ratio by about 10^-3
    of its spread. For the plain form, a / b is lognormal with median 1 and
    log sd s = log_sd sqrt(2 (1 - rho)). Its mode is exp(-s^2). The few near
    zero denominators sit far above and do not move it. For the bounded form,
    a / (a + b) is logit normal with location 0 and scale below sqrt(2). It is
    unimodal and symmetric about 0.5.
    """
    s = p["log_sd"] * np.sqrt(2.0 * (1.0 - p["rho"]))
    if p["form"] == "plain":
        return float(np.exp(-(s**2)))
    return 0.5


def mode_from_draw(x: np.ndarray, p1: float, p99: float) -> float:
    """Peak of a fine histogram of a large draw over [P1, P99].

    The histogram has 2000 bins and is smoothed by a Gaussian with an sd of 10 bins.
    """
    counts, edges = np.histogram(x, bins=2000, range=(p1, p99))
    smooth = gaussian_filter1d(counts.astype(float), 10)
    i = int(np.argmax(smooth))
    return float((edges[i] + edges[i + 1]) / 2)


def compute_reference(config: dict, shape: str) -> dict:
    """Reference quantities of one shape, with their source and the draw values."""
    p = config["shapes"][shape]
    x = reference_draw(config, shape).values
    p1, p99 = np.percentile(x, [1.0, 99.0])
    if p["kind"] == "poisson":
        empirical_mode = float(np.bincount(x.astype(int)).argmax())
    else:
        empirical_mode = mode_from_draw(x, p1, p99)
    empirical = {"mode": empirical_mode, "p1": float(p1), "p99": float(p99)}
    cf = closed_form(p)
    if cf is not None:
        ref, source = dict(cf), "closed form"
    else:
        ref = dict(empirical)
        ref["mode"] = ratio_mode(p)
        source = "mode: closed form with the +1 shift neglected; P1, P99: reference draw"
    ref["source"] = source
    ref["draw_mode"], ref["draw_p1"], ref["draw_p99"] = empirical_mode, float(p1), float(p99)
    ref["draw_size"] = int(x.size)
    if p["kind"] == "ratio" and p.get("blowup_fraction", 0.0) > 0:
        # Bulk: every value at or below the P99 of the draw.
        bulk = x[x <= np.percentile(x, 99.0)]
        ref["bulk_sd"] = float(np.std(bulk))
        ref["frac_above_8sd"] = float(np.mean(x > np.median(bulk) + 8 * np.std(bulk)))
    return {k: v if k in ("source", "draw_size") else float(v) for k, v in ref.items()}


def compute_references(config: dict) -> dict:
    """Reference quantities of every shape of `config`."""
    return {shape: compute_reference(config, shape) for shape in config["shapes"]}


def cache_key(config: dict) -> dict:
    """The config entries the reference quantities depend on."""
    return {
        "base_seed": config["base_seed"],
        "n": config["reference_draw_size"],
        "shapes": config["shapes"],
    }


def load_or_compute(config: dict, path: Path | None) -> dict:
    """Reference quantities of every shape, read from `path` when it matches the config."""
    if path is not None and path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == json.loads(json.dumps(cache_key(config))):
            return cached["references"]
    refs = compute_references(config)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": cache_key(config), "references": refs}, indent=2))
    return refs
