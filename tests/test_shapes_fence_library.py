"""Seeding, shapes, fence and library checks."""

import copy
import hashlib
import math

import numpy as np
import pytest
from scipy import stats

from binning_study import SHAPES, generate
from binning_study import library as lb
from binning_study.fence import fence_bounds, raw_fence
from binning_study.reference import closed_form, mode_from_draw
from binning_study.shapes import (
    _correlated_lognormal_pair,
    generate_from,
    mirror_constant,
    rng_for,
    shape_id,
)


def test_all_shapes_configured(cfg):
    assert sorted(cfg["shapes"]) == sorted(SHAPES)


def test_shape_id_is_sha256_prefix():
    assert shape_id("normal") == int.from_bytes(hashlib.sha256(b"normal").digest()[:4], "big")


def test_draws_do_not_depend_on_loop_position(cfg):
    """Adding a shape or a size must not change the existing draws."""
    before = {s: generate(cfg, s, 651, 3).values.copy() for s in cfg["shapes"]}
    bigger = copy.deepcopy(cfg)
    bigger["shapes"] = {
        "zz_new": {"kind": "lognormal", "median": 5.0, "log_sd": 2.0},
        **cfg["shapes"],
    }
    bigger["sizes"] = [123] + cfg["sizes"]
    for s, x in before.items():
        np.testing.assert_array_equal(generate(bigger, s, 651, 3).values, x)


def test_draws_are_reproducible_and_non_negative(cfg):
    for s in cfg["shapes"]:
        a, b = generate(cfg, s, 10000, 0).values, generate(cfg, s, 10000, 0).values
        np.testing.assert_array_equal(a, b)
        assert np.all(a >= 0) and np.all(np.isfinite(a))
        assert not np.array_equal(a, generate(cfg, s, 10000, 1).values)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("K", [651, 10000, 42441])
def test_fence_4_3_matches_library(cfg, shape, K):
    """The fence with (a, b) = (4, 3) gives the library skewness_adaptive bounds."""
    for rep in range(20):
        x = generate(cfg, shape, K, rep).values
        assert fence_bounds(x, 4, 3) == lb.bounds(x, "skewness_adaptive")


def test_fence_formula_both_branches():
    """Both sign branches, written out from the formula."""
    x = np.random.default_rng(0).lognormal(0, 1, 5000)
    sk = lb.quantile_skewness(x)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    assert sk > 0
    assert raw_fence(x, 4, 3) == pytest.approx(
        (q1 - 1.5 * math.exp(-4 * sk) * iqr, q3 + 1.5 * math.exp(3 * sk) * iqr)
    )
    y = -x
    sk = lb.quantile_skewness(y)
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    assert raw_fence(y, 4, 3) == pytest.approx(
        (q1 - 1.5 * math.exp(-3 * sk) * iqr, q3 + 1.5 * math.exp(4 * sk) * iqr)
    )


@pytest.mark.parametrize("shape", ["ratio_blowup", "ratio_bounded"])
def test_ratio_matches_library_expression(cfg, shape, monkeypatch):
    """The synthetic ratio equals the library expression, +1 shift included."""
    d = generate(cfg, shape, 651, 0)
    p = cfg["shapes"][shape]
    rng = rng_for(cfg["base_seed"], shape, 651, 0)
    a, b = _correlated_lognormal_pair(rng, 651, p["median"], p["log_sd"], p["rho"])
    n_blow = int(round(p["blowup_fraction"] * 651))
    if n_blow:
        idx = rng.choice(651, size=n_blow, replace=False)
        b[idx] = rng.uniform(0.0, 1.0, n_blow)
    data = np.column_stack([a, b])
    em = lb.expression_module
    monkeypatch.setattr(em, "extract_peak", lambda data, wl, entry: data[:, entry])
    table = {"A1": 0, "B1": 1}
    expr = "A1/B1" if p["form"] == "plain" else "A1/(A1+B1)"
    lib = em.evaluate_expression(expr, table, data, np.zeros(2))
    np.testing.assert_allclose(d.values, lib, rtol=0, atol=0)
    num_expr, den_expr = em.split_ratio(expr)
    num = em.evaluate_expression(num_expr, table, data, np.zeros(2))
    np.testing.assert_allclose(d.numerator, num)
    den = em.evaluate_expression(den_expr.strip("()"), table, data, np.zeros(2))
    np.testing.assert_allclose(d.denominator, den)


def test_library_metrics_match_facade(cfg):
    """compute_distribution_1d with fit_gaussian=False gives the façade metrics."""
    for shape in ["logn_high", "ratio_blowup", "low_counts"]:
        d = generate(cfg, shape, 10000, 0)
        for method in [m["name"] for m in lb.range_methods()]:
            for M in [25, 150]:
                kw = {"numerator": d.numerator, "denominator": d.denominator} if d.is_ratio else {}
                facade = lb.api.compute_distribution(
                    d.values, n_bins=M, bin_range_method=method, **kw
                )
                mine = dict(
                    lb.compute_distribution_1d(
                        d.values, n_bins=M, fit_gaussian=False, bin_range_method=method
                    ).metrics
                )
                if d.is_ratio:
                    mine.update(
                        lb.compute_distribution_2d(
                            d.numerator,
                            d.denominator,
                            d.num_expr,
                            d.den_expr,
                            n_bins=M,
                            bin_range_method=method,
                        ).metrics
                    )
                facade = {k: v for k, v in facade.items() if k in mine or not math.isnan(v)}
                assert set(facade) == set(mine)
                for k in facade:
                    same_nan = math.isnan(facade[k]) and math.isnan(mine[k])
                    assert same_nan or facade[k] == mine[k], k


def test_range_methods_as_expected():
    names = {m["name"] for m in lb.range_methods()}
    assert names == {"skewness_adaptive", "mean_8std", "median_8std", "medcouple", "tukey", "full"}


def test_library_version():
    assert lb.version() == "1.2.0"


def test_bimodal_mode_closed_form_matches_draw(cfg):
    p = cfg["shapes"]["bimodal"]
    cf = closed_form(p)
    assert cf["mode"] == pytest.approx(2500 * math.exp(-0.04), rel=1e-3)
    x = generate_from(p, np.random.default_rng(1), 2_000_000).values
    p1, p99 = np.percentile(x, [1, 99])
    assert mode_from_draw(x, p1, p99) == pytest.approx(cf["mode"], rel=0.01)


def test_low_counts(cfg):
    x = generate(cfg, "low_counts", 100000, 0).values
    assert np.bincount(x.astype(int)).argmax() == 2
    assert np.mean(x == 0) == pytest.approx(math.exp(-2.5), abs=0.005)


def test_ratio_blowup_has_extreme_values(cfg):
    for K in [651, 42441]:
        x = generate(cfg, "ratio_blowup", K, 0).values
        bulk = x[x <= np.percentile(x, 99)]
        n_above = np.sum(x > np.median(bulk) + 8 * np.std(bulk))
        assert n_above >= 3, (K, n_above)


def test_mirror_constant_above_p9999(cfg):
    for s in ["left_mid", "left_high"]:
        p = cfg["shapes"][s]
        p9999 = p["median"] * math.exp(p["log_sd"] * stats.norm.ppf(0.9999))
        assert mirror_constant(p) > p9999
