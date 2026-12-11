"""The studies, the config loader and the parallel run.

One case is one (shape, K, replicate) draw. Every study runs on the same
draw, so every comparison between methods is paired.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from . import library as lb
from .criteria import (
    bin_rules,
    mode_error,
    peak_antimode,
    peak_detection,
    range_criteria,
)
from .fence import fence_bounds
from .provenance import write_environment
from .reference import load_or_compute
from .shapes import KINDS, Draw, generate

# Result tables written by `run`, in order.
TABLES = (
    "range_methods",
    "skewness",
    "fence_coefficients",
    "n_bins",
    "n_bins_rules",
    "timing",
    "metric_dependence",
)

# Columns that identify one row of each table.
TABLE_KEYS = {
    "range_methods": ["shape", "K", "replicate", "method"],
    "skewness": ["shape", "K", "replicate"],
    "fence_coefficients": ["shape", "K", "replicate", "a", "b"],
    "n_bins": ["shape", "K", "replicate", "n_bins"],
    "n_bins_rules": ["shape", "K", "replicate"],
    "timing": ["shape", "K", "replicate", "task"],
    "metric_dependence": ["metric"],
}

_REQUIRED = (
    "base_seed",
    "sizes",
    "replicates",
    "reference_draw_size",
    "default_n_bins",
    "n_bins_grid",
    "coeff_a",
    "coeff_b",
    "shapes",
)


def load_config(path: str | Path) -> dict:
    """Read a YAML config, fill the defaults and check it.

    Raises ValueError when a key is missing or a value is not valid.
    """
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path}: the config must be a mapping")
    missing = [k for k in _REQUIRED if k not in config]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    config = copy.deepcopy(config)
    config["replicates"] = {int(k): int(v) for k, v in config["replicates"].items()}
    config["sizes"] = [int(k) for k in config["sizes"]]
    absent = [K for K in config["sizes"] if K not in config["replicates"]]
    if absent:
        raise ValueError(f"{path}: no replicate count for sizes {absent}")
    for shape, params in config["shapes"].items():
        if params.get("kind") not in KINDS:
            raise ValueError(f"{path}: shape {shape!r} has unknown kind {params.get('kind')!r}")
    config.setdefault("run_name", Path(path).stem)
    config.setdefault("peak_controls", [])
    config.setdefault("figure_K", max(config["sizes"]))
    config.setdefault("timing", {"shapes": [], "replicates": 0})
    config.setdefault("n_jobs", 1)
    unknown = [
        s for s in config["peak_controls"] + config["timing"]["shapes"] if s not in config["shapes"]
    ]
    if unknown:
        raise ValueError(f"{path}: unknown shapes {unknown}")
    return config


def _metrics_2d(d: Draw, n_bins: int, method: str) -> dict:
    dist = lb.compute_distribution_2d(
        d.numerator, d.denominator, d.num_expr, d.den_expr, n_bins=n_bins, bin_range_method=method
    )
    return dict(dist.metrics)


def evaluate_range(
    draw: Draw,
    method: str,
    reference: dict,
    n_bins: int = 150,
    antimode: float | None = None,
) -> dict:
    """Criteria of one library range method on one draw.

    The row holds the bounds, the kept fraction, the resolution, the tail
    coverage, the mode error and every metric of the library. It holds the
    two peak criterion when `antimode` is given, and the 2D metrics for a
    ratio draw. `reference` holds the true mode, P1 and P99.
    """
    x = draw.values
    dist = lb.compute_distribution_1d(x, n_bins=n_bins, fit_gaussian=False, bin_range_method=method)
    lo, hi = float(dist.bin_edges[0]), float(dist.bin_edges[-1])
    row = {"method": method, **range_criteria(lo, hi, reference, int(dist.counts.sum()), x.size)}
    row["mode_error"] = mode_error(dist.metrics["Mode"], reference)
    row.update(dist.metrics)
    if antimode is not None:
        row.update(peak_detection(dist.counts, dist.bin_edges, antimode))
    if draw.is_ratio:
        row.update(_metrics_2d(draw, n_bins, method))
    return row


def run_case(config: dict, refs: dict, shape: str, K: int, rep: int) -> dict:
    """Rows of every study for one (shape, K, replicate) case."""
    d = generate(config, shape, K, rep)
    x = d.values
    ref = refs[shape]
    key = {"shape": shape, "K": K, "replicate": rep}
    span = ref["p99"] - ref["p1"]
    M0 = config["default_n_bins"]
    antimode = peak_antimode(config, shape, ref)
    out = {name: [] for name in TABLES[:5]}

    # Range methods: every registered method at the default number of bins.
    bounds = {}
    for method in [m["name"] for m in lb.range_methods()]:
        row = evaluate_range(d, method, ref, M0, antimode)
        bounds[method] = (row["lower"], row["upper"])
        out["range_methods"].append({**key, **row})

    # Skewness: quantile skewness against medcouple, and their bounds.
    sk = lb.quantile_skewness(x)
    mc = lb.medcouple(x)
    (l_sk, u_sk), (l_mc, u_mc) = bounds["skewness_adaptive"], bounds["medcouple"]
    kept_sk = np.mean((x >= l_sk) & (x <= u_sk))
    kept_mc = np.mean((x >= l_mc) & (x <= u_mc))
    out["skewness"].append(
        {
            **key,
            "sk": sk,
            "MC": mc,
            "dl_scaled": (l_sk - l_mc) / span,
            "du_scaled": (u_sk - u_mc) / span,
            "kept_sk": kept_sk,
            "kept_mc": kept_mc,
            "dkept": kept_sk - kept_mc,
        }
    )

    # Fence coefficients: the grid of (a, b).
    for a in config["coeff_a"]:
        for b in config["coeff_b"]:
            lo, hi = fence_bounds(x, a, b)
            n_kept = int(np.sum((x >= lo) & (x <= hi)))
            out["fence_coefficients"].append(
                {**key, "a": a, "b": b, **range_criteria(lo, hi, ref, n_kept, x.size)}
            )

    # Number of bins, with skewness_adaptive.
    for M in config["n_bins_grid"]:
        dist = lb.compute_distribution_1d(
            x, n_bins=M, fit_gaussian=False, bin_range_method="skewness_adaptive"
        )
        row = {**key, "n_bins": M, **dist.metrics}
        row["mode_error"] = mode_error(dist.metrics["Mode"], ref)
        row["entropy_minus_log2M"] = dist.metrics["1D Shannon entropy"] - math.log2(M)
        if antimode is not None:
            row.update(peak_detection(dist.counts, dist.bin_edges, antimode))
        if d.is_ratio:
            row.update(_metrics_2d(d, M, "skewness_adaptive"))
        out["n_bins"].append(row)

    out["n_bins_rules"].append({**key, **bin_rules(x, l_sk, u_sk)})
    return out


def timing(config: dict) -> pd.DataFrame:
    """Time of each skewness measure and each range. Serial, so no worker disturbs it."""
    rows = []
    methods = [m["name"] for m in lb.range_methods()]
    for shape in config["timing"]["shapes"]:
        for K in config["sizes"]:
            for rep in range(config["timing"]["replicates"]):
                x = generate(config, shape, K, rep).values
                tasks = {f"bounds:{m}": (lambda m=m, x=x: lb.bounds(x, m)) for m in methods}
                tasks["sk"] = lambda x=x: lb.quantile_skewness(x)
                tasks["MC"] = lambda x=x: lb.medcouple(x)
                for name, fn in tasks.items():
                    t0 = time.perf_counter()
                    fn()
                    rows.append(
                        {
                            "shape": shape,
                            "K": K,
                            "replicate": rep,
                            "task": name,
                            "seconds": time.perf_counter() - t0,
                        }
                    )
    return pd.DataFrame(rows, columns=["shape", "K", "replicate", "task", "seconds"])


def _same(series: pd.Series) -> bool:
    v = series.to_numpy(dtype=float)
    return bool(np.all((v == v[0]) | (np.isnan(v) & np.isnan(v[0]))))


def _varies(df: pd.DataFrame, metric: str, keys: list[str]) -> bool | None:
    """Whether `metric` takes more than one value within one draw. None when never computed."""
    if metric not in df or df[metric].isna().all():
        return None
    return not df.groupby(keys)[metric].apply(_same).all()


def metric_dependence(range_methods: pd.DataFrame, n_bins: pd.DataFrame) -> pd.DataFrame:
    """Library flags of each metric, checked against the numbers.

    A metric flagged as independent of the number of bins must give the same
    value for every number of bins on a draw. The same holds for the range
    method. A metric flagged as dependent may still happen not to move.
    """
    keys = ["shape", "K", "replicate"]
    rows = []
    for spec in lb.METRIC_SPECS:
        v_bins = _varies(n_bins, spec.name, keys)
        v_range = _varies(range_methods, spec.name, keys)
        rows.append(
            {
                "metric": spec.name,
                "kind": spec.kind,
                "depends_on_bins": spec.depends_on_bins,
                "depends_on_range": spec.depends_on_range,
                "observed_varies_with_n_bins": v_bins,
                "observed_varies_with_range_method": v_range,
                "check_passed": not (v_bins and not spec.depends_on_bins)
                and not (v_range and not spec.depends_on_range),
            }
        )
    return pd.DataFrame(rows)


def run(config: dict, out_dir: str | Path, n_jobs: int | None = None) -> dict[str, Path]:
    """Run every study of `config` and write one Parquet table per study to `out_dir`.

    Also writes environment.json, config.yaml and references.json. Returns the
    path of each table.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = config.get("n_jobs", 1) if n_jobs is None else n_jobs
    write_environment(config, out)

    t0 = time.time()
    refs = load_or_compute(config, out / "references.json")
    print(f"references: {time.time() - t0:.0f} s", flush=True)

    cases = [
        (s, K, r)
        for K in config["sizes"]
        for s in config["shapes"]
        for r in range(config["replicates"][K])
    ]
    # Largest K first, so that the long cases do not trail at the end.
    cases.sort(key=lambda c: -c[1])
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, batch_size=1, verbose=5 if n_jobs != 1 else 0)(
        delayed(run_case)(config, refs, s, K, r) for s, K, r in cases
    )
    print(f"cases: {len(cases)} in {time.time() - t0:.0f} s", flush=True)

    tables = {
        name: pd.DataFrame([row for res in results for row in res[name]]) for name in TABLES[:5]
    }
    t0 = time.time()
    tables["timing"] = timing(config)
    print(f"timing: {time.time() - t0:.0f} s", flush=True)
    tables["metric_dependence"] = metric_dependence(tables["range_methods"], tables["n_bins"])

    paths = {}
    for name, df in tables.items():
        paths[name] = out / f"{name}.parquet"
        df.to_parquet(paths[name], index=False)
    return paths
