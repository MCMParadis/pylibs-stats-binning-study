"""Command line of the package: binning-study run, report and shapes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import library as lb
from .reference import load_or_compute
from .shapes import generate, mirror_constant
from .studies import load_config, run

# Order of the range methods in the tables and figures.
METHODS = ["skewness_adaptive", "medcouple", "tukey", "mean_8std", "median_8std", "full"]

# Paul Tol muted palette for the shapes. It is safe for colour blind readers.
TOL = [
    "#332288",
    "#88CCEE",
    "#44AA99",
    "#117733",
    "#999933",
    "#DDCC77",
    "#CC6677",
    "#882255",
    "#AA4499",
    "#555555",
]
# Okabe Ito colours for the range methods, with one marker each.
METHOD_STYLE = {
    "skewness_adaptive": ("#D55E00", "o"),
    "medcouple": ("#0072B2", "s"),
    "tukey": ("#009E73", "^"),
    "mean_8std": ("#CC79A7", "v"),
    "median_8std": ("#E69F00", "D"),
    "full": ("#000000", "x"),
}
# Shape groups of the range methods figure. Other shapes go to a last group.
GROUPS = [
    ("Symmetric", ["normal", "ratio_bounded"]),
    ("Right skewed", ["logn_low", "logn_mid", "logn_high"]),
    ("Left skewed", ["left_mid", "left_high"]),
    ("Two modes and low counts", ["bimodal", "low_counts"]),
    ("Ratio with near zero denominators", ["ratio_blowup"]),
]
# Columns of the number of bins summary and figure, with their axis labels.
N_BINS_METRICS = [
    ("1D Shannon entropy", "1D Shannon entropy (bit)"),
    ("entropy_minus_log2M", "Entropy − log2(M) (bit)"),
    ("mode_error", "Mode error"),
    ("1D Gini index (counts)", "1D Gini index (counts)"),
    ("2D Gini index", "2D Gini index"),
    ("2D Shannon entropy", "2D Shannon entropy"),
    ("Pearson-CR", "Pearson-CR"),
    ("d-KL divergence", "d-KL divergence"),
]
# Columns of the number of bins summary. The figure leaves out the raw mode.
N_BINS_SUMMARY = [m for m, _ in N_BINS_METRICS[:3]] + ["Mode"] + [m for m, _ in N_BINS_METRICS[3:]]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    return plt


def _cv(x: pd.Series) -> float:
    m = x.mean()
    return float(x.std(ddof=1) / abs(m)) if m != 0 and len(x) > 1 else np.nan


def _true_cdf(params: dict, x: np.ndarray) -> np.ndarray | None:
    """True CDF of a shape at x, for the shapes whose CDF has a closed form."""
    from scipy import stats

    if params["kind"] == "lognormal":
        return stats.lognorm.cdf(x, params["log_sd"], scale=params["median"])
    if params["kind"] == "mirrored_lognormal":
        c = mirror_constant(params)
        return stats.lognorm.sf(c - x, params["log_sd"], scale=params["median"])
    if params["kind"] == "normal":
        return stats.norm.cdf(x, params["mean"], params["sd"])
    return None


def summary_tables(run_dir: Path) -> dict[str, pd.DataFrame]:
    """CSV summary tables of one run, by file stem."""
    config = load_config(run_dir / "config.yaml")
    rm = pd.read_parquet(run_dir / "range_methods.parquet")
    sk = pd.read_parquet(run_dir / "skewness.parquet")
    fc = pd.read_parquet(run_dir / "fence_coefficients.parquet")
    nb = pd.read_parquet(run_dir / "n_bins.parquet")
    nr = pd.read_parquet(run_dir / "n_bins_rules.parquet")
    tim = pd.read_parquet(run_dir / "timing.parquet")
    dep = pd.read_parquet(run_dir / "metric_dependence.parquet")
    methods_info = {m["name"]: m for m in lb.range_methods()}
    out = {}

    t = (
        rm.groupby(["shape", "K", "method"])
        .agg(
            n_replicates=("replicate", "size"),
            kept_fraction=("kept_fraction", "mean"),
            kept_fraction_sd=("kept_fraction", "std"),
            resolution=("resolution", "mean"),
            resolution_sd=("resolution", "std"),
            tail_coverage=("tail_coverage", "mean"),
            tail_coverage_sd=("tail_coverage", "std"),
            mode_error=("mode_error", "mean"),
            mode_error_sd=("mode_error", "std"),
            cv_lower=("lower", _cv),
            cv_upper=("upper", _cv),
            cv_entropy=("1D Shannon entropy", _cv),
            cv_mode=("Mode", _cv),
            cv_gini_counts=("1D Gini index (counts)", _cv),
        )
        .reset_index()
    )
    if "both_peaks" in rm:
        bp = rm.dropna(subset=["both_peaks"]).groupby(["shape", "K", "method"]).both_peaks.mean()
        t = t.merge(bp.astype(float).rename("both_peaks_fraction").reset_index(), how="left")
    t["method_version"] = t.method.map(lambda m: methods_info[m]["version"])
    t["method_hash"] = t.method.map(lambda m: methods_info[m]["hash"])
    out["range_methods_summary"] = t

    # True mass below the lower bound and above the upper bound, for the
    # shapes whose CDF has a closed form.
    side_rows = []
    for (shape, K, method), d in rm.groupby(["shape", "K", "method"]):
        params = config["shapes"][shape]
        lo_cdf = _true_cdf(params, d.lower.to_numpy())
        if lo_cdf is None:
            continue
        hi_cdf = _true_cdf(params, d.upper.to_numpy())
        side_rows.append(
            {
                "shape": shape,
                "K": K,
                "method": method,
                "true_mass_below_lower": float(np.mean(lo_cdf)),
                "true_mass_above_upper": float(np.mean(1 - hi_cdf)),
            }
        )
    out["range_methods_dropped_mass"] = pd.DataFrame(side_rows)

    t = (
        sk.groupby(["shape", "K"])
        .agg(
            n_replicates=("replicate", "size"),
            sk=("sk", "mean"),
            MC=("MC", "mean"),
            dl_scaled=("dl_scaled", "mean"),
            du_scaled=("du_scaled", "mean"),
            dkept=("dkept", "mean"),
            kept_sk=("kept_sk", "mean"),
            kept_mc=("kept_mc", "mean"),
        )
        .reset_index()
    )
    t.insert(t.columns.get_loc("MC") + 1, "sk_minus_MC", t.sk - t.MC)
    out["skewness_summary"] = t

    corr_rows = []
    for K, d in sk.groupby("K"):
        corr_rows.append(
            {
                "K": K,
                "n": len(d),
                "pearson_r": d.sk.corr(d.MC),
                "spearman_rho": d.sk.corr(d.MC, method="spearman"),
                "mean_sk_minus_MC": (d.sk - d.MC).mean(),
                "mean_abs_sk_minus_MC": (d.sk - d.MC).abs().mean(),
                "slope_sk_on_MC": np.polyfit(d.MC, d.sk, 1)[0],
            }
        )
    out["skewness_correlation"] = pd.DataFrame(corr_rows)

    out["fence_coefficients_summary"] = (
        fc.groupby(["shape", "K", "a", "b"])
        .agg(
            kept_fraction=("kept_fraction", "mean"),
            resolution=("resolution", "mean"),
            tail_coverage=("tail_coverage", "mean"),
        )
        .reset_index()
    )

    agg = {}
    for m in N_BINS_SUMMARY:
        if m in nb:
            agg[f"{m}__mean"] = (m, "mean")
            agg[f"{m}__sd"] = (m, "std")
    t = nb.groupby(["shape", "K", "n_bins"]).agg(**agg).reset_index()
    if "both_peaks" in nb:
        bp = nb.dropna(subset=["both_peaks"]).groupby(["shape", "K", "n_bins"]).both_peaks.mean()
        t = t.merge(bp.astype(float).rename("both_peaks_fraction").reset_index(), how="left")
    out["n_bins_summary"] = t

    t = (
        nr.groupby(["shape", "K"])
        .agg(
            sturges=("sturges", "median"),
            scott=("scott", "median"),
            freedman_diaconis=("freedman_diaconis", "median"),
        )
        .reset_index()
    )
    t["fixed_n_bins"] = config["default_n_bins"]
    out["n_bins_rules_summary"] = t

    out["timing_summary"] = (
        tim.groupby(["task", "K"]).seconds.median().rename("median_seconds").reset_index()
    )
    out["metric_dependence"] = dep
    return out


def _figure_range_methods(plt, t: pd.DataFrame, shapes: list[str], colors: dict, K: int):
    d1 = t[t.K == K]
    known = {s for _, group in GROUPS for s in group}
    groups = [(label, [s for s in g if s in shapes]) for label, g in GROUPS]
    groups.append(("Other", [s for s in shapes if s not in known]))
    groups = [(label, g) for label, g in groups if g]
    n_panels = len(groups) + 1
    ncols = 3
    nrows = -(-n_panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.4 * nrows), squeeze=False)
    for ax, (label, group) in zip(axes.flat, groups, strict=False):
        for shape in group:
            for method in METHODS:
                r = d1[(d1["shape"] == shape) & (d1.method == method)]
                if r.empty:
                    continue
                r = r.iloc[0]
                _, marker = METHOD_STYLE[method]
                ax.errorbar(
                    r.kept_fraction,
                    r.resolution,
                    xerr=r.kept_fraction_sd,
                    yerr=r.resolution_sd,
                    fmt=marker,
                    color=colors[shape],
                    ms=4,
                    mfc="none" if marker != "x" else None,
                    elinewidth=0.6,
                    capsize=0,
                )
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("Kept fraction")
        ax.set_ylabel("Resolution")
        ax.set_ylim(-0.03, 1.03)
        handles = [plt.Line2D([], [], color=colors[s], lw=2) for s in group]
        ax.legend(handles, group, loc="best", frameon=False, handlelength=1.2)
    for ax in list(axes.flat)[len(groups) :]:
        ax.axis("off")
    handles = [
        plt.Line2D([], [], ls="none", marker=METHOD_STYLE[m][1], color="k", mfc="none", ms=5)
        for m in METHODS
    ]
    axes.flat[len(groups)].legend(
        handles, METHODS, loc="center", frameon=False, title="Range method"
    )
    fig.suptitle(f"Range methods at K = {K}", fontsize=9)
    fig.tight_layout()
    return fig


def _figure_skewness(plt, sk, t2, t_time, shapes, colors, K):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    ax = axes[0, 0]
    d = sk[sk.K == K]
    for shape in shapes:
        e = d[d["shape"] == shape]
        ax.scatter(e.MC, e.sk, s=4, color=colors[shape], label=shape, alpha=0.6, lw=0)
    lim = [-0.75, 0.75]
    ax.plot(lim, lim, color="0.6", lw=0.6, ls="--")
    ax.set_xlabel("Medcouple MC")
    ax.set_ylabel("Quantile skewness sk")
    ax.set_title(f"sk against MC at K = {K}", fontsize=8)
    ax.legend(frameon=False, ncol=2, markerscale=2, fontsize=6, loc="upper left")
    for ax, col, lab in [
        (axes[0, 1], "du_scaled", "Upper bound difference"),
        (axes[1, 0], "dl_scaled", "Lower bound difference"),
    ]:
        for shape in shapes:
            e = t2[t2["shape"] == shape]
            ax.plot(e.K, e[col], marker="o", ms=3, color=colors[shape], lw=1)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("K (values)")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab}, sk minus MC, over P99 − P1", fontsize=8)
    ax = axes[1, 1]
    labels = {
        "sk": "sk",
        "MC": "MC",
        "bounds:skewness_adaptive": "skewness_adaptive bounds",
        "bounds:medcouple": "medcouple bounds",
    }
    for task, color, marker in [
        ("sk", "#D55E00", "o"),
        ("MC", "#0072B2", "s"),
        ("bounds:skewness_adaptive", "#D55E00", None),
        ("bounds:medcouple", "#0072B2", None),
    ]:
        e = t_time[t_time.task == task]
        if e.empty:
            continue
        ax.plot(
            e.K,
            e.median_seconds,
            marker=marker,
            ms=3,
            color=color,
            ls="-" if marker else ":",
            lw=1,
            label=labels[task],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("K (values)")
    ax.set_ylabel("Median time (s)")
    ax.set_title("Time", fontsize=8)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _figure_n_bins(plt, t3, shapes, colors, K, M0):
    import matplotlib.ticker

    d3 = t3[t3.K == K]
    panels = [(m, lab) for m, lab in N_BINS_METRICS if f"{m}__mean" in d3]
    ncols = 4
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.2 * nrows), squeeze=False)
    grid = sorted(d3.n_bins.unique())
    for ax, (m, lab) in zip(axes.flat, panels, strict=False):
        for shape in shapes:
            e = d3[d3["shape"] == shape].sort_values("n_bins")
            if e[f"{m}__mean"].isna().all():
                continue
            y, s = e[f"{m}__mean"].to_numpy(), e[f"{m}__sd"].to_numpy()
            ax.plot(e.n_bins, y, color=colors[shape], lw=1, marker="o", ms=2)
            ax.fill_between(e.n_bins, y - s, y + s, color=colors[shape], alpha=0.2, lw=0)
        ax.axvline(M0, color="0.6", lw=0.6, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(grid)
        ax.set_xticklabels([str(v) for v in grid], rotation=90)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("M (bins)")
        ax.set_ylabel(lab)
    for ax in list(axes.flat)[len(panels) :]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=colors[s], lw=2) for s in shapes]
    fig.legend(
        handles, shapes, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06)
    )
    fig.suptitle(f"Number of bins at K = {K}, skewness_adaptive range", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def report(run_dir: Path, out: Path) -> list[Path]:
    """Write the CSV summary tables and the figures of one run to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(run_dir / "config.yaml")
    tables = summary_tables(run_dir)
    written = []
    for name, df in tables.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False, float_format="%.6g")
        written.append(path)

    plt = _pyplot()
    shapes = list(config["shapes"])
    colors = {s: TOL[i % len(TOL)] for i, s in enumerate(shapes)}
    K = config["figure_K"]
    sk = pd.read_parquet(run_dir / "skewness.parquet")
    figures = {
        "range_methods": _figure_range_methods(
            plt, tables["range_methods_summary"], shapes, colors, K
        ),
        "skewness": _figure_skewness(
            plt, sk, tables["skewness_summary"], tables["timing_summary"], shapes, colors, K
        ),
        "n_bins": _figure_n_bins(
            plt, tables["n_bins_summary"], shapes, colors, K, config["default_n_bins"]
        ),
    }
    for name, fig in figures.items():
        path = out / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    dep = tables["metric_dependence"]
    if not dep.check_passed.all():
        print("warning: metric flags do not match the numbers for:")
        print(dep[~dep.check_passed].to_string(index=False))
    return written


def plot_shapes(config: dict, K: int, out: Path) -> Path:
    """One histogram per shape at size K, replicate 0, with the true P1, P99 and mode."""
    out.mkdir(parents=True, exist_ok=True)
    refs = load_or_compute(config, out / "references.json")
    plt = _pyplot()
    shapes = list(config["shapes"])
    ncols = 2
    nrows = -(-len(shapes) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 1.9 * nrows), squeeze=False)
    for ax, shape in zip(axes.flat, shapes, strict=False):
        x = generate(config, shape, K, 0).values
        r = refs[shape]
        params = config["shapes"][shape]
        blowup = params["kind"] == "ratio" and params.get("blowup_fraction", 0.0) > 0
        # With near zero denominators the extreme values hide the bulk. The
        # histogram then stops at P99 and a note gives the extreme values.
        lo, hi = np.percentile(x, [0.1, 99.0 if blowup else 99.9])
        if blowup:
            bulk = x[x <= np.percentile(x, 99)]
            n8 = int(np.sum(x > np.median(bulk) + 8 * np.std(bulk)))
            ax.text(
                0.97,
                0.80,
                f"{n8} values above 8 sd of the bulk\nmaximum {x.max():.0f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )
        if params["kind"] == "poisson":
            ax.hist(x, bins=np.arange(-0.5, x.max() + 1.5), color="0.5")
        else:
            ax.hist(x[(x >= lo) & (x <= hi)], bins=150, color="0.5")
        for v, c in [(r["p1"], "#0072B2"), (r["p99"], "#0072B2"), (r["mode"], "#D55E00")]:
            ax.axvline(v, color=c, lw=1)
        if "antimode" in r:
            ax.axvline(r["antimode"], color="#009E73", lw=1, ls="--")
        ax.set_title(shape, fontsize=8)
        ax.set_ylabel("Count")
    for ax in list(axes.flat)[len(shapes) :]:
        ax.axis("off")
    handles = [
        plt.Line2D([], [], color="#0072B2", lw=1),
        plt.Line2D([], [], color="#D55E00", lw=1),
        plt.Line2D([], [], color="#009E73", lw=1, ls="--"),
    ]
    fig.legend(
        handles,
        ["true P1 and P99", "true mode", "true antimode"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(f"Shapes at K = {K}, replicate 0", fontsize=9)
    fig.tight_layout()
    path = out / f"shapes_K{K}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = run(config, args.out, n_jobs=args.jobs)
    for name, path in paths.items():
        print(f"{name}: {path}")


def _report(args: argparse.Namespace) -> None:
    for path in report(args.run_dir, args.out or args.run_dir):
        print(path)


def _shapes(args: argparse.Namespace) -> None:
    print(plot_shapes(load_config(args.config), args.size, args.out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="binning-study", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run every study of a config and write the result tables")
    p.add_argument("config", type=Path, help="YAML config")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--jobs", type=int, default=None, help="parallel jobs (default: config n_jobs)")
    p.set_defaults(func=_run)

    p = sub.add_parser("report", help="write the summary tables and figures of a run")
    p.add_argument("run_dir", type=Path, help="directory written by run")
    p.add_argument("--out", type=Path, default=None, help="output directory (default: run_dir)")
    p.set_defaults(func=_report)

    p = sub.add_parser("shapes", help="plot one histogram per shape")
    p.add_argument("config", type=Path, help="YAML config")
    p.add_argument("--size", type=int, default=42441, help="number of values K")
    p.add_argument("--out", type=Path, default=Path("figures"), help="output directory")
    p.set_defaults(func=_shapes)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
