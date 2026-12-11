# pylibs-stats-binning-study

This package generates synthetic signals of known distribution and processes
them with [pylibs-stats](https://github.com/MCMParadis/pylibs-stats). It
measures how the binning choices of pylibs-stats affect the distributions and
the metrics. The choices are the bin range method, the coefficients of the
skewness adaptive fence and the number of bins.

Every draw is seeded from its content: the base seed, the shape name, the
size K and the replicate number. A run is therefore reproducible, and adding a
shape or a size leaves the other draws unchanged.

## Install

The package needs Python 3.11 or later and git. pylibs-stats 1.2.0 is not on
PyPI. It is installed from its public repository at the `v1.2.0` tag.

```bash
git clone https://github.com/MCMParadis/pylibs-stats-binning-study
cd pylibs-stats-binning-study
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Run

The quick configuration runs 20 replicates per size, with K up to 42 441. It
takes about 10 s on 30 cores and a few minutes on one core.

```bash
binning-study run configs/quick.yaml --out results/quick --jobs 4
binning-study report results/quick
```

The full configuration runs 200 replicates per size, with K up to 10^6. It
takes about one hour on 30 cores.

```bash
binning-study run configs/default.yaml --out results/default --jobs 30
binning-study report results/default
```

`binning-study run` takes the number of parallel jobs from `--jobs`, or from
`n_jobs` in the config when `--jobs` is not given. `binning-study report`
writes next to the tables unless `--out` names another directory.

To plot one histogram of each shape, with the true P1, P99 and mode:

```bash
binning-study shapes configs/default.yaml --size 42441
```

This writes `figures/shapes_K42441.png`. The `--out` option changes the
directory.

From Python:

```python
from binning_study import evaluate_range, generate, load_config, references

config = load_config("configs/quick.yaml")
draw = generate(config, "bimodal", 42441, 0)
ref = references(config, "bimodal")
row = evaluate_range(draw, "skewness_adaptive", ref, n_bins=150, antimode=ref["antimode"])
```

## Shapes

All shapes are non-negative.

| Name | Distribution |
|---|---|
| `normal` | Normal with mean 1000 and sd 100. It is symmetric. |
| `logn_low`, `logn_mid`, `logn_high` | Lognormal with median 1000 and log sd 0.25, 0.5 or 1. They are skewed to the right. |
| `left_mid`, `left_high` | A constant minus a lognormal, with log sd 0.5 or 1. They are skewed to the left. |
| `bimodal` | Mixture of two lognormals with medians 2500 and 6000. It has two modes. |
| `low_counts` | Poisson with mean 2.5. It takes few distinct values. |
| `ratio_blowup` | Ratio (a + 1) / (b + 1) of two correlated lognormals. 0.5 % of the denominators are near zero, which gives a few extreme values. |
| `ratio_bounded` | Ratio (a + 1) / (a + b + 1). It stays between 0 and 1. |

The ratio shapes also keep their numerator and denominator, so the library
can bin them in 2D.

## Reference quantities

Each shape has a true mode, a true P1 and a true P99. The mixture also has a
true antimode between its two modes. They come from the closed form where it
exists. Otherwise they come from one seeded draw of 10^7 values.

## Studies

| Study | What it measures |
|---|---|
| `range_methods` | The criteria below for each bin range method of the library, at the default number of bins. |
| `skewness` | The quantile skewness sk against the medcouple MC on the same draws, and the difference of their bounds. |
| `fence_coefficients` | The kept fraction, resolution and tail coverage over a grid of the two fence coefficients a and b. The pair (4, 3) is the library method. |
| `n_bins` | The metrics over a grid of bin numbers, with the skewness adaptive range. The table `n_bins_rules` gives the bin numbers of the Sturges, Scott and Freedman Diaconis rules. |
| `timing` | The time to compute each skewness measure and each range. |
| `metric_dependence` | For each metric, whether it depends on the number of bins and on the range method. The library flags are checked against the numbers. |

## Criteria

- **Kept fraction.** The share of the values inside the bin range.
- **Resolution.** The share of the bin range inside the true [P1, P99]. With
  equal width bins, it is also the share of the bins there.
- **Tail coverage.** The share of the true [P1, P99] that the bin range covers.
- **Mode error.** The distance between the histogram mode and the true mode,
  divided by the true P99 minus P1.
- **Mass dropped below and above.** The true probability below the lower
  bound and above the upper bound. `report` computes it for the normal and
  lognormal shapes, whose CDF has a closed form.
- **Two peak detection.** The histogram is smoothed over 3 bins. The highest
  peak on each side of the antimode is taken. The two peaks count as resolved
  when the dip between them is deeper than 4 sd of Poisson noise. The
  unimodal shapes `normal` and `logn_low` also run this test, to measure its
  false positive rate.

## Output files

`binning-study run` writes to the directory given:

- one Parquet table per study: `range_methods.parquet`, `skewness.parquet`,
  `fence_coefficients.parquet`, `n_bins.parquet`, `n_bins_rules.parquet`,
  `timing.parquet` and `metric_dependence.parquet`.
- `references.json`, with the reference quantities of each shape.
- `config.yaml`, with the config used.
- `environment.json`, with the versions and commits of pylibs-stats and of
  this package, the Python and dependency versions, the config and the base
  seed.

`binning-study report` writes CSV summary tables and figures:

- `range_methods_summary.csv` and `range_methods_dropped_mass.csv`.
- `skewness_summary.csv` and `skewness_correlation.csv`.
- `fence_coefficients_summary.csv`.
- `n_bins_summary.csv` and `n_bins_rules_summary.csv`.
- `timing_summary.csv` and `metric_dependence.csv`.
- `range_methods.png`, `skewness.png` and `n_bins.png`.

`binning-study shapes` also caches the reference quantities in
`references.json` next to its figure.

## Tests

```bash
ruff check .
ruff format --check .
pytest -q
pytest -q -m slow
```

The tests check the seeding, the shapes, the fence and the link to the
library. A fingerprint test runs a small config and compares a hash of its
sorted tables with a stored value. The slow test does the same for the quick
config. Any change to the draws or the criteria changes these hashes.

## Licence

BSD 3-Clause. See `LICENSE`.
