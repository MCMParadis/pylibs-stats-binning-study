"""One test per public API function, and the regression fingerprints."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fingerprint import fingerprint

import binning_study as bs
from binning_study.studies import TABLES

ROOT = Path(__file__).resolve().parents[1]

# Fingerprint of the tiny config below.
TINY_FINGERPRINT = "6b5ecf70aaff116c116ebd55c80bb0a593d7245547d9f9525029998a1b53fa73"
# Fingerprint of configs/quick.yaml. Its tables matched the earlier code exactly.
QUICK_FINGERPRINT = "e6f489ed720ad9b08c026b77598bcf45d96ee5326785502cfc6053e039553f3c"


def test_shapes():
    assert len(bs.SHAPES) == 10
    assert "bimodal" in bs.SHAPES and "ratio_blowup" in bs.SHAPES


def test_load_config(tmp_path):
    config = bs.load_config(ROOT / "configs" / "quick.yaml")
    assert config["replicates"] == {651: 20, 10000: 20, 42441: 20}
    assert sorted(config["shapes"]) == sorted(bs.SHAPES)
    bad = dict(config, shapes={"x": {"kind": "nope"}})
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="unknown kind"):
        bs.load_config(path)
    path.write_text(yaml.safe_dump({"base_seed": 1}))
    with pytest.raises(ValueError, match="missing keys"):
        bs.load_config(path)


def test_generate(cfg):
    d = bs.generate(cfg, "ratio_blowup", 651, 0)
    assert isinstance(d, bs.Draw) and d.is_ratio
    assert d.values.shape == d.numerator.shape == d.denominator.shape == (651,)
    np.testing.assert_array_equal(d.values, bs.generate(cfg, "ratio_blowup", 651, 0).values)
    assert not bs.generate(cfg, "normal", 651, 0).is_ratio


def test_references(tiny):
    ref = bs.references(tiny, "bimodal")
    assert set(ref) == {"mode", "antimode", "p1", "p99"}
    assert ref["p1"] < ref["mode"] < ref["antimode"] < ref["p99"]
    assert bs.references(tiny, "normal")["antimode"] is None
    assert bs.references(tiny, "normal")["mode"] == 1000.0


def test_evaluate_range(tiny):
    d = bs.generate(tiny, "bimodal", 651, 0)
    ref = bs.references(tiny, "bimodal")
    row = bs.evaluate_range(d, "skewness_adaptive", ref, n_bins=150, antimode=ref["antimode"])
    assert row["method"] == "skewness_adaptive"
    assert row["lower"] < row["upper"]
    for key in ("kept_fraction", "resolution", "tail_coverage"):
        assert 0.0 <= row[key] <= 1.0
    assert row["mode_error"] >= 0 and "both_peaks" in row
    full = bs.evaluate_range(d, "full", ref)
    assert full["kept_fraction"] == 1.0 and "both_peaks" not in full


def test_run(tiny_run):
    out, paths = tiny_run
    assert list(paths) == list(TABLES)
    for name in ("environment.json", "config.yaml", "references.json"):
        assert (out / name).exists()
    rm = pd.read_parquet(paths["range_methods"])
    assert len(rm) == 10 * 2 * 6
    assert pd.read_parquet(paths["metric_dependence"]).check_passed.all()
    env = (out / "environment.json").read_text()
    assert "hostname" not in env and '"pylibs_stats_version": "1.2.0"' in env


def test_tiny_fingerprint(tiny_run):
    out, _ = tiny_run
    assert fingerprint(out) == TINY_FINGERPRINT


@pytest.mark.slow
def test_quick_fingerprint(tmp_path):
    config = bs.load_config(ROOT / "configs" / "quick.yaml")
    bs.run(config, tmp_path, n_jobs=-1)
    assert fingerprint(tmp_path) == QUICK_FINGERPRINT
