"""The report and shapes commands on a small run."""

import yaml

from binning_study.cli import main


def test_report(tiny_run, tmp_path):
    out, _ = tiny_run
    main(["report", str(out), "--out", str(tmp_path)])
    for name in ("range_methods.png", "skewness.png", "n_bins.png", "range_methods_summary.csv"):
        assert (tmp_path / name).exists()


def test_shapes(tiny, tmp_path):
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(tiny))
    main(["shapes", str(config_path), "--size", "651", "--out", str(tmp_path)])
    assert (tmp_path / "shapes_K651.png").exists()
