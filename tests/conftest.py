from pathlib import Path

import pytest
import yaml

import binning_study as bs
from binning_study import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "quick.yaml")


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """Small config: every shape, one size, two replicates."""
    config = yaml.safe_load((ROOT / "configs" / "quick.yaml").read_text())
    config.update(
        run_name="tiny",
        sizes=[651],
        replicates={651: 2},
        reference_draw_size=100_000,
        n_bins_grid=[25, 150],
        coeff_a=[3, 4],
        coeff_b=[3],
        timing={"shapes": ["normal"], "replicates": 1},
        n_jobs=1,
    )
    path = tmp_path_factory.mktemp("config") / "tiny.yaml"
    path.write_text(yaml.safe_dump(config))
    return bs.load_config(path)


@pytest.fixture(scope="session")
def tiny_run(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    return out, bs.run(tiny, out, n_jobs=1)
