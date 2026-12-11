"""Hash of the result tables of a run, used as a regression fingerprint."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from binning_study.studies import TABLE_KEYS, TABLES


def fingerprint(out: Path) -> str:
    """SHA-256 of every table sorted on its keys. Timing seconds are left out."""
    h = hashlib.sha256()
    for name in TABLES:
        df = pd.read_parquet(out / f"{name}.parquet")
        if name == "timing":
            df = df.drop(columns="seconds")
        df = df[sorted(df.columns)].sort_values(TABLE_KEYS[name]).reset_index(drop=True)
        h.update(name.encode())
        h.update(df.to_csv(index=False).encode())
    refs = json.loads((out / "references.json").read_text())["references"]
    h.update(json.dumps(refs, sort_keys=True).encode())
    return h.hexdigest()
