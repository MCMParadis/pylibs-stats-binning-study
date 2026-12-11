"""Provenance record of a run, written to environment.json."""

from __future__ import annotations

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import yaml

from . import library as lb

PACKAGE = "pylibs-stats-binning-study"
DEPENDENCIES = ("numpy", "scipy", "pandas", "pyarrow", "pyyaml", "joblib", "matplotlib")

# Library record entries left out. The hostname names the machine.
_DROPPED = ("hostname",)


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def package_commit() -> str | None:
    """Git commit of this package, when it runs from a git checkout."""
    here = Path(__file__).resolve().parent
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            cwd=here,
            capture_output=True,
            text=True,
            check=False,
        )
        sha = rev.stdout.strip() if rev.returncode == 0 else ""
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return None
    if not sha:
        return None
    return sha + ("-dirty" if dirty else "")


def environment(config: dict) -> dict:
    """Versions, commits, config and base seed of a run."""
    record = {k: v for k, v in lb.environment_record().items() if k not in _DROPPED}
    return {
        "package": PACKAGE,
        "package_version": _version(PACKAGE),
        "package_commit": package_commit(),
        "pylibs_stats_version": lb.version(),
        "pylibs_stats_commit": lb.source_commit() or record.get("git_sha"),
        "pylibs_stats_record": record,
        "python_version": platform.python_version(),
        "dependencies": {name: _version(name) for name in DEPENDENCIES},
        "range_methods": lb.range_methods(),
        "base_seed": config["base_seed"],
        "config": config,
    }


def write_environment(config: dict, out: Path) -> dict:
    """Write environment.json and config.yaml to `out`."""
    env = environment(config)
    (out / "environment.json").write_text(json.dumps(env, indent=2, default=str))
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return env
