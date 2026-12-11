"""Criteria computed on one bin range or one histogram."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks

# Number of noise sd a dip must reach for two peaks to count as resolved.
DIP_SDS = 4.0


def interval_overlap(l1: float, u1: float, l2: float, u2: float) -> float:
    """Length of the overlap of [l1, u1] and [l2, u2]."""
    return max(0.0, min(u1, u2) - max(l1, l2))


def range_criteria(lo: float, hi: float, ref: dict, n_kept: int, n: int) -> dict:
    """Bounds, kept fraction, resolution and tail coverage of the range [lo, hi].

    The resolution is the share of the range inside the true [P1, P99]. With
    equal width bins it is also the share of the bins there. The tail coverage
    is the share of the true [P1, P99] that the range covers.
    """
    p1, p99 = ref["p1"], ref["p99"]
    overlap = interval_overlap(lo, hi, p1, p99)
    return {
        "lower": lo,
        "upper": hi,
        "kept_fraction": n_kept / n,
        "resolution": overlap / (hi - lo) if hi > lo else math.nan,
        "tail_coverage": overlap / (p99 - p1),
    }


def mode_error(mode: float, ref: dict) -> float:
    """Distance from the true mode, as a share of the true P99 - P1 span."""
    return abs(mode - ref["mode"]) / (ref["p99"] - ref["p1"])


def peak_antimode(config: dict, shape: str, ref: dict) -> float | None:
    """Split point of the two peak criterion, or None when it does not apply.

    This is the true antimode of a two component mixture. For a unimodal
    control shape it is a point halfway between the mode and P99. Two peaks
    found around it are false positives.
    """
    if "antimode" in ref:
        return ref["antimode"]
    if shape in config.get("peak_controls", []):
        return ref["mode"] + 0.5 * (ref["p99"] - ref["mode"])
    return None


def smoothed(counts: np.ndarray) -> np.ndarray:
    """Moving average over 3 bins, of the same length. The end bins average what exists."""
    c = counts.astype(float)
    num = np.convolve(c, np.ones(3), mode="same")
    den = np.convolve(np.ones_like(c), np.ones(3), mode="same")
    return num / den


def peak_detection(counts: np.ndarray, edges: np.ndarray, antimode: float) -> dict:
    """Two peak criterion on the histogram smoothed over 3 bins.

    `n_local_maxima` counts every local maximum. Noise leaves many of them,
    so the count is reported but not used. For `both_peaks`, the highest
    local maximum on each side of the antimode is taken. The two peaks are
    resolved when the lowest count between them is below the smaller peak by
    more than DIP_SDS noise sd. Under Poisson noise that sd is
    sqrt((peak + dip) / 3) for averages over 3 bins.
    """
    s = smoothed(counts)
    peaks, _ = find_peaks(np.concatenate([[-1.0], s, [-1.0]]))
    peaks = peaks - 1
    centers = (edges[:-1] + edges[1:]) / 2
    left = [p for p in peaks if centers[p] < antimode]
    right = [p for p in peaks if centers[p] > antimode]
    both = False
    if left and right:
        pl = max(left, key=lambda p: s[p])
        pr = max(right, key=lambda p: s[p])
        lower_peak = min(s[pl], s[pr])
        dip = s[pl : pr + 1].min()
        both = bool(lower_peak - dip > DIP_SDS * np.sqrt((lower_peak + dip) / 3.0))
    return {"n_local_maxima": int(len(peaks)), "both_peaks": both}


def bin_rules(x: np.ndarray, lo: float, hi: float) -> dict:
    """Number of bins over [lo, hi] given by the Sturges, Scott and Freedman Diaconis rules.

    The rules use the values inside [lo, hi] only.
    """
    w = x[(x >= lo) & (x <= hi)]
    n = w.size
    sd = float(np.std(w, ddof=1)) if n > 1 else 0.0
    q1, q3 = np.percentile(w, [25.0, 75.0]) if n else (0.0, 0.0)
    width = hi - lo

    def n_from_width(h):
        return int(math.ceil(width / h)) if h > 0 and width > 0 else 1

    return {
        "lower": lo,
        "upper": hi,
        "n_kept": n,
        "sturges": int(math.ceil(math.log2(n)) + 1) if n else 1,
        "scott": n_from_width(3.49 * sd * n ** (-1 / 3)) if n else 1,
        "freedman_diaconis": n_from_width(2.0 * (q3 - q1) * n ** (-1 / 3)) if n else 1,
    }
