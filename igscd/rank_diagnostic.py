"""Separate class ranking from fraction magnitudes in two composition estimates.

Run on a local NPZ containing q (measured compositions), p0 and p1 (estimates):
    python rank_diagnostic.py example.npz
or call compare(q, p0, p1). The measured outcome is required. No parameters are fitted.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import rel_entr


def probabilities(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValueError("Expected a nonempty location-by-type matrix, at least two types.")
    if np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("A composition must be nonnegative and finite.")
    mass = x.sum(axis=1, keepdims=True)
    if np.max(np.abs(mass - 1)) > 1e-6:
        raise ValueError("Every row must sum to one. Condition on the same groups first.")
    return x / mass


def terms(a, b):
    mid = (a + b) / 2
    return (rel_entr(a, mid) + rel_entr(b, mid)) / 2


def _cross(q, scores, values):
    order = np.argsort(-scores, axis=1, kind="stable")
    a = np.take_along_axis(q, order, axis=1)
    s = np.take_along_axis(scores, order, axis=1)
    b = np.sort(values, axis=1)[:, ::-1]
    cost = terms(a, b).sum(axis=1)
    # Each share has equal chance of occupying any position in its tied block.
    # Average the per-cell divergence, not the shares, over the possible assignments.
    tied = (np.diff(s, axis=1) == 0).any(axis=1)
    for i in np.flatnonzero(tied):
        edges = np.r_[0, np.flatnonzero(np.diff(s[i]) != 0) + 1, s.shape[1]]
        cost[i] = sum(terms(a[i, lo:hi, None], b[i, None, lo:hi]).sum() / (hi - lo)
                      for lo, hi in zip(edges[:-1], edges[1:]))
    return cost


def compare(q, p0, p1):
    """Return per-location JS losses and differences (natural logarithms).

    Positive gains favor the candidate p1. Ordered pairs of type labels across the
    three matrices must be identical. Supply the same rows, endpoints and denominator.
    """
    q, p0, p1 = (probabilities(x) for x in (q, p0, p1))
    if q.shape != p0.shape or q.shape != p1.shape:
        raise ValueError("Truth and both predictions must have identical shapes.")
    e00 = terms(q, p0).sum(axis=1)
    e11 = terms(q, p1).sum(axis=1)
    e01 = _cross(q, p0, p1)
    e10 = _cross(q, p1, p0)
    order = ((e00 - e10) + (e01 - e11)) / 2
    values = ((e00 - e01) + (e10 - e11)) / 2
    return dict(raw=e00, projected=e11, raw_order_projected_values=e01,
                projected_order_raw_values=e10, total_gain=e00-e11,
                order_gain=order, values_gain=values,
                order_gain_at_projected_values=e01-e11)


def summary(q, p0, p1):
    return {k: float(v.mean()) for k, v in compare(q, p0, p1).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ arrays q, p0, p1 with aligned rows and columns")
    opts = parser.parse_args()
    with np.load(opts.input, allow_pickle=False) as d:
        print(json.dumps(summary(d["q"], d["p0"], d["p1"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
