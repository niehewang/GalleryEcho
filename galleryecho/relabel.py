"""Analytic ID persistence curves for disjoint query pairs.

Conditioned on fixed responses, each returned position retains its original
ID with probability q. Every other position receives its own unused ID.
Each matched collision survives with probability q**2. Independence refers
only to these synthetic position masks, never to the underlying retrievals.
"""

from __future__ import annotations

import operator

import numpy as np


def _integers(values, name, low, high):
    if np.ma.isMaskedArray(values):
        raise ValueError(f"{name} cannot have a mask")
    a = np.asarray(values)
    if a.dtype.kind not in "iu" or not a.size:
        raise ValueError(f"{name} must be a nonempty integer array")
    # Inspect range before casting unsigned types to signed 64-bit.
    if int(a.min()) < low or int(a.max()) > high:
        raise ValueError(f"{name} outside [{low}, {high}]")
    return a.astype(np.int64, copy=False)


def _inputs(hits, directions, thresholds, k):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be a positive integer")
    try:
        k = operator.index(k)
    except TypeError as exc:
        raise ValueError("k must be a positive integer") from exc
    if k < 1:
        raise ValueError("k must be a positive integer")
    h = _integers(hits, "hits", 0, k)
    if h.ndim != 4 or h.shape[2] < 2:
        raise ValueError("hits must have axes owner, gallery, positive+nulls, edge")
    o, g, _, b = h.shape
    if k > np.iinfo(np.int64).max // (4 * b):
        raise ValueError("count support exceeds signed arithmetic range")
    d = _integers(directions, "directions", -1, 1)
    t = _integers(thresholds, "thresholds", -b * k, b * k)
    if d.shape != (o, b) or t.shape != (o, g):
        raise ValueError("directions or thresholds misaligned with hits")
    pos = (d == 1)[:, None, None, :]
    neg = (d == -1)[:, None, None, :]
    # A fixed second-highest calibration score must be attainable for this
    # owner under the same signs, edge count and query depth.
    lo = -k * np.count_nonzero(d == -1, axis=1)[:, None]
    hi = k * np.count_nonzero(d == 1, axis=1)[:, None]
    if np.any((t < lo) | (t > hi)):
        raise ValueError("threshold unattainable with this owner's fixed signs")
    return (np.sum(h * pos, axis=-1), np.sum(h * neg, axis=-1), h.sum(axis=-1), t, k)


def _tables(n, p):
    """Probability mass and strict lower tails for Bin(j,p), j=0,...,n."""
    pmf = np.zeros((n + 1, n + 1), dtype=np.float64)
    pmf[0, 0] = 1.0
    for j in range(1, n + 1):
        pmf[j, :j] = (1.0 - p) * pmf[j - 1, :j]
        pmf[j, 1 : j + 1] += p * pmf[j - 1, :j]
    lower = np.zeros((n + 1, n + 2), dtype=np.float64)
    np.cumsum(pmf, axis=-1, out=lower[:, 1:])
    if not np.allclose(lower[:, -1], 1.0, rtol=0.0, atol=2e-13):
        raise ArithmeticError("binomial probability mass loss")
    return pmf, lower


def _above(a, b, cut, pmf, lower):
    """Pr[Bin(a,p)-Bin(b,p) > cut] for independent binomials."""
    support = np.arange(int(a.max()) + 1)
    # Given U=i, require V < i-cut. Accumulate the desired tail directly,
    # avoiding loss of precision from subtraction near a probability of 1.
    j = np.clip(support - cut[..., None], 0, lower.shape[1] - 1)
    x = pmf[a, : support.size]
    y = lower[b[..., None], j]
    return np.clip(np.sum(x * y, axis=-1), 0.0, 1.0)


def _equal(a, b, pmf):
    """Probability of a tie between independent binomials."""
    n = int(min(a.max(), b.max())) + 1
    return np.clip(np.sum(pmf[a, :n] * pmf[b, :n], axis=-1), 0.0, 1.0)


def _summarize(q, tp, fp, wins, ties, lost, active_lost, score_zero, return_units):
    auc = np.clip(wins + 0.5 * ties, 0.0, 1.0)
    # Within an owner and a gallery, integrate the independent positive
    # and negative masks before reducing over nulls. Do not multiply
    # marginal averages over different owners or galleries.
    units = {"fpr": fp, "auc": auc, "win": wins, "tie": ties}
    groups = {"tpr": tp}
    for prefix, z in (("", lost), ("active_", active_lost), ("score_", score_zero)):
        groups[prefix + "zero_pos"] = z[..., 0]
        units[prefix + "zero_neg"] = z[..., 1:]
        units[prefix + "both_zero"] = z[..., :1] * z[..., 1:]
        units[prefix + "auc_upper"] = 1.0 - 0.5 * units[prefix + "both_zero"]
    if (
        np.any(ties + 2e-12 < units["score_both_zero"])
        or np.any(wins + ties > 1.0 + 2e-12)
        or np.any(lost > active_lost + 2e-12)
        or np.any(active_lost > score_zero + 2e-12)
    ):
        raise ArithmeticError("inconsistent collision, cancellation or tie mass")
    groups.update({name: x.mean(axis=-1) for name, x in units.items()})
    row = {"q": q, "survival": q * q}
    row.update({name: float(x.mean()) for name, x in groups.items()})
    row["by_group"] = {name: x.tolist() for name, x in groups.items()}
    if return_units:
        row["by_comparison"] = {name: x.tolist() for name, x in units.items()}
    return row


def analyze(hits, directions, thresholds, *, k=10, return_units=False):
    """Integrate 21 ID-retention probabilities with no random sampling.

    hits[o,g,m,e] contains raw integer intersections for b disjoint pairs.
    Axis m has one matched positive followed by all independent negatives.
    directions[o,e] is in {-1,0,1}. thresholds[o,g] is the fixed integer
    second-largest *uncentered signed sum* from the calibration sample.
    A score is accepted iff strictly above this threshold. k is the original
    retrieval list length. No signs, scores or thresholds are fitted here.

    Output is JSON-compatible. Each row holds a balanced average over
    owners and galleries, plus by_group arrays of shape (owners,galleries).
    Optional by_comparison adds per-negative values to support paired reuse.
    This function cannot verify response identity or edge disjointness from
    the counts. Callers must validate these before invoking it.
    """
    plus, minus, total, cuts, k = _inputs(hits, directions, thresholds, k)
    o, g, m = total.shape
    # Difference of positive and negative services. Each mask is a fresh
    # event, even when local ID strings in different services coincide.
    a = plus[..., :1] + minus[..., 1:]
    b = minus[..., :1] + plus[..., 1:]
    n = int(max(plus.max(), minus.max(), a.max(), b.max()))
    rows = []
    for step in range(21):
        q = step / 20.0
        p = q * q
        pmf, lower = _tables(n, p)
        accepted = _above(plus, minus, cuts[..., None], pmf, lower)
        wins = _above(a, b, np.zeros_like(a), pmf, lower)
        ties = _equal(a, b, pmf)
        zero = _equal(plus, minus, pmf)
        # 0**0=1 for empty supports at q=1.
        lost = np.power(1.0 - p, total)
        active = np.power(1.0 - p, plus + minus)
        rows.append(
            _summarize(
                q, accepted[..., 0], accepted[..., 1:], wins, ties, lost, active, zero, return_units
            )
        )
    return {
        "owners": o,
        "galleries": g,
        "null_models": m - 1,
        "pairs": int(np.shape(hits)[-1]),
        "k": k,
        "threshold_rule": "uncentered signed sum strictly greater than fixed cut",
        "mask_rule": "independent ID retention per position, otherwise unique alias",
        "rows": rows,
    }
