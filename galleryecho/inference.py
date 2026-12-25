"""Conditional model-verification AUC, crossed bootstrap, calibration and pooled ROC.

Axes are (methods, owners, fixed galleries, services). In evaluation panels,
column zero is the matched positive and the other columns identify common null
models across the entire panel. Calibration panels contain only held-out nulls.
"""

from __future__ import annotations

import operator

import numpy as np


ATOL = 1e-12


def _panel(x, *, calibration_only=False):
    if np.ma.isMaskedArray(x):
        raise ValueError("masked scores are not a complete panel")
    a = np.asarray(x)
    if a.ndim != 4 or min(a.shape) == 0 or (not calibration_only and a.shape[-1] < 2):
        raise ValueError("need a complete four-axis panel and at least one null model")
    if a.dtype.kind not in "iuf":
        raise ValueError("expected real scores")
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("all scores must be finite")
    return a


def _integer(value, low, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"invalid {name}")
    value = operator.index(value)
    if value < low:
        raise ValueError(f"{name} must be at least {low}")
    return value


def _labels(a):
    m, o, g, cols = a.shape
    return {
        "methods": m,
        "owners": o,
        "fixed_galleries": g,
        "null_models": cols - 1,
        "positives_per_method": o * g,
        "negative_scores_per_method": o * g * (cols - 1),
    }


def _pooled_tolerance_auc(positive, negative):
    """Count pooled strict wins and half-ties via two binary searches.

    Use direct differences in the searches to preserve the floating boundary.
    """
    x = positive.ravel()
    y = np.sort(negative.ravel())

    def count(wins_only):
        lo = np.zeros(len(x), dtype=np.int64)
        hi = np.full(len(x), len(y), dtype=np.int64)
        while np.any(lo < hi):
            mid = (lo + hi) // 2
            with np.errstate(over="ignore"):
                d = x - y[np.minimum(mid, len(y) - 1)]
            move_right = d > ATOL if wins_only else d >= -ATOL
            lo = np.where(move_right & (lo < hi), mid + 1, lo)
            hi = np.where(move_right, hi, mid)
        return int(lo.sum())

    return (count(True) + count(False)) / (2 * len(x) * len(y))


def _cluster_frequencies(rng, r, n):
    draws = rng.integers(n, size=(r, n), dtype=np.int64)
    draws += n * np.arange(r, dtype=np.int64)[:, None]
    return np.bincount(draws.ravel(), minlength=r * n).reshape(r, n)


def _bootstrap(units, seed, repetitions):
    # units[m,o,k] holds twice the number of wins, including half-ties,
    # summed over all fixed galleries. One shared resample per method panel.
    methods, owners, nulls = units.shape
    child = np.random.SeedSequence(seed).spawn(2)
    owner_rng, null_rng = [np.random.Generator(np.random.PCG64(s)) for s in child]
    cells = units.reshape(methods, owners * nulls).astype(np.float64)
    batch = max(1, min(512, 1048576 // (owners * nulls)))
    totals = np.empty((repetitions, methods), dtype=np.float64)
    for start in range(0, repetitions, batch):
        r = min(batch, repetitions - start)
        wo = _cluster_frequencies(owner_rng, r, owners)
        wk = _cluster_frequencies(null_rng, r, nulls)
        weights = (wo[:, :, None] * wk[:, None, :]).reshape(r, owners * nulls)
        totals[start : start + r] = weights.astype(np.float64) @ cells.T
    return totals


def _ci(totals, scale):
    return (np.quantile(totals, [0.025, 0.975], method="linear") / scale).tolist()


def _contrast(totals, draws, scale, j):
    return {
        "reference": 0,
        "other": j,
        "difference": float((totals[0] - totals[j]) / scale),
        "ci95": _ci(draws[:, 0] - draws[:, j], scale),
    }


def _strongest(totals, draws, scale):
    if len(totals) == 1:
        return None
    observed = int(totals[1:].max())
    winners = np.flatnonzero(totals[1:] == observed) + 1
    best = draws[:, 1:].max(axis=1)
    gap = draws[:, 0] - best
    tied = draws[:, 1:] == best[:, None]
    multiplicity = tied.sum(axis=1)
    return {
        "observed_best_methods": winners.tolist(),
        "observed_advantage": float((totals[0] - observed) / scale),
        "fixed_winner": _contrast(totals, draws, scale, int(winners[0])),
        "reselected_ci95": _ci(gap, scale),
        "reselected_positive_fraction": float(np.mean(gap > 0)),
        "reselected_zero_fraction": float(np.mean(gap == 0)),
        "reselected_negative_fraction": float(np.mean(gap < 0)),
        "bootstrap_tied_best_fraction": float(np.mean(multiplicity > 1)),
        "bootstrap_best_share_methods_1_onward": (tied / multiplicity[:, None]).mean(0).tolist(),
        "diagnostic_only": True,
        "limitation": "Data-selected maximum. No simultaneous or post-selection coverage claim.",
    }


def infer(scores, seed=18720, repetitions=5000):
    """Summarize matched AUC and paired percentile intervals for 0 minus j."""
    a = _panel(scores)
    seed = _integer(seed, 0, "seed")
    repetitions = _integer(repetitions, 2, "repetitions")
    methods, owners, galleries, cols = a.shape
    nulls = cols - 1
    with np.errstate(over="ignore"):
        d = a[..., :1] - a[..., 1:]
    # Two points for a win, one for |difference| <= ATOL, zero otherwise.
    twice = (d > ATOL).astype(np.uint8) + (d >= -ATOL)
    units = twice.sum(axis=2, dtype=np.int64)
    totals = units.sum(axis=(1, 2))
    draws = _bootstrap(units, seed, repetitions)
    scale = 2 * owners * galleries * nulls
    records = []
    for m in range(methods):
        table = twice[m].sum(axis=2, dtype=np.int64)
        records.append(
            {
                "method": m,
                "auc": float(totals[m] / scale),
                "auc_by_owner_gallery": (table / (2 * nulls)).tolist(),
                "auc_by_owner": (table.sum(axis=1) / (2 * galleries * nulls)).tolist(),
                "auc_by_gallery": (table.sum(axis=0) / (2 * owners * nulls)).tolist(),
                "ci95": _ci(draws[:, m], scale),
                "wins": int(np.count_nonzero(twice[m] == 2)),
                "ties": int(np.count_nonzero(twice[m] == 1)),
                "comparisons": scale // 2,
                "pooled_auc_tol": _pooled_tolerance_auc(a[m, ..., 0], a[m, ..., 1:]),
            }
        )
    return {
        "dimensions": _labels(a),
        "tie_atol": ATOL,
        "methods": records,
        "estimand": "Mean of within-owner, within-gallery AUCs with equal cell weights.",
        "pooled_diagnostic": "pooled_auc_tol compares every positive to every null across all cells.",
        "bootstrap": {
            "seed": seed,
            "repetitions": repetitions,
            "interval": "95% pointwise percentile, linear",
            "units": "Owners and null models independently resampled with replacement.",
            "fixed": "Same sampled indices across methods and galleries. Galleries fixed.",
            "singleton_axes": [
                k for k, size in (("owners", owners), ("null_models", nulls)) if size == 1
            ],
            "limitations": "Conditional on gallery and upstream choices. Requires distinct exchangeable "
            "owners and distinct exchangeable null models in consistent column order.",
        },
        "contrasts": [_contrast(totals, draws, scale, j) for j in range(1, methods)],
        "strongest": _strongest(totals, draws, scale),
    }


def calibration(scores, calib, alpha=0.05):
    """One-sided matched split-conformal decisions with conservative ties."""
    a = _panel(scores)
    reference = _panel(calib, calibration_only=True)
    if a.shape[:3] != reference.shape[:3]:
        raise ValueError("calibration method, owner and gallery axes must match")
    if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha):
        raise ValueError("expected scalar alpha")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    n = reference.shape[-1]
    # Enumerate attainable p values, avoiding floor(alpha*(n+1)) rounding.
    rank = int(np.searchsorted(np.arange(1, n + 2) / (n + 1), alpha, side="right"))
    methods = []
    for m in range(len(a)):
        panel = a[m]
        controls = reference[m]
        with np.errstate(over="ignore"):
            d = panel[..., :1] - controls
        pos_p = (1 + np.count_nonzero(d <= ATOL, axis=-1)) / (n + 1)
        if rank:
            threshold = np.partition(controls, n - rank, axis=-1)[..., n - rank]
            with np.errstate(over="ignore"):
                delta = panel - threshold[..., None]
            accepted = delta > ATOL
            on_cutoff = np.abs(delta) <= ATOL
            cutoff = threshold.tolist()
        else:
            accepted = on_cutoff = np.zeros(panel.shape, dtype=bool)
            cutoff = None
        if not np.array_equal(accepted[..., 0], pos_p <= alpha):
            raise ArithmeticError("rank cutoff disagrees with conservative p-values")
        pos, neg = accepted[..., 0], accepted[..., 1:]
        methods.append(
            {
                "method": m,
                "tpr": float(pos.mean()),
                "fpr": float(neg.mean()),
                "true_positives": int(pos.sum()),
                "positives": int(pos.size),
                "false_positives": int(neg.sum()),
                "negatives": int(neg.size),
                "tpr_by_owner": pos.mean(axis=1).tolist(),
                "fpr_by_owner": neg.mean(axis=(1, 2)).tolist(),
                "tpr_by_gallery": pos.mean(axis=0).tolist(),
                "fpr_by_gallery": neg.mean(axis=(0, 2)).tolist(),
                "fpr_by_null": neg.mean(axis=(0, 1)).tolist(),
                "positive_p_by_owner_gallery": pos_p.tolist(),
                "cutoff_by_owner_gallery": cutoff,
                "positive_ties_at_cutoff": int(on_cutoff[..., 0].sum()),
                "negative_ties_at_cutoff": int(on_cutoff[..., 1:].sum()),
            }
        )
    return {
        "dimensions": _labels(a),
        "methods": methods,
        "alpha": alpha,
        "tie_atol": ATOL,
        "n_calibration": n,
        "minimum_p": 1 / (n + 1),
        "reachable": bool(rank),
        "rank_from_top": rank or None,
        "max_calibration_ge_with_ties": rank - 1 if rank else None,
        "attainable_level": rank / (n + 1),
        "rule": "p=(1+count(test-calibration <= tolerance))/(n_calibration+1). Flag iff p <= alpha.",
        "limitations": "Requires held-out calibration nulls exchangeable with each test null in "
        "each fixed cell. Marginal control only. Reused scores are dependent.",
    }


def pooled_roc(scores):
    """Empirical pooled curves. Exact equal thresholds enter as one step.

    The initial threshold is None (above the maximum score). Each subsequent
    point includes all scores >= threshold. Use infer for matched AUC.
    """
    a = _panel(scores)
    curves = []
    for m, panel in enumerate(a):
        pos = panel[..., 0].ravel()
        neg = panel[..., 1:].ravel()
        raw = np.concatenate((pos, neg))
        order = np.argsort(-raw, kind="stable")
        values = raw[order]
        last = np.r_[values[1:] != values[:-1], True]
        positive = order < len(pos)
        tp = np.r_[0, np.cumsum(positive, dtype=np.int64)[last]]
        fp = np.r_[0, np.cumsum(~positive, dtype=np.int64)[last]]
        area = np.sum(np.diff(fp).astype(np.float64) * (tp[1:] + tp[:-1])) / (
            2 * len(pos) * len(neg)
        )
        curves.append(
            {
                "method": m,
                "thresholds": [None] + values[last].tolist(),
                "fpr": (fp / len(neg)).tolist(),
                "tpr": (tp / len(pos)).tolist(),
                "auc": float(area),
                "pooled_auc_tol": _pooled_tolerance_auc(pos, neg),
            }
        )
    return {
        "dimensions": _labels(a),
        "methods": curves,
        "tie_atol": ATOL,
        "estimand": "Pooled ROC from exact score thresholds. No owner or gallery matching.",
        "area": "auc uses exact ties. pooled_auc_tol is a separate tolerant pairwise calculation.",
    }
