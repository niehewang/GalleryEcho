"""One reference Gram versus a stack of aligned Grams."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

KEYS = (
    "LinearCKA",
    "AngularProcrustes",
    "mNN",
    "RSA",
    "SAC",
    "ModelDiff",
    "U-CenteredCKA",
    "Pearson",
)
_EPS = np.finfo(np.float64).eps


def _check(G, H):
    g, h = np.asarray(G), np.asarray(H)
    if g.ndim != 2 or g.shape[0] < 8 or g.shape[0] != g.shape[1]:
        raise ValueError("expected a square reference Gram with n >= 8")
    if h.ndim != 3 or h.shape[0] == 0 or h.shape[1:] != g.shape:
        raise ValueError("expected nonempty M x n x n targets with matching query counts")
    for raw in (g, h):
        if raw.dtype.kind not in "iuf" or (raw.dtype.kind == "f" and raw.itemsize < 4):
            raise ValueError("expected real integers or floating point of at least 32 bits")

    def tolerance(a):
        return (
            4 * np.finfo(np.float32).eps if a.dtype.kind == "f" and a.itemsize == 4 else 64 * _EPS
        )

    n = len(g)
    x = np.empty((len(h) + 1, n, n), dtype=np.float64)
    x[0], x[1:] = g, h
    tol = np.full(len(x), tolerance(h), dtype=np.float64)
    tol[0] = tolerance(g)
    if not np.isfinite(x).all():
        raise ValueError("Gram contains nonfinite entries")
    if (np.abs(x.diagonal(axis1=1, axis2=2) - 1).max(axis=1) > tol).any():
        raise ValueError("Gram must have unit diagonal")
    if (np.abs(x).max(axis=(1, 2)) > 1 + tol).any():
        raise ValueError("unit Gram entries must have magnitude <= 1")
    transposed = x.swapaxes(1, 2)
    if (np.abs(x - transposed).max(axis=(1, 2)) > tol).any():
        raise ValueError("Gram must be symmetric")
    x = (x + transposed) * 0.5
    i = np.arange(n)
    x[:, i, i] = 1.0
    if (np.linalg.eigvalsh(x)[:, 0] < -n * tol).any():
        raise ValueError("Gram must be positive semidefinite")
    return x


def _cos(x, lower=-1.0):
    """Rows are independent flattened statistics. Undefined norms yield exact zero."""
    x = x.reshape(len(x), -1)
    norm = np.linalg.norm(x, axis=1)
    bad = norm == 0
    unit = x / np.where(bad, 1.0, norm)[:, None]
    score = (unit[0] * unit[1:]).sum(axis=1)
    np.clip(score, lower, 1.0, out=score)
    missing = bad[0] | bad[1:]
    score[missing] = 0
    return score, missing


def _center_vector(x):
    shifted = x - x.min(axis=1, keepdims=True)
    return shifted - shifted.mean(axis=1, keepdims=True)


def _angular(a):
    """Thin positive-eigenspace factors per rank, then exact batched singular values."""
    d, v = np.linalg.eigh(a)
    keep = (d[:, -1:] > 0) & (d > 16 * _EPS * a.shape[1] * d[:, -1:])
    ranks = keep.sum(axis=1)
    bad = (ranks[0] == 0) | (ranks[1:] == 0)
    values = np.zeros(len(a) - 1)
    if ranks[0] == 0:
        return values, bad
    d[~keep] = 0
    weights = d.sum(axis=1)
    weights[ranks == 0] = 1
    v *= np.sqrt(d / weights[:, None])[:, None, :]
    lhs = v[0, :, -ranks[0] :].T
    # Positive eigenvalues are the last r columns. Never form a squared singular-value problem.
    for rank in np.unique(ranks[1:]):
        if rank:
            idx = np.flatnonzero(ranks[1:] == rank)
            cross = lhs @ v[idx + 1, :, -rank:]
            values[idx] = np.linalg.svd(cross, compute_uv=False).sum(axis=1)
    np.clip(values, 0.0, 1.0, out=values)
    return values, bad


def _mnn(x, diag):
    n = x.shape[1]
    q = min(5, n - 1)
    work = x.copy()
    work[:, diag, diag] = -np.inf
    cutoff = np.partition(work, n - q, axis=2)[:, :, n - q, None]
    above, ties = work > cutoff, work == cutoff
    probability = (q - above.sum(axis=2, keepdims=True)) / ties.sum(axis=2, keepdims=True)
    p = above + ties * probability
    return (p[0] * p[1:]).sum(axis=(1, 2)) / (n * q)


def compare(G, H):
    """Return float64 scores[M,8], bool undefined[M,8], bool constant[M,2] in G,H order."""
    x = _check(G, H)
    m, n = len(x) - 1, x.shape[1]
    diag = np.arange(n)
    a, b = np.triu_indices(n, 1)
    upper = np.ascontiguousarray(x[:, a, b])
    low = upper.min(axis=1)
    spread = upper.max(axis=1) - low
    constant = np.empty((m, 2), dtype=bool)
    constant[:, 0], constant[:, 1] = spread[0] == 0, spread[1:] == 0
    scores = np.empty((m, len(KEYS)), dtype=np.float64)
    undefined = np.zeros_like(scores, dtype=bool)

    shifted = x - 1.0
    mu = shifted.mean(axis=2)
    centered = shifted - (mu[:, :, None] + mu[:, None, :]) + mu.mean(axis=1)[:, None, None]
    scores[:, 0], undefined[:, 0] = _cos(centered, 0.0)
    scores[:, 1], undefined[:, 1] = _angular(centered)
    scores[:, 2] = _mnn(x, diag)
    ranks = rankdata(upper, method="average", axis=1)
    scores[:, 3], undefined[:, 3] = _cos(_center_vector(ranks))
    scores[:, 4] = -2.0 * np.abs(upper[0] - upper[1:]).sum(axis=1) / (n * n)
    scores[:, 5], undefined[:, 5] = _cos(1.0 - upper)

    k = x - low[:, None, None]
    k[:, diag, diag] = 0.0
    r = k.sum(axis=2) / (n - 2)
    u = k - (r[:, :, None] + r[:, None, :]) + (r.sum(axis=1) / (n - 1))[:, None, None]
    u[:, diag, diag] = 0.0
    u[np.abs(u).max(axis=(1, 2)) <= 64 * _EPS * n * spread] = 0.0
    scores[:, 6], undefined[:, 6] = _cos(u)
    scores[:, 7], undefined[:, 7] = _cos(_center_vector(upper))
    return scores, undefined, constant
