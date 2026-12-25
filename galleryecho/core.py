"""Compact reference implementation for the primary contrast and the rank test.
Inputs are integer arrays of rankings, with the desired prefix already retained.
There is no ID alignment outside a single model and a single gallery.
Requires NumPy. Suited to verifying selected examples and small pools.
"""

from itertools import combinations
import numpy as np


def _counts(lists, edges):
    lists = np.asarray(lists)
    if lists.ndim < 2 or lists.dtype.kind not in "iu" or not lists.shape[-1] or not lists.shape[-2]:
        raise ValueError("expected query by depth array of integer identifiers")
    if np.any(np.diff(np.sort(lists, axis=-1), axis=-1) == 0):
        raise ValueError("repeated item within a list")
    edges = np.asarray(edges)
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or edges.min() < 0
        or edges.max() >= lists.shape[-2]
    ):
        raise ValueError("invalid pair index")
    out = np.empty((*lists.shape[:-2], len(edges)), np.int64)
    for start in range(0, len(edges), 1024):
        i, j = edges[start : start + 1024].T
        out[..., start : start + len(i)] = (lists[..., i, :, None] == lists[..., j, None, :]).sum(
            axis=(-1, -2)
        )
    return out


def _greedy(edges, weight, budget):
    selected = []
    used = set()
    for i in np.argsort(-weight, kind="stable"):
        if not used.intersection(edges[i]):
            selected.append(i)
            used.update(edges[i])
            if len(used) == budget:
                return np.asarray(selected)
    raise ValueError("budget exceeds the feasible set")


def enroll(local, budget=16, rank_test=False):
    """local has shape (registrants, four galleries, candidates, depth).
    For the primary score put the source first, then six peers. For the rank
    test pass all 20 rows and predesignate a claim index before computing scores.
    """
    z = np.asarray(local)
    if z.ndim != 4 or z.shape[:2] != (20 if rank_test else 7, 4):
        raise ValueError("registrants/galleries")
    n, k = z.shape[-2:]
    if k > 20 or budget < 2 or budget % 2 or budget > n:
        raise ValueError("depth or budget")
    edges = np.array(list(combinations(range(n), 2)), dtype=np.int64)
    x = _counts(z, edges)
    if rank_test:
        t = 20 * x - x.sum(axis=0)
        w = ((t.sum(1) ** 2) - (t**2).sum(1)).sum(0)
    else:
        w = np.abs(6 * x[0].sum(0) - x[1:].sum((0, 1)))
    select = _greedy(edges, w, budget)
    return edges[select].ravel(), x[..., select]


def observed(replies):
    """Submit images in the order returned by enroll. Pass just those B lists."""
    a = np.asarray(replies)
    if a.ndim != 2 or len(a) % 2:
        raise ValueError("queries must come in pairs")
    return _counts(a, np.arange(len(a)).reshape(-1, 2))


def signed(x, h):
    """Score one response or an array of responses given selected registration counts."""
    x = np.asarray(x, dtype=np.int64)
    u = x[1:].sum((0, 1))
    return ((np.asarray(h) - u / 24) * np.sign(6 * x[0].sum(0) - u)).mean(-1)


def rank_p(x, h):
    """Return a conservative p value for each row for one response."""
    x = np.asarray(x, dtype=np.int64)
    if x.ndim != 3 or x.shape[:2] != (20, 4):
        raise ValueError("rank test requires 20 rows")
    d = (20 * x - x.sum(0)).sum(1)
    y = 80 * np.asarray(h, dtype=np.int64) - x.sum((0, 1))
    denom = np.linalg.norm(d, axis=1)
    s = np.divide(d @ y, denom, out=np.zeros(20), where=denom > 0).round(9)
    return (s[:, None] >= s[None, :]).mean(0)
