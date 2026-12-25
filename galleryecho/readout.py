"""Comparison of response functionals on the very same ordered panels."""

import numpy as np
from . import batchmetrics

KEYS = (
    "Echo",
    "Linear",
    "AbsMatch",
    "First",
    "LatentSign",
    "DeepSign",
    "UnsignedGap",
    "RankWeighted",
) + batchmetrics.KEYS


def intersections(a):
    if a.ndim != 3 or a.dtype.kind not in "iu" or not a.size or a.min() < 0:
        raise ValueError("expected a batch of lists")
    m, n, k = a.shape
    if k > 100 or (np.diff(np.sort(a, axis=-1), axis=-1) == 0).any():
        raise ValueError("invalid list")
    flat = a.reshape(m, -1)
    idx = np.argsort(flat, kind="stable", axis=1)
    ids = np.take_along_axis(flat, idx, axis=1)
    rows = idx // k
    h = np.zeros((m, n, n), dtype=np.int16)
    pos = np.arange(n)
    h[:, pos, pos] = k
    for d in range(1, n):
        t, p = np.nonzero(ids[:, d:] == ids[:, :-d])
        if not len(t):
            break
        i, j = rows[t, p], rows[t, p + d]
        np.add.at(h, (t, i, j), 1)
        np.add.at(h, (t, j, i), 1)
    return h


def pair_rank(a, p=0.9):
    # Mean of the first k fractional overlaps weighted by (1-p)p^(d-1); normalized by finite mass.
    m, n, k = a.shape
    i = np.arange(k)
    w = (1 - p) * (p**i) / (i + 1) / (1 - p**k)
    tail = w[::-1].cumsum()[::-1]
    u = tail[np.maximum.outer(i, i)]
    return np.einsum("mbij,ij->mb", a[:, ::2, :, None] == a[:, 1::2, None, :], u, optimize=False)


def reference(local, latent, depth):
    nm, r, n, k = local.shape
    assert (nm, r) == (7, 4) and n % 2 == 0 and n >= 8
    c = intersections(local.reshape(-1, n, k)).reshape(nm, r, n, n).astype("int32")
    g = c[0].sum(0)
    u = c[1:].sum(axis=(0, 1))
    delta = g * 6 - u
    i = np.arange(0, n, 2)
    z = delta[i, i + 1]
    return dict(
        g=g / 4, u=u / 24, d=delta / 24, k=k, z=z, latent=np.sign(latent), deep=np.sign(depth)
    )


def compare(ref, results):
    m, n, k = results.shape
    assert ref["k"] == k
    i = np.arange(0, n, 2)
    h = intersections(results)
    a = h[:, i, i + 1]
    centered = h - ref["u"]
    c = centered[:, i, i + 1]
    sign = np.sign(ref["z"])
    # Subtraction of a fixed reference constant does not affect any within-owner ranking.
    scores = [
        (c * sign).mean(1),
        np.einsum("mij,ij->m", centered, ref["d"]) * 0.5,
        a.mean(1),
        (results[:, ::2, 0] == results[:, 1::2, 0]).mean(1),
        (a * ref["latent"]).mean(1),
        (a * ref["deep"]).mean(1),
        -abs(a - ref["g"][i, i + 1]).mean(1),
        (pair_rank(results) * sign).mean(1),
    ]
    extras, bad, constant = batchmetrics.compare(ref["g"] / k, h / k)
    score = np.column_stack([*scores, extras])
    assert np.isfinite(score).all()
    flags = np.column_stack([bad, constant, a.sum(1) == 0, (h.sum(axis=(1, 2)) == n * k)])
    return score, flags, a.astype("uint8")
