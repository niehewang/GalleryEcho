"""Symmetric gallery selection and permutation rank inference."""

import numpy as np
from scipy.sparse import csr_matrix

PANELS = ("Repeat", "Dispersion", "Peak", "Random")
READS = ("Cos", "Sign", "Distance", "Dot")
BUDGETS = (8, 16, 32, 64)


def counts(rank):
    # rank has shape [models,4,n,20]. No cross-site item correspondence is read.
    M, R, n, k = rank.shape
    assert R == 4 and k >= 10 and 64 <= n <= 2000
    z = rank[..., :10]
    assert (
        z.dtype.kind in "iu" and z.min() >= 0 and (np.diff(np.sort(z, axis=-1), axis=-1) > 0).all()
    )
    index = tuple(a.astype("int32") for a in np.triu_indices(n, 1))
    out = np.empty((M, R, len(index[0])), np.uint8)
    for a in range(M):
        for r in range(R):
            _, u = np.unique(z[a, r].ravel(), return_inverse=True)
            x = csr_matrix(
                (np.ones(n * 10, np.uint8), u.ravel(), np.arange(n + 1) * 10),
                shape=(n, int(u.max()) + 1),
            )
            out[a, r] = (x @ x.T).toarray()[index]
    return out, index


def prior(x):
    assert x.shape[:2] == (19, 4) and 0 <= x.min() <= x.max() <= 10
    total = x.sum(1, dtype=np.int32)
    return (
        total.min(0),
        total.max(0),
        x.sum(0, dtype=np.int32),
        (total * total).sum(0, dtype=np.int32),
        (x * x).sum((0, 1), dtype=np.int32),
    )


def weights(summary, one):
    mn, mx, s, s2, u = summary
    x = one.astype(np.int32)
    t = x.sum(0, dtype=np.int32)
    v = s + x
    z = v.sum(0, dtype=np.int32)
    # First two weights scaled down by the common strictly positive factor 20.
    spread = 20 * (s2 + t * t) - z * z
    noise = 20 * (u + (x * x).sum(0, dtype=np.int32)) - (v * v).sum(0, dtype=np.int32)
    peak = np.maximum(20 * np.maximum(t, mx) - z, z - 20 * np.minimum(t, mn))
    return spread - noise, spread, peak


def match(w, index, budget=64):
    L, R = index
    assert w.shape == L.shape == R.shape and w.dtype.kind == "i"
    b = min(len(w), 4096)
    while True:
        cut = np.partition(w, -b)[-b]
        above = np.flatnonzero(w > cut)
        top = np.sort(np.r_[above, np.flatnonzero(w == cut)[: b - len(above)]])
        seen = set()
        q = []
        for i in top[np.argsort(-w[top], kind="stable")]:
            a, c = int(L[i]), int(R[i])
            if a not in seen and c not in seen:
                seen.update([a, c])
                q.extend((a, c))
                if len(q) == budget:
                    return q
        if b == len(w):
            raise ValueError("not enough edges")
        b = min(3 * b, len(w))


def enroll(peers, owners, index, n, cfg):
    assert peers.shape[:2] == (19, 4) and owners.shape[:2] == (16, 4)
    info = prior(peers)
    ids = np.empty((4, 16, 64), np.int32)
    X = np.empty((4, 16, 20, 4, 32), np.uint8)
    for j, a in enumerate(owners):
        for p, w in enumerate(weights(info, a)):
            ids[p, j] = match(w, index)
        ids[3, j] = np.random.default_rng(980000 + cfg * 100 + j).permutation(n)[:64]
        for p in range(4):
            q = ids[p, j]
            assert len(set(q)) == 64 and 0 <= q.min() and q.max() < n
            i, k = np.sort(q.reshape(32, 2), axis=1).T
            where = i * (2 * n - i - 1) // 2 + k - 1 - i
            X[p, j, 0] = a[:, where]
            X[p, j, 1:] = peers[:, :, where]
    return X, ids


def intersections(y):
    return (y[..., ::2, :, None] == y[..., 1::2, None, :]).sum((-1, -2))


def projections(x, h):
    # Inputs [20,4,m] and [site,response,m]. Axes of output [read,site,response,registrant].
    X = x.astype("int64").sum(1)
    z = X.sum(0)
    d = 20 * X - z
    y = 80 * h.astype("int64") - z
    dot = y @ d.T
    norm = np.sqrt((d * d).sum(1))
    cos = np.divide(dot, norm, out=np.zeros(dot.shape), where=norm > 0)
    sign = y @ np.sign(d).T
    distance = -((y[..., None, :] - d) ** 2).sum(-1)
    return np.round(np.stack([cos, sign, distance, dot]), 9)


def replay(X, ids, answers):
    n = answers.shape[2]
    assert answers.shape == (64, 3, n, 10) and np.all(
        np.diff(np.sort(answers, axis=-1), axis=-1) > 0
    )
    ht = np.empty((4, 16, 3, 34, 32), np.uint8)
    z = np.empty((4, 4, 4, 16, 3, 34, 20))
    for j in range(16):
        y = answers[[j, *range(16, 48), 48 + j]].transpose(1, 0, 2, 3)
        for p in range(4):
            t = intersections(y[:, :, ids[p, j]])
            ht[p, j] = t
            for bi, b in enumerate(BUDGETS):
                z[p, :, bi, j] = projections(X[p, j, :, :, : b // 2], t[:, :, : b // 2])
    assert np.isfinite(z).all()
    return ht, z
