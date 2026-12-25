"""Proxy-gallery transfer of pair contrasts. No access to any target response.
Fit once per configuration on six reference models. No file, device or network I/O.
BLAS should be single threaded. Requires NumPy and SciPy.
"""

import numpy as np
from scipy.sparse import csr_matrix

DEPTHS = (1, 2, 5, 10, 20)
METHODS = ("Transfer", "Ranks", "Cosine", "Uncentered", "Single", "Delta", "Deep", "Gap")
COLUMNS = ("r1", "r2", "r5", "r10", "r20", "c2", "c4", "c8")
_RIDGE = 0.01
_TILE = 32768
_DEPTH = np.asarray(DEPTHS, dtype=np.float64)


def _check(r, v):
    if r.ndim != 3 or r.shape[0] != 4 or r.shape[-1] != 20 or r.dtype.kind not in "iu":
        raise ValueError("expected four local lists of depth 20 per candidate")
    if r.min() < 0 or (np.diff(np.sort(r, axis=-1), axis=-1) == 0).any():
        raise ValueError("illegal identifier or duplicated item within one list")
    if v.ndim != 2 or len(v) != r.shape[1] or not 1 <= v.shape[1] <= 4096 or v.dtype.kind != "f":
        raise ValueError("latent dimension")
    if not np.allclose(np.linalg.norm(v, axis=-1), 1.0, rtol=0, atol=1e-4):
        raise ValueError("expected normalized finite vectors")
    if not 2 <= len(v) <= 2000:
        raise ValueError("candidate count must be 2 to 2000")


def _features(r, v, index, out, c):
    _check(r, v)
    a = v.astype(np.float64)
    c[:] = (a @ a.T)[index]
    n = len(v)
    for j, rank in enumerate(r):
        # Only local equalities matter, with one independent codebook per list collection.
        _, inv = np.unique(rank.ravel(), return_inverse=True)
        z = inv.reshape(n, 20).astype(np.int32)
        for t, k in enumerate(DEPTHS):
            x = csr_matrix(
                (np.ones(n * k, np.uint8), z[:, :k].ravel(), np.arange(n + 1, dtype=np.int32) * k),
                shape=(n, int(z.max()) + 1),
            )
            # Dot products are at most 20. The use of uint8 is safe even for complete overlap.
            out[j, t] = (x @ x.T).toarray()[index]


def _powers(c):
    p = np.maximum(c, 0.0) ** 2
    q = p * p
    return np.stack((p, q, q * q), axis=-2)


def _train(raw, c):
    # Sufficient statistics of the exact leave-one-gallery-out regression.
    # The last five columns are the held-out responses for all five target depths.
    E = c.shape[1]
    base = np.zeros((13, 13), dtype=np.float64)
    contrast = np.zeros_like(base)
    tot = np.zeros(13)
    N = 6 * 4 * E
    for i in range(0, E, _TILE):
        end = min(E, i + _TILE)
        u = raw[:, :, :, i:end]
        s = u.sum(axis=1, dtype=np.int16)
        z = np.empty((6, 13, end - i))
        z[:, 5:8] = _powers(c[:, i:end])
        for j in range(4):
            z[:, :5] = (s - u[:, j]) / (3 * _DEPTH[None, :, None])
            z[:, 8:] = u[:, j] / _DEPTH[None, :, None]
            avg = z.mean(axis=0)
            tot += avg.sum(axis=1) * 6
            a = z.transpose(1, 0, 2).reshape(13, -1)
            base += a @ a.T
            # Explicit subtraction prevents cancellation when all reference responses nearly agree.
            centered = (z - avg[None]).transpose(1, 0, 2).reshape(13, -1)
            contrast += centered @ centered.T
    avg = tot / N
    global_cov = base / N - np.outer(avg, avg)
    cov = contrast / N
    return cov, global_cov


def _solve(cov, cols):
    # Scale-aware ridge: standardized coefficients receive an equal penalty.
    beta = np.zeros((8, 5), dtype=np.float64)
    idx = np.array([i for i in cols if cov[i, i] > 1e-14], dtype=np.int64)
    if len(idx):
        xx = cov[np.ix_(idx, idx)]
        xy = cov[idx, 8:]
        sd = np.sqrt(xx.diagonal())
        a = xx / sd[:, None] / sd[None, :] + _RIDGE * np.eye(len(idx))
        beta[idx] = np.linalg.solve(a, xy / sd[:, None]) / sd[:, None]
    return beta


def _coeff(cov, global_cov):
    result = dict(
        Transfer=_solve(cov, range(8)),
        Ranks=_solve(cov, range(5)),
        Cosine=_solve(cov, range(5, 8)),
        Uncentered=_solve(global_cov, range(8)),
        Single=np.zeros((8, 5), dtype=np.float64),
    )
    for j in range(5):
        result["Single"][j, j] = _solve(cov, [j])[j, j]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("fit")
    return result


def _choose(index, w, budget):
    # Exact descending greedy order, then pair-index order, including ties at the cutoff.
    left, right = index
    keep = min(len(w), 1024)
    while True:
        cutoff = np.partition(w, len(w) - keep)[len(w) - keep]
        a = np.flatnonzero(w > cutoff)
        b = np.sort(np.r_[a, np.flatnonzero(w == cutoff)[: keep - len(a)]])
        # Negation is safe since all caller scores are signed or float.
        order = b[np.argsort(-w[b], kind="stable")]
        used = set()
        answer = []
        for edge in order:
            i, j = int(left[edge]), int(right[edge])
            if i not in used and j not in used:
                used.update([i, j])
                answer.append(edge)
                if 2 * len(answer) == budget:
                    return np.asarray(answer)
        if keep == len(w):
            raise RuntimeError("incomplete match")
        keep = min(keep * 2, len(w))


class _State:
    def __init__(self, raw, c, index, cov, global_cov):
        self._raw = raw
        self._index = index
        self._n = int(index[1][-1] + 1)
        self._sum = raw.sum(axis=(0, 1), dtype=np.int16)
        self._mean = c.mean(axis=0)
        self._powers = np.zeros((3, c.shape[1]))
        for v in c:
            self._powers += _powers(v)
        self._powers /= 6
        self._cov = cov
        self._global = global_cov
        self._beta = _coeff(cov, global_cov)

    def report(self):
        """Fitted coefficients and moment matrices, JSON-compatible. No query vectors."""
        return dict(
            n=self._n,
            depths=list(DEPTHS),
            ridge=_RIDGE,
            columns=list(COLUMNS),
            samples=24 * len(self._mean),
            models=6,
            galleries=4,
            centered=self._cov.tolist(),
            uncentered=self._global.tolist(),
            coefficients={name: coef.tolist() for name, coef in self._beta.items()},
        )

    def plan(self, owner, vectors, budget=32, depths=(1, 2, 5, 10)):
        """Return plans[k][method]. Each selected pair is contiguous in ids.
        Use direction for predicted orientation, or sign(numerator) for the ordinary Echo ablation.
        Signs are applied only after selecting pairs. No dependence on the test responses.
        """
        if not isinstance(budget, (int, np.integer)) or budget % 2 or not 2 <= budget <= self._n:
            raise ValueError("budget must be even and feasible")
        levels = tuple(depths)
        if not levels or any(k not in DEPTHS for k in levels) or len(set(levels)) != len(levels):
            raise ValueError("target depths")
        owner, vectors = np.asarray(owner), np.asarray(vectors)
        if len(vectors) != self._n:
            raise ValueError("owner/peer size")
        o = np.empty(self._raw.shape[1:], dtype=np.uint8)
        c = np.empty_like(self._mean)
        _features(owner, vectors, self._index, o, c)
        D = 6 * o.sum(axis=0, dtype=np.int16) - self._sum
        gap = c - self._mean
        X = np.empty((8, D.shape[1]), dtype=np.float64)
        X[:5] = D / (24 * _DEPTH[:, None])
        X[5:] = _powers(c) - self._powers
        left, right = self._index
        deep_idx = _choose(self._index, np.abs(D[4]), budget)
        gap_idx = _choose(self._index, np.abs(gap), budget)
        bundle = {}
        for depth in levels:
            k = int(depth)
            t = DEPTHS.index(k)
            delta_idx = _choose(self._index, np.abs(D[t]), budget)
            by_name = {}
            for method in METHODS:
                if method == "Delta":
                    idx = delta_idx
                    pred = D[t, idx] / 24.0
                elif method == "Deep":
                    idx = deep_idx
                    pred = D[4, idx] / 24.0
                elif method == "Gap":
                    idx = gap_idx
                    pred = gap[idx]
                elif method == "Single":
                    coeff = self._beta[method][t, t]
                    idx = (
                        delta_idx if coeff != 0 else _choose(self._index, np.zeros(len(c)), budget)
                    )
                    pred = coeff * D[t, idx] / 24.0
                else:
                    # Quantize to a trillionth of a hit before sorting for a reproducible tie rule.
                    fitted = np.round(k * (self._beta[method][:, t] @ X), 12)
                    if not np.isfinite(fitted).all():
                        raise ArithmeticError("predict")
                    idx = _choose(self._index, np.abs(fitted), budget)
                    pred = fitted[idx]
                ids = np.stack([left[idx], right[idx]], axis=1).ravel()
                raw = np.concatenate(
                    [o[None, :, t, :][:, :, idx], self._raw[:, :, t, :][:, :, idx]], axis=0
                )
                assert raw.shape == (7, 4, budget // 2)
                assert len(np.unique(ids)) == budget
                by_name[method] = dict(
                    ids=ids.tolist(),
                    raw=raw.tolist(),
                    numerator=D[t, idx].tolist(),
                    cosdiff=gap[idx].tolist(),
                    deep=D[4, idx].tolist(),
                    weight16=int(np.abs(D[t, idx[:8]]).sum()),
                    direction=np.sign(pred).astype(int).tolist(),
                    prediction=pred.tolist(),
                )
            bundle[k] = by_name
        return bundle


def fit(local, vectors):
    """Fit using only six reference models on four inventories, with no owners or test data.
    local has shape [6,4,n,20], vectors shape [6,n,d]. Both in the same candidate order.
    """
    local, vectors = np.asarray(local), np.asarray(vectors)
    if local.ndim != 4 or vectors.ndim != 3 or len(local) != 6 or len(vectors) != 6:
        raise ValueError("expected exactly six reference models")
    _check(local[0], vectors[0])
    n = local.shape[2]
    index = tuple(x.astype(np.int32) for x in np.triu_indices(n, 1))
    E = n * (n - 1) // 2
    raw = np.empty((6, 4, 5, E), dtype=np.uint8)
    c = np.empty((6, E), dtype=np.float64)
    for m in range(6):
        _features(local[m], vectors[m], index, raw[m], c[m])
    cov, global_cov = _train(raw, c)
    return _State(raw, c, index, cov, global_cov)
