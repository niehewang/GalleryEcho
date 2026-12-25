"""Role-blind sequential interaction. Choices see only the proxy bank and paid feedback."""

import numpy as np
from . import rank


def register(local):
    z, index = rank.counts(local)
    assert z.shape[:2] == (35, 4)
    prior = rank.prior(z[:19])
    designs = {}
    n = local.shape[2]
    for j, a in enumerate(z[19:]):
        w = rank.weights(prior, a)[0]
        edge = np.asarray(rank.match(w, index, budget=62)).reshape(31, 2)
        i, k = edge.T
        baseline = i * (2 * n - i - 1) // 2 + k - i - 1
        limit = min(4096, len(w))
        cut = np.partition(w, -limit)[-limit]
        top = np.flatnonzero(w > cut)
        ties = np.flatnonzero(w == cut)[: limit - len(top)]
        shortlist = np.union1d(np.r_[top, ties], baseline)
        x = np.concatenate([a[None], z[:19]])[:, :, shortlist]
        uv = np.array([index[0][shortlist], index[1][shortlist]]).T.copy()
        base = np.searchsorted(shortlist, baseline)
        assert np.array_equal(uv[base], edge)
        assert np.array_equal(
            rank.intersections(local[[19 + j, *range(19)]][:, :, edge.ravel(), :10]), x[:, :, base]
        )
        designs.update({f"j{j}_{k}": v for k, v in dict(x=x, uv=uv, base=base[:16]).items()})
    return designs


def proxy(x):
    assert x.shape[:2] == (20, 4)
    avg = x.mean(1)
    mu = 0.6 * avg + 0.4 * avg.mean(0)
    v = 1 + x.var(1, ddof=1).mean(0)
    a, b = np.triu_indices(20, k=1)
    h = -np.expm1(-((mu[a] - mu[b]) ** 2) / (8 * v))
    return mu, v, a, b, h


def schedule(x, uv, base, n, cases, reply):
    # No role label. Stable canonical rows make the floating-point reductions deterministic.
    order = sorted(range(20), key=lambda i: x[i].tobytes())
    mu, v, a, b, h = proxy(x[order])
    assert uv.shape == (x.shape[-1], 2) and (uv[:, 0] < uv[:, 1]).all()
    assert (np.diff(uv[:, 0] * n + uv[:, 1]) > 0).all()
    rows = np.arange(cases)
    log = np.zeros((cases, 20))
    chosen = np.empty((3, cases, 16), np.int32)
    hits = np.empty_like(chosen, dtype=np.uint8)
    for method in range(3):
        used = np.zeros((cases, n), bool)
        for t in range(16):
            if method == 2:
                ids = np.full(cases, base[t])
            else:
                if method == 0:
                    p = np.exp(log - log.max(1, keepdims=True))
                    p /= p.sum(1, keepdims=True)
                    gain = np.round(np.sqrt(p[:, a] * p[:, b]) @ h, 9)
                    if not t:
                        first = gain[0].copy()
                        static = np.full(len(a), 1 / 20)
                else:
                    util = first if t == 0 else np.round(static @ h, 9)
                    gain = np.broadcast_to(util, (cases, len(util))).copy()
                gain[used[:, uv[:, 0]] | used[:, uv[:, 1]]] = -1
                ids = gain.argmax(1)
                assert np.all(gain[rows, ids] >= 0)
            if method == 1:
                static *= 1 - h[:, ids[0]]
            query = uv[ids]
            assert not used[rows[:, None], query].any()
            used[rows[:, None], query] = True
            chosen[method, :, t] = ids
            obs = reply(method, t, query.copy())
            assert obs.shape == (cases,) and np.all((0 <= obs) & (obs <= 10))
            hits[method, :, t] = obs
            if method == 0:
                log -= ((obs[:, None] - mu[:, ids].T) ** 2) / (2 * v[ids, None])
    assert (chosen[0, :, 0] == chosen[1, :, 0]).all()
    assert np.all(chosen[1:, :] == chosen[1:, :1])
    return uv[chosen].reshape(3, cases, 32), x[:, :, chosen].transpose(2, 3, 0, 1, 4), hits


def replay(designs, answers):
    n = answers.shape[2]
    assert (
        answers.shape == (64, 3, n, 10) and (np.diff(np.sort(answers, axis=-1), axis=-1) > 0).all()
    )
    ids = np.empty((3, 16, 3, 34, 32), np.int32)
    local = np.empty((3, 16, 3, 34, 20, 4, 16), np.uint8)
    hits = np.empty((3, 16, 3, 34, 16), np.uint8)
    for j in range(16):
        y = answers[[j, *range(16, 48), 48 + j]].transpose(1, 0, 2, 3).reshape(102, n, 10)

        def paid(method, t, q):
            pair = y[np.arange(102)[:, None], q]
            return (pair[:, 0, :, None] == pair[:, 1, None, :]).sum((1, 2))

        args = [designs[f"j{j}_{k}"] for k in ("x", "uv", "base")]
        i, m, o = schedule(*args, n, 102, paid)
        ids[:, j] = i.reshape(3, 3, 34, 32)
        hits[:, j] = o.reshape(3, 3, 34, 16)
        local[:, j] = m.reshape(3, 3, 34, 20, 4, 16)
    return ids, local, hits
