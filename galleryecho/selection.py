"""Registration-side design. No target index, label, score or identifier is accepted."""

import time
import numpy as np
from scipy.sparse import csr_matrix
from . import entropy


def upper(n):
    return np.triu_indices(n, 1)


def edge(n, a, b):
    i, j = np.minimum(a, b), np.maximum(a, b)
    return i * (2 * n - i - 1) // 2 + j - i - 1


def gram(a):
    n, k = a.shape
    if (
        k < 1
        or k > 100
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or (np.diff(np.sort(a), axis=-1) == 0).any()
    ):
        raise ValueError("corrupt ranking")
    # Recode within ONE site before the sparse multiplication.
    _, local = np.unique(a.ravel(), return_inverse=True)
    z = csr_matrix(
        (np.ones(n * k, dtype=np.uint8), local.ravel(), np.arange(n + 1) * k),
        shape=(n, int(local.max()) + 1),
    )
    return (z @ z.T).toarray()


def edges(r, k, index):
    if r.ndim != 4 or r.shape[1] != 4 or r.shape[3] < k:
        raise ValueError("local only")
    return np.stack([np.stack([gram(x[:, :k])[index] for x in m]) for m in r])


def affinity(vectors, index):
    return np.stack([(x.astype(np.float64) @ x.astype(np.float64).T)[index] for x in vectors])


def best(weights, n, budget, index):
    if (
        budget % 2
        or budget > n
        or len(weights) != n * (n - 1) // 2
        or not np.isfinite(weights).all()
    ):
        raise ValueError("panel")
    count = min(len(weights), 1024)
    left, right = index
    while True:
        level = np.partition(weights, len(weights) - count)[len(weights) - count]
        ix = np.flatnonzero(weights > level)
        ix = np.sort(np.concatenate((ix, np.flatnonzero(weights == level)[: count - len(ix)])))
        order = ix[np.argsort(-weights[ix], kind="stable")]
        taken = set()
        out = []
        for t in order:
            a, b = int(left[t]), int(right[t])
            if a not in taken and b not in taken:
                out.extend([a, b])
                taken.update([a, b])
                if len(out) == budget:
                    return out
        if count == len(weights):
            raise RuntimeError("unreachable")
        count = min(count * 3, len(weights))


def contrast(counts):
    per = counts[0].astype("int32") * 6 - counts[1:].sum(0, dtype="int32")
    return per, per.sum(0, dtype="int32")


def nominal(ids, N):
    # Entropy selectors over individual local top-1 labels. All peers index each proxy in the same local order.
    assert ids.shape == (7, 4, N)
    masks = np.zeros((4, N), dtype=np.uint32)
    for i, j in entropy._PAIRS:
        masks = (masks << 1) | (ids[i] == ids[j])
    marg = entropy._RANK[entropy._costs(masks)]
    hist = np.full(4, entropy._FULL, dtype=np.uint32)
    used = np.zeros(N, dtype=bool)
    cond = []
    for _ in range(32):
        rank = entropy._RANK[entropy._costs(masks, hist)]
        rank[used] = entropy._BLOCKED
        win = int(rank.argmin())
        if rank[win] == entropy._RANK[entropy._COST[hist].sum()]:
            win = int(np.argmin(np.where(used, entropy._BLOCKED, marg)))
        hist &= masks[:, win]
        used[win] = True
        cond.append(win)
    return {"FBIone": np.argsort(marg, kind="stable")[:32].tolist(), "ZhangOne": cond}


def design(counts, index, n, budget, aff, same, k, seed, deep=None, ones=None, exact_solver=None):
    by_site, delta = contrast(counts)
    weights = abs(delta)

    def select(w):
        return best(w, n, budget, index)

    t = time.perf_counter()
    plans = {"Delta": select(weights)}
    timing = {"Delta": time.perf_counter() - t}
    diag = {}
    if deep is not None:
        # One alternative uses fixed deeper enrolment only. Sign and offset in score are still at k.
        plans["Deep"] = select(abs(deep))
    if k == 10:
        plans["Stable"] = select(weights - 2 * by_site.std(0))
        plans["Owner"] = select(counts[0].sum(0, dtype="int32"))
        plans["Near"] = select(aff[0])
        plans["Gap"] = select(abs(aff[0] - aff[1:].mean(0)))
        plans["OneGallery"] = select(abs(by_site[0]))
        plans["OnePeer"] = select(
            abs(counts[0].sum(0, dtype="int32") - counts[1].sum(0, dtype="int32"))
        )
        plans["Up"] = select(delta)
        plans["Down"] = select(-delta)
        plans["Scaled"] = select(weights / np.sqrt(1 + counts[1:].var(axis=(0, 1))))
        # Keep the most similar registered pairs satisfying a first-hit collision.
        teacher = select(np.where(same, aff[0], -2.0))
        slots = edge(n, np.array(teacher[::2]), np.array(teacher[1::2]))
        diag["teacher_valid_pairs"] = int(same[slots].sum())
        plans["Teacher"] = teacher
        plans.update(ones)
        t = time.perf_counter()
        more, diagnostics = entropy.plans(counts, n, budget)
        timing["joint_entropy"] = time.perf_counter() - t
        plans.update(more)
        diag["entropy"] = diagnostics
        if exact_solver is not None:
            t = time.perf_counter()
            plans["Exact"], diag["exact"] = exact_solver(weights, n, 16)
            timing["exact"] = time.perf_counter() - t
        rng = np.random.default_rng(seed)
        for r in range(12):
            plans[f"Random{r:02d}"] = rng.choice(n, size=budget, replace=False).tolist()
    placed = {}
    for name, ids in plans.items():
        assert len(ids) == len(set(ids)) and max(ids) < n and min(ids) >= 0
        q = np.array(ids)
        idx = edge(n, q[::2], q[1::2])
        c = counts[:, :, idx]
        placed[name] = dict(
            ids=ids,
            raw=c.tolist(),
            numerator=delta[idx].tolist(),
            weight16=int(weights[idx[:8]].sum()),
        )
    if "Exact" in placed:
        assert placed["Exact"]["weight16"] >= placed["Delta"]["weight16"]
    return placed, diag, timing
