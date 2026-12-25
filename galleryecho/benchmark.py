"""Run a matched, fixed-budget comparison on synthetic or local rankings."""

import argparse

import numpy as np

from . import exact, readout, selection as s

PANELS = ("Delta", "FBI", "Zhang", "Teacher", "FBIone", "ZhangOne", "Owner", "Gap", "Near")


def register(local, vectors, owner_seed, *, exact_panel=False):
    """Only the four local galleries enter the design. Source precedes six peers."""
    local = np.asarray(local)
    vectors = np.asarray(vectors)
    if local.ndim != 4 or local.shape[:2] != (7, 4) or local.shape[-1] != 20:
        raise ValueError("expected seven local models and four galleries at depth 20")
    n = local.shape[2]
    if n < 32 or vectors.ndim != 3 or vectors.shape[:2] != (7, n):
        raise ValueError(
            "at least 32 candidates and an aligned vector per model and candidate required"
        )
    if not np.allclose(np.linalg.norm(vectors, axis=-1), 1, rtol=0, atol=1e-4):
        raise ValueError("normalize candidate vectors before registration")
    index = s.upper(n)
    aff = s.affinity(vectors, index)
    deep = s.contrast(s.edges(local, 20, index))[1]
    counts = s.edges(local, 10, index)
    ones = s.nominal(local[:, :, :, 0], n)
    first = local[0, 0, :, 0]
    plans, diag, _ = s.design(
        counts,
        index,
        n,
        32,
        aff,
        first[index[0]] == first[index[1]],
        10,
        986600 + owner_seed,
        deep=deep,
        ones=ones,
        exact_solver=exact.match if exact_panel else None,
    )
    frozen = {}
    for name, plan in plans.items():
        ids = np.asarray(plan["ids"][:16])
        edges = s.edge(n, ids[::2], ids[1::2])
        cos = aff[0, edges] - aff[1:, edges].mean(0)
        ref = readout.reference(local[:, :, ids, :10], cos, deep[edges])
        frozen[name] = (ids, ref)
        if name == "Teacher":
            diag["valid16"] = int((first[ids[::2]] == first[ids[1::2]]).sum())
    return frozen, diag


def replay(frozen, replies, panels=PANELS):
    """Simulator only. The score for a panel consumes its own 16 rows per service."""
    if replies.ndim != 3 or replies.shape[-1] < 10:
        raise ValueError("expected (services, candidates, depth >= 10)")
    for name in panels:
        ids, ref = frozen[name]
        scores, _, _ = readout.compare(ref, replies[:, ids, :10])
        yield scores.T


def synthetic(seed=12, n=64):
    """A tiny random projection exercise with shared inputs and disjoint galleries."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n + 5 * 96, 24))
    w = rng.normal(size=(16, 24, 12))
    w[7] = w[0] + 0.08 * w[7]
    x = features @ w
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    q, g = x[:, :n], x[:, n:].reshape(16, 5, 96, 12)

    def ranked(a, b):
        return np.argsort(-(a @ b.swapaxes(-1, -2)), kind="stable", axis=-1)[..., :20]

    local = ranked(q[:7, None], g[:7, :4])
    replies = ranked(q[7:], g[7:, 4])
    return local, q[:7], replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", help="Local NPZ with local, vectors, replies arrays")
    parser.add_argument("--owner-seed", type=int, default=87606)
    parser.add_argument(
        "--all", action="store_true", help="Also run the ablations and twelve random panels"
    )
    parser.add_argument(
        "--exact", action="store_true", help="Also solve the cardinality-constrained optimum"
    )
    args = parser.parse_args()
    if args.rankings:
        with np.load(args.rankings, allow_pickle=False) as z:
            local, vectors, replies = z["local"], z["vectors"], z["replies"]
    else:
        print("Synthetic smoke test only")
        local, vectors, replies = synthetic()
    if replies.shape[0] < 2 or replies.shape[1] != local.shape[2]:
        raise ValueError("one positive, at least one null, and shared candidate order required")
    plans, diag = register(local, vectors, args.owner_seed, exact_panel=args.exact)
    names = list(plans) if args.all else list(PANELS) + (["Exact"] if args.exact else [])
    print(f"Teacher first-hit matches among eight pairs: {diag['valid16']}")
    print("Within-case AUC. Positive first, independent controls next.")
    print("Selector        " + " ".join(f"{r:>9}" for r in readout.KEYS))
    for name, scores in zip(names, replay(plans, replies, names)):
        d = scores[:, :1] - scores[:, 1:]
        auc = ((d > 1e-12).astype(int) + (d >= -1e-12)).mean(axis=1) / 2
        print(f"{name:15} " + " ".join(f"{a:9.4f}" for a in auc))


if __name__ == "__main__":
    main()
