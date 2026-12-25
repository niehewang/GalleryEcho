"""Exact fixed-cardinality matching on nonnegative int32 complete graphs."""

from __future__ import annotations

import operator
import warnings

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def _check(ok, message):
    if not ok:
        raise RuntimeError(message)


def _edge_ids(i, j, n):
    return i * (2 * n - i - 1) // 2 + (j - i - 1)


def _kernel(quality, n, b):
    """Mutual top-(2b-1) followed by a global prefix under one strict order."""
    degree = 2 * b - 1
    limit = (b - 1) * (4 * b - 3) + 1
    i, j = np.triu_indices(n, 1)
    tied_vertices = 0
    if degree < n - 1:
        w = np.full((n, n), -1, dtype=np.int32)
        w[i, j] = w[j, i] = quality
        del i, j
        # At a fixed endpoint, lexicographic pair order is ascending neighbor ID.
        cut = np.partition(w, n - degree, axis=1)[:, n - degree, None].copy()
        higher = w > cut
        equal = w == cut
        needed = degree - higher.sum(axis=1, keepdims=True)
        tied_vertices = int(np.count_nonzero(equal.sum(axis=1, keepdims=True) > needed))
        keep = higher | (equal & (equal.cumsum(axis=1, dtype=np.int16) <= needed))
        _check(np.all(keep.sum(axis=1) == degree), "local prefix cardinality")
        i, j = np.nonzero(np.triu(keep & keep.T, k=1))
    ids = _edge_ids(i, j, n)
    weights = quality[ids]
    order = np.lexsort((ids, -weights))[:limit]
    _check(len(order) >= b, "kernel too small")
    cutoff = int(weights[order[-1]])
    diagnostics = {
        "degree_limit": degree,
        "global_limit": limit,
        "local_tied_cutoff_vertices": tied_vertices,
        "after_local": len(ids),
        "after_global": len(order),
        "pruned_local": len(quality) - len(ids),
        "pruned_global": len(ids) - len(order),
        "pruned_total": len(quality) - len(order),
        "global_cutoff_weight": cutoff,
        "global_cutoff_ties": int(np.count_nonzero(weights == cutoff)),
        "global_cutoff_kept": int(np.count_nonzero(weights[order] == cutoff)),
        "positive_kept": int(np.count_nonzero(weights[order])),
    }
    return np.column_stack((i[order], j[order])), ids[order], diagnostics


def _solve(pairs, weights, b):
    # Subtract a common integer offset and divide by the gcd. Fixed cardinality
    # preserves all objective comparisons and equalities under both operations.
    offset = int(weights.min())
    shifted = weights.astype(np.int64) - offset
    scale = int(np.gcd.reduce(shifted)) or 1
    costs = shifted // scale
    m = len(pairs)
    vertices, row = np.unique(pairs.ravel(), return_inverse=True)
    nv = len(vertices)
    columns = np.arange(m)
    rows = np.r_[row, np.full(m, nv)]
    cols = np.r_[np.repeat(columns, 2), columns]
    matrix = csc_matrix((np.ones(3 * m), (rows, cols)), shape=(nv + 1, m))
    constraint = LinearConstraint(matrix, np.r_[np.zeros(nv), b], np.r_[np.ones(nv), b])
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS-specific thread and absolute gap options.
        warnings.filterwarnings(
            "ignore",
            message=r"Unrecognized options detected: .*" r"passed to HiGHS verbatim.",
            category=RuntimeWarning,
        )
        result = milp(
            c=-costs.astype(np.float64),
            integrality=np.ones(m, dtype=np.uint8),
            bounds=Bounds(0, 1),
            constraints=constraint,
            options={"threads": 1, "mip_rel_gap": 0.0, "mip_abs_gap": 0.0, "presolve": True},
        )
    _check(
        result.success and result.status == 0,
        f"HiGHS did not establish optimality (status={result.status}): {result.message}",
    )
    x = np.asarray(result.x, dtype=np.float64)
    _check(x.shape == (m,) and np.isfinite(x).all(), "invalid incumbent vector")
    chosen = np.flatnonzero(x > 0.5)
    rounded = np.zeros(m)
    rounded[chosen] = 1.0
    residual = float(np.max(np.abs(x - rounded)))
    _check(residual <= 1e-6, "nonbinary incumbent")
    _check(len(chosen) == b and len(np.unique(pairs[chosen])) == 2 * b, "infeasible incumbent")
    integer = int(costs[chosen].sum(dtype=np.int64))
    primal, dual, gap = result.fun, result.mip_dual_bound, result.mip_gap
    _check(
        all(z is not None and np.isfinite(z) for z in (primal, dual, gap)),
        "missing finite solver bounds",
    )
    # Both values are negated for minimization. Disallow a bound that could
    # hide even one better integer point, regardless of reported relative gap.
    _check(
        abs(integer + primal) < 0.25 and abs(integer + dual) < 0.25,
        "objective or dual bound disagrees with integer incumbent",
    )
    _check(
        integer * scale + b * offset == int(weights[chosen].sum(dtype=np.int64)),
        "integer scaling inconsistency",
    )
    return chosen, {
        "engine": "scipy.optimize.milp/HiGHS",
        "threads": 1,
        "status": int(result.status),
        "message": str(result.message),
        "mip_nodes": int(result.mip_node_count),
        "mip_gap": float(gap),
        "max_binary_residual": residual,
        "minimization_primal": float(primal),
        "minimization_dual_bound": float(dual),
        "integer_offset_per_edge": offset,
        "integer_scale": scale,
        "variables": m,
        "vertex_constraints": nv,
        "cardinality": b,
    }


def match(quality, n, budget):
    """Return (ordered endpoints, JSON diagnostics) for budget/2 disjoint edges.

    quality is int32 in np.triu_indices(n,1) order. Zeros are valid edges.
    The selected edges are sorted by decreasing quality then by (i,j), i < j.
    """
    if any(isinstance(v, (bool, np.bool_)) for v in (n, budget)):
        raise ValueError("n and budget must be integers")
    n, budget = operator.index(n), operator.index(budget)
    if not (2 <= n <= 2000 and 0 <= budget <= n and budget % 2 == 0):
        raise ValueError("expected 2 <= n <= 2000 and even budget in [0,n]")
    if np.ma.isMaskedArray(quality):
        raise ValueError("masked edges cannot define the complete graph")
    q = np.asarray(quality)
    size = n * (n - 1) // 2
    if q.shape != (size,) or q.dtype != np.int32 or q.min() < 0:
        raise ValueError(f"expected {size} nonnegative int32 edge weights")
    b = budget // 2
    diag = {
        "n": n,
        "budget": budget,
        "edges_total": size,
        "positive_input_edges": int(np.count_nonzero(q)),
        "pairs_required": b,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "edge_order": "decreasing integer weight, then ascending (i,j)",
    }
    if b == 0 or q.max() == q.min():
        reason = "zero_budget" if b == 0 else "constant_complete_graph"
        pairs = np.arange(budget, dtype=np.int64).reshape(-1, 2)
        ids = _edge_ids(pairs[:, 0], pairs[:, 1], n)
        diag.update(
            kernel=None,
            solver={"engine": "direct", "reason": reason},
            tie_policy="lexicographically first feasible matching",
        )
    else:
        graph, index, kernel = _kernel(q, n, b)
        chosen, solver = _solve(graph, q[index], b)
        pairs, ids = graph[chosen], index[chosen]
        diag.update(
            kernel=kernel,
            solver=solver,
            tie_policy="one optimum returned by HiGHS, membership may depend on version",
        )
    nodes = pairs.ravel().tolist()
    values = q[ids].tolist()
    _check(
        len(nodes) == len(set(nodes)) == budget
        and np.all(pairs[:, 0] < pairs[:, 1])
        and np.all(pairs >= 0)
        and np.all(pairs < n),
        "invalid endpoints",
    )
    _check(np.array_equal(_edge_ids(pairs[:, 0], pairs[:, 1], n), ids), "edge-to-row mismatch")
    _check(
        list(zip(values, ids.tolist()))
        == sorted(zip(values, ids.tolist()), key=lambda x: (-x[0], x[1])),
        "invalid output order",
    )
    diag.update(
        objective=sum(values),
        edge_indices=ids.tolist(),
        selected_weights=values,
        zero_selected=values.count(0),
        repeated_selected_weights=b - len(set(values)),
        pruned_edges=0 if diag["kernel"] is None else diag["kernel"]["pruned_total"],
    )
    return nodes, diag
