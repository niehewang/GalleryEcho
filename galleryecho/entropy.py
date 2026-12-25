"""Two probe selectors for seven registered models, four proxy galleries.

Only the registration-side overlap counts are used. See README.md for sources,
the matching constraint, tie rules and a derivation of the integer rank table.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
import math
import operator

import numpy as np


_M, _R = 7, 4
_PAIRS = tuple((i, j) for i in range(1, _M) for j in range(i))
_FULL = (1 << len(_PAIRS)) - 1
_BLOCKED = np.iinfo(np.int16).max


def _partitions(prefix=(0,)):
    # Restricted-growth strings represent every partition of the seven models once.
    if len(prefix) == _M:
        yield prefix
        return
    for label in range(max(prefix) + 2):
        yield from _partitions(prefix + (label,))


def _tables():
    # Each cell of size s contributes s**s to a product. Encode prime powers
    # additively in radices 41,9,5,5 for exponents of 2, 3**3, 5**5, 7**7.
    code = (0, 0, 2, 41, 8, 369, 88, 1845)
    cost = np.full(_FULL + 1, -1, dtype=np.int16)
    groups = np.zeros(_FULL + 1, dtype=np.uint8)
    factors = {}
    for p in _partitions():
        mask = 0
        for i, j in _PAIRS:
            mask = (mask << 1) | (p[i] == p[j])
        sizes = tuple(Counter(p).values())
        c = sum(code[s] for s in sizes)
        cost[mask] = c
        groups[mask] = len(sizes)
        factors[c] = math.prod(s**s for s in sizes)
    products = {}
    for parts in combinations_with_replacement(factors, _R):
        key = sum(parts)
        prod = math.prod(factors[c] for c in parts)
        if products.setdefault(key, prod) != prod:
            raise RuntimeError("non-injective entropy product code")
    rank = np.full(max(products) + 1, -1, dtype=np.int16)
    log = np.zeros(len(rank), dtype=np.float64)
    for i, key in enumerate(sorted(products, key=products.get)):
        rank[key] = i
        log[key] = math.log2(products[key])
    for a in (cost, groups, rank, log):
        a.setflags(write=False)
    return cost, groups, rank, log


_COST, _GROUPS, _RANK, _LOG = _tables()
_INITIAL = _R * int(_COST[_FULL])


def _support(counts, n):
    # A site-wise constant label has zero gain for every history.
    active = np.zeros(counts.shape[-1], dtype=bool)
    for r in range(_R):
        for m in range(1, _M):
            active |= counts[m, r] != counts[0, r]
    edges = np.flatnonzero(active)
    row = np.arange(n, dtype=np.int64)
    start = row * (2 * n - row - 1) // 2
    left = np.searchsorted(start, edges, side="right") - 1
    right = edges - start[left] + left + 1
    masks = np.zeros((_R, len(edges)), dtype=np.uint32)
    for r, mask in enumerate(masks):
        labels = np.take(counts[:, r], edges, axis=1)
        for i, j in _PAIRS:
            mask <<= 1
            mask |= labels[i] == labels[j]
    return left.astype(np.int32), right.astype(np.int32), masks


def _costs(masks, history=None):
    costs = np.zeros(masks.shape[1], dtype=np.int16)
    for r, mask in enumerate(masks):
        costs += _COST[mask if history is None else mask & history[r]]
    return costs


def _bits(before, after):
    # Logs are for reporting only. Selection uses exact product ranks.
    return float((_LOG[before] - _LOG[after]) / (_R * _M))


def _select(n, budget, left, right, masks, marginal, conditional):
    available = np.ones(n, dtype=bool)
    order = _RANK[marginal]
    history = np.full(_R, _FULL, dtype=np.uint32)
    current = _INITIAL
    selected, trace = [], []
    saturated_after = exhausted_at = None
    for t in range(budget // 2):
        remaining = n - 2 * t
        feasible = remaining * (remaining - 1) // 2
        best = int(order.argmin()) if len(order) else None
        supported = best is not None and order[best] != _BLOCKED
        ties = int(np.count_nonzero(order == order[best])) if supported else feasible
        primary_ties = ties
        if conditional:
            # A zero maximal gain cannot increase after removing endpoints.
            minimum = current
            if supported and current != 0 and exhausted_at is None:
                new = marginal if t == 0 else _costs(masks, history)
                if t == 0:
                    minimum = int(new[best])
                else:
                    ranks = _RANK[new]
                    ranks[order == _BLOCKED] = _BLOCKED
                    winner = int(ranks.argmin())
                    minimum = int(new[winner])
                    if minimum != current:
                        best = winner
                        ties = primary_ties = int(np.count_nonzero(ranks == ranks[best]))
            if minimum == current:
                exhausted_at = exhausted_at or (t + 1)
                primary_ties = feasible
        if supported:
            i, j = int(left[best]), int(right[best])
            marginal_bits = _bits(_INITIAL, int(marginal[best]))
            history &= masks[:, best]
            order[(left == i) | (right == i) | (left == j) | (right == j)] = _BLOCKED
        else:
            # Includes omitted edges even when all counts are nonzero constants.
            i, j = map(int, np.flatnonzero(available)[:2])
            marginal_bits = 0.0
        available[i] = available[j] = False
        selected.extend((i, j))
        updated = int(np.sum(_COST[history]))
        if updated == 0 and saturated_after is None:
            saturated_after = t + 1
        trace.append(
            {
                "pair": [i, j],
                "feasible_edges": feasible,
                "primary_ties": primary_ties,
                "lexicographic_ties": ties,
                "marginal_bits": marginal_bits,
                "conditional_bits": _bits(current, updated),
                "joint_bits": _bits(_INITIAL, updated),
                "groups_after": _GROUPS[history].tolist(),
                "marginal_fallback": bool(conditional and exhausted_at is not None),
            }
        )
        current = updated
    return selected, {
        "saturated_after_pairs": saturated_after,
        "first_zero_max_conditional_step": exhausted_at,
        "fallback_steps": sum(s["marginal_fallback"] for s in trace),
        "primary_tie_steps": sum(s["primary_ties"] > 1 for s in trace),
        "lexicographic_tie_steps": sum(s["lexicographic_ties"] > 1 for s in trace),
        "steps": trace,
    }


def plans(counts, n, budget):
    """Return ordered query indices and JSON diagnostics for FBI and Zhang.

    counts[m,r,e] is the uint8 top-k overlap count for the e-th strict
    upper-triangle pair in NumPy order. Budget counts distinct image queries.
    Each adjacent output pair belongs to one probe. All even prefixes are valid.
    """
    if any(isinstance(z, (bool, np.bool_)) for z in (n, budget)):
        raise ValueError("n and budget must be integers")
    n, budget = operator.index(n), operator.index(budget)
    if n < 2 or budget < 0 or budget > n or budget % 2:
        raise ValueError("expected n >= 2 and an even image budget in [0,n]")
    edges = n * (n - 1) // 2
    counts = np.asarray(counts)
    if counts.dtype != np.uint8 or counts.shape != (_M, _R, edges):
        raise ValueError(f"expected uint8 shape (7,4,{edges})")
    left, right, masks = _support(counts, n)
    marginal = _costs(masks)
    result = {}
    info = {
        "n": n,
        "budget": budget,
        "models": _M,
        "galleries": _R,
        "total_edges": edges,
        "positive_entropy_edges": len(left),
    }
    for name in ("FBI", "Zhang"):
        result[name], info[name] = _select(
            n, budget, left, right, masks, marginal, conditional=name == "Zhang"
        )
    return result, info
