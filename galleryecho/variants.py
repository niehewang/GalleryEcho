"""Lineage controls. All variants use the same evaluation queries and disjoint galleries."""

import torch
import torch.nn.functional as F
import numpy as np
from .service import project

VARIANTS = (
    "Quant8",
    "Prune50",
    "Prune80",
    "Reset",
    "NewProxy",
    "Adapt",
    "Student",
    "SharedInit",
    "SharedOrder",
)


def perturb(w, name):
    if name == "Quant8":
        step = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-10) / 127.0
        return torch.round(w / step) * step
    if name in ("Prune50", "Prune80"):
        ratio = {"Prune50": 0.50, "Prune80": 0.80}[name]
        q = w.clone()
        index = torch.argsort(w.abs().flatten(), stable=True)[: int(w.numel() * ratio)]
        q.view(-1)[index] = 0.0
        return q
    raise ValueError("unregistered perturbation")


def initialize(dim, nc, seed, device):
    torch.manual_seed(seed)
    w = torch.nn.Linear(dim, 128, bias=False, device=device).weight.detach()
    c = torch.randn(nc, 128, device=device) * 0.05
    return w, c


def fit(x, y, w, c, n, lr):
    w, c = torch.nn.Parameter(w.clone()), torch.nn.Parameter(c.clone())
    opt = torch.optim.AdamW([w, c], lr=lr, weight_decay=0.01)
    for _ in range(n):
        for b in torch.randperm(len(x), device=x.device).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(24 * project(x[b], w) @ F.normalize(c, dim=1).T, y[b])
            loss.backward()
            opt.step()
    assert torch.isfinite(w).all()
    return w.detach()


def challenge(x, y, nc, seed, w0, order, name):
    # Separate the initialization stream from the permutation stream.
    alt, altc = initialize(x.shape[1], nc, seed + 100000, x.device)
    orig, oc = initialize(x.shape[1], nc, seed, x.device)
    assert torch.equal(orig, w0) and not torch.equal(alt, w0)
    rng = torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.random.get_rng_state()
    test = torch.randperm(len(x), device=x.device)
    assert torch.equal(test, order)
    if x.is_cuda:
        torch.cuda.set_rng_state(rng, x.device)
    else:
        torch.random.set_rng_state(rng)
    if name == "SharedInit":
        torch.manual_seed(seed + 200000)
        return fit(x, y, orig, oc, 8, 0.002)
    if name == "SharedOrder":
        return fit(x, y, alt, altc, 8, 0.002)
    if name == "Replay":
        return fit(x, y, orig, oc, 8, 0.002)
    raise ValueError("unregistered challenge")


def fork(x, y, w, c, seed, lr):
    torch.manual_seed(seed + 300000)
    return fit(x, y, w, c, 4, lr)


def student(x, w, seed):
    # Simulate representation supervision on separate images. This is stronger than the ID-only auditor.
    torch.manual_seed(seed + 400000)
    v = torch.nn.Linear(x.shape[1], 128, bias=False, device=x.device).weight
    opt = torch.optim.AdamW([v], lr=0.002, weight_decay=0.01)
    target = project(x, w).detach()
    for _ in range(12):
        for ids in torch.randperm(len(x), device=x.device).split(512):
            opt.zero_grad(set_to_none=True)
            loss = 1 - (project(x[ids], v) * target[ids]).sum(1).mean()
            loss.backward()
            opt.step()
    assert torch.isfinite(v).all()
    return v.detach()


def create(name, seed, state, x, y, extra, labels):
    if name.startswith("Shared"):
        return challenge(x, y, len(state["proxy4"]), seed, state["init"], state["order1"], name)
    if name == "Reset":
        return fork(x, y, state["head4"], state["proxy4"], seed, 0.002)
    if name == "NewProxy":
        torch.manual_seed(seed + 500000)
        c = torch.randn_like(state["proxy4"]) * 0.05
        return fork(x, y, state["head4"], c, seed, 0.002)
    if name == "Adapt":
        return fork(extra, labels, state["head4"], state["proxy4"], seed, 0.0005)
    if name == "Student":
        return student(extra, state["head4"], seed)
    return perturb(state["head4"], name)


def reserve(part):
    pool = np.concatenate([part["expansion"], part["unused_test"]])[len(part["target_0"]) :]
    assert len(pool) >= 32
    tail = pool[: min(10000, len(part["train"]) // 2)]
    for key, rows in part.items():
        if key not in ("expansion", "unused_test"):
            assert not np.intersect1d(tail, rows).size
    return tail
