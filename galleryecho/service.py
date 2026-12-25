"""Independent retrieval heads, simulated site-local identifiers and utility traces."""

import numpy as np
import torch
import torch.nn.functional as F


def project(x, w):
    return F.normalize(F.linear(x, w), dim=1)


def learn(x, y, nc, seed, record=None):
    torch.manual_seed(seed)
    w = torch.nn.Linear(x.shape[1], 128, bias=False, device=x.device).weight
    proxy = torch.nn.Parameter(torch.randn(nc, 128, device=x.device) * 0.05)
    if record is not None:
        record["init"] = w.detach().cpu().numpy().copy()
    opt = torch.optim.AdamW([w, proxy], lr=0.002, weight_decay=0.01)
    for epoch in range(1, 9):
        losses = []
        order = torch.randperm(len(x), device=x.device)
        if record is not None and epoch == 1:
            record["order1"] = order.detach().cpu().numpy().copy()
        for idx in order.split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(24 * project(x[idx], w) @ F.normalize(proxy, dim=1).T, y[idx])
            loss.backward()
            opt.step()
            losses.append(loss.detach() * len(idx))
        if epoch in (4, 8):
            assert torch.isfinite(w).all() and torch.isfinite(proxy).all()
            if record is not None and epoch == 4:
                record["proxy4"] = proxy.detach().cpu().numpy().copy()
            yield epoch, w.detach().clone(), torch.stack(losses).sum().item() / len(x)


def search(q, g, k=20):
    assert q.ndim == g.ndim == 2 and q.shape[1] == g.shape[1] and 0 < k < len(g)
    values = q @ g.T
    order = torch.argsort(values, dim=1, descending=True, stable=True)[:, : k + 1]
    v = values.gather(1, order)
    assert (v[:, :-1] >= v[:, 1:]).all()
    return order[:, :k].to(torch.int32).cpu().numpy(), (v[:, :-1] == v[:, 1:]).sum(0).cpu().numpy()


def quality(ids, q_label, g_label):
    a = g_label[ids] == q_label[:, None]
    return np.array(
        [a[:, 0].mean(), a[:, :5].any(1).mean(), a[:, :10].mean(), a[:, :10].any(1).mean()]
    )
