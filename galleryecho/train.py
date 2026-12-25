"""Train one 93-head configuration and evaluate selected comparisons from fixed features."""

import argparse
import csv
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import inference, readout, service
from .benchmark import PANELS, register, replay


def example():
    rng = np.random.default_rng(8)
    return (
        rng.normal(size=(128, 24)).astype("f"),
        np.arange(128) % 8,
        rng.normal(size=(32, 24)).astype("f"),
        rng.normal(size=(8, 64, 24)).astype("f"),
    )


def inputs(arrays, device):
    train, labels, candidates, galleries = arrays
    if train.ndim != 2 or labels.shape != (len(train),) or labels.dtype.kind not in "iu":
        raise ValueError("expected a feature matrix and a vector of integer training labels")
    nc = len(np.unique(labels))
    if nc < 2 or labels.min() != 0 or labels.max() != nc - 1:
        raise ValueError("class IDs must cover 0 through C-1")
    if (
        candidates.ndim != 2
        or len(candidates) < 32
        or galleries.ndim != 3
        or len(galleries) != 8
        or galleries.shape[1] <= 20
    ):
        raise ValueError(
            "need >=32 candidates, four proxies, three targets and one transfer gallery"
        )
    for a in (train, candidates, galleries):
        if (
            a.shape[-1] != train.shape[1]
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or not (np.linalg.norm(a, axis=-1) > 0).all()
        ):
            raise ValueError("use nonzero finite float32 vectors of the same dimension")

    def normalized(x):
        return F.normalize(torch.as_tensor(x, device=device), dim=-1)

    return (
        normalized(train),
        torch.as_tensor(labels, dtype=torch.long, device=device),
        nc,
        normalized(candidates),
        normalized(galleries),
    )


def simulate(arrays, cfg, device):
    """Private simulation cache. Keep target rankings away from the registration functions."""
    if not 0 <= cfg <= 8:
        raise ValueError("configuration index must be 0 through 8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x, y, nc, candidates, galleries = inputs(arrays, device)
    seed0 = 87600 + cfg * 100
    queries = []
    local = []
    targets = []
    for j in range(93):
        for epoch, head, _ in service.learn(x, y, nc, seed0 + j):
            if (epoch == 4 and j >= 22) or (epoch == 8 and j < 6):
                continue
            with torch.inference_mode():
                q = service.project(candidates, head)

                def rank(g):
                    return service.search(q, service.project(g, head))[0]

                if epoch == 4:
                    queries.append(q.cpu().numpy())
                    local.append(np.stack([rank(g) for g in galleries[:4]]))
                else:
                    top = [rank(g)[:, :10] for g in galleries[4:7]]
                    transferred = rank(galleries[7])[:, :10] if 22 <= j < 61 else None
                    targets.append((np.stack(top), transferred))
    local = np.stack(local)
    queries = np.stack(queries)
    matched = np.stack([x[0] for x in targets[:16]])
    calibration = np.stack([x[0] for x in targets[16:55]], axis=1)
    external = np.stack([x[1] for x in targets[16:55]])
    negatives = np.stack([x[0] for x in targets[55:]], axis=1)
    panels = []
    for i in range(16):
        group = [i + 6, *range(6)]
        plans, _ = register(local[group], queries[group], seed0 + 6 + i)
        live = np.concatenate([matched[i, :, None], negatives, calibration], axis=1)
        answers = np.concatenate([live.reshape(216, len(candidates), 10), external], axis=0)
        panels.append(np.vstack(list(replay(plans, answers))))
    return np.stack(panels, axis=1)


def report(scores, cfg):
    labels = [(p, r) for p in PANELS for r in readout.KEYS]
    live = scores[:, :, :216].reshape(len(labels), 16, 3, 72)
    test = live[..., :33]
    control = live[..., 33:]
    external = np.broadcast_to(scores[:, :, None, 216:], control.shape)
    stats = inference.infer(test, seed=18720 + cfg)["methods"]
    local = inference.calibration(test, control)["methods"]
    other = inference.calibration(test, external)["methods"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["cfg", "panel", "read", "auc", "lo", "hi", "tpr", "fpr", "transfer_tpr", "transfer_fpr"]
    )
    for (p, r), s, a, b in zip(labels, stats, local, other):
        writer.writerow([cfg, p, r, s["auc"], *s["ci95"], a["tpr"], a["fpr"], b["tpr"], b["fpr"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--features", help="Local NPZ with train, labels, candidates, galleries")
    group.add_argument("--synthetic", action="store_true", help="Smoke test from random features")
    parser.add_argument("--cfg", type=int, choices=range(9), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.synthetic:
        print("Synthetic validation only", file=sys.stderr)
        arrays = example()
    else:
        with np.load(args.features, allow_pickle=False) as z:
            arrays = tuple(z[k] for k in ("train", "labels", "candidates", "galleries"))
    report(simulate(arrays, args.cfg, args.device), args.cfg)


if __name__ == "__main__":
    main()
