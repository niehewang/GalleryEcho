"""Verify the main panel, calibration rates and lineage summaries from aggregate counts."""

import csv
from pathlib import Path

import numpy as np

from .inference import _bootstrap

ROOT = Path(__file__).resolve().parents[1] / "results"
WEIGHT = np.array([0.2] + [0.1] * 8)


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(cond, message):
    if not cond:
        raise ValueError(message)


def calculation():
    reference = rows("reference")
    names = [(r["panel"], r["read"]) for r in reference]
    check(len(set(names)) == len(names) == 32 and names[0] == ("Delta", "Echo"), "method list")
    units = np.full((9, 32, 16, 32), -1, dtype=np.int8)
    for r in rows("credits"):
        c, o = int(r["cfg"]), int(r["owner"])
        j = names.index((r["panel"], r["read"]))
        text = r["credits"]
        check(0 <= c < 9 and 0 <= o < 16 and len(text) == 33 and text[0] == "c", "credit row")
        check(set(text[1:]) <= set("0123456") and units[c, j, o, 0] == -1, "credit value")
        units[c, j, o] = list(map(int, text[1:]))
    check(units.min() >= 0, "incomplete panel")
    scale = 2 * 16 * 3 * 32
    configuration = units.sum((2, 3)) / scale
    auc = WEIGHT @ configuration
    boot = sum(
        w * (_bootstrap(u, 18720 + c, 5000) / scale) for c, (w, u) in enumerate(zip(WEIGHT, units))
    )
    interval = np.quantile(boot, [0.025, 0.975], axis=0)
    paired = np.quantile(boot[:, :1] - boot, [0.025, 0.975], axis=0)
    actual = np.vstack((auc, interval, auc[0] - auc, paired)).T
    expected = [[float(r[k]) for k in ("auc", "lo", "hi", "gap", "glo", "ghi")] for r in reference]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    return names, actual, configuration[:, 0]


def rates(records, offsite=False):
    check([int(r["cfg"]) for r in records] == list(range(9)), "configuration order")
    fields = ["wins", "ties", "n", "tp", "fp", "pos", "neg"]
    if offsite:
        fields[3:5] = ["otp", "ofp"]
    m = np.array([[int(r[k]) for k in fields] for r in records])
    win, tie, n, tp, fp, pos, neg = m.T
    check(
        np.all(m >= 0)
        and np.all(win + tie <= n)
        and np.all(tp <= pos)
        and np.all(fp <= neg)
        and np.all(pos == 48)
        and np.all(n == neg)
        and np.all(n > 0),
        "invalid denominators",
    )
    return np.stack(((win + tie / 2) / n, tp / pos, fp / neg), axis=1)


def main():
    names, result, primary = calculation()
    print(
        "Selector            Score                   AUC       95% CI         Difference to primary [95% CI]"
    )
    for (p, r), (auc, lo, hi, gap, gl, gh) in zip(names, result):
        print(f"{p:19} {r:20} {auc:7.4f}  [{lo:.4f}, {hi:.4f}]   {gap:.4f} [{gl:.4f}, {gh:.4f}]")
    operating = rows("operating")
    local = rates(operating)
    distant = rates(operating, True)
    np.testing.assert_allclose(local[:, 0], primary, atol=1e-12, rtol=0)
    print("\nConfiguration             AUC    local TPR/FPR    transferred TPR/FPR")
    for r, x, y in zip(operating, local, distant):
        print(
            f"{r['ds']+' '+r['model']:26} {x[0]:.4f}  {x[1]:.4f}/{x[2]:.4f}    {y[1]:.4f}/{y[2]:.4f}"
        )
    print("Five-domain macro", WEIGHT @ local, (WEIGHT @ distant)[1:])
    lineage = rows("lineage")
    print("\nMatched lineage                  AUC      TPR      FPR (transferred cutoff)")
    for name in dict.fromkeys(r["name"] for r in lineage):
        a = rates([r for r in lineage if r["name"] == name])
        if name == "Original8":
            np.testing.assert_allclose(a, distant, rtol=0, atol=1e-12)
        x = WEIGHT @ a
        print(f"{name:30} {x[0]:.4f}   {x[1]:.4f}   {x[2]:.4f}")
        if name == "SharedInit":
            np.testing.assert_allclose(x, [2 / 3, 83 / 120, 0.61875], atol=1e-12, rtol=0)


if __name__ == "__main__":
    main()
