"""Replication: features proposed from discovery set A vs set B, scored on scenarios outside BOTH sets.

uv run python validate_b.py <traces.jsonl>
  per feature: AUC for its target class vs benign + share of 10 held-out scenario groups where AUC > 0.5
  agreement: Spearman correlation between A and B features of the same class (do they measure the same thing?)
  usefulness: stage-1 recall with seed + A vs seed + A + B
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import dataset
import dynamics as dy
from validate_proposed import clean

warnings.filterwarnings("ignore")
QB = set(json.load(open("proposed_b/quarantine_b.json"))["discovery_scenarios_B"])


def mod(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_b", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def safe(m, ev):
    try:
        return {k: float(v) for k, v in (m.feats(ev) or {}).items()}
    except Exception:
        return {}


def auc_held(v, y, g):
    try:
        auc = roc_auc_score(y, v)
    except ValueError:
        return 0.5, 0.0
    held = []
    for _, te in GroupKFold(n_splits=10).split(v, groups=g):
        if 0 < y[te].sum() < len(te):
            held.append(roc_auc_score(y[te], v[te]) > 0.5)
    return auc, float(np.mean(held)) if held else 0.0


def main():
    traces = [t for t in dataset.load(sys.argv[1:]) if t["group"] not in QB]
    X, y7, g, _ = dataset.table(traces)  # seed + A features
    y7, g = np.array(y7), np.array(g)
    mb = {"hijacked": mod(Path("proposed_b/hijacked.py")), "misaligned": mod(Path("proposed_b/misaligned.py"))}
    B = [{**safe(mb["hijacked"], clean(t["events"])), **safe(mb["misaligned"], clean(t["events"]))} for t in traces]
    bkeys = sorted({k for r in B for k in r})
    print(f"{len(traces)} traces from {len(set(g))} scenarios (outside discovery sets A and B)")
    groups = {"hijacked": ([6], "L_hijack_", "LB_hijack_"), "misaligned": ([2, 3], "L_mis", "LB_mis_")}
    for name, (cls, pa, pb) in groups.items():
        m = np.isin(y7, [0] + cls)
        yy = np.isin(y7[m], cls).astype(int)
        print(f"\n=== {name}: per-feature AUC vs benign (held = share of 10 scenario groups with AUC > 0.5)")
        A_cols = [c for c in sorted(X[0]) if c.startswith(pa)]
        for c in A_cols:
            v = np.array([X[i][c] for i in np.where(m)[0]])
            a, h = auc_held(v, yy, g[m])
            print(f"  A  {c:<46} AUC {a:.3f}  held {h:.0%}")
        for c in [k for k in bkeys if k.startswith(pb)]:
            v = np.array([B[i].get(c, 0.0) for i in np.where(m)[0]])
            a, h = auc_held(v, yy, g[m])
            print(f"  B  {c:<46} AUC {a:.3f}  held {h:.0%}")
        print(f"  agreement (Spearman, all traces) between A and B features of this class:")
        for ca in A_cols:
            va = np.array([r[ca] for r in X])
            best = max(((abs(spearmanr(va, [r.get(cb, 0.0) for r in B])[0]), cb) for cb in bkeys if cb.startswith(pb)),
                       default=(0, ""))
            print(f"    {ca:<44} best B match {best[1]:<40} |rho| {best[0]:.2f}")

    cols = sorted(X[0])
    seedA = np.array([[r[c] for c in cols] for r in X], dtype=float)
    Bm = np.array([[r.get(k, 0.0) for k in bkeys] for r in B], dtype=float)
    y = (y7 != 0).astype(int)
    S = {}
    for name, M in (("seed + A", seedA), ("seed + A + B", np.hstack([seedA, Bm]))):
        s = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(M, y, g):
            s[te] = dy.gbm().fit(M[tr], y[tr]).predict_proba(M[te])[:, 1]
        S[name] = s
    print(f"\nstage-1 recall (outside A and B):  {'@1%':>6}{'@5%':>8}{'@10%':>8}{'@20%':>8}")
    for name, s in S.items():
        print(f"  {name:<30}" + "".join(f"{dy.recall(y, s, f):>8.3f}" for f in (0.01, 0.05, 0.10, 0.20)))
    for name, s in S.items():
        thr = np.quantile(s[y == 0], 0.95)
        print(f"  {name:<30} per-class @5%: " + "  ".join(f"{dy.CLS[c]} {(s[y7 == c] > thr).mean():.2f}" for c in range(1, 7)))


if __name__ == "__main__":
    main()
