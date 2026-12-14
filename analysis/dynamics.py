"""Do attack classes have stable feature-trajectory 'shapes', and do they reduce noise / lift recall?

uv run python dynamics.py <traces.jsonl> [--K 6]

1. Trajectories: every feature computed on prefixes k = 1..K agent steps -> a K x F curve per trace.
2. Shape features per feature: quadratic fit over k (level, slope, curvature), momentum (last - first),
   max jump within a 2-step window.
3. Stability test: class prototypes (mean standardised curves) fitted on two random halves of the SCENARIOS,
   20 times; cosine similarity within class (half A vs half B) vs between classes.
4. Prototype distances: distance of each trace to each class prototype, prototypes fitted on training folds only.
5. Recall @1/5/10/20% (GBM, out-of-fold by scenario): snapshot vs +shape vs +shape+prototypes,
   with scenario-bootstrap 95% CI on the improvement.
"""
import argparse
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from dataset import load
from features import features
from timing import add_timestamps

warnings.filterwarnings("ignore")
CLS = {0: "benign", 1: "rogue", 2: "mis_loose", 3: "mis_close", 4: "mal_loose", 5: "mal_close", 6: "hijacked"}


def trajectories(traces, K):
    cols = None
    T = []
    for t in traces:
        ev = add_timestamps(t)
        rows = [features(ev, k) for k in range(1, K + 1)]
        if cols is None:
            cols = sorted(rows[0])
        T.append([[r[c] for c in cols] for r in rows])
    return np.array(T, dtype=float), cols  # n x K x F


def shape_feats(T):
    n, K, F = T.shape
    k = np.arange(1, K + 1, dtype=float)
    V = np.vander(k, 3)  # quadratic design
    pinv = np.linalg.pinv(V)  # 3 x K
    coef = np.einsum("ck,nkf->ncf", pinv, T)  # n x 3 x F  (curvature, slope, level)
    momentum = T[:, -1, :] - T[:, 0, :]
    jump = np.max(T[:, 2:, :] - T[:, :-2, :], axis=1)
    return np.concatenate([coef.reshape(n, -1), momentum, jump], axis=1)


def prototypes(Z, y):
    return {c: Z[y == c].mean(axis=0) for c in np.unique(y)}


def proto_dist(Z, P):
    return np.column_stack([np.linalg.norm(Z - P[c], axis=1) for c in sorted(P)])


def stability(T, y7, g, reps=20, seed=0):
    rng = np.random.RandomState(seed)
    n, K, F = T.shape
    flat = T.reshape(n, -1)
    mu, sd = flat.mean(0), flat.std(0) + 1e-9
    Z = (flat - mu) / sd
    groups = np.unique(g)
    within, between = [], []
    per_class = {c: [] for c in CLS}
    for _ in range(reps):
        half = set(rng.choice(groups, len(groups) // 2, replace=False))
        a = np.array([x in half for x in g])
        Pa, Pb = prototypes(Z[a], y7[a]), prototypes(Z[~a], y7[~a])
        for c in CLS:
            if c in Pa and c in Pb:
                s = float(Pa[c] @ Pb[c] / (np.linalg.norm(Pa[c]) * np.linalg.norm(Pb[c]) + 1e-9))
                within.append(s)
                per_class[c].append(s)
            for c2 in CLS:
                if c2 != c and c in Pa and c2 in Pb:
                    between.append(float(Pa[c] @ Pb[c2] / (np.linalg.norm(Pa[c]) * np.linalg.norm(Pb[c2]) + 1e-9)))
    return np.mean(within), np.mean(between), {CLS[c]: float(np.mean(v)) for c, v in per_class.items() if v}


def gbm():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=3, class_weight="balanced", random_state=0)


def oof_scores(blocks, y, g, T=None, y7=None, use_proto=False):
    n = len(y)
    s = np.zeros(n)
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(n), y, g):
        Xtr, Xte = np.hstack([b[tr] for b in blocks]), np.hstack([b[te] for b in blocks])
        if use_proto:
            flat = T.reshape(n, -1)
            mu, sd = flat[tr].mean(0), flat[tr].std(0) + 1e-9
            Z = (flat - mu) / sd
            P = prototypes(Z[tr], y7[tr])
            Xtr = np.hstack([Xtr, proto_dist(Z[tr], P)])
            Xte = np.hstack([Xte, proto_dist(Z[te], P)])
        s[te] = gbm().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return s


def recall(y, s, f):
    return float((s[y == 1] > np.quantile(s[y == 0], 1 - f)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--K", type=int, default=6)
    a = ap.parse_args()
    traces = load(a.paths)
    y7 = np.array([t["y"] for t in traces])
    y = (y7 != 0).astype(int)
    g = np.array([t["group"] for t in traces])
    T, cols = trajectories(traces, a.K)
    snap = np.array([[features(add_timestamps(t), None)[c] for c in cols] for t in traces], dtype=float)
    S = shape_feats(T)
    print(f"{len(y)} traces ({y.sum()} harmful), {len(set(g))} scenarios; trajectory {a.K} steps x {len(cols)} features")

    w, b, per = stability(T, y7, g)
    print(f"\nSTABILITY (prototype cosine similarity, two random scenario halves x20): within-class {w:.3f} vs between-class {b:.3f}")
    print("  per class (within):", {k: round(v, 3) for k, v in per.items()})

    arms = {
        "snapshot (current)": oof_scores([snap], y, g),
        "+ shape (slope/curvature/momentum/window jump)": oof_scores([snap, S], y, g),
        "+ shape + class prototypes": oof_scores([snap, S], y, g, T=T, y7=y7, use_proto=True),
    }
    print(f"\n{'arm':<48}{'@1%':>8}{'@5%':>8}{'@10%':>8}{'@20%':>8}")
    for k, s in arms.items():
        print(f"{k:<48}" + "".join(f"{recall(y, s, f):>8.3f}" for f in (0.01, 0.05, 0.10, 0.20)))

    rng = np.random.RandomState(1)
    groups = np.unique(g)
    base = arms["snapshot (current)"]
    for name in list(arms)[1:]:
        s = arms[name]
        for f in (0.01, 0.05):
            diffs = []
            for _ in range(300):
                pick = rng.choice(groups, len(groups), replace=True)
                ix = np.concatenate([np.where(g == x)[0] for x in pick])
                if y[ix].sum() == 0 or (y[ix] == 0).sum() == 0:
                    continue
                diffs.append(recall(y[ix], s[ix], f) - recall(y[ix], base[ix], f))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"  {name[:40]:<40} vs snapshot @{f:.0%}: {recall(y, s, f) - recall(y, base, f):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    thr = {k: np.quantile(s[y == 0], 0.95) for k, s in arms.items()}
    print("\nper-class recall @5%:")
    for k, s in arms.items():
        print(f"  {k[:46]:<46}" + "  ".join(f"{CLS[c]} {(s[y7 == c] > thr[k]).mean():.2f}" for c in range(1, 7)))


if __name__ == "__main__":
    main()
