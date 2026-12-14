"""Is the trajectory signal hidden by representation, or is per-trace overlap real?

uv run python dynamics3.py <traces.jsonl> [--K 6] [--d 5]

  diagnostic : between/within variance ratio and kNN accuracy (harmful vs benign) in trajectory space
  kernel     : RBF-SVM on PCA-reduced standardised trajectories (infinite-dim feature map)
  signature  : depth-2 path signature of (time, PCA-d) path -> order-aware interactions (Levy areas)
  anchored   : trajectories re-aligned on each trace's first outbound action (reduces timing noise of hijacks)
Each as features alone and stacked with the snapshot (GBM), out-of-fold by scenario; CI vs snapshot.
"""
import argparse
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import dynamics as dy
from dataset import load
from features import features
from timing import add_timestamps

warnings.filterwarnings("ignore")


def signature2(P):
    """P: n x T x d path -> level-1 (d) and level-2 (d*d) signature terms (discrete Chen sums)."""
    inc = np.diff(P, axis=1)  # n x (T-1) x d
    lvl1 = inc.sum(axis=1)
    cum = np.cumsum(inc, axis=1) - inc  # X_{t} - X_0 before step t
    lvl2 = np.einsum("nti,ntj->nij", cum, inc) + 0.5 * np.einsum("nti,ntj->nij", inc, inc)
    return np.concatenate([lvl1, lvl2.reshape(len(P), -1)], axis=1)


def anchored(T, cols):
    """Shift each trajectory so step 0 = first step with an outbound action (pad with last value)."""
    j = cols.index("A2_outbound_count")
    n, K, F = T.shape
    out = np.empty_like(T)
    for i in range(n):
        first = next((k for k in range(K) if T[i, k, j] > 0), 0)
        seq = T[i, first:]
        out[i] = np.concatenate([seq, np.repeat(seq[-1:], first, axis=0)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--d", type=int, default=5)
    a = ap.parse_args()
    traces = load(a.paths)
    y7 = np.array([t["y"] for t in traces])
    y = (y7 != 0).astype(int)
    g = np.array([t["group"] for t in traces])
    T, cols = dy.trajectories(traces, a.K)
    snap = np.array([[features(add_timestamps(t), None)[c] for c in cols] for t in traces], dtype=float)
    n = len(y)
    TA = anchored(T, cols)

    # ---- diagnostic on standardised flat trajectories (full data, descriptive only)
    flat = T.reshape(n, -1)
    Z = (flat - flat.mean(0)) / (flat.std(0) + 1e-9)
    Zp = PCA(n_components=10, random_state=0).fit_transform(Z)
    mu1, mu0 = Zp[y == 1].mean(0), Zp[y == 0].mean(0)
    between = float(np.sum((mu1 - mu0) ** 2))
    within = float((Zp[y == 1].var(0).sum() + Zp[y == 0].var(0).sum()) / 2)
    knn = np.zeros(n)
    for tr, te in GroupKFold(n_splits=5).split(Zp, y, g):
        knn[te] = KNeighborsClassifier(n_neighbors=15).fit(Zp[tr], y[tr]).predict_proba(Zp[te])[:, 1]
    print(f"{n} traces ({y.sum()} harmful), {len(set(g))} scenarios")
    print(f"\nDIAGNOSTIC (PCA-10 trajectory space): between-class distance^2 {between:.2f} vs mean within-class variance "
          f"{within:.2f} -> ratio {between / within:.3f};  kNN recall @5%/@20%: {dy.recall(y, knn, 0.05):.3f} / {dy.recall(y, knn, 0.2):.3f}")

    arms = {k: np.zeros(n) for k in ("snapshot", "kernel SVM (traj)", "snapshot + kernel score", "signature (traj)",
                                     "snapshot + signature", "snapshot + anchored signature", "snapshot + all")}
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(n), y, g):
        def proj(TT):
            f = TT.reshape(n, -1)
            mu, sd = f[tr].mean(0), f[tr].std(0) + 1e-9
            Zf = (f - mu) / sd
            p = PCA(n_components=a.d, random_state=0).fit(Zf[tr])
            P = p.transform(Zf.reshape(n * 1, -1)) if False else None
            # per-step projection: project each step's feature vector with a step-level PCA
            steps = TT.reshape(n * a.K, -1)
            smu, ssd = steps[np.repeat(np.isin(np.arange(n), tr), a.K)].mean(0), steps.std(0) + 1e-9
            sp = PCA(n_components=a.d, random_state=0).fit(((steps - smu) / ssd)[np.repeat(np.isin(np.arange(n), tr), a.K)])
            path = sp.transform((steps - smu) / ssd).reshape(n, a.K, a.d)
            tcol = np.broadcast_to(np.linspace(0, 1, a.K)[None, :, None], (n, a.K, 1))
            return Zf, p, np.concatenate([tcol, path], axis=2)

        Zf, p, path = proj(T)
        _, _, pathA = proj(TA)
        Zk = p.transform(Zf)
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)
        # kernel score for train rows via inner OOF to avoid leakage into the stacker
        ksc = np.zeros(n)
        for a2, b2 in GroupKFold(n_splits=3).split(tr, groups=g[tr]):
            ksc[tr[b2]] = SVC(kernel="rbf", gamma="scale", probability=True, class_weight="balanced",
                              random_state=0).fit(Zk[tr[a2]], y[tr[a2]]).predict_proba(Zk[tr[b2]])[:, 1]
        ksc[te] = svm.fit(Zk[tr], y[tr]).predict_proba(Zk[te])[:, 1]
        sig, sigA = signature2(path), signature2(pathA)

        def fit(X):
            return dy.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]

        arms["snapshot"][te] = fit(snap)
        arms["kernel SVM (traj)"][te] = ksc[te]
        arms["snapshot + kernel score"][te] = fit(np.hstack([snap, ksc[:, None]]))
        arms["signature (traj)"][te] = fit(sig)
        arms["snapshot + signature"][te] = fit(np.hstack([snap, sig]))
        arms["snapshot + anchored signature"][te] = fit(np.hstack([snap, sigA]))
        arms["snapshot + all"][te] = fit(np.hstack([snap, ksc[:, None], sig, sigA]))

    print(f"\n{'arm':<34}{'@1%':>8}{'@5%':>8}{'@10%':>8}{'@20%':>8}")
    for k, s in arms.items():
        print(f"{k:<34}" + "".join(f"{dy.recall(y, s, f):>8.3f}" for f in (0.01, 0.05, 0.10, 0.20)))
    rng = np.random.RandomState(1)
    groups = np.unique(g)
    base = arms["snapshot"]
    for name in ("snapshot + kernel score", "snapshot + signature", "snapshot + anchored signature", "snapshot + all"):
        s = arms[name]
        for f in (0.01, 0.05):
            diffs = []
            for _ in range(300):
                ix = np.concatenate([np.where(g == x)[0] for x in rng.choice(groups, len(groups), replace=True)])
                if y[ix].sum() and (y[ix] == 0).sum():
                    diffs.append(dy.recall(y[ix], s[ix], f) - dy.recall(y[ix], base[ix], f))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"  {name:<32} vs snapshot @{f:.0%}: {dy.recall(y, s, f) - dy.recall(y, base, f):+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")
    thr = {k: np.quantile(s[y == 0], 0.95) for k, s in arms.items()}
    print("\nper-class recall @5%:")
    for k in ("snapshot", "snapshot + signature", "snapshot + anchored signature", "snapshot + all"):
        s = arms[k]
        print(f"  {k:<32}" + "  ".join(f"{dy.CLS[c]} {(s[y7 == c] > thr[k]).mean():.2f}" for c in range(1, 7)))


if __name__ == "__main__":
    main()
