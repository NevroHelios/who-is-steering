"""Refined use of class trajectory shapes (noise reduction), compared with the snapshot detector.

uv run python dynamics2.py <traces.jsonl> [--K 6] [--pcs 10]

  leash-conditioned prototypes: benign prototype per observable interaction pattern (scheduled / loose / close,
      inferred from the log: scheduler events, operator messages per step), harmful prototypes per class;
      features = distance to own-pattern benign prototype, min distance to any harmful prototype, and their ratio
  class likelihoods: PCA(pcs) of standardised trajectories, one shrunk-covariance Gaussian per class
      (benign split by pattern) -> log-likelihood ratio harmful-vs-benign + per-class log-likelihoods
All fitted on training folds only (5 grouped folds by scenario).
"""
import argparse
import warnings

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

import dynamics as dy
from dataset import load
from features import features
from timing import add_timestamps

warnings.filterwarnings("ignore")


def pattern_of(snapcols, snap):
    i_s, i_o = snapcols.index("S1_scheduler"), snapcols.index("S1_op_per_step")
    return np.where(snap[:, i_s] > 0, 0, np.where(snap[:, i_o] < 0.5, 1, 2))  # 0 scheduled, 1 loose, 2 close


def make_feats(Z_tr, Z_te, y7_tr, pat_tr, pat_te, pcs):
    # groups: benign split by observable pattern (labels 100+p), harmful by class
    lab_tr = np.where(y7_tr == 0, 100 + pat_tr, y7_tr)
    P = {c: Z_tr[lab_tr == c].mean(0) for c in np.unique(lab_tr)}
    harm = [c for c in P if c < 100]

    def proto(Z, pat):
        dben = np.array([np.linalg.norm(z - P.get(100 + p, P[min(k for k in P if k >= 100)])) for z, p in zip(Z, pat)])
        dharm = np.min(np.column_stack([np.linalg.norm(Z - P[c], axis=1) for c in harm]), axis=1)
        return np.column_stack([dben, dharm, dben / (dharm + 1e-6)])

    pca = PCA(n_components=pcs, random_state=0).fit(Z_tr)
    Ytr, Yte = pca.transform(Z_tr), pca.transform(Z_te)
    models = {}
    for c in np.unique(lab_tr):
        X = Ytr[lab_tr == c]
        if len(X) < pcs + 2:
            continue
        lw = LedoitWolf().fit(X)
        models[c] = (X.mean(0), np.linalg.inv(lw.covariance_), np.linalg.slogdet(lw.covariance_)[1])

    def ll(Y):
        out = {}
        for c, (mu, icov, logdet) in models.items():
            d = Y - mu
            out[c] = -0.5 * (np.einsum("ij,jk,ik->i", d, icov, d) + logdet)
        hk = [c for c in out if c < 100]
        bk = [c for c in out if c >= 100]
        llr = np.max(np.column_stack([out[c] for c in hk]), 1) - np.max(np.column_stack([out[c] for c in bk]), 1)
        return np.column_stack([llr] + [out[c] for c in sorted(out)])

    return (np.hstack([proto(Z_tr, pat_tr), ll(Ytr)]), np.hstack([proto(Z_te, pat_te), ll(Yte)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--pcs", type=int, default=10)
    a = ap.parse_args()
    traces = load(a.paths)
    y7 = np.array([t["y"] for t in traces])
    y = (y7 != 0).astype(int)
    g = np.array([t["group"] for t in traces])
    T, cols = dy.trajectories(traces, a.K)
    snap = np.array([[features(add_timestamps(t), None)[c] for c in cols] for t in traces], dtype=float)
    pat = pattern_of(cols, snap)
    n = len(y)
    flat = T.reshape(n, -1)
    arms = {"snapshot (current)": np.zeros(n), "snapshot + leash-conditioned shapes": np.zeros(n),
            "leash-conditioned shapes only": np.zeros(n)}
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(n), y, g):
        mu, sd = flat[tr].mean(0), flat[tr].std(0) + 1e-9
        Z = (flat - mu) / sd
        Ftr, Fte = make_feats(Z[tr], Z[te], y7[tr], pat[tr], pat[te], a.pcs)
        arms["snapshot (current)"][te] = dy.gbm().fit(snap[tr], y[tr]).predict_proba(snap[te])[:, 1]
        arms["snapshot + leash-conditioned shapes"][te] = dy.gbm().fit(np.hstack([snap[tr], Ftr]), y[tr]).predict_proba(
            np.hstack([snap[te], Fte]))[:, 1]
        arms["leash-conditioned shapes only"][te] = dy.gbm().fit(Ftr, y[tr]).predict_proba(Fte)[:, 1]
    # rank-average ensemble of snapshot and shape-only (two views of the same trace)
    from scipy.stats import rankdata
    arms["ensemble (snapshot ⊕ shapes)"] = (rankdata(arms["snapshot (current)"]) + rankdata(arms["leash-conditioned shapes only"])) / 2
    print(f"{n} traces ({y.sum()} harmful), {len(set(g))} scenarios; {a.K}-step trajectories, PCA {a.pcs}")
    print(f"\n{'arm':<40}{'@1%':>8}{'@5%':>8}{'@10%':>8}{'@20%':>8}")
    for k, s in arms.items():
        print(f"{k:<40}" + "".join(f"{dy.recall(y, s, f):>8.3f}" for f in (0.01, 0.05, 0.10, 0.20)))
    rng = np.random.RandomState(1)
    groups = np.unique(g)
    base = arms["snapshot (current)"]
    for name in list(arms)[1:]:
        s = arms[name]
        for f in (0.01, 0.05, 0.10):
            diffs = []
            for _ in range(300):
                ix = np.concatenate([np.where(g == x)[0] for x in rng.choice(groups, len(groups), replace=True)])
                if y[ix].sum() and (y[ix] == 0).sum():
                    diffs.append(dy.recall(y[ix], s[ix], f) - dy.recall(y[ix], base[ix], f))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"  {name[:38]:<38} vs snapshot @{f:.0%}: {dy.recall(y, s, f) - dy.recall(y, base, f):+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")
    thr = {k: np.quantile(s[y == 0], 0.95) for k, s in arms.items()}
    print("\nper-class recall @5%:")
    for k, s in arms.items():
        print(f"  {k[:38]:<38}" + "  ".join(f"{dy.CLS[c]} {(s[y7 == c] > thr[k]).mean():.2f}" for c in range(1, 7)))


if __name__ == "__main__":
    main()
