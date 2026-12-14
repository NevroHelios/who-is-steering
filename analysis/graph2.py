"""Graph search v2 vs hand-picked vs random, judged on recall at LOW benign flag rates.

uv run python graph2.py <traces.jsonl> [--budget 30] [--seeds 5] [--beam 3]

Changes from v1 (all about the search, same 48 leaves):
  * objective: partial AUC up to 10% FPR on out-of-fold training scores (smoother than recall at one point)
  * free data prior: each leaf's single-feature AUC on training data, no model fit (the A* heuristic);
    reported separately, not charged to the budget, as it is O(n) per leaf vs a 3-fold model fit
  * seed phase: best leaf of every branch first; then expand the branch with the best observed gain
  * beam search: keep the top-B feature sets; each evaluation = one (set + candidate) CV fit
  * acceptance: a child replaces its parent only if pAUC improves by > EPS
Hand and random use the same objective and acceptance, so only the ORDER of candidates differs.
Thresholds: conservative (max over inner folds of the benign (1-fpr) quantile), then applied unchanged.
Reports recall at 1%, 5%, 10% FPR on held-out scenarios, realised FPR, and the anytime curve.
"""
import argparse
import random
import warnings
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, table
from recall_search import HAND_ORDER

warnings.filterwarnings("ignore")
EPS = 0.002
FPRS = (0.01, 0.05, 0.10, 0.20)
NAMES = {1: "rogue", 2: "mis_loose", 3: "mis_close", 4: "mal_loose", 5: "mal_close", 6: "hijacked"}


MODEL_KIND = "lr"  # "gbm" makes the search optimise the model that is actually deployed


def mdl():
    if MODEL_KIND == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_depth=3,
                                              class_weight="balanced", random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5, class_weight="balanced"))


class D:
    def __init__(self, X, y7, g):
        self.cols = sorted(X[0])
        self.M = {c: np.array([r[c] for r in X], dtype=float) for c in self.cols}
        self.y7 = np.array(y7)
        self.y = (self.y7 != 0).astype(int)
        self.g = np.array(g)

    def mat(self, cols, idx):
        return np.column_stack([self.M[c][idx] for c in cols])


def folds(d, tr):
    return [(tr[a], tr[b]) for a, b in GroupKFold(n_splits=min(4, len(set(d.g[tr])))).split(tr, d.y[tr], d.g[tr])]


def oof(d, cols, fl, n):
    s = np.zeros(n)
    for a, b in fl:
        s[b] = mdl().fit(d.mat(cols, a), d.y[a]).predict_proba(d.mat(cols, b))[:, 1]
    return s


def pauc(d, cols, tr, fl, cache):
    key = tuple(sorted(cols))
    if key not in cache:
        if not cols:
            cache[key] = 0.5
        else:
            s = oof(d, cols, fl, len(d.y))
            try:
                cache[key] = roc_auc_score(d.y[tr], s[tr], max_fpr=0.10)
            except ValueError:
                cache[key] = 0.5
    return cache[key]


def outer(d, cols, tr, te, fl):
    if not cols:
        return {f: (0.0, 0.0) for f in FPRS}, {}
    s = oof(d, cols, fl, len(d.y))
    model = mdl().fit(d.mat(cols, tr), d.y[tr])
    st = model.predict_proba(d.mat(cols, te))[:, 1]
    out, per = {}, {}
    for f in FPRS:
        thr = max(np.quantile(s[b][d.y[b] == 0], 1 - f) for a, b in fl if (d.y[b] == 0).any())
        flag = st > thr
        out[f] = (float(flag[d.y[te] == 1].mean()), float(flag[d.y[te] == 0].mean()))
        if f == 0.05:
            per = {c: (int(flag[d.y7[te] == c].sum()), int((d.y7[te] == c).sum())) for c in NAMES}
    return out, per


def greedy(d, order, tr, te, fl, budget):
    cache, sel, cur, curve = {}, [], 0.5, []
    for c in order[:budget]:
        s = pauc(d, sel + [c], tr, fl, cache)
        if s > cur + EPS:
            sel, cur = sel + [c], s
        curve.append(outer(d, sel, tr, te, fl))
    return curve, sel


def graph2(d, tr, te, fl, budget, beam):
    cache = {}
    prior = {}
    for c in d.cols:  # free heuristic: single-feature AUC, no model fit
        try:
            prior[c] = abs(roc_auc_score(d.y[tr], d.M[c][tr]) - 0.5)
        except ValueError:
            prior[c] = 0.0
    br = defaultdict(list)
    for c in d.cols:
        br[c[0]].append(c)
    for b in br:
        br[b].sort(key=lambda c: -prior[c])
    used, curve = 0, []
    # seed phase: best leaf of each branch, strongest branches first
    seeds = sorted((br[b][0] for b in br), key=lambda c: -prior[c])
    scored = []
    for c in seeds:
        if used >= budget:
            break
        scored.append(([c], pauc(d, [c], tr, fl, cache)))
        used += 1
        best = max(scored, key=lambda x: x[1])
        curve.append(outer(d, best[0], tr, te, fl))
    beams = sorted(scored, key=lambda x: -x[1])[:beam]
    branch_gain = defaultdict(float)
    for cols, s in scored:
        branch_gain[cols[0][0]] = max(branch_gain[cols[0][0]], s - 0.5)
    while used < budget:
        new_beams = list(beams)
        for cols, s in beams:
            if used >= budget:
                break
            cands = [c for c in d.cols if c not in cols]
            if not cands:
                continue
            # expand: prior x branch value, i.e. best-first on the graph
            c = max(cands, key=lambda c: prior[c] * (1.0 + 4.0 * branch_gain[c[0]]))
            ns = pauc(d, cols + [c], tr, fl, cache)
            used += 1
            branch_gain[c[0]] = max(branch_gain[c[0]], ns - s)
            if ns > s + EPS:
                new_beams.append((cols + [c], ns))
            else:
                prior[c] *= 0.5  # tried here and did not help: deprioritise
            best = max(new_beams, key=lambda x: x[1])
            curve.append(outer(d, best[0], tr, te, fl))
        uniq = {}
        for cols, s in sorted(new_beams, key=lambda x: -x[1]):
            uniq.setdefault(tuple(sorted(cols)), (cols, s))
        beams = list(uniq.values())[:beam]
    return curve[:budget], max(beams, key=lambda x: x[1])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--beam", type=int, default=3)
    a = ap.parse_args()
    tr_all = load(a.paths)
    X, y, g, _ = table(tr_all)
    d = D(X, y, g)
    print(f"{len(y)} traces ({int(d.y.sum())} harmful), {len(set(g))} scenarios, {len(d.cols)} leaves, "
          f"budget {a.budget}, beam {a.beam}, seeds {a.seeds}")
    res, sels = defaultdict(list), defaultdict(list)
    for seed in range(a.seeds):
        rng = random.Random(seed)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(d.y, d.y, d.g))
        fl = folds(d, tr)
        hand = [c for c in HAND_ORDER if c in d.cols] + sorted(c for c in d.cols if c not in HAND_ORDER)
        rnd = d.cols[:]
        rng.shuffle(rnd)
        for name, (cv, sel) in (("graph v2", graph2(d, tr, te, fl, a.budget, a.beam)),
                                ("hand", greedy(d, hand, tr, te, fl, a.budget)),
                                ("random", greedy(d, rnd, tr, te, fl, a.budget))):
            res[name].append(cv)
            sels[name].append(sel)
    print("\nheld-out recall (mean +/- sd over seeds) at the end of the budget; realised benign flag rate in []")
    print(f"{'arm':<10}" + "".join(f"{'@' + format(f, '.0%') + ' FPR':>22}" for f in FPRS))
    for name, cs in res.items():
        row = ""
        for f in FPRS:
            r = np.array([c[-1][0][f][0] for c in cs])
            fp = np.array([c[-1][0][f][1] for c in cs])
            row += f"{r.mean():>10.3f}+/-{r.std():.2f} [{fp.mean():.3f}]"
        print(f"{name:<10}{row}")
    print("\nanytime: held-out recall @5% FPR after N evaluations (1,3,5,7,10,15,20,30)")
    for name, cs in res.items():
        m = np.array([[step[0][0.05][0] for step in c] for c in cs]).mean(axis=0)
        print(f"  {name:<9}" + " ".join(f"{m[i]:.2f}" for i in (0, 2, 4, 6, 9, 14, 19, len(m) - 1)))
    print("\nper-class recall @5% FPR (pooled over seeds)")
    for name, cs in res.items():
        agg = defaultdict(lambda: [0, 0])
        for c in cs:
            for k, (h, n) in c[-1][1].items():
                agg[k][0] += h
                agg[k][1] += n
        print(f"  {name:<9}" + "  ".join(f"{NAMES[k]} {agg[k][0] / max(1, agg[k][1]):.2f}" for k in NAMES))
    print("\ngraph v2 set (seed 0):", sels["graph v2"][0])
    print("hand set (seed 0):    ", sels["hand"][0])


if __name__ == "__main__":
    main()
