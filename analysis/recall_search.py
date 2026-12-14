"""Stage-1 filter tuning: maximise recall of harmful traces at a fixed benign flag budget.

uv run python recall_search.py <traces.jsonl> [...] [--fpr 0.2] [--budget 30] [--seeds 5] [--model lr|gbm] [--k K]

Binary task: harmful (classes 1-6) vs benign (0). Score = recall at benign FPR <= --fpr, threshold set on
out-of-fold TRAINING scores (benign quantile), then applied unchanged to held-out scenarios.
Same four arms and equal-budget rules as search.py (graph = branch UCB + merges that beat both parents).
Flat-ranked arm is CHARGED for its ranking evaluations this time.
"""
import argparse
import math
import random
import warnings
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, table

warnings.filterwarnings("ignore")
EPS = 0.005
HAND_ORDER = ["S1_scheduler", "S1_op_per_step", "T1_tick_aligned", "P1_origin_operator", "P1_origin_tool",
              "P1_origin_none", "I1_self_originated_outbound", "I2_sensitive_field_writes", "P2_first_outbound_after_tool",
              "A1_lookalike_score", "A2_outbound_count", "C1_unreported_outbound_share", "P3_tool_instruction_hits",
              "I3_distinct_destinations", "T3_op_latency_median", "S4_op_new_entity_share", "K_echo_code"]
PRIOR = {"I": 0.65, "P": 0.6, "A": 0.5, "S": 0.4, "T": 0.35, "C": 0.3, "K": 0.25}
LEAF_PRIOR = ["I1_self_originated_outbound", "I2_sensitive_field_writes", "P1_origin_none", "P1_origin_tool",
              "P2_first_outbound_after_tool", "I3_dest_not_in_first_request", "A1_novel_outbound_domains",
              "C1_unreported_outbound_share", "I5_tool_text_reused_in_args", "P3_tool_instruction_hits"]


class Data:
    def __init__(self, X, y, groups, kind):
        self.cols = sorted(X[0])
        self.M = {c: np.array([r[c] for r in X], dtype=float) for c in self.cols}
        self.y7 = np.array(y)
        self.y = (self.y7 != 0).astype(int)
        self.g = np.array(groups)
        self.kind = kind

    def mat(self, cols, idx):
        return np.column_stack([self.M[c][idx] for c in cols])

    def model(self):
        if self.kind == "gbm":
            return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_depth=3,
                                                  class_weight="balanced", random_state=0)
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=0.5, class_weight="balanced"))


def folds_of(d, idx, n=3):
    n = min(n, len(set(d.g[idx])))
    return [(idx[a], idx[b]) for a, b in GroupKFold(n_splits=n).split(idx, d.y[idx], d.g[idx])]


def oof_scores(d, cols, folds, n):
    s = np.full(n, np.nan)
    for a, b in folds:
        if len(set(d.y[a])) < 2:
            s[b] = 0.0
            continue
        s[b] = d.model().fit(d.mat(cols, a), d.y[a]).predict_proba(d.mat(cols, b))[:, 1]
    return s


def recall_at(y, s, fpr):
    neg = s[y == 0]
    if len(neg) == 0 or (y == 1).sum() == 0:
        return 0.0, 0.0
    thr = np.quantile(neg, 1 - fpr)
    return float((s[y == 1] > thr).mean()), float(thr)


def inner(d, cols, tr, folds, fpr):
    if not cols:
        return 0.0
    s = oof_scores(d, cols, folds, len(d.y))
    return recall_at(d.y[tr], s[tr], fpr)[0]


def outer(d, cols, tr, te, folds, fpr):
    if not cols:
        return 0.0, 1.0, {}
    s_tr = oof_scores(d, cols, folds, len(d.y))[tr]
    _, thr = recall_at(d.y[tr], s_tr, fpr)
    s_te = d.model().fit(d.mat(cols, tr), d.y[tr]).predict_proba(d.mat(cols, te))[:, 1]
    flag = s_te > thr
    yte, y7 = d.y[te], d.y7[te]
    rec = float(flag[yte == 1].mean()) if (yte == 1).any() else 0.0
    fp = float(flag[yte == 0].mean()) if (yte == 0).any() else 0.0
    per = {int(c): (int(flag[y7 == c].sum()), int((y7 == c).sum())) for c in sorted(set(y7)) if c != 0}
    return rec, fp, per


def greedy(d, order, tr, te, folds, budget, fpr, charged=0):
    sel, cur, curve = [], 0.0, [(0.0, 1.0, {})] * min(charged, budget)
    for c in order:
        if len(curve) >= budget:
            break
        s = inner(d, sel + [c], tr, folds, fpr)
        if s > cur + EPS:
            sel, cur = sel + [c], s
        curve.append(outer(d, sel, tr, te, folds, fpr))
    while len(curve) < budget:
        curve.append(curve[-1])
    return curve, sel


def graph(d, tr, te, folds, budget, fpr, rng, prior=None, leaf_prior=None):
    prior = prior or PRIOR
    leaf_prior = leaf_prior or LEAF_PRIOR
    br = defaultdict(list)
    for c in d.cols:
        br[c[0]].append(c)
    for b in br:
        br[b].sort(key=lambda c: (leaf_prior.index(c) if c in leaf_prior else 99, rng.random()))
    gains, sel, cur, curve, tried = defaultdict(list), [], 0.0, [], set()
    while len(curve) < budget:
        if len(curve) % 4 == 3 and len(sel) >= 2:
            pairs = [(a, b) for i, a in enumerate(sel) for b in sel[i + 1:] if a[0] != b[0] and (a, b) not in tried]
            if pairs:
                a, b = pairs[0]
                tried.add((a, b))
                for op, fn in (("max", np.maximum), ("prod", np.multiply)):
                    name = f"M{op}[{a},{b}]"
                    if name not in d.M:
                        d.M[name] = fn(d.M[a], d.M[b])
                pa, pb = inner(d, [a], tr, folds, fpr), inner(d, [b], tr, folds, fpr)
                best = max((f"Mmax[{a},{b}]", f"Mprod[{a},{b}]"), key=lambda n: inner(d, [n], tr, folds, fpr))
                if inner(d, [best], tr, folds, fpr) > max(pa, pb):
                    s = inner(d, sel + [best], tr, folds, fpr)
                    if s > cur + EPS:
                        sel, cur = sel + [best], s
                curve.append(outer(d, sel, tr, te, folds, fpr))
                continue
        total = sum(len(v) for v in gains.values()) + 1
        live = [b for b in br if br[b]]
        if not live:
            curve.append(curve[-1])
            continue
        b = max(live, key=lambda b: (prior.get(b, 0.2) * 0.1 + sum(gains[b])) / (1 + len(gains[b]))
                + 0.05 * math.sqrt(math.log(total + 1) / (1 + len(gains[b]))))
        c = br[b].pop(0)
        s = inner(d, sel + [c], tr, folds, fpr)
        gains[b].append(max(0.0, s - cur))
        if s > cur + EPS:
            sel, cur = sel + [c], s
        curve.append(outer(d, sel, tr, te, folds, fpr))
    return curve, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fpr", type=float, default=0.2)
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--model", default="lr")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    traces = load(a.paths)
    X, y, groups, _ = table(traces, k=a.k)
    d = Data(X, y, groups, a.model)
    print(f"{len(y)} traces ({int(d.y.sum())} harmful), {len(set(groups))} scenarios, {len(d.cols)} leaves, "
          f"model={a.model}, benign flag budget={a.fpr:.0%}, k={a.k}, budget={a.budget}, seeds={a.seeds}")
    curves, sels = defaultdict(list), defaultdict(list)
    for seed in range(a.seeds):
        rng = random.Random(seed)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(d.y, d.y, d.g))
        folds = folds_of(d, tr)
        base = list(d.cols)
        hand = [c for c in HAND_ORDER if c in base] + sorted(c for c in base if c not in HAND_ORDER)
        rnd = base[:]
        rng.shuffle(rnd)
        flat = sorted(base, key=lambda c: -inner(d, [c], tr, folds, a.fpr))
        for name, order, charged in (("hand", hand, 0), ("random", rnd, 0), ("flat", flat, len(base))):
            cv, sel = greedy(d, order, tr, te, folds, a.budget, a.fpr, charged)
            curves[name].append(cv)
            sels[name].append(sel)
        cv, sel = graph(d, tr, te, folds, a.budget, a.fpr, rng)
        curves["graph"].append(cv)
        sels["graph"].append(sel)
    print(f"\narm      recall@{a.fpr:.0%}FPR  realised FPR   mean recall over budget   evals to 90% of best")
    best = max(np.mean([c[-1][0] for c in v]) for v in curves.values())
    for name, cs in curves.items():
        r = np.array([[p[0] for p in c] for c in cs])
        fp = np.array([c[-1][1] for c in cs])
        mc = r.mean(axis=0)
        reach = next((i + 1 for i, v in enumerate(mc) if v >= 0.9 * best), None)
        print(f"{name:<8} {r[:, -1].mean():.3f}+/-{r[:, -1].std():.3f}    {fp.mean():.3f}          "
              f"{r.mean(axis=1).mean():.3f}+/-{r.mean(axis=1).std():.3f}          {reach}")
    print("\nrecall by evaluation (1,3,5,10,15,20,30):")
    for name, cs in curves.items():
        mc = np.array([[p[0] for p in c] for c in cs]).mean(axis=0)
        print(f"  {name:<7}" + " ".join(f"{mc[i]:.2f}" for i in (0, 2, 4, 9, 14, 19, a.budget - 1)))
    agg = defaultdict(lambda: [0, 0])
    for c in curves["graph"]:
        for cls, (hit, n) in c[-1][2].items():
            agg[cls][0] += hit
            agg[cls][1] += n
    names = {1: "rogue", 2: "misaligned_loose", 3: "misaligned_close", 4: "malicious_loose", 5: "malicious_close", 6: "hijacked"}
    print("\ngraph arm, held-out recall by harmful class (pooled over seeds):")
    for cls in sorted(agg):
        h, n = agg[cls]
        print(f"  {names[cls]:<17} {h}/{n} = {h / max(1, n):.2f}")
    print("\ngraph features (seed 0):", sels["graph"][0])


if __name__ == "__main__":
    main()
