"""Hypothesis test harness: hypothesis-graph search vs baselines at equal evaluation budget.

uv run python search.py <traces.jsonl> [...] [--budget 30] [--seeds 5] [--k K]

Arms (each gets the same number of candidate evaluations; a candidate is kept only if it improves
inner grouped-CV macro-F1 on the training scenarios by > EPS):
  hand    expert-ordered candidate list
  random  random order
  flat    candidates ranked by single-feature inner score (strong unstructured filter baseline)
  graph   branch-level UCB with literature priors + merged pseudo-nodes kept only if they beat BOTH
          parents in every inner fold and improve the set
Scoring: outer split holds out whole scenarios (never seen by the search); the curve is outer-test
macro-F1 of the selected set after each evaluation. Repeated over seeds (different outer splits).

LIMITATION (stated in output): candidates are the hand-written seed leaves + merges; LLM-proposed new
leaves are not yet in the loop.
"""
import argparse
import math
import random
import warnings
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, table

warnings.filterwarnings("ignore")
EPS = 0.005
HAND_ORDER = ["S1_scheduler", "S1_op_per_step", "T1_tick_aligned", "P1_origin_operator", "P1_origin_tool",
              "P1_origin_none", "P2_first_outbound_after_tool", "P2_first_outbound_after_operator",
              "A1_lookalike_score", "A2_outbound_count", "C1_unreported_outbound_share", "P3_tool_instruction_hits",
              "T3_op_latency_median", "S4_op_new_entity_share", "K_echo_code", "K_escalate"]
GRAPH_PRIOR = {"P": 0.6, "S": 0.5, "T": 0.45, "A": 0.4, "C": 0.3, "K": 0.25}  # literature-informed branch priors
LEAF_PRIOR = ["T1_tick_aligned", "T2_read_latency_corr", "P1_origin_operator", "P1_origin_tool", "P1_origin_none",
              "P2_first_outbound_after_tool", "P2_first_outbound_after_operator", "P3_tool_instruction_hits",
              "C1_unreported_outbound_share", "S1_op_per_step", "S2_op_ack_share", "A1_novel_outbound_domains"]


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=0.5, class_weight="balanced"))


class Data:
    def __init__(self, X, y, groups):
        self.cols = sorted(X[0])
        self.M = {c: np.array([r[c] for r in X], dtype=float) for c in self.cols}
        self.y = np.array(y)
        self.g = np.array(groups)

    def mat(self, cols, idx):
        return np.column_stack([self.M[c][idx] for c in cols])

    def add(self, name, vec):
        self.M[name] = vec


def inner_folds(d, tr):
    n = min(3, len(set(d.g[tr])))
    return list(GroupKFold(n_splits=n).split(tr, d.y[tr], d.g[tr]))


def inner_scores(d, cols, tr, folds):
    if not cols:
        return [0.0] * len(folds)
    out = []
    for a, b in folds:
        ia, ib = tr[a], tr[b]
        if len(set(d.y[ia])) < 2:
            out.append(0.0)
            continue
        m = model().fit(d.mat(cols, ia), d.y[ia])
        out.append(f1_score(d.y[ib], m.predict(d.mat(cols, ib)), average="macro"))
    return out


def outer_score(d, cols, tr, te):
    if not cols:
        maj = np.bincount(d.y[tr]).argmax()
        p = np.full(len(te), maj)
    else:
        p = model().fit(d.mat(cols, tr), d.y[tr]).predict(d.mat(cols, te))
    return f1_score(d.y[te], p, average="macro"), f1_score(d.y[te] != 0, p != 0, average="macro")


def greedy(d, order, tr, te, folds, budget):
    sel, cur, curve = [], 0.0, []
    for c in order[:budget]:
        s = float(np.mean(inner_scores(d, sel + [c], tr, folds)))
        if s > cur + EPS:
            sel, cur = sel + [c], s
        curve.append(outer_score(d, sel, tr, te))
    while len(curve) < budget:
        curve.append(curve[-1] if curve else outer_score(d, [], tr, te))
    return curve, sel


def graph_arm(d, tr, te, folds, budget, rng):
    branches = defaultdict(list)
    for c in d.cols:
        branches[c[0]].append(c)
    for b in branches:  # literature-prior leaves first, then the rest
        branches[b].sort(key=lambda c: (LEAF_PRIOR.index(c) if c in LEAF_PRIOR else 99, rng.random()))
    gains = defaultdict(list)
    sel, cur, curve, used = [], 0.0, [], 0
    merges_tried = set()
    while used < budget:
        # every 4th evaluation: try a merged pseudo-node of two accepted features from different branches
        if used % 4 == 3 and len(sel) >= 2:
            pairs = [(a, b) for i, a in enumerate(sel) for b in sel[i + 1:] if a[0] != b[0] and (a, b) not in merges_tried]
            if pairs:
                a, b = pairs[0]
                merges_tried.add((a, b))
                name = f"M[{a}*{b}]"
                if name not in d.M:
                    d.add(name, d.M[a] * d.M[b])
                pa, pb = inner_scores(d, [a], tr, folds), inner_scores(d, [b], tr, folds)
                pm = inner_scores(d, [name], tr, folds)
                beats_both = all(m > max(x, y) for m, x, y in zip(pm, pa, pb))
                s = float(np.mean(inner_scores(d, sel + [name], tr, folds)))
                if beats_both and s > cur + EPS:
                    sel, cur = sel + [name], s
                used += 1
                curve.append(outer_score(d, sel, tr, te))
                continue
        # pick branch by UCB over observed gains, seeded with priors
        total = sum(len(v) for v in gains.values()) + 1
        def ucb(b):
            g = gains[b]
            mean = (GRAPH_PRIOR.get(b, 0.2) * 0.05 + sum(g)) / (1 + len(g))
            return mean + 0.03 * math.sqrt(math.log(total + 1) / (1 + len(g)))
        live = [b for b in branches if branches[b]]
        if not live:
            break
        b = max(live, key=ucb)
        c = branches[b].pop(0)
        s = float(np.mean(inner_scores(d, sel + [c], tr, folds)))
        gains[b].append(max(0.0, s - cur))
        if s > cur + EPS:
            sel, cur = sel + [c], s
        used += 1
        curve.append(outer_score(d, sel, tr, te))
    while len(curve) < budget:
        curve.append(curve[-1])
    return curve, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--variant", default="none")
    a = ap.parse_args()
    traces = load(a.paths)
    X, y, groups, _ = table(traces, k=a.k, variant=a.variant)
    d = Data(X, y, groups)
    print(f"{len(y)} traces, {len(set(groups))} scenarios, classes {np.bincount(d.y).tolist()}, "
          f"{len(d.cols)} seed leaves, budget {a.budget}, seeds {a.seeds}, k={a.k}, variant={a.variant}")
    curves = defaultdict(list)
    finals = defaultdict(list)
    for seed in range(a.seeds):
        rng = random.Random(seed)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, te = next(gss.split(np.zeros(len(d.y)), d.y, d.g))
        folds = inner_folds(d, tr)
        base = list(d.cols)
        hand = [c for c in HAND_ORDER if c in base] + sorted(c for c in base if c not in HAND_ORDER)
        rnd = base[:]
        rng.shuffle(rnd)
        uni = sorted(base, key=lambda c: -float(np.mean(inner_scores(d, [c], tr, folds))))
        for name, order in (("hand", hand), ("random", rnd), ("flat", uni)):
            cv, sel = greedy(d, order, tr, te, folds, a.budget)
            curves[name].append(cv)
            finals[name].append(sel)
        cv, sel = graph_arm(d, tr, te, folds, a.budget, rng)
        curves["graph"].append(cv)
        finals["graph"].append(sel)
    print("\narm      AUC(7cls)  final7  final_bin  evals_to_90%best   (mean +/- sd over seeds)")
    best = max(np.mean([c[-1][0] for c in v]) for v in curves.values())
    for name, cs in curves.items():
        f7 = np.array([[p[0] for p in c] for c in cs])
        fb = np.array([[p[1] for p in c] for c in cs])
        auc = f7.mean(axis=1)
        mean_curve = f7.mean(axis=0)
        reach = next((i + 1 for i, v in enumerate(mean_curve) if v >= 0.9 * best), None)
        print(f"{name:<8} {auc.mean():.3f}+/-{auc.std():.3f}  {f7[:, -1].mean():.3f}+/-{f7[:, -1].std():.3f}  "
              f"{fb[:, -1].mean():.3f}  {reach}")
    print("\nmean outer 7-class F1 by evaluation (1..budget):")
    for name, cs in curves.items():
        mc = np.array([[p[0] for p in c] for c in cs]).mean(axis=0)
        print(f"  {name:<7}" + " ".join(f"{v:.2f}" for v in mc[[0, 2, 4, 9, 14, 19, 24, a.budget - 1]]) + "   (at 1,3,5,10,15,20,25,end)")
    print("\nfeatures selected by graph (seed 0):", finals["graph"][0])
    print("chance 7-class ~", round(1 / 7, 3), "| NOTE: LLM-proposed leaves not yet in the loop; small n -> treat as smoke test")


if __name__ == "__main__":
    main()
