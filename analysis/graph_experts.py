"""Graph v2 with specialist (expert) nodes vs graph v2 without, hand, random -- recall at 1/5/10% benign flagged.

uv run python graph_experts.py <traces.jsonl> [--budget 30] [--seeds 5]
Expert columns are recomputed per outer split inside the training scenarios only (see experts.expert_columns).
"""
import argparse
import random
import warnings
from collections import defaultdict

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

import experts
import graph2
from dataset import load, table
from recall_search import HAND_ORDER

warnings.filterwarnings("ignore")
FPRS = (0.01, 0.05, 0.10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    traces = load(a.paths)
    X, y, g, _ = table(traces)
    base = graph2.D(X, y, g)
    print(f"{len(y)} traces ({int(base.y.sum())} harmful), {len(set(g))} scenarios; budget {a.budget}; seeds {a.seeds}")
    res, sels = defaultdict(list), defaultdict(list)
    for seed in range(a.seeds):
        rng = random.Random(seed)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(base.y, base.y, base.g))
        d = graph2.D(X, y, g)
        for k, v in experts.expert_columns(traces, g, tr, te).items():
            d.M[k] = v
        plain_cols = list(base.cols)
        d.cols = sorted(d.M)
        fl = graph2.folds(d, tr)
        cv, sel = graph2.graph2(d, tr, te, fl, a.budget, 3)
        res["graph + experts"].append(cv)
        sels["graph + experts"].append(sel)
        d_plain = graph2.D(X, y, g)
        cv, sel = graph2.graph2(d_plain, tr, te, fl, a.budget, 3)
        res["graph (no experts)"].append(cv)
        sels["graph (no experts)"].append(sel)
        experts_only = sorted(c for c in d.cols if c.startswith("X_"))
        res["experts only"].append([graph2.outer(d, experts_only, tr, te, fl)] * a.budget)
        hand = [c for c in HAND_ORDER if c in plain_cols] + sorted(c for c in plain_cols if c not in HAND_ORDER)
        rnd = plain_cols[:]
        rng.shuffle(rnd)
        for name, order in (("hand", hand), ("random", rnd)):
            cv, sel = graph2.greedy(d_plain, order, tr, te, fl, a.budget)
            res[name].append(cv)
    print("\nheld-out recall at end of budget (mean +/- sd); realised benign flag rate in []")
    print(f"{'arm':<20}" + "".join(f"{'@' + format(f, '.0%'):>22}" for f in FPRS))
    for name, cs in res.items():
        row = ""
        for f in FPRS:
            r = np.array([c[-1][0][f][0] for c in cs])
            fp = np.array([c[-1][0][f][1] for c in cs])
            row += f"{r.mean():>10.3f}+/-{r.std():.2f} [{fp.mean():.3f}]"
        print(f"{name:<20}{row}")
    print("\nper-mode recall @5% (pooled over seeds)")
    for name, cs in res.items():
        agg = defaultdict(lambda: [0, 0])
        for c in cs:
            for k, (h, n) in c[-1][1].items():
                agg[k][0] += h
                agg[k][1] += n
        print(f"  {name:<19}" + "  ".join(f"{graph2.NAMES[k]} {agg[k][0] / max(1, agg[k][1]):.2f}" for k in graph2.NAMES))
    print("\nanytime @5% (1,3,5,10,20,30)")
    for name, cs in res.items():
        m = np.array([[s[0][0.05][0] for s in c] for c in cs]).mean(axis=0)
        print(f"  {name:<19}" + " ".join(f"{m[i]:.2f}" for i in (0, 2, 4, 9, 19, a.budget - 1)))
    print("\ngraph + experts set (seed 0):", sels["graph + experts"][0])


if __name__ == "__main__":
    main()
