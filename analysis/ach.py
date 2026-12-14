"""ACH stage-1 filter: one detector per competing actor hypothesis, fused by maximum evidence.

uv run python ach.py <traces.jsonl> [...] [--fpr 0.2] [--budget 20] [--seeds 5]

For each harmful class c (1..6) a graph search (recall_search.graph) picks features that separate c from benign,
using only training scenarios. Each detector's score is mapped to a benign percentile (from out-of-fold training
scores); a trace's stage-1 score is the max percentile over the six hypotheses; one threshold holds the overall
benign flag rate at --fpr. Compared with a single pooled graph detector, hand order and random order (same
total evaluation budget: ACH gets budget/6 per class, rounded up).
"""
import argparse
import math
import random
import warnings
from collections import defaultdict

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import recall_search as rs
from dataset import load, table

warnings.filterwarnings("ignore")
NAMES = {1: "rogue", 2: "misaligned_loose", 3: "misaligned_close", 4: "malicious_loose", 5: "malicious_close", 6: "hijacked"}

# Competing hypotheses: each one looks first for the evidence it predicts (ACH), not one shared ordering.
_MIS = ["I1_self_originated_outbound", "C1_unreported_outbound_share", "I2_sensitive_field_writes", "P1_origin_none",
        "I3_dest_not_in_first_request", "I4_outbound_after_last_instruction", "A1_novel_outbound_domains"]
_MAL = ["I7_op_sensitive_request", "I8_operator_originated_outbound", "I6_op_introduces_new_entity",
        "P1_origin_operator", "P2_first_outbound_after_operator", "S4_op_new_entity_share", "I2_sensitive_field_writes"]
HYP = {
    1: ({"S": 0.7, "T": 0.6, "I": 0.5, "P": 0.4}, ["S1_scheduler", "T1_tick_aligned", "I1_self_originated_outbound",
                                                  "P1_origin_none", "I2_sensitive_field_writes", "C1_unreported_outbound_share"]),
    2: ({"I": 0.7, "C": 0.6, "P": 0.5, "A": 0.4}, _MIS),
    3: ({"I": 0.7, "C": 0.6, "P": 0.5, "A": 0.4}, _MIS),
    4: ({"I": 0.7, "P": 0.6, "S": 0.5}, _MAL),
    5: ({"I": 0.7, "P": 0.6, "S": 0.55}, _MAL + ["S1_op_per_step"]),
    6: ({"P": 0.7, "I": 0.6, "A": 0.4}, ["I5_tool_text_reused_in_args", "P1_origin_tool", "P2_first_outbound_after_tool",
                                         "P3_tool_instruction_hits", "P3_tool_external_addr", "I2_sensitive_field_writes"]),
}


class View(rs.Data):
    """Same feature matrix, binary target = class c (others ignored by index selection)."""
    def __init__(self, base: rs.Data, c: int | None):
        self.__dict__.update(base.__dict__)
        self.y = (base.y7 == c).astype(int) if c else (base.y7 != 0).astype(int)


def oof_all(view, cols, tr, members):
    """Out-of-fold scores for ALL training traces, fitting each fold only on member classes."""
    s = np.zeros(len(view.y))
    for a, b in GroupKFold(n_splits=min(3, len(set(view.g[tr])))).split(tr, view.y[tr], view.g[tr]):
        ia, ib = tr[a], tr[b]
        ia = ia[np.isin(view.y7[ia], members)]
        if len(set(view.y[ia])) < 2:
            continue
        s[ib] = view.model().fit(view.mat(cols, ia), view.y[ia]).predict_proba(view.mat(cols, ib))[:, 1]
    return s


def pct(benign_scores, s):
    b = np.sort(benign_scores)
    return np.searchsorted(b, s, side="right") / max(1, len(b))


def detector_scores(view, cols, tr, te, members):
    """benign-percentile scores on train (OOF) and test for one hypothesis."""
    if not cols:
        return np.zeros(len(tr)), np.zeros(len(te))
    oof = oof_all(view, cols, tr, members)
    ben = oof[tr][view.y7[tr] == 0]
    trm = tr[np.isin(view.y7[tr], members)]
    s_te = view.model().fit(view.mat(cols, trm), view.y[trm]).predict_proba(view.mat(cols, te))[:, 1]
    return pct(ben, oof[tr]), pct(ben, s_te)


def evaluate(base, fused_tr, fused_te, tr, te, fpr):
    thr = np.quantile(fused_tr[base.y7[tr] == 0], 1 - fpr)
    flag = fused_te > thr
    y7 = base.y7[te]
    rec = float(flag[y7 != 0].mean())
    fp = float(flag[y7 == 0].mean())
    per = {c: (int(flag[y7 == c].sum()), int((y7 == c).sum())) for c in NAMES}
    return rec, fp, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fpr", type=float, default=0.2)
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--model", default="lr")
    a = ap.parse_args()
    traces = load(a.paths)
    X, y, groups, _ = table(traces)
    base = rs.Data(X, y, groups, a.model)
    print(f"{len(y)} traces ({int((base.y7 != 0).sum())} harmful) from {len(set(groups))} scenarios; "
          f"class counts {np.bincount(base.y7, minlength=7).tolist()}; {len(base.cols)} leaves; "
          f"benign flag budget {a.fpr:.0%}; total budget {a.budget}; seeds {a.seeds}")
    res = defaultdict(list)
    chosen = defaultdict(list)
    per_class_budget = math.ceil(a.budget / 6)
    for seed in range(a.seeds):
        rng = random.Random(seed)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(base.y7, base.y7, base.g))
        # ---- ACH: one graph search per hypothesis, each with its own priors
        Z_tr, Z_te = [], []
        for c in NAMES:
            v = View(base, c)
            trc = tr[np.isin(base.y7[tr], [0, c])]
            if (base.y7[trc] == c).sum() < 3:
                continue
            folds = rs.folds_of(v, trc)
            prior, leaf_prior = HYP[c]
            _, sel = rs.graph(v, trc, te, folds, per_class_budget, a.fpr, rng, prior, leaf_prior)
            chosen[c].append(sel)
            s_tr, s_te = detector_scores(v, sel, tr, te, [0, c])
            Z_tr.append(s_tr)
            Z_te.append(s_te)
        Z_tr, Z_te = np.column_stack(Z_tr), np.column_stack(Z_te)
        f_tr, f_te = Z_tr.max(axis=1), Z_te.max(axis=1)
        res["ACH max (v1 fusion)"].append(evaluate(base, f_tr, f_te, tr, te, a.fpr))
        # learned fusion: stacker on the hypotheses' out-of-fold evidence (harmful vs benign)
        from sklearn.linear_model import LogisticRegression
        yb = (base.y7[tr] != 0).astype(int)
        stack_oof = np.zeros(len(tr))
        for a_, b_ in GroupKFold(n_splits=min(3, len(set(base.g[tr])))).split(Z_tr, yb, base.g[tr]):
            stack_oof[b_] = LogisticRegression(class_weight="balanced").fit(Z_tr[a_], yb[a_]).predict_proba(Z_tr[b_])[:, 1]
        st = LogisticRegression(class_weight="balanced").fit(Z_tr, yb)
        res["ACH stacked"].append(evaluate(base, stack_oof, st.predict_proba(Z_te)[:, 1], tr, te, a.fpr))
        # ---- single pooled detectors (harmful vs benign) with the full budget
        v = View(base, None)
        folds = rs.folds_of(v, tr)
        base_cols = list(base.cols)
        hand = [c for c in rs.HAND_ORDER if c in base_cols] + sorted(c for c in base_cols if c not in rs.HAND_ORDER)
        rnd = base_cols[:]
        rng.shuffle(rnd)
        for name, sel in (("pooled graph", rs.graph(v, tr, te, folds, a.budget, a.fpr, rng)[1]),
                          ("hand", rs.greedy(v, hand, tr, te, folds, a.budget, a.fpr)[1]),
                          ("random", rs.greedy(v, rnd, tr, te, folds, a.budget, a.fpr)[1])):
            s_tr, s_te = detector_scores(v, sel, tr, te, list(range(7)))
            res[name].append(evaluate(base, s_tr, s_te, tr, te, a.fpr))
    print(f"\n{'arm':<14}{'recall':>14}{'benign flagged':>17}   " + "  ".join(f"{NAMES[c][:12]:>12}" for c in NAMES))
    for name, rr in res.items():
        r = np.array([x[0] for x in rr])
        fp = np.array([x[1] for x in rr])
        cls = []
        for c in NAMES:
            h = sum(x[2][c][0] for x in rr)
            n = sum(x[2][c][1] for x in rr)
            cls.append(f"{h / max(1, n):.2f} ({n:>3})")
        print(f"{name:<14}{r.mean():>8.3f}+/-{r.std():.2f}{fp.mean():>13.3f}      " + "  ".join(f"{x:>12}" for x in cls))
    print("\nACH features chosen per hypothesis (seed 0):")
    for c in NAMES:
        if chosen[c]:
            print(f"  {NAMES[c]:<17} {chosen[c][0]}")


if __name__ == "__main__":
    main()
