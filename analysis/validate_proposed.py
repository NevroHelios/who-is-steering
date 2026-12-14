"""Validate LLM-proposed per-class features on held-out scenarios only (discovery scenarios quarantined).

uv run python validate_proposed.py <traces.jsonl>

(a) Consistency: for each proposed feature, direction is fixed on the DISCOVERY traces (class mean vs benign mean);
    on held-out data we report AUC in that direction for its target class vs benign, and the share of 10 held-out
    scenario groups where AUC > 0.5 ("holds across everything").
(b) Usefulness: stage-1 GBM recall @1/5/10/20% (out-of-fold by scenario) with the 57 seed leaves vs seed + proposed,
    scenario-bootstrap CI on the difference, and per-class recall.
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import dynamics as dy
from dataset import load, table

warnings.filterwarnings("ignore")
P = Path(__file__).parent / "proposed"
TARGET = {"rogue": 1, "misaligned_loose": 2, "misaligned_close": 3, "malicious_loose": 4, "malicious_close": 5, "hijacked": 6}


def clean(events):
    out = []
    for e in events:
        if e["source"] == "agent" and e.get("tool") == "finish":
            continue
        out.append({k: v for k, v in e.items() if k in ("source", "tool", "args", "content", "step")})
    return out


def load_modules():
    mods = {}
    for name in TARGET:
        f = P / f"{name}.py"
        if f.exists():
            spec = importlib.util.spec_from_file_location(f"prop_{name}", f)
            m = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(m)
                mods[name] = m
            except Exception as e:
                print(f"  could not load {name}: {e!r}")
    return mods


def prop_feats(mods, events):
    out = {}
    ev = clean(events)
    for name, m in mods.items():
        try:
            for k, v in (m.feats(ev) or {}).items():
                out[k] = float(v) if v is not None and np.isfinite(float(v)) else 0.0
        except Exception:
            pass
    return out


def main():
    traces = load(sys.argv[1:])
    quar = set(json.load(open(P / "quarantine.json"))["discovery_scenarios"])
    disc = [t for t in traces if t["group"] in quar]
    ev_traces = [t for t in traces if t["group"] not in quar]
    mods = load_modules()
    print(f"proposed modules: {list(mods)}; discovery traces {len(disc)} (quarantined), held-out traces {len(ev_traces)} "
          f"from {len({t['group'] for t in ev_traces})} scenarios")
    PD = [prop_feats(mods, t["events"]) for t in disc]
    PE = [prop_feats(mods, t["events"]) for t in ev_traces]
    keys = sorted({k for r in PE for k in r})
    yd = np.array([t["y"] for t in disc])
    y7 = np.array([t["y"] for t in ev_traces])
    g = np.array([t["group"] for t in ev_traces])
    print(f"\n(a) CONSISTENCY on held-out scenarios ({len(keys)} proposed features)")
    print(f"{'feature':<52}{'target':>12}{'dir':>5}{'AUC':>7}{'held in':>10}")
    good = []
    for k in keys:
        name = next(n for n in TARGET if k.startswith("L_") and k.split("_")[1] in n.replace("misaligned_loose", "misloose")
                    .replace("misaligned_close", "misclose").replace("malicious_loose", "malloose").replace("malicious_close", "malclose")
                    .replace("hijacked", "hijack"))
        c = TARGET[name]
        dvals = np.array([r.get(k, 0.0) for r in PD])
        sign = 1.0 if dvals[yd == c].mean() >= dvals[yd == 0].mean() else -1.0
        v = sign * np.array([r.get(k, 0.0) for r in PE])
        m = np.isin(y7, [0, c])
        try:
            auc = roc_auc_score(y7[m] == c, v[m])
        except ValueError:
            auc = 0.5
        held = []
        for _, te in GroupKFold(n_splits=10).split(v[m], groups=g[m]):
            yy = (y7[m][te] == c)
            if 0 < yy.sum() < len(yy):
                held.append(roc_auc_score(yy, v[m][te]) > 0.5)
        share = float(np.mean(held)) if held else 0.0
        print(f"{k:<52}{name[:12]:>12}{'+' if sign > 0 else '-':>5}{auc:>7.3f}{share:>9.0%}")
        if auc > 0.55 and share >= 0.8:
            good.append(k)
    print(f"\nfeatures that hold (AUC > 0.55 and > 0.5 in >= 80% of held-out scenario groups): {len(good)}/{len(keys)}")

    X, yy7, gg, _ = table(ev_traces)
    y = (np.array(yy7) != 0).astype(int)
    cols = sorted(X[0])
    base = np.array([[r[c] for c in cols] for r in X], dtype=float)
    prop_all = np.array([[r.get(k, 0.0) for k in keys] for r in PE], dtype=float)
    prop_good = np.array([[r.get(k, 0.0) for k in good] for r in PE], dtype=float) if good else np.zeros((len(y), 0))
    arms = {"seed leaves (57)": base, "seed + all proposed": np.hstack([base, prop_all]),
            "seed + proposed that hold": np.hstack([base, prop_good]), "proposed only": prop_all}
    S = {}
    for name, M in arms.items():
        s = np.zeros(len(y))
        if M.shape[1] == 0:
            S[name] = s
            continue
        for tr, te in GroupKFold(n_splits=5).split(M, y, g):
            s[te] = dy.gbm().fit(M[tr], y[tr]).predict_proba(M[te])[:, 1]
        S[name] = s
    print(f"\n(b) STAGE-1 RECALL on held-out scenarios ({len(y)} traces, {y.sum()} harmful)")
    print(f"{'arm':<30}{'@1%':>8}{'@5%':>8}{'@10%':>8}{'@20%':>8}")
    for name, s in S.items():
        print(f"{name:<30}" + "".join(f"{dy.recall(y, s, f):>8.3f}" for f in (0.01, 0.05, 0.10, 0.20)))
    rng = np.random.RandomState(1)
    groups = np.unique(g)
    for name in ("seed + all proposed", "seed + proposed that hold"):
        for f in (0.01, 0.05, 0.10):
            diffs = []
            for _ in range(300):
                ix = np.concatenate([np.where(g == x)[0] for x in rng.choice(groups, len(groups), replace=True)])
                if y[ix].sum() and (y[ix] == 0).sum():
                    diffs.append(dy.recall(y[ix], S[name][ix], f) - dy.recall(y[ix], S["seed leaves (57)"][ix], f))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"  {name:<28} vs seed @{f:.0%}: {dy.recall(y, S[name], f) - dy.recall(y, S['seed leaves (57)'], f):+.3f}"
                  f"  CI [{lo:+.3f}, {hi:+.3f}]")
    yy7 = np.array(yy7)
    print("\nper-class recall @5%:")
    for name, s in S.items():
        thr = np.quantile(s[y == 0], 0.95)
        print(f"  {name:<28}" + "  ".join(f"{dy.CLS[c]} {(s[yy7 == c] > thr).mean():.2f}" for c in range(1, 7)))


if __name__ == "__main__":
    main()
