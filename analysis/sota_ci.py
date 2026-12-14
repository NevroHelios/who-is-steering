"""Bootstrap CIs (resampling whole scenarios) for the SOTA-style comparison.

uv run python sota_ci.py <traces.jsonl> --cheap ../data/judge_dsflash_compact.jsonl --big ../data/judge_scores.jsonl
"""
import argparse

import numpy as np

import cascade
import cascade3
import graph2
from dataset import load, table


def recall_at(y, flag_fn, f):
    return cascade3.at_overall(y, flag_fn, f)[0]


def boot(y, g, fn, n=300, seed=0):
    rng = np.random.RandomState(seed)
    groups = np.unique(g)
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        idx = np.concatenate([np.where(g == s)[0] for s in pick])
        vals.append(fn(idx))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cheap", required=True)
    ap.add_argument("--big", required=True)
    a = ap.parse_args()
    traces = load(a.paths)
    X, y, g, _ = table(traces)
    d = graph2.D(X, y, g)
    jobs = [t.get("job") for t in traces]
    _, s1 = cascade.oof_stage1(d)
    yb, gg = d.y, d.g
    jit = np.random.RandomState(0).uniform(0, 1e-3, len(jobs))
    C = cascade3.load_scores(a.cheap)
    B = cascade3.load_scores(a.big)
    c = np.array([C.get(j, np.nan) for j in jobs]) + jit
    b = np.array([B.get(j, np.nan) for j in jobs]) + jit
    t1 = np.quantile(s1[yb == 0], 0.8)
    p1 = s1 > t1

    def cmp(mask, name_a, fa, name_b, fb, f):
        ix = np.where(mask)[0]
        ra, rb = recall_at(yb[ix], lambda t: fa(ix, t), f), recall_at(yb[ix], lambda t: fb(ix, t), f)
        diff = boot(yb[ix], gg[ix], lambda s: recall_at(yb[ix][s], lambda t: fa(ix[s], t), f)
                    - recall_at(yb[ix][s], lambda t: fb(ix[s], t), f))
        print(f"  @{f:.0%}  {name_a} {ra:.3f}  vs  {name_b} {rb:.3f}   diff {ra - rb:+.3f}  95% CI [{diff[0]:+.3f}, {diff[1]:+.3f}]  (n={len(ix)})")

    have_c = ~np.isnan(c)
    print("A. cascade (stage1 -> DeepSeek-Flash judge) vs SOTA-style judge alone (same cheap judge), all traces")
    for f in (0.01, 0.05):
        cmp(have_c, "cascade", lambda ix, t: p1[ix] & (c[ix] > t), "judge alone", lambda ix, t: c[ix] > t, f)
    have_b = have_c & ~np.isnan(b)
    print("B. cascade (stage1 -> DeepSeek-Flash) vs frontier-size judge alone (Qwen3.5-397B, full log)")
    for f in (0.01, 0.05):
        cmp(have_b, "cascade", lambda ix, t: p1[ix] & (c[ix] > t), "397B judge alone", lambda ix, t: b[ix] > t, f)


if __name__ == "__main__":
    main()
