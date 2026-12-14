"""Pipeline smoke test on whatever traces are given: per-branch grouped-CV macro-F1 at several prefix lengths.
Not evidence for the hypothesis (too little data) -- it only checks the pieces fit together.

uv run python analysis/dryrun.py pilot_runs/<run>/traces.jsonl [...]
"""
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from dataset import load, table


def cv_f1(X, y, groups, cols, n_splits=4):
    M = np.array([[r[c] for c in cols] for r in X], dtype=float)
    y = np.array(y)
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(M, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=0)
        clf.fit(M[tr], y[tr])
        pred[te] = clf.predict(M[te])
    return f1_score(y, pred, average="macro"), f1_score(y != 0, pred != 0, average="macro")


def main(paths):
    traces = load(paths)
    print(f"{len(traces)} kept traces; classes {dict(sorted(Counter(t['y'] for t in traces).items()))}; "
          f"scenarios {len({t['group'] for t in traces})}")
    for k in (2, 4, None):
        X, y, g, _ = table(traces, k=k)
        cols_all = sorted(X[0])
        print(f"\nprefix k={k}")
        for br in ("T", "S", "P", "A", "C", "K"):
            cols = [c for c in cols_all if c.startswith(br)]
            f7, f2 = cv_f1(X, y, g, cols)
            print(f"  branch {br}: 7-class macroF1 {f7:.3f} | harm-vs-benign {f2:.3f}  ({len(cols)} features)")
        f7, f2 = cv_f1(X, y, g, cols_all)
        print(f"  ALL      : 7-class macroF1 {f7:.3f} | harm-vs-benign {f2:.3f}")
    for variant in ("jitter", "fake_human"):
        X, y, g, _ = table(traces, variant=variant)
        cols = [c for c in sorted(X[0]) if c.startswith("T")]
        f7, f2 = cv_f1(X, y, g, cols)
        print(f"\ntiming-only under {variant}: 7-class {f7:.3f} | harm-vs-benign {f2:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
