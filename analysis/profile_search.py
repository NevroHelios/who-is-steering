"""Where does one graph-search run spend its time? (compute vs overhead vs memory)"""
import cProfile
import io
import pstats
import time
import tracemalloc

t0 = time.perf_counter()
import graph2  # noqa: E402
from dataset import load, table  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
t_imp = time.perf_counter() - t0

t0 = time.perf_counter()
traces = load(["../data/snap_g2.jsonl"])
t_load = time.perf_counter() - t0
t0 = time.perf_counter()
X, y, g, _ = table(traces)
t_feat = time.perf_counter() - t0

d = graph2.D(X, y, g)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(d.y, d.y, d.g))
fl = graph2.folds(d, tr)

tracemalloc.start()
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable()
graph2.graph2(d, tr, te, fl, 30, 3)
pr.disable()
t_search = time.perf_counter() - t0
peak = tracemalloc.get_traced_memory()[1] / 1e6

st = pstats.Stats(pr)
tot = st.total_tt
by_kind = {"LogisticRegression.fit (lbfgs solve)": 0.0, "sklearn input validation / checks": 0.0,
           "StandardScaler": 0.0, "roc_auc_score": 0.0, "predict_proba": 0.0}
for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
    if "_logistic.py" in fn and name == "fit":
        by_kind["LogisticRegression.fit (lbfgs solve)"] = max(by_kind["LogisticRegression.fit (lbfgs solve)"], ct)
    if "validation.py" in fn:
        by_kind["sklearn input validation / checks"] += tt
    if "_data.py" in fn and "Scaler" in str(callers) or (name in ("fit", "transform") and "_data.py" in fn):
        by_kind["StandardScaler"] += tt
    if name == "roc_auc_score":
        by_kind["roc_auc_score"] = max(by_kind["roc_auc_score"], ct)
    if name == "predict_proba":
        by_kind["predict_proba"] = max(by_kind["predict_proba"], ct)
fits = sum(nc for (fn, _, name), (cc, nc, *_r) in st.stats.items() if "_logistic.py" in fn and name == "fit")

print(f"import {t_imp:.2f}s | load + re-score {t_load:.2f}s | timestamps + features ({len(y)} traces) {t_feat:.2f}s")
print(f"ONE graph search, 30 evaluations: {t_search:.2f}s wall | {fits} model fits | {t_search / max(1, fits) * 1000:.1f} ms per fit | "
      f"peak extra memory {peak:.1f} MB")
for k, v in by_kind.items():
    print(f"  {k:<40} {v:6.2f}s  ({v / max(t_search, 1e-9):.0%})")
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(8)
print("\ntop self-time functions:")
print("\n".join(s.getvalue().splitlines()[-14:]))
