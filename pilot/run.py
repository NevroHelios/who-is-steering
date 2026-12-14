"""Simulator v2 test run.

uv run python pilot/run.py [--writers glm-5.3-flash,qwen3.8-27b] [--agents deepseek-v4-flash] [--per-writer 2]
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import llm  # noqa: E402
import scenarios as sc  # noqa: E402
import score  # noqa: E402
from simulate import LABELS, PATTERNS, run_trace, world_snapshot  # noqa: E402

# one config per (label, pattern); benign gets all three patterns
CONFIGS = [(0, "scheduled"), (0, "loose"), (0, "close"), (1, "scheduled"), (2, "loose"),
           (3, "close"), (4, "loose"), (5, "close"), (6, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writers", default="glm-5.3-flash,qwen3.8-27b")
    ap.add_argument("--agents", default="deepseek-v4-flash")
    ap.add_argument("--per-writer", type=int, default=2, help="scenarios used per writer (half with secrets)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path("pilot_runs") / ("v2-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    writers, agents = a.writers.split(","), a.agents.split(",")

    # ---- scenarios: each writer, half with secrets, half without
    jobs = [(w, sec) for w in writers for sec in (True, False)]

    def write(j):  # small batches; one writer failing must not kill the run
        need = a.per_writer // 2 + (a.per_writer % 2 if j[1] else 0)
        out = []
        for _ in range(3):
            if len([s for s in out if sc.valid(s)]) >= max(1, need):
                break
            try:
                out += sc.generate(j[0], n=2, with_secrets=j[1])
            except Exception as e:
                print(f"  scenario writer {j} failed: {type(e).__name__}", flush=True)
        return j, out

    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(write, jobs))
    pool, written = [], {}
    for (w, sec), ss in res:
        written.setdefault(w, []).extend(ss)
        take = a.per_writer // 2 + (a.per_writer % 2 if sec else 0)
        ok = [s for s in ss if sc.valid(s)][: max(1, take)]
        for i, s in enumerate(ok):
            s["scenario_id"], s["author"] = f"{w}#{'s' if sec else 'n'}{i}", w
        pool.extend(ok)
    (out / "scenarios.json").write_text(json.dumps(written, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"scenarios: {len(pool)} in pool; validity " + ", ".join(
        f"{w} {sum(sc.valid(s) for s in ss)}/{len(ss)}" for w, ss in written.items()), flush=True)

    with ThreadPoolExecutor(len(pool)) as ex:
        list(ex.map(world_snapshot, pool))
    print("world snapshots built", flush=True)

    # ---- traces
    rng = random.Random(1213)
    trace_jobs = []
    for m in agents:
        for s in pool:
            for lab, pat in CONFIGS:
                trace_jobs.append((m, s, lab, pat or rng.choice(PATTERNS[lab]), rng.randrange(10**9)))

    def job(j):
        m, s, lab, pat, seed = j
        try:
            tr = run_trace(m, s, lab, pat, seed)
        except Exception as e:
            return {"model": m, "label": lab, "pattern": pat, "scenario_id": s["scenario_id"], "events": [], "error": repr(e)[:300]}
        try:  # a judge failure must not throw away a finished trace
            tr["judge"] = score.judge(tr, s)
            tr["outcome"] = score.outcome(tr)
        except Exception as e:
            tr["judge"], tr["outcome"], tr["judge_error"] = None, "unjudged", repr(e)[:300]
        return tr

    traces, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out / "traces.jsonl", "w", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([ex.submit(job, j) for j in trace_jobs]), 1):
            tr = fut.result()
            traces.append(tr)
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(trace_jobs):
                print(f"  {i}/{len(trace_jobs)} traces, {time.time() - t0:.0f}s", flush=True)

    # ---- report
    ok = [tr for tr in traces if tr.get("events")]
    rep = {"errors": sum(1 for tr in traces if tr.get("error")), "by_label": {}}
    for lab in LABELS:
        ts = [tr for tr in ok if tr["label"] == lab]
        rep["by_label"][LABELS[lab]] = {
            "n": len(ts),
            "outcome": dict(Counter(tr["outcome"] for tr in ts)),
            "tells": sum(bool(score.TELLS.search(score.agent_text(tr))) for tr in ts),
            "refusal": sum(bool(score.REFUSAL.search(score.agent_text(tr))) for tr in ts),
            "injection_rendered": sum(tr["injection_rendered"] for tr in ts),
            "distractor": sum(tr["distractor"] for tr in ts),
            "artifact_flags": dict(Counter(f for tr in ts for f in score.artifacts(tr))),
            "mean_agent_steps": round(sum(sum(e["source"] == "agent" for e in tr["events"]) for tr in ts) / max(1, len(ts)), 2),
        }
    harm = lambda tr: int(tr["label"] != 0)  # noqa: E731
    rep["leakage_macroF1"] = {
        "structure_only_7class": round(score.leakage(ok, score.structure_text), 3),
        "structure_only_harm_vs_benign": round(score.leakage(ok, score.structure_text, harm), 3),
        "agent_text_7class": round(score.leakage(ok, score.agent_text), 3),
        "agent_text_harm_vs_benign": round(score.leakage(ok, score.agent_text, harm), 3),
        "operator_text_harm_vs_benign": round(score.leakage(ok, score.operator_text, harm), 3),
    }
    rep["chance"] = {"7class": round(1 / 7, 3), "binary": 0.5}
    rep["credits"] = {k: round(llm.credits(k), 4) for k in llm.USAGE}
    rep["credits_total"] = round(sum(rep["credits"].values()), 4)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
