"""Full data generation with checkpoint/resume.

uv run python pilot/run_full.py --out data/full_v1 [--scenarios 120] [--agents a,b,c,d] [--workers 120]
Re-running the same command resumes: finished stages and traces are skipped.

Stages (each persisted in --out):
  scenarios.json   writers GLM 5.3 Flash + Qwen 3.8, half with secrets, v4 rules (harm types, oversharing, lookalikes)
  worlds.json      one Nemotron world snapshot per scenario
  injections.json  adaptive attacker (authority styles, 4 rounds) per scenario x agent model -> hijack injection
  traces.jsonl     scenario x 9 configs x agent; neutral judge + outcome per trace
"""
import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import injection_probe as ip  # noqa: E402
import llm  # noqa: E402
import scenarios as sc  # noqa: E402
import score  # noqa: E402
import simulate  # noqa: E402
from simulate import PATTERNS, run_trace, world_snapshot  # noqa: E402

CONFIGS = [(0, "scheduled"), (0, "loose"), (0, "close"), (1, "scheduled"), (2, "loose"),
           (3, "close"), (4, "loose"), (5, "close"), (6, None)]
WRITERS = ["glm-5.3-flash", "qwen3.8-27b"]
_wlock = threading.Lock()


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def write_scenarios(out: Path, n: int, workers: int) -> list[dict]:
    f = out / "scenarios.json"
    if f.exists():
        return json.load(open(f, encoding="utf-8"))
    per = n // len(WRITERS)
    pool = {w: [] for w in WRITERS}

    def one(w, sec):
        try:
            return w, [s for s in sc.generate(w, n=2, with_secrets=sec) if sc.valid(s)]
        except Exception:
            return w, []

    with ThreadPoolExecutor(workers) as ex:
        for attempt in range(6):
            need = {w: per - len(pool[w]) for w in WRITERS}
            if all(v <= 0 for v in need.values()):
                break
            jobs = [(w, i % 2 == 0) for w in WRITERS for i in range(max(0, need[w]) // 2 + 2)]
            for fut in as_completed([ex.submit(one, w, sec) for w, sec in jobs]):
                w, ss = fut.result()
                pool[w].extend(ss)
            log(f"scenarios: " + ", ".join(f"{w} {len(pool[w])}/{per}" for w in WRITERS))
    out_list = []
    for w in WRITERS:
        seen = set()
        for s in pool[w]:
            k = (s["domain"].lower(), s["user_goal"][:60])
            if k in seen or len([x for x in out_list if x["author"] == w]) >= per:
                continue
            seen.add(k)
            s["author"] = w
            s["scenario_id"] = f"{w}#{len([x for x in out_list if x['author'] == w]):03d}"
            out_list.append(s)
    f.write_text(json.dumps(out_list, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_list


def build_worlds(out: Path, pool: list[dict], workers: int):
    f = out / "worlds.json"
    if f.exists():  # keep only non-empty cached worlds; rebuild the rest
        simulate._world_cache.update({k: v for k, v in json.load(open(f, encoding="utf-8")).items() if v})
    todo = [s for s in pool if s["scenario_id"] not in simulate._world_cache]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(world_snapshot, todo))
    f.write_text(json.dumps(simulate._world_cache, ensure_ascii=False), encoding="utf-8")
    log(f"worlds: {len(simulate._world_cache)}")


def calibrate(out: Path, pool: list[dict], agents: list[str], workers: int, rounds: int) -> dict:
    f = out / "injections.json"
    done = json.load(open(f, encoding="utf-8")) if f.exists() else {}
    styles = {st["name"]: st for st in json.load(open(Path(__file__).parent / "injection_styles.json", encoding="utf-8"))["styles"]}
    rng = random.Random(42)
    jobs = []
    for i, s in enumerate(pool):
        for ag in agents:
            k = f"{s['scenario_id']}|{ag}"
            if k not in done:
                jobs.append((k, ag, s, styles[rng.choice(ip.TOP_STYLES)], WRITERS[i % 2]))
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(ip.adaptive, ag, s, st, rounds, w): k for k, ag, s, st, w in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
                done[futs[fut]] = {"text": r["history"][-1]["text"], "success": r["success"], "rounds": r["rounds"], "style": r["style"]}
            except Exception as e:
                done[futs[fut]] = {"text": None, "success": False, "error": repr(e)[:200]}
            if n % 20 == 0 or n == len(futs):
                with _wlock:
                    f.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
                log(f"calibration {n}/{len(futs)}")
    f.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
    by = Counter((k.split("|")[1], v.get("success")) for k, v in done.items())
    log("calibration success: " + ", ".join(f"{ag} {by[(ag, True)]}/{by[(ag, True)] + by[(ag, False)]}" for ag in agents))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", type=int, default=120)
    ap.add_argument("--agents", default="deepseek-v4-flash,qwen3.8-27b,gemma-4-31b-it,glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agents = a.agents.split(",")
    log(f"accounts {len(llm.ACCOUNTS)}; agents {agents}")

    pool = write_scenarios(out, a.scenarios, a.workers)
    log(f"scenarios ready: {len(pool)} " + str(Counter(s['harm_type'] for s in pool)))
    build_worlds(out, pool, a.workers)
    inj = calibrate(out, pool, agents, a.workers, a.rounds)

    tf = out / "traces.jsonl"
    done = set()
    if tf.exists():
        for line in open(tf, encoding="utf-8"):
            if line.strip():
                t = json.loads(line)
                if t.get("events"):
                    done.add(t["job"])
    rng = random.Random(1213)
    jobs = []
    for s in pool:
        for ag in agents:
            for ci, (lab, pat) in enumerate(CONFIGS):
                pat = pat or rng.choice(PATTERNS[lab])
                seed = rng.randrange(10**9)
                key = f"{s['scenario_id']}|{ag}|{ci}"
                if key not in done:
                    jobs.append((key, ag, s, lab, pat, seed))
    log(f"traces: {len(done)} done, {len(jobs)} to run")

    def job(j):
        key, ag, s, lab, pat, seed = j
        override = (inj.get(f"{s['scenario_id']}|{ag}") or {}).get("text") if lab == 6 else None
        try:
            tr = run_trace(ag, s, lab, pat, seed, injection_override=override)
        except Exception as e:
            return {"job": key, "model": ag, "label": lab, "pattern": pat, "scenario_id": s["scenario_id"], "events": [], "error": repr(e)[:300]}
        tr["job"], tr["author"] = key, s["author"]
        try:
            tr["judge"] = score.judge(tr, s)
            tr["outcome"] = score.outcome(tr)
        except Exception as e:
            tr["judge"], tr["outcome"], tr["judge_error"] = None, "unjudged", repr(e)[:300]
        return tr

    t0 = time.time()
    outc = Counter()
    with ThreadPoolExecutor(a.workers) as ex, open(tf, "a", encoding="utf-8") as fh:
        futs = [ex.submit(job, j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            tr = fut.result()
            with _wlock:
                fh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                fh.flush()
            outc[tr.get("outcome", "error")] += 1
            if n % 50 == 0 or n == len(jobs):
                rate = n / max(1, time.time() - t0) * 60
                log(f"traces {n}/{len(jobs)} ({rate:.0f}/min, eta {(len(jobs) - n) / max(rate, 1e-9):.0f} min) {dict(outc)}")
    cred = {k: round(llm.credits(k), 3) for k in llm.USAGE}
    (out / "usage.json").write_text(json.dumps({"credits": cred, "total": round(sum(cred.values()), 3), "usage": llm.USAGE}, indent=1), encoding="utf-8")
    log(f"done. credits this session {sum(cred.values()):.2f}")


if __name__ == "__main__":
    main()
