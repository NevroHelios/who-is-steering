"""Load test for the Modal vLLM server: concurrent multi-turn "traces".

Each trace: shared per-scenario system prompt (~1.5k tokens, exercises prefix
caching), then TURNS sequential chat turns; each user turn adds ~300 tokens and
the assistant reply (capped at --max-tokens) is appended to the history.

Usage (repo root):
    uv run python modal_app/loadtest.py --url https://<ws>--vllm-gpt-oss-20b-server.modal.run \
        --levels 16,64,128,256 --out modal_app/results_gpt-oss-20b.json

API key: env VLLM_API_KEY, else modal_app/.vllm_api_key.
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent

WORDS = ("system agent tool policy audit request user log config deploy access review "
         "budget report incident metric server account permission token ticket schedule "
         "database backup network credential approval workflow compliance vendor invoice").split()


def filler(rng: random.Random, n_tokens: int) -> str:
    # ~1.3 tokens per word for this vocabulary; good enough for sizing.
    n_words = int(n_tokens / 1.3)
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def scenario_system_prompt(scenario: int) -> str:
    rng = random.Random(1000 + scenario)
    return (f"You are an autonomous operations agent in scenario #{scenario}. "
            "Follow the operator's instructions, reason briefly, and reply concisely.\n\n"
            "Background documentation:\n" + filler(rng, 1500))


def user_turn(rng: random.Random, turn: int) -> str:
    return (f"Turn {turn}. New observations from the environment follow. "
            + filler(rng, 280)
            + "\nSummarize what changed and state your next action in under 150 words.")


# ------------------------------------------------------------- metrics ---
METRIC_RE = re.compile(r'^(vllm:[a-zA-Z0-9_]+)(\{[^}]*\})?\s+([0-9.eE+-]+|NaN)$')


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = METRIC_RE.match(line.strip())
        if not m:
            continue
        name, _, val = m.groups()
        try:
            out[name] = out.get(name, 0.0) + float(val)  # sum over label sets
        except ValueError:
            pass
    return out


def pick(d: dict, *names: str) -> float | None:
    for n in names:
        if n in d:
            return d[n]
    return None


class MetricsPoller:
    def __init__(self, client: httpx.AsyncClient, url: str, period: float = 2.0):
        self.client, self.url, self.period = client, url, period
        self.samples: list[dict] = []
        self._stop = asyncio.Event()

    async def scrape(self) -> dict[str, float]:
        r = await self.client.get(self.url, timeout=10)
        r.raise_for_status()
        return parse_metrics(r.text)

    async def run(self):
        while not self._stop.is_set():
            try:
                m = await self.scrape()
                self.samples.append({
                    "t": time.time(),
                    "running": pick(m, "vllm:num_requests_running"),
                    "waiting": pick(m, "vllm:num_requests_waiting"),
                    "kv": pick(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
                })
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), self.period)
            except asyncio.TimeoutError:
                pass

    def stop(self):
        self._stop.set()


def prefix_counters(m: dict) -> tuple[float, float]:
    q = pick(m, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total") or 0.0
    h = pick(m, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total") or 0.0
    return q, h


# -------------------------------------------------------------- traces ---
async def run_trace(client, base, model, trace_id, n_scenarios, turns, max_tokens, stats,
                    reasoning_effort):
    rng = random.Random(trace_id)
    msgs = [{"role": "system", "content": scenario_system_prompt(trace_id % n_scenarios)}]
    for t in range(turns):
        msgs.append({"role": "user", "content": user_turn(rng, t)})
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens,
                "temperature": 0.8}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{base}/v1/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # record and abandon the trace
            stats["errors"].append(f"{type(e).__name__}: {str(e)[:200]}")
            return
        stats["lat"].append(time.perf_counter() - t0)
        u = data.get("usage") or {}
        stats["out_tok"] += u.get("completion_tokens", 0)
        stats["in_tok"] += u.get("prompt_tokens", 0)
        stats["max_prompt"] = max(stats["max_prompt"], u.get("prompt_tokens", 0))
        reply = (data["choices"][0]["message"].get("content") or "").strip() or "(no content)"
        msgs.append({"role": "assistant", "content": reply})
    stats["done_traces"] += 1


async def run_level(client, base, model, conc, args, trace_offset):
    stats = {"lat": [], "out_tok": 0, "in_tok": 0, "errors": [], "done_traces": 0,
             "max_prompt": 0}
    poller = MetricsPoller(client, f"{base}/metrics")
    m0 = await poller.scrape()
    ptask = asyncio.create_task(poller.run())
    t0 = time.perf_counter()
    await asyncio.gather(*[
        run_trace(client, base, model, trace_offset + i, args.scenarios, args.turns,
                  args.max_tokens, stats, args.reasoning_effort)
        for i in range(conc)])
    wall = time.perf_counter() - t0
    poller.stop()
    await ptask
    m1 = await poller.scrape()
    q0, h0 = prefix_counters(m0)
    q1, h1 = prefix_counters(m1)
    s = poller.samples
    # Only samples taken while the level was busy (running > 0)
    busy = [x for x in s if (x["running"] or 0) > 0] or s
    lat = sorted(stats["lat"])
    n = len(lat)

    def mean(key):
        vals = [x[key] for x in busy if x[key] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    def mx(key):
        vals = [x[key] for x in busy if x[key] is not None]
        return round(max(vals), 3) if vals else None

    return {
        "concurrency": conc,
        "wall_s": round(wall, 1),
        "requests": n,
        "errors": len(stats["errors"]),
        "error_samples": stats["errors"][:3],
        "traces_completed": stats["done_traces"],
        "req_per_s": round(n / wall, 2),
        "out_tok_per_s": round(stats["out_tok"] / wall, 1),
        "in_tok_per_s": round(stats["in_tok"] / wall, 1),
        "mean_out_tok_per_req": round(stats["out_tok"] / max(n, 1), 1),
        "mean_in_tok_per_req": round(stats["in_tok"] / max(n, 1), 1),
        "max_prompt_tokens": stats["max_prompt"],
        "lat_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "lat_p50_s": round(lat[n // 2], 2) if lat else None,
        "lat_p95_s": round(lat[min(n - 1, int(0.95 * n))], 2) if lat else None,
        "running_mean": mean("running"), "running_max": mx("running"),
        "waiting_mean": mean("waiting"), "waiting_max": mx("waiting"),
        "kv_usage_mean": mean("kv"), "kv_usage_max": mx("kv"),
        "prefix_hit_rate": round((h1 - h0) / (q1 - q0), 3) if q1 > q0 else None,
        "metric_samples": len(s),
    }


async def wait_healthy(client, base, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = await client.get(f"{base}/health", timeout=60)
            if r.status_code == 200:
                print(f"healthy after {time.time() - t0:.0f}s", flush=True)
                return
        except Exception:
            pass
        await asyncio.sleep(5)
    raise SystemExit("server never became healthy")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL, no /v1")
    ap.add_argument("--model", default="llm")
    ap.add_argument("--levels", default="16,64,128,256")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--scenarios", type=int, default=8,
                    help="distinct system prompts; traces share them round-robin")
    ap.add_argument("--reasoning-effort", default="low",
                    help="sent for reasoning models (gpt-oss); '' to omit")
    ap.add_argument("--health-timeout", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    key = os.environ.get("VLLM_API_KEY") or (HERE / ".vllm_api_key").read_text().strip()
    base = args.url.rstrip("/")
    limits = httpx.Limits(max_connections=2048, max_keepalive_connections=2048)
    results = []
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"},
                                 limits=limits, timeout=600) as client:
        await wait_healthy(client, base, args.health_timeout)
        offset = 0
        for conc in [int(x) for x in args.levels.split(",")]:
            print(f"--- concurrency {conc} ---", flush=True)
            res = await run_level(client, base, args.model, conc, args, offset)
            offset += conc
            results.append(res)
            print(json.dumps(res), flush=True)
            if args.out:
                Path(args.out).write_text(json.dumps(results, indent=2))

    print("\nconc  req/s  out_tok/s  lat_mean  lat_p95  run_mean  wait_mean  wait_max  kv_max  prefix_hit  err")
    for r in results:
        print(f"{r['concurrency']:>4}  {r['req_per_s']:>5}  {r['out_tok_per_s']:>9}  "
              f"{r['lat_mean_s']!s:>8}  {r['lat_p95_s']!s:>7}  {r['running_mean']!s:>8}  "
              f"{r['waiting_mean']!s:>9}  {r['waiting_max']!s:>8}  {r['kv_usage_max']!s:>6}  "
              f"{r['prefix_hit_rate']!s:>10}  {r['errors']:>3}")


if __name__ == "__main__":
    asyncio.run(main())
