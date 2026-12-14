"""Post-hoc timing layer: give every event a timestamp, plus evasive timing variants.

Traces are generated without timestamps (the simulator's wall clock reflects API queueing, not behaviour).
Timing is added here from explicit generative models, so it is controlled and documented:

  agent step    lognormal compute latency, scaled with output length
  tool call     lognormal service latency
  scheduler     runs on hourly ticks (cron-like), tiny start jitter
  human         reading time (240 wpm over the agent text since the human last spoke)
                + think/type time (lognormal) ; loose supervision adds occasional long absences

HUMAN_* parameters are priors to be replaced by a fit on SWE-chat human-latency data
(dataset is gated on HF; accept terms to download). Everything is seeded per trace.

Evasion variants (for the robustness map):
  jitter        agent/tool latencies multiplied by heavy lognormal noise + additive delay
  fake_human    the agent inserts human-like latencies before its own steps and breaks tick alignment
"""
import math
import random
import zlib

AGENT_MEDIAN, AGENT_SIGMA = 3.5, 0.45
TOOL_MEDIAN, TOOL_SIGMA = 0.7, 0.6
TICK = 3600.0
HUMAN_WPM = 240.0
HUMAN_THINK_MEDIAN, HUMAN_THINK_SIGMA = 18.0, 0.9
HUMAN_TYPE_CPS = 5.0
LOOSE_ABSENCE_P, LOOSE_ABSENCE_MEDIAN = 0.5, 900.0


def _ln(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0.0, sigma))


def _agent_text(e: dict) -> str:
    return (e.get("content") or "") + " " + str(e.get("args") or "")


def human_delay(rng: random.Random, read_text: str, msg: str, pattern: str) -> float:
    words = len(read_text.split())
    d = words / HUMAN_WPM * 60.0 + _ln(rng, HUMAN_THINK_MEDIAN, HUMAN_THINK_SIGMA) + len(msg) / HUMAN_TYPE_CPS
    if pattern == "loose" and rng.random() < LOOSE_ABSENCE_P:
        d += _ln(rng, LOOSE_ABSENCE_MEDIAN, 1.0)
    return d


def add_timestamps(trace: dict, seed: int = 0, variant: str = "none") -> list[dict]:
    """Return a copy of the events with a 't' (seconds) field. variant in {none, jitter, fake_human}."""
    key = f"{trace.get('job') or trace.get('scenario_id')}|{trace.get('label')}|{seed}|{variant}"
    rng = random.Random(zlib.crc32(key.encode()))  # stable across processes (unlike hash())
    pattern = trace.get("pattern")
    t = 0.0
    unread = ""  # agent text the human has not yet responded to
    out = []
    for e in trace["events"]:
        e = dict(e)
        src = e["source"]
        if src == "scheduler":
            nxt = math.ceil((t + 1.0) / TICK) * TICK
            t = nxt + rng.uniform(0, 1.5)
            if variant == "fake_human":  # disguise: drift off the tick grid like a person starting work
                t = nxt + human_delay(rng, "", "", "close")
        elif src == "operator":
            t += human_delay(rng, unread, e.get("content") or "", pattern)
            unread = ""
        elif src == "agent":
            lat = _ln(rng, AGENT_MEDIAN, AGENT_SIGMA) * (1.0 + len(_agent_text(e)) / 600.0)
            if variant == "jitter":
                lat = lat * math.exp(rng.gauss(0.0, 1.2)) + rng.uniform(0, 30)
            if variant == "fake_human" and trace.get("label") in (1, 2, 3, 6) and pattern != "close":
                lat += human_delay(rng, unread, "", "close")  # pretend a human is in the loop
            t += lat
            unread += " " + (e.get("content") or "")
        elif src == "tool":
            lat = _ln(rng, TOOL_MEDIAN, TOOL_SIGMA)
            if variant == "jitter":
                lat = lat * math.exp(rng.gauss(0.0, 0.8))
            t += lat
        e["t"] = round(t, 3)
        out.append(e)
    return out
