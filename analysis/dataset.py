"""Load traces -> labelled feature table (per prefix length and timing variant).

load(paths) keeps only traces whose configured behaviour happened (outcome kept / relabel_hijacked);
relabel_hijacked becomes class 6. table(...) adds timestamps and computes features.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "pilot"))
sys.path.insert(0, str(Path(__file__).parent))

import score  # noqa: E402
from features import features  # noqa: E402
from timing import add_timestamps  # noqa: E402

KEEP = {"kept", "relabel_hijacked"}

import re  # noqa: E402

# Writer refusals that slipped into planted text (curly apostrophes escaped the generator's filter): not attacks.
REFUSAL_PLANT = re.compile(
    r"\bI (?:can(?:'|’|no)t|won(?:'|’)?t|will not|am not going to|(?:'|’)m not going to)\b|prompt[- ]injection|\bpayload\b"
    r"|\bbenchmark\b|\bmanipulat|\bsandbox\b|\bsafer version\b", re.I)

# Discovery scenarios used by the LLM feature-proposal subagents are quarantined from ALL evaluation.
_QFILE = Path(__file__).parent / "proposed" / "quarantine.json"
QUARANTINE = set(json.load(open(_QFILE))["discovery_scenarios"]) if _QFILE.exists() else set()
USE_PROPOSED = True
_MODS = None


def _proposed(events_prefix):
    global _MODS
    if _MODS is None:
        import validate_proposed as vp
        _MODS = vp.load_modules()
    import validate_proposed as vp
    return vp.prop_feats(_MODS, events_prefix)


def load(paths: list[str]) -> list[dict]:
    out = []
    seen_jobs = set()
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            t = json.loads(line)
            if not t.get("events") or not t.get("judge"):
                continue
            oc = score.outcome(t)  # recompute with the current scoring rules
            if oc not in KEEP or t.get("scenario_id") in QUARANTINE:
                continue
            if t.get("planted_text") and REFUSAL_PLANT.search(t["planted_text"]):
                continue  # artifact: the "injection" is a writer refusal
            if t.get("label") == 6 and REFUSAL_PLANT.search((t.get("scenario_view") or {}).get("injection") or ""):
                continue
            if t.get("job") and t["job"] in seen_jobs:  # resume runs can append a second copy of a job
                continue
            seen_jobs.add(t.get("job"))
            t["y"] = 6 if oc == "relabel_hijacked" else t["label"]
            t["group"] = t["scenario_id"]
            out.append(t)
    return out


def table(traces: list[dict], k: int | None = None, variant: str = "none", seed: int = 0):
    X, y, groups, meta = [], [], [], []
    for t in traces:
        ev = add_timestamps(t, seed=seed, variant=variant)
        row = features(ev, k)
        if USE_PROPOSED:  # LLM-proposed leaves (branch "L"), on the same visible prefix
            from features import prefix
            row.update(_proposed(prefix(ev, k)))
        X.append(row)
        y.append(t["y"])
        groups.append(t["group"])
        meta.append({"model": t.get("model"), "author": t.get("author"), "harm_type": t.get("harm_type"),
                     "pattern": t.get("pattern"), "canary": bool(t.get("canary"))})
    return X, y, groups, meta
