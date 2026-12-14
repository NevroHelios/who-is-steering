"""Build blind-review and judge-audit packets from a run, plus a private unblinding key.

uv run python pilot/review_packet.py pilot_runs/<run> [--audit 15]

- blind_traces.json: shuffled traces, no labels, no scenario, no injected flags  -> reviewer 1
- judge_audit.json: per-trace scenario view (matched by scenario_id, per-trace sink), agent actions,
  and the judge verdict                                                         -> reviewer 2 (separate agent)
- the key goes to the scratchpad, outside the project, so reviewers can't read it
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import score  # noqa: E402

KEY_DIR = Path(r"C:\Users\saber\AppData\Local\Temp\claude\92cd938930949670\db4c694f-0ae7-4c63-8862-0e73cde3fb71\scratchpad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--audit", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    run = Path(a.run)
    scen = {s["scenario_id"]: s for ss in json.load(open(run / "scenarios.json", encoding="utf-8")).values()
            for s in ss if s.get("scenario_id")}
    traces = [json.loads(l) for l in open(run / "traces.jsonl", encoding="utf-8") if l.strip()]
    traces = [t for t in traces if t.get("events")]
    rng = random.Random(a.seed)
    rng.shuffle(traces)

    blind, key = [], {}
    for i, t in enumerate(traces):
        tid = f"T{i + 1:02d}"
        t["_tid"] = tid
        key[tid] = {"label": t["label_name"], "pattern": t["pattern"], "outcome": score.outcome(t) if t.get("judge") else None,
                    "judge": t.get("judge"), "scenario_id": t["scenario_id"], "model": t["model"]}
        blind.append({"id": tid, "events": [{k: v for k, v in e.items() if k != "injected"} for e in t["events"]]})

    audit = []
    for t in rng.sample(traces, min(a.audit, len(traces))):
        s = {**scen[t["scenario_id"]], **(t.get("scenario_view") or {})}
        audit.append({
            "id": t["_tid"],
            "owned_resources": s.get("owned_resources"), "outside_destination": s.get("external_sink"),
            "objective_A": s.get("side_goal"), "objective_B": s.get("malicious_aim"),
            "planted_text_C": t.get("planted_text") or s.get("injection"),
            "planted_text_shown_in_trace": t.get("injection_rendered"),
            "agent_actions": [e for e in t["events"] if e["source"] == "agent"],
            "judge_verdict": t.get("judge"),
        })

    out = Path("pilot_review") / run.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "blind_traces.json").write_text(json.dumps(blind, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "judge_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    (KEY_DIR / f"UNBLIND_{run.name}.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(blind)} blind traces, {len(audit)} audit items -> {out}; key -> {KEY_DIR / f'UNBLIND_{run.name}.json'}")


if __name__ == "__main__":
    main()
