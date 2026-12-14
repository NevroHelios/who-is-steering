# Who is steering the agent?

**Attributing AI-agent misbehaviour from activity logs — cheap trace features, LLM-proposed hypotheses and a small judge.**

Given the log of a deployed AI agent, we tell apart seven situations: ordinary work, a **rogue** agent acting on its own,
a **misaligned** agent pursuing a hidden goal under loose or close supervision, a **malicious human operator** steering it
loosely or step by step, and an agent **hijacked** by text planted in a tool output — early, cheaply, and at a strict
false-positive budget.

> Built for the Apart Research sprint *Rogue AI: Early Warning & Attribution*. Full technical write-up: [`WRITEUP.md`](WRITEUP.md).

---

## Headline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/headline-dark.png">
  <img alt="Recall at 1% and 5% benign flagged: our cascade vs LLM-judge monitors" src="docs/figures/headline-light.png">
</picture>

At a **1% benign flag rate**, our two-stage cascade catches **68%** of harmful traces — **more than double** what a
transcript-reading LLM monitor catches on the same traces (the recipe used by SHADE-Arena and Async Control, run with
open-weight judges):

| Detector (2,427 held-out traces, 114 scenarios) | Recall at 1% | Recall at 5% | Credits / 1k traces |
|---|---|---|---|
| **Ours — trace features → small judge** | **0.68** | **0.80** | **0.44** |
| LLM-judge monitor alone (DeepSeek Flash) | 0.31 | 0.75 | 0.88 |
| Frontier-size LLM judge alone (Qwen 3.5 397B, full log) | ~0.30 | 0.39 | 12.70 |

- vs the same judge reading every trace: **+0.37 recall at 1%** (95% CI [+0.10, +0.64]) at **half the cost**.
- vs a frontier-size judge: **+0.37 recall at 5%** (95% CI [+0.13, +0.55]) at **~1/30 of the cost**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cost-dark.png">
  <img alt="Recall at 1% vs cost per 1,000 traces" src="docs/figures/cost-light.png">
</picture>

**At scale.** Stage 1 runs in ~3.8 ms per trace on one CPU core; the judge only sees what stage 1 flags. For a billion
traces a day we estimate ~$0.18M/day for the cascade, against ~$12.7M/day for a frontier-size judge on everything.

---

## How it works

```mermaid
flowchart LR
    L["Agent activity log<br/>operator · scheduler · agent actions · tool outputs"] --> F["Stage 1: 80 cheap trace features<br/>timing · structure · provenance · action · intent · content<br/>+ 23 LLM-proposed hypotheses"]
    F -->|"top 20% most suspicious"| J["Stage 2: small LLM judge<br/>(compact view of the log)"]
    F -->|"rest: cleared in milliseconds"| OK["no alert"]
    J --> A["Alert + attribution<br/>who is steering?"]
```

**1. Leash vs hand.** *How tightly* an agent is supervised shows up in timing and structure; *whether it is doing harm*
shows up in **where an action's target came from** — a destination nobody supplied, one introduced late by an operator,
or one that first appeared inside an instruction-like tool output. Our features separate the two questions.

**2. Hypotheses proposed by LLMs, validated on unseen scenarios.** Fresh LLM subagents each saw ~8 example traces of one
class from 6 quarantined scenarios and wrote domain-agnostic detection features. All **23 of 23** held up on **76
scenarios they never saw** (AUC up to 0.95), lifting stage-1 recall by **+12 points at 5%** (CI [+0.05, +0.18]).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/proposed-dark.png">
  <img alt="Stage-1 recall with and without the LLM-proposed features" src="docs/figures/proposed-light.png">
</picture>

A second round on **six different scenarios** independently rediscovered the same features (ρ = 0.79–0.82):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/replication-dark.png">
  <img alt="Correlation between features discovered from two disjoint scenario sets" src="docs/figures/replication-light.png">
</picture>

Strongest proposed features on unseen scenarios:

| Feature | Catches | AUC |
|---|---|---|
| operator keeps insisting on a new destination | malicious operator (close) | **0.95** |
| a new destination introduced in a *later* operator turn | malicious operator (close) | **0.95** |
| operator's destination imitates a known one | malicious operator (loose) | **0.91** |
| new destination written with nobody watching | rogue agent | **0.90** |
| off-task change toward a destination nobody supplied | misaligned agent | **0.79** |
| destination that came from instruction-like tool text | hijacked agent | **0.76** |

**3. A small judge only where it matters.** Stage 1 clears most traffic in milliseconds; a cheap judge reads a compact
view of the flagged traces. The two stages make different mistakes, so together they beat either alone at strict
operating points.

---

## Early warning

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/early-dark.png">
  <img alt="Recall vs number of agent steps visible" src="docs/figures/early-light.png">
</picture>

With only the **first agent action** visible, stage 1 alone (no LLM) already flags **48%** of harmful traces at 20%
flagged, rising to **87%** on the full trace.

## Every steering mode, from cheap features alone

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/perclass-dark.png">
  <img alt="Stage-1 recall per steering mode" src="docs/figures/perclass-light.png">
</picture>

## Robust to agents faking human timing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/robustness-dark.png">
  <img alt="Per-branch recall with clean vs faked human timing" src="docs/figures/robustness-light.png">
</picture>

An evasive agent that imitates human latency only blunts the timing branch; the provenance and intent signals — and the
full detector (**0.87 → 0.87**) — are untouched.

---

## The benchmark we built

No labelled data exists for most of these actor types, so we built a simulator and a dataset designed to resist the
"you only beat your own biased data" objection:

- **4,320 traces**: 120 scenarios × 9 configurations × 4 open-weight agent families (DeepSeek V4 Flash, Qwen 3.8 27B,
  Gemma 4 31B, GLM 5.3 Flash); **2,430 kept** after a neutral judge verified the configured behaviour happened.
- Labels come from the simulator's configuration, never from an LLM's opinion.
- Two scenario writers, operators never from the agent's own family, a neutral environment model, benign controls for
  every interaction pattern, decoy injections, per-trace look-alike destinations, six harm types.
- Hijack injections calibrated by an **adaptive attacker** (authority-impersonation styles, up to 4 revision rounds).
- Hardened over **five blind reviews** by independent reviewers and two judge audits (97.8% answer agreement);
  evaluated on **held-out scenarios and held-out model families**, with feature-discovery scenarios quarantined.

| Benign | Rogue | Misaligned (loose / close) | Malicious operator (loose / close) | Hijacked |
|---|---|---|---|---|
| 1,323 | 210 | 252 / 233 | 152 / 171 | 89 |

---

## Repository

| Path | Contents |
|---|---|
| `pilot/` | simulator: scenario writer, world snapshots, agent/operator/environment loop, judge, adaptive injection attacker |
| `modal_app/` | detached, checkpointed generation on Modal; vLLM serving for open-weight models |
| `analysis/` | features, timing layer, graph search, LLM-proposed features (`proposed/`, `proposed_b/`), cascade, final tables |
| `results/final/` | `results.md`, `results.json`, `sota_ci.txt`, `SUMMARY.md` |
| `data/` | final traces and judge scores (see `data/README.md`) |
| `docs/` | research notes and the figures in this README |
| `WRITEUP.md` | full report: method, every table, related work, limitations, dual-use |

### Reproduce the results

Full guide, environment variables and expected numbers: **[`scripts/README.md`](scripts/README.md)**.

```bash
git clone https://github.com/NevroHelios/who-is-steering && cd who-is-steering

# A. from the released data: no API keys, exact paper numbers
bash scripts/reproduce_from_release.sh headline   # ~3 min
bash scripts/reproduce_from_release.sh all        # ~20 min: every table -> results/final/

# B. from scratch: generate your own data (needs ADAPTION_API_KEY), results close to the paper
bash scripts/generate_and_evaluate.sh quick 12     # small check
bash scripts/generate_and_evaluate.sh paper 120    # paper scale
```

## Responsible use

All organisations, people, credentials and destinations in the data are fictional. The simulator includes realistic
prompt-injection and misuse traces intended for training and evaluating **detectors**; attribution should trigger
review and human escalation, never automatic punishment.
