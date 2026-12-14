# Reproducing the results

Two ways, depending on how much you want to re-run.

| | What it re-runs | Needs | Time | Cost |
|---|---|---|---|---|
| **A. From the released data** | features, stage 1, cascade, all tables and CIs | `uv` only | 3–20 min | free |
| **B. From scratch** | new scenarios, new traces, judges, analysis | `uv` + inference API keys | hours | ≈ 40 credits at paper scale |

Path A gives the paper's numbers exactly. Path B uses new LLM samples and new scenarios, so numbers will differ in the
decimals but should be close (the quantities to compare are listed at the end).

## Setup (both paths)

1. Install [uv](https://docs.astral.sh/uv/) (Python 3.12+ is fetched automatically).
2. `git clone https://github.com/NevroHelios/who-is-steering && cd who-is-steering`
3. On Windows run the scripts from Git Bash or WSL.

## A. From the released data (no keys)

```bash
bash scripts/reproduce_from_release.sh headline   # ~3 min
bash scripts/reproduce_from_release.sh all        # ~20 min -> results/final/results.md
bash scripts/reproduce_from_release.sh site       # ~10 min -> site/data/, docs/figures/
```

Expected `headline` output:

```
@1%  cascade 0.676  vs  judge alone 0.309   diff +0.367  95% CI [+0.096, +0.642]
@5%  cascade 0.758  vs  397B judge alone 0.392   diff +0.366  95% CI [+0.125, +0.553]
```

## B. From scratch: generate your own data

### Environment variables

| Variable | Required | What for |
|---|---|---|
| `ADAPTION_API_KEY` | **yes** | LLM inference (scenario writers, agents, operators, environment, judges) via [Adaption Labs](https://adaptionlabs.ai) |
| `ADAPTION_API_KEY_2` … `ADAPTION_API_KEY_20` | no | extra accounts; each adds ≈ 45 requests/min of throughput |
| Modal login (`uv run modal token new`) | only for `modal` mode | run generation detached in the cloud |

Set them in your shell, e.g. `export ADAPTION_API_KEY=...`. Keys are read from the environment only and never written to disk.
For `modal` mode also create the Modal secret once: `uv run modal secret create adaption-keys ADAPTION_API_KEY=... [ADAPTION_API_KEY_2=...]`.

Models used (all open-weight, served by Adaption): scenario writers GLM 5.3 Flash and Qwen 3.8 27B; agents DeepSeek V4
Flash, Qwen 3.8 27B, Gemma 4 31B, GLM 5.3 Flash; environment and labelling judge Nemotron SEA-LION 120B; stage-2 judges
DeepSeek V4.1 Flash and Gemma 4 26B-A4B; frontier-size baseline Qwen 3.5 397B.

### Run

```bash
# quick check: 12 scenarios (~430 traces)
bash scripts/generate_and_evaluate.sh quick 12

# paper scale: 120 scenarios (~4,320 traces)
bash scripts/generate_and_evaluate.sh paper 120            # on this machine
bash scripts/generate_and_evaluate.sh paper 120 modal      # detached on Modal; then fetch and re-run in local mode
```

Every stage is checkpointed: if anything stops, run the same command again and it resumes.

**Throughput.** Each trace needs ≈ 45 LLM calls. One API account (≈ 45 requests/min) gives ≈ 1 trace/min, so the paper
scale takes days on one key and ≈ 4 hours on 17 keys. The quick check takes a few hours on one key.

**Cost** (paper scale): generation ≈ 27 credits, cheap judges ≈ 1–2 credits, the 397B baseline judge ≈ 30 credits on all
kept traces (skip that line in the script to save it).

### What should match

On your own data, compare `results/<run>/sota_ci.txt` and `results/<run>/results.md` with the paper:

| Quantity | Paper |
|---|---|
| Cascade recall at 1% benign flagged | 0.68 |
| Small LLM judge alone at 1% | 0.31 |
| Cascade − judge at 1% | +0.37 (CI excludes 0) |
| Cascade recall at 5% | 0.80 |
| Stage 1 alone at 1 / 5 / 10 / 20% | 0.30 / 0.61 / 0.74 / 0.87 |

The claim to check is the ordering: the cascade beats the same judge alone at strict flag rates.

**Note on the LLM-proposed features.** They are fixed code in `analysis/proposed/`; on new data they are applied as-is,
which is a stronger generalisation test than the paper's. The quarantine list excludes the same scenario ids from
evaluation; with new data you may delete `analysis/proposed/quarantine.json` to evaluate on every scenario.
