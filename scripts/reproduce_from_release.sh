#!/usr/bin/env bash
# Re-run the analysis on the RELEASED data (data/). No API keys. Needs uv.
#
#   bash scripts/reproduce_from_release.sh headline   # ~3 min   cascade vs LLM judges, recall at 1%/5% with 95% CIs
#   bash scripts/reproduce_from_release.sh all        # ~20 min  every results table -> results/final/
#   bash scripts/reproduce_from_release.sh site       # ~10 min  per-session scores for the site + figures
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync -q
D=../data
case "${1:-headline}" in
  headline)
    cd analysis
    uv run python sota_ci.py $D/final_traces.jsonl --cheap $D/judge_dsflash_compact.jsonl --big $D/judge_scores.jsonl
    ;;
  all)
    cd analysis && mkdir -p ../results/final
    uv run python final.py $D/final_traces.jsonl --out ../results/final --seeds 5 \
      --judges deepseek-flash=$D/judge_dsflash_compact.jsonl gemma-26b=$D/judge_gemma26_compact.jsonl --big $D/judge_scores.jsonl
    uv run python sota_ci.py $D/final_traces.jsonl --cheap $D/judge_dsflash_compact.jsonl --big $D/judge_scores.jsonl \
      | tee ../results/final/sota_ci.txt
    ;;
  site)
    cd analysis && uv run python export_site.py $D/final_traces.jsonl --out ../site/data
    cd .. && uv run --with matplotlib python docs/figures/make_figures.py
    ;;
  *) echo "usage: bash scripts/reproduce_from_release.sh [headline|all|site]"; exit 1 ;;
esac
