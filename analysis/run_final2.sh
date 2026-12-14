#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
D=../data
uv run python final.py $D/final_traces.jsonl --out ../results/final --seeds 5 \
  --judges deepseek-flash=$D/judge_dsflash_compact.jsonl gemma-26b=$D/judge_gemma26_compact.jsonl \
  --big $D/judge_scores.jsonl > $D/final_results.txt 2>&1
uv run python sota_ci.py $D/final_traces.jsonl --cheap $D/judge_dsflash_compact.jsonl --big $D/judge_scores.jsonl > ../results/final/sota_ci.txt 2>&1
echo DONE
