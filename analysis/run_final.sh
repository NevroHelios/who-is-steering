#!/usr/bin/env bash
# Final results on the complete dataset. Run from analysis/:  bash run_final.sh
set -e
cd "$(dirname "$0")"
D=../data
uv run modal volume get --force evasive-data full_v1/traces.jsonl $D/full_v1_partial/traces.jsonl >/dev/null 2>&1
cp $D/full_v1_partial/traces.jsonl $D/final_traces.jsonl
echo "traces: $(wc -l < $D/final_traces.jsonl)"
# cheap judges on any kept trace not yet scored (resumable)
uv run python judge_baseline.py $D/final_traces.jsonl --out $D/judge_dsflash_compact.jsonl --model deepseek-v4.1-flash-1017 --compact --workers 48 > $D/judge_dsflash_full.txt 2>&1 &
uv run python judge_baseline.py $D/final_traces.jsonl --out $D/judge_gemma26_compact.jsonl --model gemma-4-26b-a4b-it --compact --workers 48 > $D/judge_gemma26_full.txt 2>&1 &
wait
tail -n 1 $D/judge_dsflash_full.txt $D/judge_gemma26_full.txt
uv run python final.py $D/final_traces.jsonl --out ../results/final --seeds 5 \
  --judges deepseek-flash=$D/judge_dsflash_compact.jsonl gemma-26b=$D/judge_gemma26_compact.jsonl \
  --big $D/judge_scores.jsonl > $D/final_results.txt 2>&1
uv run python sota_ci.py $D/final_traces.jsonl --cheap $D/judge_dsflash_compact.jsonl --big $D/judge_scores.jsonl > ../results/final/sota_ci.txt 2>&1
echo "DONE: ../results/final/results.md and sota_ci.txt"
