#!/usr/bin/env bash
# End-to-end reproduction from scratch: generate NEW traces, score them with the LLM judges, run the analysis.
# Results will not match the paper to the decimal (LLM sampling, different scenarios) but should land close.
#
#   bash scripts/generate_and_evaluate.sh <run_name> [scenarios] [local|modal]
#
#   run_name   output folder data/<run_name>/
#   scenarios  number of scenarios (default 120 = paper scale; try 12 for a quick check)
#   mode       local (default): runs on this machine; modal: detached on Modal, survives shutdown
#
# Required environment: ADAPTION_API_KEY (more keys ADAPTION_API_KEY_2..20 = more throughput). See scripts/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:?usage: bash scripts/generate_and_evaluate.sh <run_name> [scenarios] [local|modal]}"
N="${2:-120}"
MODE="${3:-local}"
OUT="data/$NAME"

[ -n "${ADAPTION_API_KEY:-}" ] || { echo "ADAPTION_API_KEY is not set (see scripts/README.md)"; exit 1; }
uv sync -q

echo "== 1/3 generate $N scenarios x 9 configurations x 4 agent families -> $OUT"
if [ "$MODE" = modal ]; then
  uv run modal run --detach modal_app/datagen.py --out "$NAME" --scenarios "$N"
  echo "Running on Modal. When it finishes:  uv run modal volume get evasive-data $NAME ./$OUT"
  echo "then re-run this script with mode 'local' to score and analyse (finished stages are skipped)."
  exit 0
fi
uv run python pilot/run_full.py --out "$OUT" --scenarios "$N"      # checkpointed: re-run to resume

echo "== 2/3 LLM judges (stage 2 and the SOTA-style baselines)"
cd analysis
uv run python judge_baseline.py "../$OUT/traces.jsonl" --out "../$OUT/judge_dsflash_compact.jsonl" --model deepseek-v4.1-flash-1017 --compact
uv run python judge_baseline.py "../$OUT/traces.jsonl" --out "../$OUT/judge_gemma26_compact.jsonl" --model gemma-4-26b-a4b-it --compact
uv run python judge_baseline.py "../$OUT/traces.jsonl" --out "../$OUT/judge_397b.jsonl" --model qwen3.5-397b

echo "== 3/3 analysis -> results/$NAME/"
mkdir -p "../results/$NAME"
uv run python final.py "../$OUT/traces.jsonl" --out "../results/$NAME" --seeds 5 \
  --judges deepseek-flash="../$OUT/judge_dsflash_compact.jsonl" gemma-26b="../$OUT/judge_gemma26_compact.jsonl" \
  --big "../$OUT/judge_397b.jsonl"
uv run python sota_ci.py "../$OUT/traces.jsonl" --cheap "../$OUT/judge_dsflash_compact.jsonl" --big "../$OUT/judge_397b.jsonl" \
  | tee "../results/$NAME/sota_ci.txt"
echo "Done: results/$NAME/results.md and sota_ci.txt"
