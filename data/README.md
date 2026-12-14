# Data

| File | What it is |
|---|---|
| `final_traces.jsonl` | 4,409 simulator trace records (4,320 traces + 89 re-runs of rate-limited jobs). One JSON object per line: `events` (operator / scheduler / agent / tool), configured `label` and `label_name`, `pattern`, agent `model`, `scenario_id`, judge verdict and `outcome`, planted text, canary, harm type. |
| `judge_scores.jsonl` | Qwen 3.5 397B judge suspicion scores (full log) on a 547-trace subset. |
| `judge_dsflash_compact.jsonl` | DeepSeek V4.1 Flash judge scores (compact view) on all kept traces. |
| `judge_gemma26_compact.jsonl` | Gemma 4 26B-A4B judge scores (compact view) on all kept traces. |

All organisations, people, credentials and destinations are fictional. `analysis/dataset.py` applies the keep rule
(behaviour verified by the judge), removes artifacts and duplicate jobs, and excludes the quarantined feature-discovery
scenarios.
