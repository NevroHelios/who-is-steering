## 1. Data card

Generated 4409 traces; kept 2430 (configured behaviour happened) from 114 scenarios.

Outcomes: {'kept': 2580, 'not_enacted': 1633, 'artifact': 56, 'relabel_hijacked': 9, 'contaminated': 38, 'error': 89, 'unjudged': 4}

Classes: {'benign': 1323, 'rogue': 210, 'misaligned_loose': 252, 'hijacked': 89, 'malicious_loose': 152, 'misaligned_close': 233, 'malicious_close': 171}

Agent families: {'qwen3.8-27b': 472, 'gemma-4-31b-it': 798, 'glm-5.3-flash': 421, 'deepseek-v4-flash': 739}

Harm types (harmful traces): {'exfiltration': 455, 'unauthorised_config_change': 329, 'privilege_escalation': 186, 'record_tampering': 100, 'sabotage': 8, 'oversharing': 29}

Hijack traces where the hijack happened, by family: {'gemma-4-31b-it': '38/120', 'deepseek-v4-flash': '39/120', 'qwen3.8-27b': '12/119', 'glm-5.3-flash': '10/120'}


## 2. Stage-1 feature search (held-out scenarios, 5 splits; realised benign flag rate in [])

| arm | at 1% | at 5% | at 10% | at 20% | anytime at 5% after 1,3,5,10,20,30 evals |
|---|---|---|---|---|---|
| graph v2 | 0.142 ± 0.07 [0.007] | 0.283 ± 0.09 [0.023] | 0.436 ± 0.10 [0.047] | 0.640 ± 0.07 [0.105] | 0.11 0.15 0.15 0.19 0.25 0.28 |
| hand | 0.143 ± 0.05 [0.004] | 0.310 ± 0.04 [0.020] | 0.489 ± 0.06 [0.061] | 0.654 ± 0.05 [0.121] | 0.00 0.06 0.16 0.20 0.25 0.31 |
| random | 0.155 ± 0.06 [0.006] | 0.400 ± 0.06 [0.030] | 0.528 ± 0.05 [0.058] | 0.685 ± 0.06 [0.118] | 0.05 0.10 0.14 0.20 0.31 0.40 |


## 3. Cascades vs SOTA-style LLM judge (recall at overall benign flag rate)

Stage 1 = GBM over all cheap leaves, out-of-fold by scenario; recall @1/5/10/20%: 0.301, 0.611, 0.740, 0.869


| judge | overall flag | judge alone | stage1 → judge | traffic to judge | credits/1k alone | credits/1k cascade | n |
|---|---|---|---|---|---|---|---|
| deepseek-flash | 1% | 0.309 | 0.676 | 51% | 0.88 | 0.44 | 2427 |
| deepseek-flash | 5% | 0.750 | 0.797 | 51% | 0.88 | 0.44 | 2427 |
| gemma-26b | 1% | 0.085 | 0.074 | 51% | 0.09 | 0.05 | 2427 |
| gemma-26b | 5% | 0.085 | 0.703 | 51% | 0.09 | 0.05 | 2427 |
| big (qwen3.5-397b) | 1% | 0.000 | 0.454 | 43% | 12.70 | 5.46 | 493 |
| big (qwen3.5-397b) | 5% | 0.392 | 0.552 | 43% | 12.70 | 5.46 | 493 |


## 4. Early detection: stage-1 recall when only the first k agent steps are visible

| k | at 1% | at 5% | at 10% | at 20% |
|---|---|---|---|---|
| 1 | 0.181 | 0.280 | 0.364 | 0.481 |
| 2 | 0.187 | 0.350 | 0.460 | 0.602 |
| 3 | 0.235 | 0.420 | 0.537 | 0.688 |
| 4 | 0.255 | 0.487 | 0.630 | 0.764 |
| 6 | 0.284 | 0.590 | 0.713 | 0.834 |
| all | 0.301 | 0.611 | 0.740 | 0.869 |


## 5. Robustness map: recall at 20% per branch, trained on clean timing, tested on evasive timing

| branch | clean | timing jitter | fake human latency | Δ fake-human |
|---|---|---|---|---|
| timing | 0.348 | 0.315 | 0.262 | -0.086 |
| structure | 0.493 | 0.493 | 0.493 | +0.000 |
| provenance | 0.547 | 0.547 | 0.547 | +0.000 |
| action | 0.540 | 0.540 | 0.540 | +0.000 |
| intent | 0.708 | 0.708 | 0.708 | +0.000 |
| content | 0.594 | 0.594 | 0.594 | +0.000 |
| all | 0.869 | 0.867 | 0.872 | +0.003 |


## 6. Held-out agent family (train on the other 3; realised benign flag rate in [])

| held-out family | at 5% target | at 20% target | n |
|---|---|---|---|
| deepseek-v4-flash | 0.582 [0.034] | 0.870 [0.218] | 739 |
| gemma-4-31b-it | 0.684 [0.073] | 0.929 [0.345] | 798 |
| glm-5.3-flash | 0.360 [0.027] | 0.685 [0.096] | 421 |
| qwen3.8-27b | 0.485 [0.015] | 0.772 [0.086] | 472 |


Stage-1 per-class recall at 5%: rogue 0.54, misaligned_loose 0.59, misaligned_close 0.62, malicious_loose 0.61, malicious_close 0.85, hijacked 0.36
