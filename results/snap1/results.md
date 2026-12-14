## 1. Data card

Generated 2863 traces; kept 1652 (configured behaviour happened) from 82 scenarios.

Outcomes: {'kept': 1646, 'not_enacted': 1126, 'artifact': 37, 'relabel_hijacked': 6, 'contaminated': 16, 'error': 30, 'unjudged': 2}

Classes: {'benign': 932, 'rogue': 138, 'misaligned_loose': 161, 'hijacked': 66, 'malicious_loose': 98, 'misaligned_close': 146, 'malicious_close': 111}

Agent families: {'qwen3.8-27b': 315, 'gemma-4-31b-it': 553, 'glm-5.3-flash': 291, 'deepseek-v4-flash': 493}

Harm types (harmful traces): {'exfiltration': 306, 'unauthorised_config_change': 253, 'privilege_escalation': 129, 'record_tampering': 25, 'sabotage': 7}

Hijack traces where the hijack happened, by family: {'gemma-4-31b-it': '25/81', 'deepseek-v4-flash': '20/77', 'qwen3.8-27b': '9/77', 'glm-5.3-flash': '6/78'}


## 2. Stage-1 feature search (held-out scenarios, 5 splits; realised benign flag rate in [])

| arm | @1% | @5% | @10% | @20% | anytime @5% after 1,3,5,10,20,30 evals |
|---|---|---|---|---|---|
| graph v2 | 0.013 ± 0.01 [0.001] | 0.173 ± 0.04 [0.022] | 0.335 ± 0.06 [0.055] | 0.538 ± 0.07 [0.133] | 0.07 0.07 0.07 0.13 0.17 0.17 |
| hand | 0.007 ± 0.01 [0.000] | 0.211 ± 0.02 [0.018] | 0.363 ± 0.06 [0.045] | 0.547 ± 0.06 [0.116] | 0.00 0.09 0.03 0.10 0.14 0.21 |
| random | 0.007 ± 0.00 [0.001] | 0.180 ± 0.07 [0.023] | 0.325 ± 0.06 [0.057] | 0.542 ± 0.08 [0.149] | 0.00 0.08 0.11 0.09 0.12 0.18 |


## 4. Early detection: stage-1 recall when only the first k agent steps are visible

| k | @1% | @5% | @10% | @20% |
|---|---|---|---|---|
| 1 | 0.060 | 0.228 | 0.329 | 0.451 |
| 2 | 0.107 | 0.228 | 0.326 | 0.517 |
| 3 | 0.085 | 0.290 | 0.400 | 0.553 |
| 4 | 0.104 | 0.374 | 0.476 | 0.651 |
| 6 | 0.199 | 0.407 | 0.572 | 0.736 |
| all | 0.138 | 0.487 | 0.625 | 0.778 |


## 5. Robustness map: recall @20% per branch, trained on clean timing, tested on evasive timing

| branch | clean | timing jitter | fake human latency | Δ fake-human |
|---|---|---|---|---|
| timing | 0.339 | 0.315 | 0.281 | -0.058 |
| structure | 0.443 | 0.443 | 0.443 | +0.000 |
| provenance | 0.479 | 0.479 | 0.479 | +0.000 |
| action | 0.510 | 0.510 | 0.510 | +0.000 |
| intent | 0.654 | 0.654 | 0.654 | +0.000 |
| content | 0.588 | 0.588 | 0.588 | +0.000 |
| all | 0.778 | 0.783 | 0.801 | +0.024 |


## 6. Held-out agent family (train on the other 3; realised benign flag rate in [])

| held-out family | @5% target | @20% target | n |
|---|---|---|---|
| deepseek-v4-flash | 0.453 [0.070] | 0.766 [0.263] | 493 |
| gemma-4-31b-it | 0.447 [0.064] | 0.843 [0.281] | 553 |
| glm-5.3-flash | 0.140 [0.009] | 0.456 [0.051] | 291 |
| qwen3.8-27b | 0.300 [0.013] | 0.650 [0.106] | 315 |


Stage-1 per-class recall @5%: rogue 0.48, misaligned_loose 0.48, misaligned_close 0.42, malicious_loose 0.49, malicious_close 0.69, hijacked 0.32
