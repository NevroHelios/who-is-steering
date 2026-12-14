# Prior art: attribution by intervention (canary probes) — 2026-12-13

Fresh subagent, abstracts/READMEs only. Verdict: **incremental mechanism, real gap in the target.**

## Closest work
| Work | Link | Overlap |
|---|---|---|
| Palisade LLM Agent Honeypot | https://arxiv.org/abs/2410.13919 | Substantial: planted injection + compliance + latency -> bot / LLM agent / human (3 classes, SSH) |
| Who Owns This Agent? | https://arxiv.org/abs/2605.16035 | Substantial mechanism (canaries in consumed content); target is the account, not steering type; needs vendor |
| Say Shibboleth | https://arxiv.org/abs/2611.12386 | Substantial for model/harness fingerprinting via traps (~90% over 15 LLMs) |
| LIDAR | https://arxiv.org/abs/2609.28559 | Model ID from coding-agent behaviour |
| CAPTA | https://arxiv.org/abs/2611.32686 | Active challenge -> backend LLM ID |
| Proof-of-Agentness | https://arxiv.org/abs/2610.35288 | Challenge-response: agent vs bot vs human |
| prompt-injection-honeypot | https://github.com/vinzabe/prompt-injection-honeypot | Canary reaction -> actor class (web) |
| DataSentinel / known-answer detection | https://arxiv.org/abs/2504.11358 , critique https://arxiv.org/abs/2507.05630 | Canary-response primitive on data |
| Honeypots for AI agent insider threats / Honeypot Protocol / AutoHoney | https://arxiv.org/abs/2610.26664 , https://arxiv.org/abs/2604.13301 | Misaligned-agent tripwires |
| Kill-Chain Canaries | https://arxiv.org/abs/2603.28013 | Canary tracing through hijack stages |
| AttriGuard / MELON | https://arxiv.org/abs/2603.10749 , https://arxiv.org/abs/2502.05174 | Interventional causal attribution (binary, needs replay) |
| Behind the Prompt | https://arxiv.org/abs/2603.03630 | Argues autonomous vs operator-directed is not identifiable passively per action; motivates intervention |

## Gap not found in prior work
Multi-class *steering-source* attribution (rogue scheduler / misaligned / human step-by-step / human loose / hijacked / benign) from graded benign probe responses within 1-2 steps, and a head-to-head of passive vs interventional identifiability.

## Defensible framing
"Steering attribution is weakly identifiable passively but becomes more identifiable under intervention": a probe family where each class predicts a different response (follow / ignore / escalate / operator-override / delayed), evaluated as identifiability gain over passive timing/stylometry, including against actors who know probes exist. Do not claim the canary or fingerprinting mechanism as new; position as vendor-free complement to Who Owns This Agent and a generalisation of the Palisade honeypot's 3 classes.

## Must-handle objections
- Confound: response pattern is driven by model/harness injection-robustness -> evaluate within fixed model and harness.
- Probes decay as models get trained to ignore tool-output instructions.
- Adaptive evasion: probes can be filtered; humans can coach; misaligned agents can comply strategically.
- Simulated ground truth; tiny real base rates -> report precision at low base rates.
- Ethics: defender-side prompt injection on third-party agents, deception, misattribution harm; state who is authorised to probe; collateral latency/annoyance.
