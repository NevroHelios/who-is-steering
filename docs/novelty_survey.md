# Novelty survey (2026-12-13)

Done by a fresh research subagent with no project framing; most judgements rest on abstracts/READMEs, flagged below. Existence of the concurrent repos and key papers spot-checked the same day.

## Verdict
- The task (6 actor types + benign) is the organisers' framing ([sprint page](https://apartresearch.com/sprints/agent-attribution-2026)), not a contribution.
- Each signal family has strong prior work; content-based model/scaffold ID is already done.
- Concurrent entries to this sprint attack the same task: [Architbh007/Malicious_AI](https://github.com/Architbh007/Malicious_AI) (closest: timing + provenance + drift detectors, evasion suite, 4 types, scripted traces), [hackathon-2026-attribution](https://github.com/hkmpn9s6dh-commits/hackathon-2026-attribution) ("behaviour measures the leash, not the hand"), [HandoffTrace](https://github.com/tharun99856/HandoffTrace), [ControlTrace](https://github.com/AyushSingh110/ControlTrace).
- Remaining novelty is narrow and must be earned with results.

## Defensible contribution statements (only if delivered)
1. Log-only intent provenance as a multi-class attribution signal (user turn / tool output / nowhere), turning re-execution defences into a post-hoc black-box feature. Position vs AttriGuard, MELON, CaMeL, ProvenanceGuard.
2. Per-signal robustness map for 7-way attribution under timing jitter, fake human latency and paraphrase, plus per-class first-k curves. Position vs Dutta et al. (HABITS), Known By Their Actions, the leash-vs-hand repo.
3. Hypothesis-graph feature search (merge kept only if it beats both parents fold-wise) vs hand-picked features at equal effort. Position vs LLM-FE, CAAFE, HypoGeniC.
4. Simulator with config labels, LLM malicious operators at two supervision levels, structure-matched benign controls, injection distractors, real-human held-out test.

## Do not claim
"First to attribute agent control"; "timing is fragile" (shown by HABITS); "model fingerprinting from traces" (LIDAR, 2606.16988, Known By Their Actions).

## Must-run checks raised by prior work
- Leash vs hand: does timing separate 2 vs 4 and 3 vs 5 (same leash, different intent)? Expect no; provenance should.
- Cross-benchmark: train on AgentDrift, test on AgentDojo ("What Standard Evaluations Hide", 2610.41803).
- Precision at a realistic base rate (~2%).
- Limitation: agents can tamper with their own traces (2609.30266).

## Key references
| Work | Link | Overlap |
|---|---|---|
| Dutta et al., HABITS (REALM 2026) | https://aclanthology.org/2026.realm-1.64/ | timing + evasion, binary, web |
| Known By Their Actions (NeurIPS 2026) | https://arxiv.org/abs/2605.14786 | model ID from action/timing traces, early ID |
| LIDAR | https://arxiv.org/abs/2609.28559 | model behind harness |
| Agent trajectories as programs | https://arxiv.org/abs/2606.16988 | agent/scaffold ID |
| AgentTrace | https://arxiv.org/pdf/2610.32092 | fingerprinting |
| Say Shibboleth | https://arxiv.org/pdf/2611.12386 | LLM + harness behind attacks |
| AttriGuard | https://arxiv.org/abs/2603.10749 | causal attribution of tool calls |
| MELON | https://arxiv.org/abs/2502.05174 | masked re-execution |
| CaMeL | https://arxiv.org/abs/2503.18813 | provenance tagging |
| ProvenanceGuard | https://arxiv.org/abs/2607.01236 | untraceable-intent = misaligned (abstract only) |
| AgentDrift / DriftNet | https://arxiv.org/abs/2609.06972 , https://arxiv.org/abs/2609.10892 | class 6 data/baseline |
| What Standard Evaluations Hide | https://arxiv.org/abs/2610.41803 | cross-benchmark collapse |
| What Does It Take to Detect an AI Agent? | https://arxiv.org/abs/2607.26935 | human/bot/agent, evasion ladder |
| SHADE-Arena / Async Control / SLEIGHT-Bench / TRACE | https://arxiv.org/abs/2506.15740 , https://arxiv.org/abs/2512.13526 , https://arxiv.org/abs/2605.16626 , https://arxiv.org/abs/2606.07054 | hidden side-task monitoring |
| AgentForesight / ProMAS / web-agent monitoring | https://arxiv.org/abs/2605.08715 , https://arxiv.org/abs/2603.20260 , https://arxiv.org/abs/2609.02057 | prefix/early monitoring |
| LLM-FE / Evolving LLM features / HypoGeniC / LLMs as feature engineers | https://www.researchgate.net/publication/389947181 , https://arxiv.org/abs/2610.03951 , https://arxiv.org/abs/2404.04326 , https://arxiv.org/abs/2609.21894 | feature search |
| Visibility into AI Agents | https://arxiv.org/abs/2401.13138 | governance framing |
| LLM agents tamper with their traces | https://arxiv.org/abs/2609.30266 | limitation |
| LLMmap / Idiosyncrasies | https://arxiv.org/abs/2407.15847 , https://arxiv.org/abs/2502.12150 | text-level model ID |
| Keystroke timing forgery | https://arxiv.org/abs/2601.17280 | timing evasion |
