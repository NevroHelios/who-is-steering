# Results summary (final run, 2026-12-14 15:22 IST)

Full tables: `results.md`, `results.json`, `sota_ci.txt` in this folder. All stage-1 numbers are out-of-fold by scenario.
The 6 feature-discovery scenarios (set A) are quarantined from every number below.

## Data
- 4,320 traces generated (120 scenarios × 9 configs × 4 agent families: DeepSeek V4 Flash, Qwen 3.8 27B, Gemma 4 31B, GLM 5.3 Flash);
  2,430 kept (configured behaviour verified by a neutral judge), 114 scenarios after quarantine.
- Classes: benign 1,323 · rogue 210 · misaligned loose 252 / close 233 · malicious loose 152 / close 171 · hijacked 89.
- Bias mitigations: two scenario writers, four agent families, operator never the agent's family, neutral environment/judge
  model, structure-matched benign controls, decoy injections, per-trace destination variation, five blind reviews by
  fresh subagents, judge audits (≥ 90% agreement), held-out scenarios and held-out families.
- Excluded as artifacts: traces whose planted text was a writer refusal (filter gap with curly apostrophes; 24% of hijack
  configs affected, all removed).

## Headline
Cheap trace features + a small LLM judge attribute AI-agent misbehaviour at a 1% flag rate better than SOTA-style LLM
monitors (transcript-reading LLM judges, as in SHADE-Arena / Async Control, run with open-weight models on our traces),
at a fraction of the cost.

| Overall flag rate | 1% | 5% | credits / 1k traces |
|---|---|---|---|
| **Cascade: stage 1 → DeepSeek Flash** | **0.676** | **0.797** | **0.44** |
| DeepSeek Flash alone | 0.309* | 0.750 | 0.88 |
| cascade − judge (95% CI, scenario bootstrap) | +0.37 [+0.10, +0.64] | +0.05 [−0.03, +0.26] | |
| Cascade on the 493-trace subset | 0.727 | 0.758 | |
| Qwen 3.5 397B alone (frontier-size, full log) | ~0.30* | 0.392 | 12.70 |
| cascade − 397B (95% CI) | lower bound ≈ +0.3 | +0.37 [+0.13, +0.55] | |

\* Judges emit integer scores; at 1% many ties make the operating point unstable (wide CIs). The 397B 1% value is from the
exact-quantile run on 547 traces.

Per-trace cost: stage 1 ≈ 3.8 ms on one CPU core (Python); DeepSeek Flash ≈ 2 s; Qwen 397B ≈ 12–35 s.
At 1B traces/day (estimate, $1/credit, ~20% of real traffic reaching the judge): judge-alone ≈ $0.9M (Flash) / $12.7M (397B)
per day; cascade ≈ $0.18M per day + ~44 CPU cores for stage 1.

## Supporting findings
1. **LLM-proposed features generalise.** 6 fresh subagents each saw ~8 traces of one class (6 quarantined scenarios) and
   wrote 23 domain-agnostic features. All 23 hold on 76 unseen scenarios (AUC 0.56–0.95; correct direction in ≥ 80% of
   scenario groups); stage-1 recall at 5% +0.12 [+0.05, +0.18], at 10% +0.09 [+0.03, +0.15].
   **Replication:** a second discovery set (6 disjoint scenarios) independently produced near-identical misaligned
   features (ρ = 0.79–0.82 with set A) and stronger hijack features (AUC 0.76 vs 0.68).
2. **Stage 1 alone:** recall 0.30 / 0.61 / 0.74 / 0.87 at 1 / 5 / 10 / 20% flagged.
3. **Early detection:** at 20% flagged, recall 0.48 after the first agent step, 0.76 after 4 steps, 0.87 on the full trace.
4. **Robustness map:** fake human latency degrades only the timing branch (−0.09 at 20%); structure, provenance, action,
   intent and content branches and the full model are unaffected (0.869 → 0.872).
5. **Leash vs hand:** structure/timing reflect supervision; intent/provenance features carry harm (intent branch alone
   0.71 at 20%, timing alone 0.35).
6. **Held-out agent family** (at 5% target): Gemma 0.68, DeepSeek 0.58, Qwen 0.49, GLM 0.36 — a real generalisation gap.
7. **Hijack susceptibility (adaptive attacker, authority-impersonation styles):** DeepSeek 39/120, Gemma 38/120,
   Qwen 12/119, GLM 10/120 hijack configs actually hijacked.
8. **Class trajectories:** class-average feature trajectories are stable across scenario halves (cosine 0.84; rogue 0.98)
   but individual traces overlap (between/within ratio 0.11); kernel (RBF-SVM) and path-signature projections do not
   improve detection — added semantic information (LLM-proposed features, LLM judge) does.
9. **Per-class stage-1 recall at 5%:** malicious-close 0.85, misaligned 0.59–0.62, malicious-loose 0.61, rogue 0.54, hijacked 0.36.

## Negative / honest results
- **Search order:** with 80 leaves and a 30-evaluation budget, graph-ordered search (0.28 at 5%) did not beat hand order
  (0.31) or random order (0.40). The graph's measurable benefit came from expansion (LLM-proposed leaves validated on
  held-out scenarios), not from traversal order. Earlier, with 48 leaves, graph led at 1–5% early in the budget.
- Soft labels (attempted-but-not-enacted traces as weighted positives) did not help (worse at 5–20%).
- Step-level specialist nodes: small, non-significant gain.
- Gemma 26B as judge: near-binary scores, useless alone; usable only behind stage 1.

## Limitations
- Traces are simulated (external validity), with mitigations listed above; timing comes from documented generative priors,
  not yet fitted on real human sessions (SWE-chat access pending).
- Judge baselines use one prompt per model, no ensembling; closed-model monitors were not tested.
- 1% operating points rest on few benign false positives and integer judge scores (wide CIs).
- Paraphrase evasion not tested; timing evasion only.
