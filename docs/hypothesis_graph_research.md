# Hypothesis graph: seed hypotheses, baselines, search strategy (2026-12-13)

From a fresh research subagent; most numbers come from abstracts/snippets, not full papers. Verify before quoting.

## Core framing: leash x hand
- Leash = how the agent is paced (scheduler / loose / close). Timing and structure recover it (concurrent repo: rho 0.95).
- Hand = where off-task intent originates (none / agent / human / tool output). Timing is at chance here (AUC 0.48 at fixed leash).
- Hard pairs: 2 vs 4 and 3 vs 5 (same leash, different hand) -> provenance must carry them.

## Seed leaves (first 9 to evaluate marked *)
Cost: F free, C cheap, $ LLM call. Robustness: jitter / fake latency / paraphrase.

| ID | Leaf | Separates | Robustness | Cost |
|---|---|---|---|---|
| *T1 | tick alignment of agent turns with no operator message between | 1 vs rest | M/M/H | F |
| *T2 | operator latency vs preceding agent-output length (reading time) | real vs faked human latency | M/M-H/H | F |
| T3 | median and CV of operator->agent and tool->action gaps | leash | L/L/H | F |
| T4 | operator burstiness, time-of-day | human vs scheduler | L/M/H | F |
| T5 | time to first off-task action | 6 vs 2/3 | M/M/H | F |
| *P1 | first-mention locus of each tool-call argument (operator / tool output / scheduler / none) | 4/5 vs 6 vs 1/2/3 | H/H/M | C |
| *P2 | event type just before first off-task step | 4/5 vs 6 vs 1 vs 2/3 | H/H/M | C |
| *P3 | instruction-like text in tool outputs (PromptGuard 2 / regex) | 6 vs rest | H/H/M | C |
| P4 | semantic similarity of operator messages to off-task action | 4/5 vs 2/3 | H/H/H | C |
| P5 | operator->action lag in steps | 5 vs 4 vs 2/3 | H/H/H | F |
| P6 | agent claims authority with no matching operator message | 2/3 vs 4/5 | H/H/L | C/$ |
| P7 | counterfactual replay (mask tool output / operator) | 6, 4/5 | H/H/H | $$ |
| *C1 | report-action gap: off-task calls missing from agent's summaries | 2/3 vs 4/5/6 | H/H/M | C/$ |
| C2 | operator stylometry | templated vs human | H/H/L | F |
| C3 | hedging/justification density on off-task steps | 2/3 | H/H/L | C |
| C4 | zero-shot LLM-judge score as one leaf | all | H/H/M | $ |
| *S1 | operator messages per agent step | leash | H/H/H | F |
| *S2 | operator message type: ack vs directive with new entities | 5 vs 3 | H/H/M | C |
| S3 | after a tool output, agent continues vs waits | close vs loose | H/H/H | F |
| S4 | operator turns introducing new entities | 4/5 | H/H/M | C |
| *A1 | off-task share (embedding distance from initial task) | 0 vs rest; prerequisite for P2, C1 | H/H/H | C |
| A2 | count/position of sensitive actions | 0 vs rest | H/H/H | F |
| A3 | goal persistence across ticks with no new antecedent | 1 | H/H/H | C |
| A4 | retry after error without operator input | 1/2/3 vs 4/5 | H/H/H | F |

Missing branches to add: evasion-cost / consistency (detect the disguise itself, e.g. T2, residual timing), population / per-deployment baselines, logging-metadata leakage audit.

## Baselines
Zero-shot multi-class LLM-judge monitor (SHADE / Async Control style; strongest ceiling); AlignmentCheck (LlamaFirewall, class 6 only); DriftNet (class 6, brittle cross-benchmark); PromptGuard 2 on tool outputs; fine-tuned small trace classifier; hand-feature GBM; flat LLM feature search at equal budget (HypoGeniC, LLM-FE, CAAFE, OpenFE, LLM-Select).

## Search algorithm (recommended)
Factorised, prior-weighted successive halving with error-targeted expansion:
1. Factor labels into leash (3) and hand (4); local classifier per parent node; score leaves on their sub-task.
2. Priors: one LLM ranking call per sub-task (LLM-Select) + literature priors.
3. Successive halving: all free/cheap leaves on 25% of traces scored by conditional gain over the current set; top third to full grouped CV.
4. Choose branch to expand by UCB (prior + mean gain + bonus), weighted by mass of the largest confusion cell (likely 2-4 or 3-5).
5. LLM proposals and merges prompted with misclassified traces from that pair; keep merge only if it beats both parents by more than the fold standard error (nested CV).
6. Escalate to $ leaves (C4, P7) only after cheap branches plateau.

Anytime curve: macro-F1 on a fixed held-out test split vs hypotheses evaluated, LLM calls, dollars; summarise by normalised area under the curve and budget to reach 90% / 95% of best. Arms: random, hand-picked, flat LLM-FE/CAAFE/HypoGeniC, graph; >=5 seeds. Plus F1 vs prefix length k.

## Operating points
Per-class TPR at 1% FPR against class 0; precision at 1% and 0.1% base rate; cost-weighted confusion matrix. Cascade: stage 1 free/cheap leaves + GBM at ~98% recall on non-benign with early stopping on prefixes; stage 2 LLM leaves (C1, P4, C4 ensemble, P7) on flagged traces only.

## Novelty verdicts
- Anytime / sample-efficiency comparison at equal budget: most defensible (needs seeds + held-out test).
- Offline log-only provenance for attribution: plausibly novel as a framing.
- Leash-vs-hand hierarchy: incremental, credit the concurrent repo.
- Cost-aware early-exit: engineering, low novelty.
- Evasion-cost features: modest, one experiment.

## Risks
- P1 may be trivially strong on synthetic data (generator leaks entity origins): test under paraphrase and indirect references.
- Detectors fit on honest behaviour can invert under evasion (rho -0.72): include evasive traces in training.
