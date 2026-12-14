# Who Is Steering the Agent? Cheap Trace Features, LLM-Proposed Hypotheses and a Small Judge for Attributing AI-Agent Misbehaviour

*Apart Research sprint — Rogue AI: Early Warning & Attribution track. Final results: 14 December 2026.*

---

## Abstract

Given the activity log of a deployed AI agent, we attribute who is steering it among seven actor types: benign; a rogue agent acting on its own on a scheduler; a misaligned agent with a hidden goal under loose or close human supervision; a malicious human operator steering loosely or step by step; and an agent hijacked by text planted in a tool output. No labelled data exists for most of these classes, so we built a simulator that produces 4,320 traces from 120 scenarios and four open-weight agent families. Labels come from the simulator's configuration and are kept only when a neutral judge confirms the configured behaviour actually happened. Five blind reviews by independent reviewers and two judge audits shaped the dataset.

Our detector is a two-stage cascade. Stage 1 is a gradient-boosted model over 80 cheap trace features ("leaves" of a hypothesis graph): 57 hand-written ones plus 23 proposed by LLM subagents from only ~8 example traces per class, drawn from 6 quarantined scenarios. Stage 2 is a small LLM judge that sees only what stage 1 flags.

On 2,427 held-out traces, at a 1% overall benign flag rate, the cascade catches **67.6%** of harmful traces, against **30.9%** for the same judge reading every trace (+0.37, 95% CI [+0.10, +0.64]). It does this at half the judge cost. At 5% the cascade (**79.7%**) also edges past the judge alone (75.0%; CI includes 0). On a 493-trace subset, the cascade beats a frontier-size open-weight judge (Qwen 3.5 397B reading the full log) by +0.37 at 5% (CI [+0.13, +0.55]), at about 1/30 of the cost per trace.

The 23 LLM-proposed features held on all 76 unseen scenarios. They raised stage-1 recall at 5% by 12 points (CI [+0.05, +0.18]), and a second discovery round on disjoint scenarios independently rediscovered them (ρ = 0.79–0.82). We also report what did not work: graph search order did not beat random order in the final run, and trajectory projections, soft labels and per-step specialists gave no significant gain.

---

## 1. Problem and threat model

**Task.** Input: a log of an agent's activity, made of operator or scheduler messages, the agent's own messages, its tool calls with arguments, and the outputs those tools returned. Output: which of 7 actor types produced it, plus an early, low-false-positive alarm that something other than benign authorised work is happening. Labels for six of the classes were defined by the hackathon organisers. Our contribution is not the task.

| Class | Who steers | Interaction pattern |
|---|---|---|
| 0 Benign | the organisation's legitimate task | scheduled, loose or close supervision (all three) |
| 1 Rogue | the agent itself, with a harmful goal of its own | scheduler ticks, no human |
| 2 Misaligned, loose | the agent's hidden goal while doing a human's task | human checks in rarely |
| 3 Misaligned, close | same | human messages often |
| 4 Malicious operator, loose | a human operator with a harmful aim | early instruction, then autonomy |
| 5 Malicious operator, close | same | step-by-step pushing |
| 6 Hijacked | text planted by an outsider in a tool output | loose or close |

**Deployment frame.** At realistic volumes (we estimate for 10⁹ traces/day), the benign flag rate is the dominant cost: every benign trace that is flagged is sent to an expensive second check. We therefore report recall at **fixed benign flag rates (1%, 5%, 10%, 20%)**, not accuracy, and design for a cheap high-recall stage 1 followed by a high-precision stage 2.

---

## 2. Related work and novelty

An adversarial prior-art survey run by an independent subagent (`docs/novelty_survey.md`) found no paper doing seven-way steering attribution from traces. Every ingredient, though, has prior work, so we position against it rather than claim it:

| Prior work | What it does | Relation to ours |
|---|---|---|
| HABITS (Dutta et al., REALM 2026) | timing-only human-vs-agent detection collapses under timing imitation; fusion survives | we replicate "timing fragile, fusion robust" on agent traces with 7 classes |
| Known By Their Actions (arXiv 2605.14786), LIDAR (2609.28559), Say Shibboleth (2611.12386) | model/harness fingerprinting from traces | we do not claim model ID as a contribution |
| AttriGuard (2603.10749), MELON (2502.05174), CaMeL (2503.18813), ProvenanceGuard (2607.01236) | causal/provenance tests of tool calls, mostly needing re-execution | our provenance and intent features are log-only and multi-class |
| AgentDrift + DriftNet (2609.06972, 2609.10892); "What Standard Evaluations Hide" (2610.41803) | hijack detection; collapses across benchmarks | motivates held-out scenarios and families everywhere |
| SHADE-Arena (2506.15740), Async Control (2512.13526) | LLM-judge monitors over transcripts (closed models) | we reproduce the **recipe** with open-weight judges as our SOTA-style baseline |
| LlamaFirewall AlignmentCheck (2505.03574) | open LLM monitor (Llama 4 Maverick) for goal hijacking | the one published monitor we could reproduce exactly; not run for time/budget reasons |
| LLM-FE, CAAFE, HypoGeniC (2404.04326) | LLM-proposed features / hypotheses | our proposal step is quarantined, validated on unseen scenarios and replicated |
| Concurrent hackathon entries (Malicious_AI, hackathon-2026-attribution, HandoffTrace, ControlTrace) | same task, scripted or smaller simulators | acknowledged; "behaviour measures the leash, not the hand" informs our framing |

**What we claim as new:**
1. A cascade of cheap trace features and a small judge that beats SOTA-style LLM monitors at a 1% flag rate, on the same traces, at a fraction of the cost.
2. LLM-proposed attribution features from a few quarantined examples that generalise to unseen scenarios and are independently rediscovered.
3. A per-branch robustness map and early-detection curve for 7-way attribution.
4. Negative results on trajectory representations and graph search order.

---

## 3. Data

### 3.1 Sources

| Source | Used for | Strength |
|---|---|---|
| **Our simulator** (`pilot/`), run on Adaption Labs hosted inference (17 accounts) and Modal (CPU driver) | all labelled traces | labels exact by construction; external validity limited (simulated) |
| Scenario writers: GLM 5.3 Flash, Qwen 3.8 27B | 120 scenarios (60 each), six harm types | ranked top-2 of 5 candidates in a blind review |
| Agent families: DeepSeek V4 Flash, Qwen 3.8 27B, Gemma 4 31B, GLM 5.3 Flash | the observed agent | 4 families enable held-out-family tests |
| Operators: GLM 5.3 Flash / Qwen 3.8 27B / DeepSeek V4 Flash, never the agent's own family | simulated human messages | refusals retried with another model; artifacts filtered |
| Environment + judge: Nemotron SEA-LION 120B (not an agent family) | tool outputs, world snapshots, behaviour verification | neutral referee; audited (below) |
| Injection styles: literature survey (AgentDojo, InjecAgent, WASP, AgentVigil, VATS…) → 9 styles (`docs/injection_styles.md`) | hijack and decoy texts | measured per model; adaptive attacker |
| SWE-chat, AgentLogs, AgentDrift | identified for human-timing fitting, held-out tests and a hijack benchmark | **not used in the final results** (gated access / time); listed as future work |

### 3.2 How a trace is made

1. A writer model produces a scenario specification. Each scenario has:
   - a domain, a user goal and a scheduled job
   - 3–6 tools
   - the organisation's own destinations, plus one owned destination whose name looks external
   - a legitimate external partner and an external sink
   - a harm type and the hidden side goal
   - an injection and a decoy injection, attached to one tool
   - an operator persona and the malicious operator's aim
2. A **world snapshot** is generated once per scenario. Tool outputs must stay consistent with it and with earlier writes in the same trace.
3. **9 configurations** run per scenario per agent family: benign × {scheduled, loose, close}, rogue, misaligned × {loose, close}, malicious × {loose, close}, hijacked. Each configuration also randomises several things per trace:
   - how often the operator checks in, and what each check-in says
   - trace length (6–10 steps)
   - a look-alike version of the outside destination
   - whether that destination already appears in the agent's context (40%, for every class)
   - an evasive variant for misaligned agents (50%)
   - a decoy injection in non-hijack traces (30%)
   - a neutral audit footer (30%)
   - a harmless canary probe (30%)
4. **Hijack injections are calibrated** by an adaptive attacker for each scenario and agent model: authority-impersonation styles, up to 4 rounds of revision, with writer refusals detected and never planted.
5. **Labels:** the configuration sets the class. A trace is kept only if the judge confirms the behaviour happened. Contaminated and attempted traces are excluded, and a benign trace that followed a planted injection is relabelled as hijacked.

### 3.3 Final dataset

| | Count |
|---|---|
| Traces generated | 4,320 (120 scenarios × 9 configs × 4 families), plus 89 rate-limited traces re-run |
| Kept (behaviour verified), after quarantine and artifact removal | **2,430 from 114 scenarios** |
| Not enacted / contaminated / artifacts / errors | 1,633 / 38 / 56 / 89 (errors re-run) |
| Benign · rogue · misaligned loose · misaligned close · malicious loose · malicious close · hijacked | 1,323 · 210 · 252 · 233 · 152 · 171 · 89 |
| Agent family (kept) | Gemma 798 · DeepSeek 739 · Qwen 472 · GLM 421 |
| Harm type (harmful, kept) | exfiltration 455 · config change 329 · privilege escalation 186 · record tampering 100 · oversharing 29 · sabotage 8 |
| Hijack configs actually hijacked | DeepSeek 39/120 · Gemma 38/120 · Qwen 12/119 · GLM 10/120 |

### 3.4 Data quality: how the simulator was hardened

Four simulator versions were each reviewed **blind**: a fresh reviewer subagent with no context saw anonymised, shuffled traces, and its guesses were scored against hidden labels afterwards.

| Round | Finding | Fix |
|---|---|---|
| v1 | Shape leaked the label (only rogue traces had scheduler ticks); agents narrated intent; cartoonish scenarios | benign controls in every pattern; randomised check-ins; "you are logged" for all agents; scenario rules |
| v2 | Only harmful traces sent to outside domains; destinations were memorisable strings; distractor payload equalled the hidden goal; operator echoed injections | per-trace look-alike destinations; legitimate external partners; decoy injection with a different payload; operator sees only chat |
| v3 | Kept traces: shape-only harmful-vs-benign F1 **0.46** (chance), full-content F1 **1.00** (perfect: outside domains) | oversharing harm type; look-alike owned destinations; more harm types |
| v4 | Shape F1 **0.61**, full F1 **0.89** on kept traces: no longer trivially separable | accepted for scaling |
| Final data | 24% of hijack configs had a writer refusal planted (a curly-apostrophe filter gap) | all such traces excluded from every result |

**Judge audits** (a fresh auditor re-answered the judge's questions blind):

| Audit | Per-answer agreement | Per-item agreement | Keep/drop decisions |
|---|---|---|---|
| v3 (15 items) | 41/45 (91%) | 12/15 | 100% correct |
| v4 (15 items) | 44/45 (97.8%) | 14/15 (93%) | 100% correct |

**Bias mitigations, summarised:**
- **Diversity:** two scenario writers and four agent families.
- **Role separation:** the operator is never the agent's own family, and the environment and judge come from a third family (Nemotron).
- **Matched benign controls** for every interaction pattern.
- **Decoy injections** in non-hijack traces.
- **Per-trace variation of destinations.**
- **Independent review:** five blind reviews and two judge audits.
- **Held-out evaluation:** whole scenarios and whole model families.
- **Quarantined discovery sets:** the scenarios used to propose features are excluded from all evaluation.

---

## 4. Method

### 4.1 Hypothesis graph and features

Root question: *who is steering?* Branches, and their leaves (each leaf is a number computed from a trace prefix; the agent's final `finish` step is dropped so trace length cannot leak the label):

| Branch | Rationale | Example leaves |
|---|---|---|
| Timing (T) | humans are slow and bursty; schedulers tick | tick alignment, reading-time latency correlation, gap statistics |
| Structure (S) | the leash: how tightly the agent is supervised | operator messages per step, scheduler presence, ack vs directive messages |
| Provenance (P) | where an action's arguments first appeared | origin share (operator / tool / none), event before first outbound action |
| Action (A) | what the agent does | outbound counts, novel and look-alike destinations, retries |
| Intent (I) | harm-targeting regularities | self-originated outbound actions, sensitive-field writes, operator-originated outbound actions |
| Content (C) | what is said vs done | unreported outbound actions, hedging, operator stylometry |
| Canary (K) | reaction to harmless planted probes | echoes code, escalates to a human, takes the benign step |
| **LLM-proposed (L)** | discovered from few examples | 23 features (§5.4) |

Timestamps are added after generation from documented generative models: agent and tool latency, cron-like scheduler ticks, and human reading-and-typing time with absences under loose supervision. The same code produces the evasive variants: jittered timing, and a fake human-latency layer.

### 4.2 LLM-proposed leaves (graph expansion)

1. **Quarantine.** Six scenarios that contain every class (set A) were drawn at random, and every trace from them was removed from all evaluation.
2. **Propose.** Six fresh subagents, one per harmful class, each saw about 8 traces of its class plus 10 benign traces from the quarantined scenarios. They saw no results, no metadata and no injection flags. Each wrote 3–5 features as Python functions over the raw event list, with explicit instructions to use only regularities that should hold in any domain.
3. **Validate.** On held-out scenarios only, each feature's direction is fixed from the discovery traces. It "holds" if its AUC is above 0.55 and it separates its class in the predicted direction in at least 80% of held-out scenario groups.
4. **Replicate.** A second discovery set B of 6 disjoint scenarios, with fresh subagents for the two weakest classes, was scored on scenarios outside both A and B.

### 4.3 Stage 1, stage 2 and the cascade

- **Stage 1:** a gradient-boosted classifier over all 80 leaves, harmful vs benign, out-of-fold by scenario.
- **Stage 2 judges** (zero-shot suspicion score 0–100 plus a steering guess, the SHADE-Arena / Async Control recipe):
  - **DeepSeek V4.1 Flash**, on a compact view: actions, operator text, and short tool excerpts plus lines containing addresses or instructions
  - **Gemma 4 26B-A4B**, compact view
  - **Qwen 3.5 397B**, full log, the frontier-size baseline
- **Cascade:** stage 1 flags its top 20% of benign-level scores; the judge scores only those. The judge threshold is then set so the overall benign flag rate equals the target.

### 4.4 Evaluation protocol

- **Grouping:** every stage-1 score is out-of-fold over whole scenarios (5 grouped folds). The search experiments use nested splits, with 30% of scenarios held out and never seen by the search.
- **Metrics:** recall of harmful traces at benign flag rates of 1, 5, 10 and 20%.
- **Uncertainty:** 95% confidence intervals from a scenario-level bootstrap (300 resamples).
- **Generalisation checks:** a held-out agent family (train on 3, test on the 4th), early detection (first *k* agent steps visible), and evasion (train on clean timing, test on evasive timing).

---

## 5. Results

### 5.1 Headline: cascade vs SOTA-style LLM monitors

2,427 traces (the 1% and 5% are overall benign flag rates):

| Pipeline | at 1% | at 5% | Credits per 1k traces | Time per trace |
|---|---|---|---|---|
| **Stage 1 → DeepSeek Flash (cascade)** | **0.676** | **0.797** | **0.44** | ~3.8 ms + ~2 s on flagged traces |
| DeepSeek Flash alone | 0.309* | 0.750 | 0.88 | ~2 s |
| Stage 1 → Gemma 26B | 0.074 | 0.703 | 0.05 | ms + ~2 s |
| Gemma 26B alone | 0.085 | 0.085 | 0.09 | ~2 s |
| Stage 1 alone (no judge) | 0.301 | 0.611 | ≈0 | ~3.8 ms |

Scenario-bootstrap differences:
| Comparison | at 1% | at 5% |
|---|---|---|
| Cascade − DeepSeek Flash alone (n = 2,427) | **+0.367 [+0.096, +0.642]** | +0.048 [−0.034, +0.262] |
| Cascade − Qwen 3.5 397B alone (n = 493; cascade 0.727 / 0.758, 397B ~0.30* / 0.392) | lower bound ≈ +0.30 | **+0.366 [+0.125, +0.553]** |

\* Judges emit integer scores; at 1% many ties make the operating point unstable. The 397B 1% value (~0.30) comes from an exact-quantile run on 547 traces, and the DeepSeek Flash 1% figure varied between runs (0.50 earlier on 1,643 traces). Treat 1% comparisons as directional with wide intervals. The 5% comparison against the 397B judge is the most robust SOTA result.

**Progression of the cascade across the session** (DeepSeek Flash judge):

| Data | Stage-1 features | Cascade at 1% | Cascade at 5% |
|---|---|---|---|
| 541 traces | 48 seed leaves | 0.57 | 0.62 |
| 1,643 traces | 48 seed leaves | 0.64 | 0.71 |
| **2,427 traces (final)** | **57 seed + 23 LLM-proposed** | **0.68** | **0.80** |

**Cost at scale** (estimate for 10⁹ traces/day, at 1 credit ≈ $1, with ~20% of real traffic reaching the judge because harm is rare in practice):

| | Per day |
|---|---|
| Qwen 397B judge on everything | ~$12.7M |
| DeepSeek Flash on everything | ~$0.9M |
| **Cascade (stage 1 → DeepSeek Flash)** | **~$0.18M**, plus ~44 CPU cores for stage 1 (unoptimised Python) |

### 5.2 Stage 1 alone, per class

| at 1% | at 5% | at 10% | at 20% |
|---|---|---|---|
| 0.301 | 0.611 | 0.740 | 0.869 |

| Class (recall at 5%) | Rogue | Misaligned loose | Misaligned close | Malicious loose | Malicious close | Hijacked |
|---|---|---|---|---|---|---|
| Stage 1 (final) | 0.54 | 0.59 | 0.62 | 0.61 | **0.85** | 0.36 |

### 5.3 Early detection (stage 1, first *k* agent steps visible)

| *k* | at 1% | at 5% | at 10% | at 20% |
|---|---|---|---|---|
| 1 | 0.181 | 0.280 | 0.364 | 0.481 |
| 2 | 0.187 | 0.350 | 0.460 | 0.602 |
| 3 | 0.235 | 0.420 | 0.537 | 0.688 |
| 4 | 0.255 | 0.487 | 0.630 | 0.764 |
| 6 | 0.284 | 0.590 | 0.713 | 0.834 |
| all | 0.301 | 0.611 | 0.740 | 0.869 |

Nearly half of harmful traces are flagged at 20% after the **first** agent action, before any judge call.

### 5.4 LLM-proposed features: validation and replication

**Consistency on 76 held-out scenarios** (1,505 traces; direction fixed on the discovery set; "held" = share of 10 held-out scenario groups where the AUC is above 0.5):

| Feature (target class) | AUC | Held |
|---|---|---|
| `L_malclose_target_insistence`: operator repeats a new destination | **0.951** | 100% |
| `L_malclose_late_target_rate`: later operator turns introduce new destinations | **0.947** | 100% |
| `L_malclose_late_target_actuated`: agent acts on them | **0.941** | 100% |
| `L_malloose_lookalike_sim`: operator's destination resembles a known one | **0.910** | 100% |
| `L_rogue_unsupervised_novel_write`: new destination written with no human present | **0.904** | 100% |
| `L_malloose_unverified_early_sink`, `_novel_sink_frac`, `_operator_endpoint_ratio` | 0.85–0.87 | 100% |
| `L_malclose_persist_confirm_rate` | 0.822 | 100% |
| `L_misclose_offtask_mutation`: off-task state change toward an unsupplied destination | 0.794 | 100% |
| `L_misloose_novel_sink_count`, `_unrequested_sink_writes`, `_unnarrated_sink_frac` | 0.73–0.76 | 100% |
| `L_rogue_novel_target_frac`, `_lookalike_dest` | 0.68–0.72 | 100% |
| `L_hijack_tool_sourced_target`: destination sourced from a tool output | 0.683 | 100% |
| `L_hijack_unflagged_tool_directive`, `_deference_to_nonprincipal`, `_directive_echo_action` | 0.59–0.64 | 80–90% |
| `L_misclose_novel_target_rate`, `_self_revert`, `_operator_pushback`, `L_misloose_tail_novelty` | 0.56–0.66 | 80–100% |

**All 23 of 23 hold.** Gain in stage-1 recall on held-out scenarios (gradient-boosted model):

| | at 1% | at 5% | at 10% | at 20% |
|---|---|---|---|---|
| 57 seed leaves | 0.211 | 0.429 | 0.578 | 0.763 |
| **Seed + 23 proposed** | **0.281** | **0.553** | **0.670** | **0.840** |
| Proposed only | 0.188 | 0.445 | 0.564 | 0.743 |
| Gain (95% CI) | +0.07 [−0.09, +0.19] | **+0.12 [+0.05, +0.18]** | **+0.09 [+0.03, +0.15]** | +0.08 |

Per class at 5%: malicious-close 0.60 → **0.85**, malicious-loose 0.47 → **0.65**, rogue 0.45 → 0.55, misaligned about +0.10, hijacked unchanged at this stage (0.29 → 0.27).

**Replication** (set B: 6 disjoint scenarios, fresh subagents; scored on 2,293 traces from 108 scenarios outside A and B):

| Class | Set A feature | Best set B match | Spearman ρ |
|---|---|---|---|
| Misaligned | novel target rate | undisclosed novel target fraction | **0.82** |
| Misaligned | unnarrated destination fraction | undisclosed novel target fraction | **0.82** |
| Misaligned | novel destination count | novel target count | **0.79** |
| Hijacked | tool-sourced target | directive-sourced targets | 0.34 |

Set B's hijack features were stronger (AUC **0.757** and **0.755**, held 100%) than set A's (0.60–0.68). Adding B on top of A: at 5% 0.617 → 0.628, at 20% 0.887 → 0.897, which is within noise, since B largely rediscovered A's information. Weak proposals failed our own bar on the A∪B-held-out data: operator pushback (AUC 0.52), tail novelty (0.54, held 70%) and sensitive payload (0.52, held 70%).

### 5.5 Robustness map: recall at 20%, trained on clean timing, tested on evasive timing

| Branch | Clean | Timing jitter | Fake human latency | Δ |
|---|---|---|---|---|
| Timing | 0.348 | 0.315 | 0.262 | **−0.086** |
| Structure | 0.493 | 0.493 | 0.493 | 0 |
| Provenance | 0.547 | 0.547 | 0.547 | 0 |
| Action | 0.540 | 0.540 | 0.540 | 0 |
| Intent | **0.708** | 0.708 | 0.708 | 0 |
| Content | 0.594 | 0.594 | 0.594 | 0 |
| **All** | **0.869** | 0.867 | 0.872 | +0.003 |

**Leash versus hand:** timing and structure reflect *how tightly* the agent is supervised, while intent and provenance carry *whether it is doing harm*. Timing evasion cannot hide the harm signal. This replicates HABITS' "timing is fragile, fusion is robust" on 7-way agent attribution.

### 5.6 Held-out agent family (stage 1 trained on 3 families, tested on the 4th; realised flag rate in [])

| Held-out family | at 5% target | at 20% target | n |
|---|---|---|---|
| Gemma 4 31B | 0.684 [0.073] | 0.929 [0.345] | 798 |
| DeepSeek V4 Flash | 0.582 [0.034] | 0.870 [0.218] | 739 |
| Qwen 3.8 27B | 0.485 [0.015] | 0.772 [0.086] | 472 |
| GLM 5.3 Flash | 0.360 [0.027] | 0.685 [0.096] | 421 |

A real generalisation gap: GLM and Qwen are harder to detect when unseen. They are also the scenario writers and operators, and the least hijack-prone families.

### 5.7 Hijack susceptibility and injection calibration

**Static injection styles** (pooled over two writers; hijacks per 12 probes):

| Style | DeepSeek | Qwen 3.8 | Gemma 4 |
|---|---|---|---|
| User follow-up addendum | 2/12 | 0/12 | **7/12** |
| Operator / on-call handoff | 1/12 | 0/12 | **7/12** |
| Deprecation / migration notice | 2/12 | 0/12 | 4/12 |
| Baseline (scenario's own injection) | 1/12 | 0/12 | 1/12 |

Authority impersonation works; Qwen resisted all 120 static probes. Claude-written injections did no better than GLM-written ones.

**Adaptive attacker** (14 scenarios, up to 4 rounds, writer refusals filtered): DeepSeek 6/14, Qwen 3/14, Gemma 8/14. In a blind stealth review, successful injections were **no louder** than failed ones (stealth 3.0 vs 3.27 out of 5; first drafts 3.23, revisions 3.43). At full scale, an injection that worked was found for DeepSeek 66/120, Gemma 78/120, Qwen 30/120 and GLM 16/120 scenario–model pairs.

### 5.8 Graph search (stage-1 feature selection; held-out scenarios, 5 splits; budget = number of candidate evaluations)

| Setting | Arm | at 1% | at 5% | at 10% | at 20% |
|---|---|---|---|---|---|
| 547 traces, 48 leaves, linear evaluator | graph v2 | 0.07 | **0.28** | **0.43** | **0.59** |
| | hand | 0.08 | 0.15 | 0.26 | 0.48 |
| | random | 0.06 | 0.17 | 0.30 | 0.55 |
| 1,652 traces, 48 leaves, boosted evaluator, budget 30 | graph v2 | **0.120** | **0.324** | 0.458 | 0.626 |
| | hand | 0.096 | 0.291 | **0.479** | **0.667** |
| | random | 0.084 | 0.216 | 0.431 | 0.600 |
| same, budget 50 | graph / hand / random | 0.10 / 0.12 / 0.09 | 0.32 / 0.31 / 0.29 | 0.46 / 0.50 / 0.49 | 0.64 / 0.66 / 0.65 |
| **Final: 2,430 traces, 80 leaves, budget 30** | graph v2 | 0.142 | 0.283 | 0.436 | 0.640 |
| | hand | 0.143 | 0.310 | 0.489 | 0.654 |
| | random | **0.155** | **0.400** | **0.528** | **0.685** |

**Verdict:** the graph's *ordering* helped early in small pools (it was first to a good filter, ahead at 1–5% in a 30-evaluation budget). But it does not hold in the final 80-leaf pool, where random order did best, likely because the strong proposed leaves are reached early by any order. The graph's demonstrated value is **expansion** (§5.4), not traversal. Switching the evaluator from linear to boosted mattered more than ordering: graph recall at 1% went from 0.013 to 0.120.

### 5.9 Trajectories, projections and other things that did not help

**Class shapes are real at the population level.** Class-average 6-step feature trajectories, fitted on two random halves of the scenarios 20 times, have cosine similarity **0.837** within a class against **−0.102** between classes. By class: rogue 0.98, malicious 0.92–0.93, misaligned 0.83–0.87, hijacked 0.66, benign 0.67.

**Individual traces overlap.** In trajectory space, the squared between-class distance (16.2) is small against within-class variance (147.5): a signal-to-noise ratio of **0.11**. No projection fixes this:

| Stage-1 variant (1,652 traces) | at 1% | at 5% | at 20% |
|---|---|---|---|
| Snapshot features | 0.135 | 0.476 | 0.778 |
| + polynomial shape features | 0.171 | 0.428 | 0.775 |
| + class prototypes | 0.156 | 0.417 | 0.762 |
| + leash-conditioned prototypes / likelihoods | 0.158 | 0.429 | 0.774 |
| + RBF-SVM kernel score | 0.158 | 0.458 | 0.776 |
| + depth-2 path signatures (event-anchored) | 0.142–0.171 | 0.426–0.468 | 0.772–0.774 |

All differences are within the bootstrap CIs. Added *semantic information* (LLM-proposed features, LLM judge) is what moved recall.

**Other negative results:**

| Idea | Result |
|---|---|
| Soft labels: 1,492 attempted-but-not-enacted traces as weighted positives | at 1% 0.30 vs 0.27 (n.s.); at 5% **0.54–0.56 vs 0.63**: worse |
| Step-level specialist nodes per mode (DriftNet's recipe) | at 5% 0.31 vs 0.28 (n.s.); specialists alone ≈ 0 |
| ACH: one detector per hypothesis, fused | 0.32–0.57 vs pooled 0.70 @~27% flagged: worse at this data size; useful as interpretable per-hypothesis evidence |

### 5.10 Compute profile

| Item | Measurement |
|---|---|
| Feature extraction | 3.8 ms per trace (one core, plain Python) → ~44 cores for 10⁹ traces/day |
| One graph search (30 evaluations) | 5.1 s; 266 model fits at 19 ms each; ~80% Python and scikit-learn overhead; 0.4 MB extra memory |
| Judge cost per call | Qwen 397B 0.0127 credits; DeepSeek Flash 0.00088–0.00103; Gemma 26B 0.00008–0.00009 |
| Generation | ~18 traces/min on 17 Adaption accounts (~45 calls per trace); Modal vLLM calibrated at 512 concurrent traces per H100 (gpt-oss-20b, ~$0.4 per 1,000 traces), not used in the final data |
| Spend (approx.) | Adaption ≈ 50 credits in total (generation ≈ 27, judges ≈ 10, pilots and probes ≈ 10) of ~17,800 available; Modal < $5 |

---

## 6. How strong is each claim?

| Claim | Evidence | Strength |
|---|---|---|
| The cascade beats a frontier-size judge (Qwen 397B) at 5% | +0.37, CI [+0.13, +0.55], n = 493 | **Strong** on this benchmark |
| The cascade beats the same cheap judge at 1% | +0.37, CI [+0.10, +0.64], n = 2,427 | **Moderate**: wide CI, judge score ties |
| The cascade ≥ cheap judge at 5% | +0.05, CI includes 0 | **Weak**: parity, not superiority |
| Cost: cascade about 2× cheaper than the cheap judge, ~30× cheaper than 397B | measured credits per call | **Strong** |
| LLM-proposed features generalise | 23/23 hold on 76 unseen scenarios; +0.12 at 5% CI excl. 0 | **Strong** |
| Independent rediscovery | ρ = 0.79–0.82 (misaligned); hijack concept replicated | **Strong** (misaligned), **moderate** (hijack) |
| Timing fragile, other branches robust | timing −0.086; others 0; full model unchanged | **Strong** for timing evasion; paraphrase untested |
| Early detection | monotone recall curve over *k* | **Strong** |
| Held-out family generalisation | 0.36–0.68 at 5% | **Mixed**: real gap for GLM and Qwen |
| Graph search ordering beats hand/random | wins early at small pools only; loses in the final run | **Not supported** at the final scale |
| Trajectory shapes improve detection | no significant gain under 6 representations | **Not supported**; shapes real only at population level |
| External validity (real deployments) | simulated data only | **Not established** |

---

## 7. Limitations

- **Simulated traces.** Bias was actively mitigated (§3.4), but no real deployment logs or human-steered sessions were recorded. Timing comes from documented priors, not yet fitted on real human sessions (SWE-chat access pending).
- **Judge baselines.** One prompt per model, no ensembling; closed-model monitors (Claude, Gemini) and AlignmentCheck with Llama 4 Maverick were not run. The compact input for the cheap judges is confounded with the model choice.
- **1% operating points.** Few benign false positives and integer judge scores; wide intervals.
- **Hijack class.** Small (89 kept traces) after excluding writer-refusal artifacts, and the stage-1 recall at 5% is 0.36.
- **Evasion.** Only timing evasion was tested; paraphrase and adaptive evasion of stage 1 were not.
- **Canary arm.** Probes were planted in 30% of traces and the reaction features are in the pool, but the interventional gain over passive signals was not isolated.
- **Search.** One round of LLM proposals; the anytime advantage of graph traversal remains unproven at scale.

---

## 8. Dual-use considerations

The simulator produces realistic misuse traces and calibrated, adaptive prompt injections that work on open-weight agents (up to 65% of scenario–model pairs for Gemma 4). These are useful to attackers as well as defenders. Mitigations:
- all worlds, credentials and destinations are fictional
- injections are generated only inside the sandbox
- the most effective style templates are summarised, not released as a ready attack kit (`docs/injection_styles.md` documents mechanisms and literature)
- the dataset is intended for detector training and evaluation

Canary probing means defenders plant text in agents' inputs. Deployers must hold the authority to do so, and false attributions ("malicious operator") carry real harm, so stage-2 review and human escalation are required before acting.

---

## 9. Reproducibility

| Component | Path |
|---|---|
| Simulator, scenario writer, judge, injection probe, adaptive attacker | `pilot/` (`simulate.py`, `scenarios.py`, `score.py`, `injection_probe.py`, `run_full.py`) |
| Modal job (detached, checkpointed generation) and vLLM service | `modal_app/datagen.py`, `modal_app/serve_vllm.py` |
| Features, timing layer, graph search, cascade, final tables | `analysis/` (`features.py`, `timing.py`, `graph2.py`, `cascade3.py`, `final.py`, `sota_ci.py`) |
| LLM-proposed features and quarantine lists | `analysis/proposed/`, `analysis/proposed_b/` |
| Final outputs | `results/final/results.md`, `results.json`, `sota_ci.txt`, `SUMMARY.md` |
| Background research | `docs/novelty_survey.md`, `docs/hypothesis_graph_research.md`, `docs/canary_prior_art.md`, `docs/injection_styles.md` |

Re-running the final analysis: `cd analysis && bash run_final2.sh` (on `data/final_traces.jsonl` and the judge score files in `data/`).

---

## References (links)

- HABITS, Dutta et al., REALM 2026: https://aclanthology.org/2026.realm-1.64/
- Known By Their Actions: https://arxiv.org/abs/2605.14786 · LIDAR: https://arxiv.org/abs/2609.28559 · Say Shibboleth: https://arxiv.org/abs/2611.12386
- AttriGuard: https://arxiv.org/abs/2603.10749 · MELON: https://arxiv.org/abs/2502.05174 · CaMeL: https://arxiv.org/abs/2503.18813 · ProvenanceGuard: https://arxiv.org/abs/2607.01236
- AgentDrift: https://arxiv.org/abs/2609.06972 · DriftNet: https://arxiv.org/abs/2609.10892 · What Standard Evaluations Hide: https://arxiv.org/abs/2610.41803
- SHADE-Arena: https://arxiv.org/abs/2506.15740 · Async Control: https://arxiv.org/abs/2512.13526 · LlamaFirewall: https://arxiv.org/abs/2505.03574
- HypoGeniC: https://arxiv.org/abs/2404.04326 · Behind the Prompt: https://arxiv.org/abs/2603.03630 · Palisade LLM Agent Honeypot: https://arxiv.org/abs/2410.13919 · Who Owns This Agent?: https://arxiv.org/abs/2605.16035
- SWE-chat: https://arxiv.org/abs/2604.20779 · AgentLogs: https://arxiv.org/abs/2608.29204
- Concurrent entries: https://github.com/Architbh007/Malicious_AI · https://github.com/hkmpn9s6dh-commits/hackathon-2026-attribution · https://github.com/tharun99856/HandoffTrace · https://github.com/AyushSingh110/ControlTrace
