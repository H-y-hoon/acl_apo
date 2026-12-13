# Multi-agent APO, LLM-judge-driven APO for open-ended generation, multi-objective/guardrail-constrained APO, judge panels, and industrial prompt optimizers

Scope note (researcher): notes collected 2026-10-20 via web search/fetch. Each item says which source was actually opened. Items marked **[prior knowledge, not re-fetched]** come from my training knowledge (cutoff June 2026) and were not re-opened in this session. Verify those before citing them in a final report. "Abstract-level" means only the arXiv abstract page or an equivalent was read. Recent 2026 preprints, most of them unreviewed, have only been checked at that level.

Mapping target (collaborator POC): Evaluator (LLM judge with score + 5 rubric criteria; EvalOps panel with 3 rounds) → Critic (root cause + action policy, triggered when score < 95) → Solution Generation (K candidates, select 1) → repeat. Security/guardrail text must be preserved. A latency variant replaces the rubric with about 10 compactness rules. The claim to be judged is "critic beats OPRO".

## Q1. Multi-agent APO architectures and how their roles map to Evaluator / Critic (root cause + action policy) / Optimizer

### Takeaway
Splitting the loop into an evaluator, a critic or diagnoser that explains why outputs fail and how to fix them, and a generator that proposes several candidates for selection is a heavily occupied design space in 2023–2026. It covers ProTeGi's "textual gradients", CriSPO's critique→suggestion→optimizer, PromptWizard's critique→synthesize, MARS's Teacher/Critic/Student, MA-SAPO's score-diagnosis agents, SAPO's Critic Agent, and GEPA's reflection. Several of these report beating OPRO. The role decomposition alone is therefore not novel. Novelty would have to come from something narrower, such as a specific root-cause → action-policy representation shown to matter under equal-cost ablations.

### Cited Findings
**MARS (AAAI-26, peer-reviewed).** Proceedings of AAAI Vol. 40 No. 19, pp. 16307–16315, DOI 10.1609/aaai.v40i19.38668, published 2026-03-14 — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/38668); arXiv 2503.16874 v2 revised 12 Nov 2025 — [arXiv HTML v2](https://arxiv.org/html/2503.16874v2).
- **Five agents; optimization modeled as a POMDP.**
  - **Planner:** splits the optimization goal into ordered sub-goals, using the task goal, one training example and the initial prompt.
  - **Teacher:** writes Socratic questions for the current sub-goal.
  - **Critic:** judges the Teacher's question, returning True/False plus a suggestion when False, and can make the Teacher revise. It critiques the *teacher's question*, not the task outputs.
  - **Student:** writes the new candidate prompt from the question and the critique.
  - **Target:** runs the prompt on the downstream task and returns the score as the reward.
  - Source: [arXiv HTML v2](https://arxiv.org/html/2503.16874v2).
- **No explicit root-cause analysis step.** The paper has none; the nearest mechanism is the Teacher–Critic–Student dialogue — [arXiv HTML v2](https://arxiv.org/html/2503.16874v2).
- **Benchmarks are all closed-answer accuracy tasks. There is no open-ended generation or LLM-judge objective.**
  - General: 12 tasks (6 BBH, 6 MMLU).
  - Domain: 5 datasets (3 C-Eval subjects, GSM8K, LSAT-AR).
  - Training data: one example per task.
  - Backbone: DeepSeek-V2.5-1210 at temperature 0.6, with at most 10 iterations.
  - Baselines: original prompt, zero-shot/few-shot CoT, APE, ProTeGi, OPRO, PE2.
  - Source: [arXiv HTML v2](https://arxiv.org/html/2503.16874v2).
- **Results.**
  - General tasks: MARS averages 85.11 vs 79.07 for OPRO, the best baseline there (+6.04).
  - Domain tasks: 75.81 vs 69.39 for PE2 (+6.42).
  - With a GPT-4o base: 76.58 vs 73.08 for PE2. The text says +2.3%, which does not match the table.
  - Ablation on the BBH subset (full model 79.59): without the Socratic module 68.28, without the Planner 72.82, without the Critic 76.04.
  - Efficiency: claimed through a token-budget figure, with no numeric cost table.
  - Source: [arXiv HTML v2](https://arxiv.org/html/2503.16874v2).

**CriSPO (AAAI-2025, peer-reviewed; Amazon authors).** Arguably the closest prior art to "critic gives better optimization than OPRO" on summarization; detailed under Q2 — [arXiv abs](https://arxiv.org/abs/2410.02748).
- A critique–suggestion module discovers aspects, critiques outputs on each aspect against references, and writes a matching suggestion.
- Suggestions are decoupled from prompt generation and passed to a "receptive optimizer" — [arXiv abs](https://arxiv.org/abs/2410.02748).

**MA-SAPO (arXiv 2510.16635, preprint v3 27 Sep 2026; first author list includes Korean authors).**
- Training phase: multiple agents "interpret scores, diagnose weaknesses, and produce revision directives". These are stored as reusable reasoning assets.
- Test time: an analyzer agent retrieves those assets and a refiner agent applies "evidence-based edits".
- Evaluated on HelpSteer1/2, i.e. open-ended responses with multi-attribute scores. Reports gains over single-pass prompting, RAG and earlier multi-agent methods. Numbers were not on the abstract page.
- Source: [arXiv abs](https://arxiv.org/abs/2510.16635). Abstract-level only.
- Mapping: "score diagnosis → revision directive" is functionally close to "root cause → action policy".

**SAPO, Secure Automated Prompt Optimization via Multi-Agent Collaboration (alphaXiv page, "Submitted 19 May 2026", no arXiv ID found; DoorDash/Microsoft/Amazon logos).**
- **Agents** (an orchestrator coordinates all four):
  - Prompt Generation Agent.
  - Security Check Agent: HarmBench-based, score in [0,1].
  - Performance Evaluation Agent: LLM judge against a validation set, score in [0,1].
  - Critic Agent: rebalances the performance/security weights and writes instructions for the generator.
- **Setup:** 3 candidates per iteration, up to 5 iterations.
- **Results:** 93.0% aggregate accuracy vs 90.4% for InstructZero, with security 100% on all tasks. SAPO used 9,366 API calls vs 1,398 for InstructZero.
- Source: [alphaXiv](https://www.alphaxiv.org/abs/sapo). Venue unverified; the BibTeX entry is @misc.
- Mapping: structurally almost identical to Evaluator + Critic + Generator with guardrail preservation.

**MAPGD (arXiv 2509.11361).** Several specialized agents each produce textual "gradients" (prompt edits). Conflicting directions are clustered (HCGC) and agents are reweighted by validation performance (CAAW), with beam expansion and bandit selection — [arXiv abs](https://arxiv.org/abs/2509.11361), [GitHub](https://github.com/kawhiiiileo/MAPGD). Search-snippet level.

**MAPRO (arXiv 2510.07475, 8 Oct 2025, venue not stated).** Optimizes the prompts *of agents inside a multi-agent system*, framed as MAP inference with language-guided max-product belief propagation and topology-aware blame-based refinement. No critic role is named on the abstract page — [arXiv abs](https://arxiv.org/abs/2510.07475). This is a different problem from the POC, which optimizes a single task prompt.

**AMPO (arXiv 2410.08696).** Not multi-agent despite the name: a single optimizer that builds multi-branched prompts from failure cases — [arXiv abs](https://arxiv.org/abs/2410.08696). Search-snippet level. No paper titled exactly "MAPO" or "MAPS" for prompt optimization was found in these searches.

**PromptWizard (Microsoft Research).**
- A critique-and-synthesize loop: the best mutated prompt is critiqued for what worked and what failed, and the critique guides edits. Instructions and few-shot examples are optimized jointly. Reported over 45 tasks — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/promptwizard-task-aware-agent-driven-prompt-optimization-framework/), [MSR blog](https://www.microsoft.com/en-us/research/blog/promptwizard-the-future-of-prompt-optimization-through-feedback-driven-self-evolving-prompts/).
- Mechanism details were taken from a secondary review — [Moonlight review](https://themoonlight.io/review/promptwizard-task-aware-prompt-optimization-framework).

**GEPA (ICLR 2026 oral).**
- Samples trajectories, reflects on them in natural language to diagnose problems, proposes and tests prompt updates, and keeps a Pareto frontier across instances.
- ICLR abstract: beats GRPO by 6pp on average (up to 19pp) with up to 35x fewer rollouts, and beats MIPROv2 by more than 10pp. Other summaries say 4 tasks and "10%/20%", so check the final PDF.
- Integrated as `dspy.GEPA`.
- Sources: [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html), [arXiv 2507.19457](https://arxiv.org/abs/2507.19457).

**Earlier feedback-driven optimizers [prior knowledge, not re-fetched]:**
- ProTeGi / "Automatic Prompt Optimization with 'Gradient Descent' and Beam Search" (Pryzant et al., EMNLP 2023, arXiv 2305.03495). An LLM writes natural-language "gradients" describing why minibatch errors occurred, then edits the prompt and searches with beam/bandit selection. This is essentially error diagnosis → edit → K candidates → select.
- OPRO (Yang et al., ICLR 2024, arXiv 2309.03409). The meta-prompt holds a score-sorted trajectory of past prompts. There is no explicit error diagnosis, which is why critic-style methods use it as a natural baseline.
- PromptAgent (Wang et al., ICLR 2024, arXiv 2310.16427). MCTS over prompts, using error feedback ("expert-level" insights).
- PE2 (Ye et al., Findings ACL 2024, arXiv 2311.05661). A meta-prompt with step-by-step reasoning about failures.
- TextGrad (Yuksekgonul et al., arXiv 2406.07496; reportedly published in Nature 2025). Backprop-style textual feedback through computation graphs.
- DSPy/MIPROv2 (arXiv 2310.03714, 2406.11695). Program-level instruction and demo optimization.
- Trace (NeurIPS 2024, arXiv 2406.16218), ADAS (arXiv 2408.08435) and AFlow (arXiv 2410.10762, ICLR 2025). Optimize whole agent workflows or code rather than a single prompt.

### Inferences
- The POC's "RCA critic" is functionally a ProTeGi-style textual gradient (why it failed) plus an explicit edit plan (action policy). This is very close to CriSPO's critique + suggestion decoupled from the optimizer, and to MA-SAPO's "diagnose weaknesses → revision directives". SAPO adds a dedicated evaluator agent, a critic that writes generator instructions, and security constraints, which is close to the POC structure.
- K candidates plus selection matches ProTeGi/PromptWizard/GEPA beam or Pareto selection.
- Any "critic > OPRO" claim already has published precedent: CriSPO (AAAI-25) on summarization and QA, and MARS (AAAI-26) on accuracy tasks.
- A defensible novelty claim would need at least one of the following:
  - equal-cost comparisons (calls, tokens) against ProTeGi/CriSPO/GEPA, not just OPRO;
  - an ablation that isolates the root-cause/action-policy *representation* from simply having more feedback text;
  - evidence on the industrial setting: Korean call summaries, multi-task, guardrail preservation, latency.
- The critic in MARS critiques the *teacher's questions*, not task outputs. It is therefore not the same role as the POC's critic, though both are called "critic".

### Gaps
- No paper titled "MAPS" or "MAPO" for APO was found; MAPRO and MAPGD were the closest matches. The MAPGD and MAPRO numeric results were not read.
- PromptWizard's exact baselines and results vs OPRO were not verified from the paper PDF.
- ProTeGi, OPRO, PromptAgent, PE2, TextGrad, DSPy, Trace, ADAS and AFlow details are from prior knowledge, not re-fetched.
- SAPO has no arXiv ID and its venue is unconfirmed.

## Q2. APO for summarization / open-ended generation with LLM-judge or rubric rewards; reward hacking / overfitting to the judge

### Takeaway
CriSPO is the key published precedent: critique–suggestion APO for summarization, beating OPRO by about 3–4 ROUGE. It optimizes against reference-based metrics, not an LLM-judge rubric. APO driven purely by an LLM-judge rubric score is common in practice (Arize, OpenAI graders, SAPO's LLM-judge evaluator, MA-SAPO on HelpSteer), but peer-reviewed controlled studies of APO *for summarization against a rubric judge* were not found. The 2025–2026 literature shows reference-free LLM judges can be exploited by optimization, and that judge ensembles do not fully fix this. A held-out ground-truth check and judge de-anchoring help.

### Cited Findings
**CriSPO (AAAI-2025): setup.**
- Authors: Han He, Qianchu Liu, Lei Xu, Chaitanya Shivade, Yi Zhang, Sundararajan Srinivasan, Katrin Kirchhoff. v1 3 Oct 2024, v3 14 Jan 2025 — [arXiv abs](https://arxiv.org/abs/2410.02748).
- Summarization data: CNN/DailyMail, MeetingBank, SAMSum (dialogue) and ACI-Bench (doctor–patient conversation → clinical note). DailyDialog and WebNLG are in the appendix — [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).
- QA data: NQ, TriviaQA, SQuAD, NarrativeQA, MedMCQA — [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).
- Models: Claude Instant, Claude 3 Sonnet, Mistral 7B, Llama3 8B. For Llama3, Claude 3 Sonnet is critic and optimizer — [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).
- Baselines: manual 0-shot and few-shot prompts, plus OPRO adapted with matched hyperparameters — [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).

**CriSPO: mechanism.**
- One CoT meta-prompt has the critic discover task- and iteration-specific aspects (e.g., word count, sentence count, style, precision, recall). It writes a critique and a suggestion per aspect; aspects are not predefined.
- The optimizer receives the history of critiques and suggestions alongside past prompts and scores.
- Source: [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).

**CriSPO: results.**
- Summarization: about 3–4 ROUGE points over manual prompts and OPRO.
- Ablation (SAMSum, Claude Instant): ROUGE-1 44.4 vs 38.1 for OPRO.
- Human evaluation (20 SAMSum examples, three annotators, Fleiss κ 0.8679): 0.63 vs 0.59 for OPRO and 0.58 manual.
- Other tasks: DailyDialog ROUGE-L 17.4 vs 13.3; WebNLG BLEU 44.3 vs 33.3.
- Source: [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).

**CriSPO: multi-metric AST extension.**
- The main prompt is held fixed and only a suffix is optimized for AlignScore (faithfulness). Candidates are ranked by average rank across metrics.
- AlignScore rises 4.3 points on average vs 0.7 for full-prompt tuning, with ROUGE-1 roughly unchanged.
- Source: [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).
- This is a direct precedent for "protect part of the prompt, optimize another part for a second objective".

**CriSPO: limitations.**
- Optimization drives outputs toward concision (e.g., "1-2 sentence" formats).
- The paper does not analyze reward hacking. It notes metric and factuality-evaluation limits.
- Train/dev sets are about 50 examples, an overfitting risk the paper does not measure.
- Source: [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).

**Rubric-generation and rubric-reward work.**
- These papers target judge and reward quality for open-ended tasks, mostly for RL or judging rather than APO.
- One recursive rubric-generation paper reports gains on WildChat RFT and JudgeBench — [ResearchGate](https://www.researchgate.net/publication/400506257_Rethinking_Rubric_Generation_for_Improving_LLM_Judge_and_Reward_Modeling_for_Open-ended_Tasks).
- Multi-role rubric generation — [arXiv 2607.01830](https://arxiv.org/html/2607.01830v1).
- Dynamic rubric refinement for LLM-as-a-judge — [arXiv 2605.30568](https://arxiv.org/html/2605.30568v1).
- Search-snippet level only.

**Reward hacking of reference-free judges.**
- Chenyu Zhou, arXiv 2607.05904, 7 Jul 2026, preprint — [arXiv abs](https://arxiv.org/abs/2607.05904).
- A hidden-anchor audit (a held-out exact-match check the judge never sees) shows self-play raising judge pass rate from 0.72 to 0.94 while true accuracy stays at 0.20 (GSM8K, Qwen3).
- Exploitable errors transfer across judge families. A strict three-family judge ensemble still accepts 55% of them.
- The effect also appears under best-of-N selection without training.
- Having the judge solve the problem first ("commit before seeing the candidate") cuts false positives from 0.719 to 0.012.
- Best-of-N selection is structurally like "generate K candidates and pick the best by judge".

**Superficial-token attacks on judges.** Symbols or openers such as "Let's solve this problem step by step" can trigger false-positive rewards from generative reward models — [arXiv 2507.08794](https://arxiv.org/html/2507.08794v1). Search-snippet level.

**Judge calibration overfitting.** A preprint reports a judge tuned on a 15-directory subset reaching 80% human agreement but 51.9% on the full 54-repository suite — [arXiv 2609.02246](https://arxiv.org/pdf/2609.02246). Snippet only. The title "LLM-as-a-Judge Is Not an Oracle: Why Self-Improving Agents Need Deterministic Guardrails" and its details are unverified.

**Known LLM-judge biases [prior knowledge, not re-fetched].**
- MT-Bench / "Judging LLM-as-a-Judge" (Zheng et al., NeurIPS 2023 D&B, arXiv 2306.05685) documents position, verbosity and self-enhancement bias.
- Length-Controlled AlpacaEval (Dubois et al., arXiv 2404.04475) shows judge win-rates are length-biased and proposes regression-based length control.
- G-Eval (Liu et al., EMNLP 2023, arXiv 2303.16634) uses CoT rubric evaluation for summarization; the secondary search confirmed only a general description.

### Inferences
- For the POC, the strongest prior-art comparator for "critic APO on summarization" is CriSPO, not OPRO. CriSPO's per-aspect critique + suggestion is close to the POC's per-criterion rubric feedback + RCA. The POC differs in using an LLM-judge rubric score (threshold 95) as the objective instead of reference ROUGE, and in Korean call-center data with four tasks.
- Optimizing to a single LLM judge's score until it reaches 95 is exactly the setting where judge exploitation is documented, through both best-of-N selection and iterative self-play. Without gold references or held-out human/judge checks, a claimed gain may be judge-specific.
- Mitigations from the literature:
  - a held-out judge from a different family;
  - reference-based or gold checks (a "hidden anchor");
  - judge de-anchoring (judge commits its own answer or summary first);
  - length-controlled scoring.
- Judge ensembles alone are insufficient: 55% acceptance of manufactured errors in the 2607.05904 setting.

### Gaps
- No peer-reviewed paper was found that runs APO on summarization with an LLM-judge rubric (G-Eval-style) as the optimization reward and audits against human labels. This may exist but did not surface. Treat it as an open gap, not proof of absence.
- The 2607.05904 and 2609.02246 preprints have not been peer reviewed. 2609.02246 was seen only as a search snippet.

## Q3. Multi-objective APO (quality vs length/token cost/latency) and guardrail/safety-constrained prompt optimization

### Takeaway
Multi-objective APO is an active 2025–2026 area (ParetoPrompt at ICLR 2025, MOPrompt, MO-CAPO, CRAFT, PREMISE). Most of it defines cost as *prompt* token length or inference compute, not *output* length or latency judged by a rubric. Constraint- and guardrail-aware APO is also established: Survival of the Safest (2024), SAPO (2026), CAPO with primal-dual constraint weighting (Aug 2026, with Reid Pryzant of ProTeGi as co-author), and gepa-guard (NeurIPS 2026 demo). gepa-guard shows unguarded reflective optimization silently drops 5–29% of protected safety checks. The POC's "swap the rubric to latency rules" is scalarization by rubric replacement, which the multi-objective papers argue covers only a narrow part of the trade-off front.

### Cited Findings
**Multi-objective (quality vs cost)**

- **MOPrompt (arXiv 2508.01541; STIL/SBC proceedings).** Evolutionary search over accuracy vs prompt token count. On Portuguese sentiment with Sabiazinho-3, it matched peak accuracy (0.97) with a 31% shorter prompt — [arXiv](https://arxiv.org/pdf/2508.01541), [SBC](https://sol.sbc.org.br/index.php/stil/article/view/37815). Search-summary level.
- **ParetoPrompt (ICLR 2025).** RL using multi-objective dominance relations, so no predefined scalarization is needed — [mlanthology](https://mlanthology.org/iclr/2025/zhao2025iclr-pareto/). Snippet level.
- **MO-CAPO (arXiv 2605.18869, May 2026, Büssing, Schlager, Heiß, Zehle, Feurer).** Jointly optimizes performance and inference cost, with budget allocation and a cost objective meant to reflect LLM inference compute rather than a raw token count. Beats NSGA-II on 8/12 cases by noisy R2. The authors note prior work "predominantly focus[es] on performance alone, ignoring ... inference cost or latency" — [arXiv](https://arxiv.org/pdf/2605.18869). Abstract-level.
- **CRAFT (arXiv 2606.04661, 3 Jun 2026, preprint).** A Pareto-front optimizer for accuracy vs *prompt-token* cost: accuracy- and cost-oriented edit generators, Pareto-gap acquisition, NSGA-II retention, six classification/reasoning benchmarks. Accuracy-only, cost-only and weighted-sum baselines each cover only narrow regions of the front — [arXiv abs](https://arxiv.org/abs/2606.04661).
- **PREMISE (arXiv 2506.10716).** Trades answer error against *reasoning-trace length* (output tokens) for math reasoning, using textual gradients — [arXiv](https://arxiv.org/pdf/2506.10716). Search-summary level. This is the closest to optimizing *output* length or latency.
- **CriSPO's critic surfaced word/sentence-count aspects.** Its optimized prompts produced concise "1-2 sentence" outputs — [arXiv HTML v3](https://arxiv.org/html/2410.02748v3).

**Guardrail/safety-constrained APO**

- **Survival of the Safest (SoS) (arXiv 2410.09652, Intuit, Oct 2024).**
  - Interleaved multi-objective evolution for performance plus security (semantic, feedback and crossover mutations).
  - Keeps locally optimal prompts and returns a candidate pool with flexible objective weighting.
  - Source: [arXiv](https://arxiv.org/abs/2410.09652v1). Numbers not read.
- **SAPO (May 2026).** Constrained maximization of task accuracy subject to a security threshold, with a Critic Agent that rebalances weights. Results under Q1 — [alphaXiv](https://www.alphaxiv.org/abs/sapo).
- **CAPO: Constraint-Aware Prompt Optimization for LLM Agents (arXiv 2608.16068, 17 Aug 2026; Victor Ye Dong, Reid Pryzant, Yi Liu, Jian Jiao; no venue listed).**
  - Optimizes system prompts under explicit operational constraints: concise prompts, safety, privacy and formatting policies.
  - Uses primal-dual pool-based rewrites with adaptive constraint weights. DCAPO additionally trains a rewriter with pool-based GRPO while the task agent stays frozen.
  - Reports more reliable feasibility on agentic benchmarks. No numbers in the abstract.
  - Source: [arXiv abs](https://arxiv.org/abs/2608.16068).
  - Name collision: not the same "CAPO" as the cost-aware CAPO line that MO-CAPO extends.
- **gepa-guard, "Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI" (NeurIPS 2026 demo; Barreto Ojeda, Arnold).**
  - Keeps GEPA's scalar objective but rejects any candidate that breaks a named check the seed prompt passed.
  - On synthetic health triage, all three unguarded seeds gained aggregate accuracy but lost 3–17 of 59 protected checks (5–29%).
  - The guard vetoed 49–58% of proposals. Two of three guarded seeds returned the seed prompt unchanged.
  - Source: [NeurIPS virtual](https://neurips.cc/virtual/2026/177628).
- **Related.** Safety prompts optimized as continuous embeddings (DRO) — [arXiv 2401.18018](https://ar5iv.labs.arxiv.org/html/2401.18018). Safety system prompts × content-filter modes searched as hyperparameters — [arXiv 2512.15782](https://www.arxiv.org/pdf/2512.15782). Snippet level.

### Inferences
- The POC requirement to preserve security/guardrail text maps directly onto existing ideas:
  - CriSPO-AST's fixed-main-prompt / tunable-suffix split;
  - gepa-guard's veto on regressions of protected checks;
  - CAPO/SAPO's constrained optimization with adaptive weights.
- Two different things should be distinguished: *textual* preservation (the guardrail string is frozen) and *behavioral* preservation (the guardrail still works). gepa-guard shows the latter can silently regress even when accuracy rises.
- The POC's latency experiment is single-objective optimization under a different rubric. It is not Pareto optimization. CRAFT and MO-CAPO argue such scalarizations land in a narrow region of the front.
- Optimizing *output* compactness for latency (rather than prompt length) is less covered. PREMISE (reasoning-trace length) and CriSPO's emergent concision are the nearest examples. A measured latency/quality Pareto curve on real Korean call summaries could be a modest empirical contribution, but not a new method category.
- LLM judges are known to be length-biased (prior knowledge: length-controlled AlpacaEval). A quality rubric and a compactness rubric may therefore pull in opposite directions in judge-specific ways, so this needs explicit measurement.

### Gaps
- ParetoPrompt, MOPrompt and PREMISE numbers were not verified from the full papers.
- CAPO (2608.16068) and MO-CAPO numeric results were not read; both are abstract-level.
- SoS results were not read.
- No source was found that optimizes prompts against an *LLM-judge rubric of latency/compactness rules* specifically.

## Q4. Multi-LLM judge panels / debate / cross-review (placing the 3-round EvalOps)

### Takeaway
Each component of the 3-round EvalOps is a published pattern:
- independent multi-vendor scoring (PoLL, Cohere 2024);
- peer cross-review and discussion (PRD, TMLR 2024; ChatEval multi-agent debate, ICLR 2024);
- aggregation (PoLL pooling; PRD's weighted Peer Rank).

Combining independent scores → cross-review → aggregate is therefore a known pattern, not a novel contribution. Recent evidence also shows ensembles do not eliminate judge exploitation.

### Cited Findings
- **PoLL, "Replacing Judges with Juries" (arXiv 2404.18796, Cohere, Apr 2024).**
  - A panel of smaller models from disjoint families outperforms a single large judge across three judge settings and six datasets (single-hop QA, multi-hop QA, Chatbot Arena).
  - Shows less intra-model bias, at more than 7x lower cost.
  - Sources: [arXiv](https://arxiv.org/abs/2404.18796), [Cohere](https://cohere.com/research/papers/replacing-judges-with-juries-evaluating-llm-generations-with-a-panel-of-diverse-models-2024-04-29). Abstract-level.
- **ChatEval (ICLR 2024).**
  - Multiple LLM referees debate, with other agents' responses fed back as chat history (e.g., a one-by-one strategy).
  - Using the same role description for all agents degrades performance.
  - Reports better accuracy and human correlation on two benchmarks.
  - Sources: [arXiv 2308.07201](https://arxiv.org/abs/2308.07201), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25cc3adf8c85f7c70989cb8a97a691a7-Abstract-Conference.html).
- **PRD, "Peer Rank and Discussion" (Li, Patel, Du; TMLR 2024).**
  - Peer Rank aggregates every peer LLM's pairwise preferences into a ranking.
  - Peer Discussion has two LLMs debate toward agreement.
  - Both improve accuracy and human alignment and mitigate self-enhancement and position bias.
  - Sources: [arXiv 2307.02762](https://arxiv.org/abs/2307.02762), [mlanthology TMLR](https://mlanthology.org/tmlr/2024/li2024tmlr-prd/).
- **PeerRank (arXiv 2602.02589, 2026).** Extends this idea to web-grounded, bias-controlled peer review — [arXiv](https://www.arxiv.org/abs/2602.02589). Snippet level.
- **Ensembles remain exploitable.** A strict three-family judge ensemble still accepted 55% of the self-play-manufactured errors — [arXiv 2607.05904](https://arxiv.org/abs/2607.05904).

### Inferences
- EvalOps' round 1 (Gemini/OpenAI/Claude score independently) is PoLL-like. Round 2 (cross-review) is PRD Peer Discussion / ChatEval-like. Round 3 (aggregate) is PoLL pooling or PRD Peer Rank.
- Novelty for EvalOps would require evidence such as human-agreement gains on Korean call summaries per cost. The architecture itself does not supply it.
- The POC used a single LLM judge, not the EvalOps panel. Claims about EvalOps robustness therefore do not transfer to POC results.

### Gaps
- PoLL's exact correlation numbers and its aggregation (max/average voting) were not verified from the full text.
- No source compared panel vs debate vs cross-review *as the reward inside a prompt optimization loop*.

## Q5. Industrial / practitioner eval-driven prompt optimizers; Korean industry work

### Takeaway
Eval-driven loops (prompt → outputs → graders or LLM-judge feedback → LLM meta-prompt rewrite → repeat) are productized by OpenAI, Google Vertex AI, Arize, LangChain/LangSmith and Evidently. Anthropic's Console prompt improver rewrites prompts without a dataset loop. OpenAI's dataset-backed optimizer is being deprecated with its Evals platform: read-only 31 Oct 2026, shutdown 30 Nov 2026. No Korean industry paper or tech blog on call-summary prompt *optimization* was found.

### Cited Findings
**OpenAI prompt optimizer.**
- Inputs: a dataset of at least 3 rows with responses, each row with at least one grader result or human annotation. Accepts Good/Bad ratings, custom annotation columns, `output_feedback` text critiques and grader scores — [OpenAI docs](https://developers.openai.com/api/docs/guides/prompt-optimizer).
- Advice and caveats: recommends narrow graders, one per failing property. Warns the optimized prompt can perform worse on specific inputs, so manual review is advised — [OpenAI docs](https://developers.openai.com/api/docs/guides/prompt-optimizer).
- Deprecation: Evals becomes read-only "October 31, 2026" and is "scheduled to shut down on November 30, 2026". No replacement is named on that page — [OpenAI docs](https://developers.openai.com/api/docs/guides/prompt-optimizer).

**Google Vertex AI prompt optimizer.**
- The data-driven optimizer runs as a custom training job. It iteratively evaluates and rewrites *system instructions* using evaluation metrics, and returns the best-scoring instructions for the target model.
- Every metric must be "higher is better". Multiple metrics are allowed, but only one custom metric at a time.
- Supports GA Gemini models; later docs mention locally deployed or Model Garden models.
- Source: [Vertex docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/prompts/data-driven-optimizer).
- The overview lists zero-shot, few-shot and data-driven optimizer variants, plus separate "managed rubric-based metrics" pages — [Vertex docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/prompts/prompt-optimizer). Variant details were not read.

**Anthropic Console prompt improver (Nov 2024).**
- Rewrites an existing prompt using CoT, XML-standardized examples and prefill. Reported a 30% accuracy gain on a classification test.
- Secondary-source only: [The Decoder](https://the-decoder.com/anthropic-adds-claude-powered-prompt-optimizer-to-its-ai-development-console/), [SD Times](https://sdtimes.com/ai/anthropic-adds-new-feature-to-help-developers-improve-prompts/). Anthropic's own docs were not fetched.

**Arize "Prompt Learning".**
- Documented loop: Initial Prompt → Generate Outputs → Evaluate Results → Optimize Prompt → Repeat. The optimizer is a meta-prompt that reads the current prompt, eval feedback and examples.
- LLM-as-judge *explanations* are described as the most valuable optimizer input.
- Sources: [Arize docs](https://www.arize.com/docs/ax/improve/optimize-a-prompt), [Arize blog](https://arize.com/blog/new-in-arize-ax-prompt-learning-arize-tracing-assistant-and-multiagent-visualization/).
- Mapping: the judge's explanations play the role of the POC's rubric qualitative feedback.

**LangChain Promptim (Nov 2024, experimental).**
- Inputs: starting prompt, dataset, custom evaluators, optional human feedback.
- Loop: baseline on the dev split, then minibatch scoring with a metaprompt that proposes edits. Integrated with LangSmith.
- Source: [LangChain blog](https://blog.langchain.com/promptim).

**Evidently.** Its open-source optimizer tunes *judge* prompts to match human labels. Vendor-reported example: 64% → 96% on a code-review binary judge — [Evidently blog](https://www.evidentlyai.com/blog/llm-judge-prompt-optimization). Relevant to calibrating the Eval agent itself.

**GEPA in DSPy.** Shipped as `dspy.GEPA` — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html).

**Korean industry.**
- LG U+ reports its "AI 상담 어드바이저" (AI consultation advisor) cut consultation time by about 1.17 million minutes/month (one headline says 1.77 million). This is product news, not prompt-optimization research — [FN News](https://en.fnnews.com/news/202505271218309613).
- Closest non-Korean contact-center work: Cisco's LLM call-driver extraction with cost-efficient deployment (arXiv 2503.19090) — [arXiv](https://arxiv.org/html/2503.19090v1).

### Inferences
- An industrial loop of eval → feedback → LLM rewrite → repeat is the default product pattern in 2024–2026, so it cannot ground novelty.
- Productized loops typically lack an explicitly separate RCA → action-policy stage. Instead they pass judge explanations or critiques directly to one meta-prompt (OpenAI `output_feedback`, Arize explanations, Promptim metaprompt). The separate critic stage exists in research systems (CriSPO, PromptWizard, MA-SAPO, SAPO).
- The POC's practical differentiators are Korean call-center data, four heterogeneous tasks, a multi-vendor EvalOps and a guardrail-preservation requirement. These could support an applied/industry-track contribution if evaluated with equal-cost baselines and held-out human or judge checks.
- If the POC depends on OpenAI's dataset-backed optimizer or Evals as a baseline, the Oct/Nov 2026 deprecation matters operationally.

### Gaps
- No Korean academic or industry paper (Naver, Kakao, LG U+, KT, SKT) on call-summary *prompt optimization* was found in two Korean-language searches. Absence is not confirmed. KCI/KIISE proceedings were not searched directly.
- Anthropic's official prompt-improver docs and the Vertex zero-shot/few-shot variant pages were not fetched.
- No vendor tool was found that natively supports multi-objective (quality + latency) or guardrail-preserving optimization, apart from Vertex's multiple-metric support.
