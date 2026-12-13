# Search/evolution/meta-prompt lineage of black-box APO (APE 2022 to 2026)

Scope note: this file covers the search, evolution and meta-prompt lineage of black-box prompt optimization. The natural-language-feedback lineage (ProTeGi, PE2, PromptAgent, TextGrad) appears here only where a taxonomy or a comparison needs it. Collection date: 2026-10-20. Bibliographic metadata (title, authors, dates, arXiv comments) comes from the arXiv export API, pulled in this session for every arXiv ID listed. Method details come from arXiv HTML or ar5iv full text unless marked otherwise. Venue status is labelled in two ways: "(arXiv comment)" means the authors' own arXiv comment field states it; "(not verified this session)" means it is my recollection and has no primary confirmation here.

How the proposal is characterized throughout: a GPT-API task LLM; a single LLM-judge Eval agent that gives a score plus 5 rubric criteria; a root-cause-analysis "critic" meta-prompt that emits a root cause and an action policy; a solution meta-prompt that produces K candidates, from which one is selected; about 10 iterations; system plus user plus guardrail text is optimized; OPRO is the only baseline; 5 repeats on in-house Korean call-summary data.

---

## Q1. APE and OPRO: what exactly do they demonstrate?

### Takeaway
APE (2022) set up the basic "LLM proposes N instructions, then select by score" pattern. Its only signal is a scalar score and it uses no error feedback. OPRO (ICLR 2024) puts sorted (solution, score) pairs into a meta-prompt and samples 8 candidates per step at temperature 1.0, which it frames explicitly as exploration versus exploitation. OPRO's tasks are 1-D linear regression (2 scalars, w and b), small TSP instances, and instruction optimization on GSM8K/BBH. It does not claim to optimize neural-network weights, and it states that it does not exploit error cases well. That stated gap is exactly what "critic" methods target.

### Cited Findings
**APE: "Large Language Models Are Human-Level Prompt Engineers"**
- Authors: Yongchao Zhou, Andrei Ioan Muresanu, Ziwen Han, Keiran Paster, Silviu Pitis, Harris Chan, Jimmy Ba (University of Toronto / Vector Institute; affiliation from my recollection, not on the arXiv metadata). arXiv 2211.01910, v1 2022-11-03, v2 2023-03-10 — [arXiv](https://arxiv.org/abs/2211.01910). Venue: ICLR 2023 (not verified this session; the arXiv comment field is empty).
- APE treats the instruction as a "program", searches a pool of LLM-proposed candidates to maximize a score function, and evaluates the chosen instruction zero-shot on another LLM. In the abstract it beats or matches human instructions on 19/24 NLP tasks — [arXiv abstract](https://arxiv.org/abs/2211.01910).
- Proposal: "forward" generation, or "reverse" infilling, from input-output demonstrations. Scores are execution accuracy (0/1) or the log-probability of the answer; execution accuracy correlated better with test performance. A multi-stage filter scores candidates on small subsets and keeps the top k%. The default sample is 50 candidates, with diminishing returns near 64; TruthfulQA used 200 — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2211.01910).
- Optional "iterative Monte Carlo search" resamples variants close to high scorers. It gave only marginal gains and is not the default — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.01910).
- Models: InstructGPT text-davinci-002 for scoring and execution. Proposers included GPT-3 variants, OPT-175B, Codex and GLM-130B. Benchmarks: 24 Instruction Induction tasks, 21 BIG-Bench Instruction Induction tasks, zero-shot CoT on MultiArith/GSM8K, and TruthfulQA. Baselines: human instructions and a "Greedy" generator with no search — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.01910).
- APE uses no feedback about specific errors; it selects on a scalar score only. Reported limitations: weak cross-model transfer unless scorer and executor match; sensitivity to the meta-prompt; zero-shot-overfit instructions that hurt few-shot use. No total dollar cost is given, but Appendix D discusses per-token cost efficiency — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.01910).

**OPRO: "Large Language Models as Optimizers"**
- Authors: Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou, Xinyun Chen (Google DeepMind). arXiv 2309.03409, v1 2023-09-07, v3 2024-04-15. arXiv comment: "ICLR 2024" (arXiv comment) — [arXiv](https://arxiv.org/abs/2309.03409).
- Claim: the optimization task is described in natural language. Each step generates new solutions from a prompt that contains previously generated solutions with their values. The best prompts beat human-designed prompts by up to 8% on GSM8K and up to 50% on BBH — [arXiv abstract](https://arxiv.org/abs/2309.03409).
- Demonstrations: (a) linear regression, optimizing only slope w and intercept b of a 1-D model on 50 synthetic points, starting from 5 random pairs, with the best 20 pairs in the meta-prompt. It is black-box because the analytic form is not in the prompt. (b) TSP, starting from 5 random solutions with up to 8 new ones per step, compared with Nearest Neighbor, Farthest Insertion and a Gurobi oracle. All LLMs found the optimum at n=10. At n=50, gpt-4 was comparable to the heuristics while the other LLMs got stuck with gaps up to 20x worse. (c) Prompt optimization on GSM8K and BBH — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Does it claim to optimize model weights? No. The paper describes "optimization solely by prompting without additional training". The authors say OPRO is not designed to beat gradient-based methods or specialized solvers, and they note context-length limits and bumpy landscapes for larger problems — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Meta-prompt structure for prompt optimization:
  - Prior instructions with training accuracies, sorted ascending, keeping the top 20 by default.
  - 3 task exemplars sampled from training by default (0 and 10 were also tested; 3 worked best because more exemplars crowd out the trajectory).
  - Meta-instructions asking for a new instruction that differs from the old ones and scores as high as possible, in square brackets.

  Source: [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Exploration and exploitation: 8 instructions are generated per step (1, 2, 4, 8 and 16 were tested; 8 was best). The default temperature is 1.0. At 0.0 and 0.5 the optimizer got stuck on the same instruction; at 1.5 and 2.0 it ignored the trajectory. The paper frames lower temperature as exploitation and higher as exploration — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Models: optimizers were PaLM 2-L, PaLM 2-L-IT, text-bison, gpt-3.5-turbo and gpt-4 (0613 versions). Scorers were PaLM 2-L and text-bison. GSM8K setup: about 3.5% of 7,473 training examples (≈260), 200 steps by default, evaluated on the 1,319-example test set — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Baselines: "Let's think step by step", APE's "Let's work this out…", "Let's solve the problem", the empty string, EvoPrompt (GA and DE), and one-step generation of 50 instructions with no trajectory — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).
- Self-reported limitations: the optimizer "does not effectively use error cases"; training accuracy often runs 5–20 points above test (overfitting); results are sensitive to initialization; a training set is required — [arXiv HTML v3](https://arxiv.org/html/2309.03409v3).

### Inferences
- OPRO is a strawman-prone sole baseline for a critic-based method. The OPRO paper itself concedes that it does not use error cases, so "adding error/root-cause analysis beats OPRO" restates a known gap that ProTeGi (2023), PE2 (2023/24), PromptAgent (2023), GEPA (2025) and MetaSPO (2025) already address (see Q2/Q3). A fair positioning needs at least one feedback-based baseline, such as ProTeGi/TextGrad/GEPA, besides OPRO.
- OPRO's "K samples per step + temperature" is itself K-candidate generation with explicit exploration/exploitation framing. The proposal's "generate K candidates, select one" is therefore not a differentiator against OPRO.
- "Higher-quality gradient" language echoes ProTeGi ("textual gradients") and TextGrad, not OPRO.

### Gaps
- APE author affiliations and ICLR 2023 venue are not confirmed from a primary page in this session.
- OPRO's exact total LLM-call/dollar cost per GSM8K run was not extracted. The defaults imply about 8 proposals × 200 steps plus scoring of each on ≈260 examples, but this is my arithmetic, not a reported figure.

---

## Q2. Evolutionary and search methods: EvoPrompt, PromptBreeder, GPS, PhaseEvo/SEE, SPRIG, DSPy (COPRO/MIPRO/MIPROv2), GEPA, C-Evolve, and 2025–2026 successors

### Takeaway
The evolutionary line moved through four stages:
- GPS (2022): a GA over prompts using back-translation and cloze generation.
- EvoPrompt and PromptBreeder (2023): LLM-as-variation-operator, score-only fitness, plus self-referential mutation-prompts in PromptBreeder.
- PhaseEvo/SEE, MIPRO and SPRIG (2024): joint instruction plus exemplar search, Bayesian surrogates, system-prompt GAs.
- GEPA (ICLR 2026 Oral): reflective mutation from execution traces and textual feedback, with Pareto-front selection.

C-Evolve, POLCA, optimize_anything and p1 (2025–26) add group/consensus fitness, priority-queue exploration, general text artifacts, and data-subset selection. By 2025, LLM reflection on failures feeding K-candidate generation, inside an explicit exploration/exploitation selection scheme, was the mainstream design and no longer a novelty.

### Cited Findings
**GPS: "Genetic Prompt Search for Efficient Few-shot Learning"**
- Hanwei Xu, Yujun Chen, Yulun Du, Nan Shao, Yanggang Wang, Haiyu Li, Zhilin Yang. arXiv 2210.17041 (2022-10-31) — [arXiv](https://arxiv.org/abs/2210.17041).
- A genetic algorithm searches for high-performing prompts. It is gradient-free, needs only a small validation set, and beats manual prompts by 2.6 points and prompt tuning — [arXiv](https://arxiv.org/abs/2210.17041).
- The Ramnath et al. survey classes GPS under genetic-algorithm candidate generation and NLL-based scoring — [survey HTML](https://arxiv.org/html/2502.16923v2).
- Venue EMNLP 2022 and the T0-based setup: not verified this session.

**EvoPrompt: "Connecting LLMs with Evolutionary Algorithms Yields Powerful Prompt Optimizers"**
- Qingyan Guo, Rui Wang, Junliang Guo, Bei Li, Kaitao Song, Xu Tan, Guoqing Liu, Jiang Bian, Yujiu Yang (Tsinghua / Microsoft Research; affiliation from my recollection). arXiv 2309.08532, ICLR 2024 (arXiv comment) — [arXiv](https://arxiv.org/abs/2309.08532).
- GA variant: roulette-wheel selection of two parents by dev score; the LLM performs crossover then mutation; the top N are kept from 2N. DE variant: the LLM mutates only the differing parts of two donor prompts, combines with the current best, then crosses over with the base prompt, with greedy replacement — [arXiv HTML v3](https://arxiv.org/html/2309.08532v3).
- Setup: population 10, 10 iterations. Dev set of 200 examples (classification), 100 (generation) or 50 (BBH). Models: GPT-3.5 (text-davinci-003) and Alpaca-7b. 31 datasets: 7 classification sets, SAMSum and ASSET, and 22 BBH tasks. Up to 25% gain on BBH — [arXiv HTML v3](https://arxiv.org/html/2309.08532v3); [arXiv abstract](https://arxiv.org/abs/2309.08532).
- Baselines: manual/PromptSource/Natural-Instructions prompts; APE, which the paper characterizes as favoring exploration; and APO/ProTeGi, characterized as favoring exploitation — [arXiv HTML v3](https://arxiv.org/html/2309.08532v3).
- Cost: API requests are N×T×(1+|D|), the same as APE. Example tokens on SST-5: about 5.4M (APE) versus 5.5M (DE). Limitations: single seed on GPT-3.5 because of budget; dependence on the initial population and dev set — [arXiv HTML v3](https://arxiv.org/html/2309.08532v3).
- Fitness is score-only; the optimizer never sees error examples or textual critiques — [arXiv HTML v3](https://arxiv.org/html/2309.08532v3).

**Promptbreeder: "Self-Referential Self-Improvement Via Prompt Evolution"**
- Chrisantha Fernando, Dylan Banarse, Henryk Michalewski, Simon Osindero, Tim Rocktäschel (Google DeepMind). arXiv 2309.16797 (2023-09-28) — [arXiv](https://arxiv.org/abs/2309.16797). Venue ICML 2024: not verified this session (the arXiv comment field is empty).
- The LLM mutates task-prompts, and the mutation-prompts that drive mutation are themselves evolved ("self-referential") — [arXiv abstract](https://arxiv.org/abs/2309.16797).
- Setup: PaLM 2-L; population of 50 units, each with typically 2 task-prompts, a mutation-prompt and, few-shot, 2–3 worked examples. Run length is 20–30 generations, about 2,000 fitness evaluations per typical run. Each candidate is scored on a batch of 100 training Q&A pairs. Selection is binary tournament: the winner's mutant overwrites the loser. Nine mutation operators are sampled uniformly: direct, EDA, hypermutation, Lamarckian, crossover and context shuffling — [arXiv HTML](https://arxiv.org/html/2309.16797).
- Benchmarks: GSM8K, SVAMP, MultiArith, AddSub, AQuA-RAT, SingleEq, CSQA, StrategyQA, the 24 APE tasks and ETHOS. Baselines: CoT, PS/PS+, PoT, Auto-CoT, APE and OPRO. Zero-shot GSM8K: 83.9% versus 80.2% for OPRO — [arXiv HTML](https://arxiv.org/html/2309.16797).
- No compute or dollar cost is reported. Stated limitations include a fixed prompting topology and that the LLM was not given fitness values — [arXiv HTML](https://arxiv.org/html/2309.16797).

**PhaseEvo, later retitled SEE: "SEE: Strategic Exploration and Exploitation for Cohesive In-Context Prompt Optimization"**
- Wendi Cui, Jiaxin Zhang, Zhuohang Li, Hao Sun, Damien Lopez, Kamalika Das, Bradley Malin, Sricharan Kumar (Intuit AI Research / Vanderbilt; affiliation from my recollection). arXiv 2402.11347.
- v1 was titled "PhaseEvo: Towards Unified In-Context Prompt Optimization for Large Language Models" — [arXiv v1](https://arxiv.org/abs/2402.11347v1). The current v2 (2025-07-12) is titled SEE, with comment "Accepted to ACL 2025 (Main Conference)" (arXiv comment) — [arXiv](https://arxiv.org/abs/2402.11347).
- Jointly optimizes instructions and in-context examples. A quad-phased design alternates global traversal (exploration) and local optimization (exploitation) and adaptively chooses LLM operators. Results on 35 tasks: average gain 13.94 while "reducing computational costs by 58.67" (units as in the abstract) — [arXiv abstract v2](https://arxiv.org/abs/2402.11347).
- This is one of the most explicit exploration/exploitation framings in the lineage. It is also by the same group as the Cui et al. heuristic-search survey (Q4).

**SPRIG: "Improving Large Language Model Performance by System Prompt Optimization"**
- Lechen Zhang, Tolga Ergen, Lajanugen Logeswaran, Moontae Lee, David Jurgens (University of Michigan / LG AI Research; affiliation from my recollection). arXiv 2410.14826, v3 2026-04-04, "Accepted at ICLR 2026" (arXiv comment) — [arXiv](https://arxiv.org/abs/2410.14826).
- An edit-based genetic algorithm builds system prompts from prespecified components. It was evaluated on 47 task types. One optimized system prompt performs on par with per-task optimized task prompts, and combining system- and task-level optimization helps further. The system prompts transfer across model families, sizes and languages — [arXiv abstract](https://arxiv.org/abs/2410.14826).
- Cost criticism: the Ramnath survey reports about 60 hours for SPRIG versus about 10 minutes for ProTeGi per task — [survey HTML](https://arxiv.org/html/2502.16923v2). MetaSPO reports SPRIG at about 300 paraphraser calls and about 140k base-model calls, against MetaSPO's 126 optimizer calls and about 18k base-model calls — [MetaSPO HTML](https://arxiv.org/html/2505.09666v2).

**DSPy and its optimizers**
- DSPy: "Compiling Declarative Language Model Calls into Self-Improving Pipelines", Khattab et al. (Stanford). arXiv 2310.03714 (2023-10-05) — [arXiv](https://arxiv.org/abs/2310.03714). Venue ICLR 2024: not verified this session.
- COPRO: coordinate-wise prompt optimization in the official DSPy source.
  - `breadth` candidate instructions per round; `depth` rounds; `init_temperature` default 1.4.
  - After the seed round the proposer receives `attempted_instructions`, i.e. prior instructions with their scores in increasing order (OPRO-style).
  - Candidates are scored on the trainset with the metric. The best is fixed per predictor before the next predictor is optimized (coordinate ascent).

  Source: [DSPy copro_optimizer.py](https://raw.githubusercontent.com/stanfordnlp/dspy/main/dspy/teleprompt/copro_optimizer.py).
- MIPRO: "Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs".
  - Authors: Krista Opsahl-Ong, Michael J Ryan, Josh Purtell, David Broman, Christopher Potts, Matei Zaharia, Omar Khattab. arXiv 2406.11695, EMNLP 2024 (arXiv comment) — [arXiv](https://arxiv.org/abs/2406.11695).
  - Mechanism: demos are bootstrapped from traces that pass the metric. A proposer LM writes instructions grounded in a dataset summary, a program summary, a prompting tip and demos. A TPE Bayesian surrogate (Optuna) chooses instruction and demo combinations, each evaluated on a random minibatch, with periodic full evaluation.
  - Models: task LM Llama-3-8B; proposer GPT-3.5 (GPT-4 for some tasks).
  - Benchmarks: 7 programs (HotPotQA, HotPotQA-Conditional, Iris, Iris-Typo, Heart Disease, ScoNe, HoVer).
  - Budget: 20–50 full-evaluation trials (about 300 minibatch trials for HotPotQA); 5 runs per method.
  - Baselines include Module-Level OPRO. The coordinate-ascent OPRO variant (CA-OPRO) was dropped as not worth its cost.
  - Results: best on 5 of 7 tasks, by up to 13%.
  - Stated limitations: single budget, proposer and task LM; difficulty inferring complex rules without a seed instruction.

  Source: [arXiv HTML v2](https://arxiv.org/html/2406.11695v2). The "MIPROv2" name is the DSPy implementation of this line.

**GEPA: "Reflective Prompt Evolution Can Outperform Reinforcement Learning"**
- Lakshya A Agrawal, Shangyin Tan, Dilara Soylu, Noah Ziems, Rishi Khare, Krista Opsahl-Ong, Arnav Singhvi, Herumb Shandilya, Michael J Ryan, Meng Jiang, Christopher Potts, Koushik Sen, Alexandros G. Dimakis, Ion Stoica, Dan Klein, Matei Zaharia, Omar Khattab (UC Berkeley / Stanford / Databricks / Notre Dame and others; affiliation partly from my recollection). arXiv 2507.19457, v2 2026-02-14, "Accepted to ICLR 2026 (Oral)" — [arXiv](https://arxiv.org/abs/2507.19457).
- What the optimizer sees: the current prompt, execution trajectories (inputs, outputs, reasoning), minibatch scores, and textual feedback from a user-defined feedback function. Feedback can include compiler errors, failed rubrics, or per-module (per-hop) feedback — [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Generation:
  - Reflective mutation: the reflection LM attributes success or failure to prompt elements and proposes a revised prompt; the module to update is chosen round-robin.
  - System-aware merge: crossover that combines the best module versions across lineages.

  Source: [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Selection:
  - Pareto-based. Candidates that are best on at least one training instance are kept and dominated ones pruned. Sampling is proportional to the number of instances a candidate leads. This is explicitly motivated by avoiding the local optima of greedy best-candidate selection, framed as exploration/exploitation.
  - Acceptance: a mutant must beat its parent on a minibatch before full validation.

  Source: [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Setup:
  - Benchmarks: HotpotQA, IFBench, HoVer, PUPA, AIME-2025, LiveBench-Math.
  - Task models: Qwen3 8B (open) and GPT-4.1 mini (proprietary).
  - Baselines: GRPO (LoRA, 24,000 rollouts), MIPROv2, and on GPT-4.1 mini also TextGrad and Trace/OptoPrime.

  Source: [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Results: +6% on average and up to about 20% over GRPO with up to 35x fewer rollouts; more than 10% over MIPROv2 (+12 points on AIME-2025) — [arXiv abstract](https://arxiv.org/abs/2507.19457). GEPA's rollout budgets were 1,839–7,051 per benchmark, 3,936 in aggregate; most of the budget went to validation — [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Ablation on Qwen3 8B, over a 48.84 baseline aggregate: SelectBestCandidate (TextGrad-style) +6.05; BeamSearch (APO-style) +5.11; GEPA-Pareto +12.44 — [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Limitations: Merge hurt Qwen3 8B on some tasks (IFBench 28.23 versus 38.61); the mutation/crossover schedule is open; validation cost dominates — [arXiv HTML v2](https://arxiv.org/html/2507.19457v2).
- Criticism: ACE (Q2, below) argues that prior context-adaptation methods suffer "brevity bias" and "context collapse" from iterative rewriting — [ACE arXiv](https://arxiv.org/abs/2510.04618). The abstract does not name GEPA specifically; I did not verify which methods ACE names in its body.

**C-Evolve: "Consensus-based Evolution for Prompt Groups"**
- Tiancheng Li, Yuhang Wang, Zhiyang Chen, Zijun Wang, Liyuan Ma, Guo-jun Qi (Westlake University). arXiv 2509.23331 (2025-09-27; arXiv comment "70 pages, 7 figures") — [arXiv](https://arxiv.org/abs/2509.23331). Listed as an ICLR 2026 poster — [ICLR 2026 virtual page](https://iclr.cc/virtual/2026/poster/10007921); [mlanthology](https://mlanthology.org/iclr/2026/li2026iclr-cevolve/).
- An island-based EA keeps the population diverse. Prompts from distinct islands form groups whose outputs are majority-voted. Fitness is a voting score, i.e. each prompt's contribution within groups, rather than individual accuracy. Results: Qwen3-8B reaches 70.67% on HotpotQA and 43.88% on IFBench, +4.95 and +2.73 over GEPA. GPT-4.1-mini reaches 47.96% on IFBench and 95.33% on MATH — [arXiv abstract](https://arxiv.org/abs/2509.23331).
- It optimizes a group of prompts plus aggregation, not a single prompt. Inference cost therefore scales with group size; this is my inference, and I did not extract cost tables.

**Other 2025–2026 successors and critiques found**
- PromptQuine: "Evolving Prompts In-Context: An Open-ended, Self-replicating Perspective". Jianyu Wang, Zhiqiang Hu, Lidong Bing. arXiv 2506.17930, ICML 2025 (journal-ref) — [arXiv](https://arxiv.org/abs/2506.17930). Evolutionary pruning of demonstrations into "gibberish" prompts that match or beat SOTA APO.
- MASS: "Multi-Agent Design: Optimizing Agents with Better Prompts and Topologies". Han Zhou, …, Sercan Ö. Arık (Google, with Cambridge co-authors; affiliation from my recollection). arXiv 2502.02533, ICLR 2026 (arXiv comment) — [arXiv](https://arxiv.org/abs/2502.02533). It interleaves block-level prompt, topology and workflow-level prompt optimization.
- ACE: "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models". Qizheng Zhang, …, James Zou, Kunle Olukotun (Stanford / SambaNova and others). arXiv 2510.04618, ICLR 2026 (arXiv comment) — [arXiv](https://arxiv.org/abs/2510.04618). Generation/reflection/curation modules make incremental "playbook" updates to avoid brevity bias and context collapse. Reported gains: +10.6% on agents and +8.6% on finance.
- POLCA: "Stochastic Generative Optimization with LLM". Xuanfei Ren, Allen Nie, Tengyang Xie, Ching-An Cheng. arXiv 2603.14769 (2026-03-16, no venue comment) — [arXiv](https://arxiv.org/abs/2603.14769). A priority queue manages exploration/exploitation under noisy feedback, with an ε-Net for diversity and an LLM summarizer for meta-learning across trials. It has a convergence proof and was evaluated on τ-bench, HotpotQA, VeriBench and KernelBench.
- optimize_anything: "A Universal API for Optimizing any Text Parameter". Agrawal et al. (GEPA team). arXiv 2605.19633, CAIS '26 (journal-ref) — [arXiv](https://arxiv.org/abs/2605.19633). Its ablations across three domains find that "actionable side information" beats score-only feedback in both convergence speed and final score. This is direct prior evidence for the proposal's core claim that critic feedback beats score-only.
- p1: "Better Prompt Optimization with Fewer Prompts". Zhaolin Gao, …, Wen Sun (Cornell and others). arXiv 2604.08801, v2 2026-08-26 (no venue comment) — [arXiv](https://arxiv.org/abs/2604.08801). It decomposes reward variance into response variance and system-prompt variance. Prompt optimization fails when response noise dominates, and filtering to high-variance user prompts beats GEPA.
- "Prompt Optimization Is a Coin Flip: Diagnosing When It Helps in Compound AI Systems". Xing Zhang et al. arXiv 2604.14585, ICML 2026 CTB workshop (arXiv comment) — [arXiv](https://arxiv.org/abs/2604.14585).
  - In 72 runs on Claude Haiku 4.5 (6 methods × 4 tasks × 3 repeats), 49% scored below zero-shot.
  - Optimization helps only when there is "exploitable output structure".
  - Joint multi-prompt interaction effects were never significant.
- "Evolution or Illusion? Rethinking Evaluation in LLM Evolutionary Search". Tal Oved, Roi Pony, Oshri Naparstek, Udi Barzelay. arXiv 2609.19799 (2026-09-17, preprint) — [arXiv](https://arxiv.org/abs/2609.19799). Method rankings change with the seeds × iterations budget, so single-budget reports are insufficient.
- "Optimize Cheap, Deploy Strong: Cost-Aware Cross-Tier Transfer for Evolutionary Optimization". Same authors. arXiv 2608.10694 (preprint) — [arXiv](https://arxiv.org/abs/2608.10694). It decouples the answering, reflection and target LLM roles in GEPA-style search, putting more than 96% of tokens on the cheapest tier for 5.6–14x lower cost.

### Inferences
- The proposal's loop (eval feedback → diagnosis → K candidates → select) is structurally a single-lineage, greedy instance of reflective mutation. GEPA's ablation shows that greedy best-candidate selection (+6.05) underperforms Pareto selection (+12.44), so the proposal's "select one" step is on the weaker side of a known design axis.
- The "critic beats score-only optimizer" claim has close prior evidence: GEPA (reflection beats MIPROv2/GRPO), optimize_anything (side information beats score-only), and EvoPrompt's framing of ProTeGi as exploitation-heavy. The novelty would have to rest on something narrower, such as an explicit separate "action policy" artifact between critique and edit, or guardrail-preserving edits. It would need an ablation against a single-call reflect-and-edit baseline (ProTeGi/GEPA-style), not only against OPRO.
- The 2026 critiques ("Coin Flip", "Evolution or Illusion", p1) imply that 5 repeats on one in-house dataset with one baseline, and no zero-shot or headroom check, is weak evidence by current standards. Reporting a seeds × iterations budget frontier and response-variance diagnostics is becoming expected.

### Gaps
- I could not read DSPy's rendered optimizer docs (dspy.ai returned only a redirect stub). COPRO is described from source code, not docs. The MIPROv2-specific changes over MIPRO are not verified.
- GEPA's dollar cost (Appendix E.3) and C-Evolve's cost tables were not extracted.
- PhaseEvo/SEE's exact four phases and operator list were not extracted beyond the abstract.
- I did not find a 2025–26 paper that directly ablates "separate critic call versus fused reflect-and-rewrite" in an otherwise identical loop. This is a candidate open niche, but an absence in a bounded search is not proof of absence.
- Affiliations marked "from my recollection" were not verified from paper PDFs in this session.

---

## Q3. P3 and MetaSPO: what gap does each claim?

### Takeaway
SPRIG (system prompt only, GA) opened the system-prompt axis. P3 (ACL 2025 Findings) claims that optimizing only the system prompt or only the user prompt is suboptimal because the two are interdependent, so it optimizes both jointly and adds online query-dependent optimization. MetaSPO (NeurIPS 2025, KAIST) claims that prior work targets task- or query-specific user prompts and neglects a task-agnostic system prompt. It poses bilevel meta-learning: a system prompt robust across user prompts and transferable to unseen tasks. MetaSPO's inner loop is failure analysis, then K candidates, then top-k selection, which closely matches the proposal's critic-then-K-candidates loop.

### Cited Findings
**P3: "Prompts Promote Prompting"**
- Xinyu Zhang, Yuanquan Hu, Fangchao Liu, Zhicheng Dou. arXiv 2507.15675 (2025-07-21), "Accepted to ACL 2025 findings" (arXiv comment) — [arXiv](https://arxiv.org/abs/2507.15675). Affiliations, per a search summary and not verified from the PDF: Renmin University of China and Huawei Poisson Lab — [search result: arXiv PDF](https://www.arxiv.org/pdf/2507.15675).
- Gap claim: multi-component prompts have system and user parts, and "unilateral approaches often yield suboptimal outcomes due to the interdependent nature of these components". P3 optimizes both iteratively offline, then uses the optimized prompts for online query-dependent optimization. Evaluated on Arena-Hard, AlpacaEval, GSM8K and GPQA — [arXiv abstract](https://arxiv.org/abs/2507.15675).

**MetaSPO: "System Prompt Optimization with Meta-Learning"**
- Yumin Choi, Jinheon Baek, Sung Ju Hwang (KAIST / DeepAuto.ai). arXiv 2505.09666, v2 2025-10-10, "NeurIPS 2025" (arXiv comment) — [arXiv](https://arxiv.org/abs/2505.09666); [NeurIPS poster page](https://neurips.cc/virtual/2025/poster/118792).
- Gap claim: prior prompt optimization focuses on user prompts for individual queries or tasks and overlooks the system prompt, which is applicable across tasks once optimized. The new problem is bilevel system prompt optimization, robust to diverse user prompts and transferable to unseen tasks — [arXiv abstract](https://arxiv.org/abs/2505.09666).
- Inner loop: per task, collect incorrect examples (3 per task), have an LLM analyze the failures, generate candidate user prompts, and keep the top-k (3 user prompts kept).
- Outer loop: pool incorrect responses across source tasks (2 per task), have the LLM analyze system-prompt failures, generate 9 candidate system prompts, and keep the best by performance across tasks and their optimized user prompts. The two loops alternate 3 times.

  Source: [arXiv HTML v2](https://arxiv.org/html/2505.09666v2).
- Models: response model Llama 3.2 3B at temperature 0 (also Llama 3.1 8B, Qwen 2.5 7B, GPT-4o mini); optimizer GPT-4o mini at temperature 1. Domains: Medical, Review, Reasoning, Safety, Grounding. 34 tasks in total, with 14 unseen target tasks — [arXiv HTML v2](https://arxiv.org/html/2505.09666v2).
- Baselines: Default, CoT, a commercial "Service" system prompt and SPRIG; ProTeGi and APE/EVO variants in ablations. OPRO is mentioned only in related work. Results: unseen-domain average 44.5 versus 32.2 (Default); test-time adaptation 54.3 versus 52.5 (SPRIG). Cost: 126 optimizer calls and about 18k base-model calls, versus SPRIG's about 300 and about 140k — [arXiv HTML v2](https://arxiv.org/html/2505.09666v2).
- Limitations: depends on optimizer-LLM capability; the authors caution against mission-critical domains such as biomedicine — [arXiv HTML v2](https://arxiv.org/html/2505.09666v2).

**SPRIG (see Q2)** is the system-prompt GA predecessor that both P3 and MetaSPO position against — [arXiv](https://arxiv.org/abs/2410.14826).

### Inferences
- The proposal optimizes System + User + guardrail text for a single task (each of the 4 tasks separately, apparently). Against this lineage it is neither task-agnostic system-prompt meta-learning (MetaSPO) nor a demonstration that joint system and user optimization beats unilateral optimization (P3), unless it runs that ablation. "We edit the system prompt too" is not a gap claim after SPRIG, P3 and MetaSPO.
- MetaSPO's loop (failure analysis → 9 candidates → select best) is mechanically very close to the proposal's RCA → K candidates → select. MetaSPO and ProTeGi should be cited as the nearest prior designs, not only OPRO.
- A guardrail- or security-preserving constraint during editing could be a distinguishing angle. None of P3, MetaSPO or SPRIG, as verified here, frames optimization as constrained by fixed guardrail text. This is unverified as a gap across the wider literature, and the Li et al. survey flags constrained optimization as underexplored (Q4).

### Gaps
- P3's internal mechanism (how candidates are generated and selected, which models, cost) was not extracted beyond the abstract.
- Whether MetaSPO's "failure analysis" step outputs an explicit action plan, as opposed to a free-form analysis, was not extracted verbatim.

---

## Q4. Survey papers (2024–2026): taxonomies, and where the proposal falls

### Takeaway
Three 2025 surveys give usable taxonomies: Ramnath et al. (EMNLP 2025, AWS), Cui et al. (ACL 2025 Findings), and Li et al. (optimization perspective). Under Ramnath's 5-part framework the proposal falls in:
- Feedback: "LLM feedback", from a single LLM-judge with rubric scores plus a critic.
- Generation: "metaprompt design / LLM rewriter".
- Filtering: "TopK greedy" with K candidates and best-of-K.
- Iteration depth: fixed or variable (a 95-score stop threshold makes it "variable").

These are already-populated cells (ProTeGi, PE2, PromptAgent, TextGrad, CRISPO, SCULPT).

### Cited Findings
**Ramnath et al., "A Systematic Survey of Automatic Prompt Optimization Techniques"**
- 21 authors incl. Kiran Ramnath, Kang Zhou, …, Lin Lee Cheong (AWS). arXiv 2502.16923. EMNLP 2025, pp. 33066–33098 (journal-ref) — [arXiv](https://arxiv.org/abs/2502.16923).
- It focuses on black-box methods that need no parameter access, search the prompt space systematically, and keep prompts interpretable — [search snippet of survey](https://arxiv.org/html/2502.16923v1).
- The 5-part framework, from [survey HTML v2](https://arxiv.org/html/2502.16923v2):
  1. Seed prompts: manual, or induced by an LLM (APE etc.).
  2. Inference evaluation and feedback:
     - Numeric scores: accuracy, reward model, entropy, NLL.
     - LLM feedback, improving either a single candidate (SCULPT, PACE, CRISPO, Autohint) or multiple candidates (ProTeGi, TextGrad, PromptAgent, PREFER, SOS, StraGo).
     - Human feedback.
  3. Candidate generation:
     - Heuristic edits: Monte Carlo (ProTeGi, PromptAgent), genetic algorithms (SPRIG, CLAPS, LMEA, SOS, StraGo, PromptBreeder, EvoPrompt, AELP, GPS, PromptWizard), word edits, pruning.
     - Auxiliary trained NN: RL, fine-tuned LLMs, GANs.
     - Metaprompt design: OPRO, PE2, DAPO, AMPO.
     - Coverage-based: MOP, ensembles.
     - Program synthesis: DSPy, MIPRO, SAMMO, DLN.
  4. Filter and retain:
     - TopK greedy: ProTeGi, AELP, DSPy, OPRO.
     - UCB/bandits: ProTeGi, SPRIG; UCT for PromptAgent; LinUCB for AELP.
     - Region-based joint search: MOP.
     - Metaheuristic ensemble: PLUM.
  5. Iteration depth: fixed versus variable (GRIPS patience, PromptAgent reward threshold).
- Open challenges: task-agnostic APO; unclear mechanisms, including that LLM self-reflection can misidentify errors; system prompts and agents (SPRIG about 60 h versus ProTeGi about 10 min per task); multimodal APO — [survey HTML v2](https://arxiv.org/html/2502.16923v2).
- GEPA (July 2025) postdates the v2 text and is not in it — [survey HTML v2](https://arxiv.org/html/2502.16923v2).

**Cui et al., "A Survey of Automatic Prompt Optimization with Instruction-focused Heuristic-based Search Algorithm"**
- Wendi Cui, Zhuohang Li, Hao Sun, Damien Lopez, Kamalika Das, Bradley A. Malin, Sricharan Kumar, Jiaxin Zhang. arXiv 2502.18746, "Accepted to ACL 2025" (arXiv comment) — [arXiv](https://arxiv.org/abs/2502.18746). The ACL Anthology lists it as Findings of ACL 2025, pp. 22093–22111, under the title "Heuristic-based Search Algorithm in Automatic Instruction-focused Prompt Optimization: A Survey" — [ACL Anthology preview](https://preview.aclanthology.org/new-sigs/2025.findings-acl.1140/).
- Taxonomy axes: where optimization occurs, what is optimized, what criteria drive it, which operators generate new prompts, and which iterative search algorithms are applied — [arXiv abstract](https://arxiv.org/abs/2502.18746).

**Li et al., "A Survey of Automatic Prompt Engineering: An Optimization Perspective"**
- Wenwu Li, Xiangfeng Wang, Wenhao Li, Bo Jin. arXiv 2502.11560 (2025-02-17, no venue comment) — [arXiv](https://arxiv.org/abs/2502.11560).
- Formalizes prompt optimization as maximization over discrete, continuous and hybrid spaces. Organizes methods by optimization variables (instructions, soft prompts, exemplars), objectives and computational frameworks (FM-based, evolutionary, gradient, RL). Flags constrained optimization and agent-oriented prompt design as underexplored — [arXiv abstract](https://arxiv.org/abs/2502.11560).

### Inferences
- In the Ramnath taxonomy the proposal's only potentially distinctive element is inside "LLM feedback". It splits feedback into (i) evaluator scores and rubric critique, (ii) a separate critic producing root cause and action policy, and (iii) a generator conditioned on that policy. The survey has no sub-category for "explicit intermediate edit plan/policy", but PE2's step-by-step reasoning template and ProTeGi's gradient-then-edit separation are close (verified at abstract level here — [PE2](https://arxiv.org/abs/2311.05661); [ProTeGi](https://arxiv.org/abs/2305.03495)).
- Under Cui et al.'s axes: where = black-box API; what = instruction plus system prompt plus guardrails; criteria = LLM-judge score and rubric; operator = critic-guided LLM rewrite; search = greedy best-of-K over about 10 iterations.
- Li et al.'s "constrained optimization underexplored" point could support a guardrail-constrained framing, if the proposal makes guardrail preservation an explicit, measured constraint.

### Gaps
- No 2026 APO survey was found in this bounded search. One may exist; I did not search exhaustively.
- Cui et al.'s full taxonomy tables were not read beyond the abstract.

---

## Q5. Which methods already use K-candidate generation plus selection and explicit exploration/exploitation framing?

### Takeaway
Nearly all of them generate K candidates and then select. Explicit exploration/exploitation framing appears in OPRO (temperature and samples per step), EvoPrompt (APE as exploration versus ProTeGi as exploitation), PhaseEvo/SEE (phases alternating exploration and exploitation), GEPA (Pareto versus greedy), POLCA (priority queue) and bandit methods (ProTeGi UCB, PromptAgent MCTS/UCT). K-candidate plus selection with exploration/exploitation is therefore standard, not novel.

### Cited Findings
| Method | Optimizer sees | K-candidate generation | Selection | Explicit explore/exploit framing | Source |
|---|---|---|---|---|---|
| APE (2022) | demos plus scalar score | about 50 sampled instructions | top-k% filter, then best by score; optional resampling | no explicit framing (EvoPrompt later labels it exploration-heavy) | [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.01910); [EvoPrompt](https://arxiv.org/html/2309.08532v3) |
| ProTeGi/"APO" (EMNLP 2023) | minibatch errors, then NL "gradients" | edits plus paraphrases | beam search plus bandit selection | bandit (UCB); labelled exploitation-heavy by EvoPrompt | [arXiv](https://arxiv.org/abs/2305.03495); [survey](https://arxiv.org/html/2502.16923v2) |
| OPRO (ICLR 2024) | top-20 (instruction, score) pairs plus 3 exemplars | 8 per step | keep best-scoring in the trajectory | yes, via temperature and samples per step | [arXiv HTML](https://arxiv.org/html/2309.03409v3) |
| EvoPrompt (ICLR 2024) | parent prompts (score-only fitness) | N offspring per generation | roulette plus top-N (GA); greedy replacement (DE) | yes, discussed in comparison with APE/ProTeGi | [arXiv HTML](https://arxiv.org/html/2309.08532v3) |
| Promptbreeder (2023) | parent prompt plus mutation-prompt; no fitness values given to the LLM | population of 50 | binary tournament | implicit (diversity through mutation operators) | [arXiv HTML](https://arxiv.org/html/2309.16797) |
| PromptAgent (2023) | model errors, then error feedback | expanded child states | MCTS (UCT) | yes, planning/MCTS | [arXiv](https://arxiv.org/abs/2310.16427); [survey](https://arxiv.org/html/2502.16923v2) |
| PhaseEvo/SEE (ACL 2025) | instructions plus examples | LLM operators per phase | phase-dependent | yes, explicitly in the title | [arXiv](https://arxiv.org/abs/2402.11347) |
| COPRO (DSPy) | prior instructions plus scores | `breadth` per round | best per predictor (coordinate ascent) | temperature 1.4 for diversity | [source](https://raw.githubusercontent.com/stanfordnlp/dspy/main/dspy/teleprompt/copro_optimizer.py) |
| MIPRO (EMNLP 2024) | data/program summaries, demos, tips | N instruction and demo sets | TPE Bayesian surrogate on minibatches | yes, implicitly through Bayesian optimization | [arXiv HTML](https://arxiv.org/html/2406.11695v2) |
| SPRIG (ICLR 2026) | component edits | GA population | GA plus UCB (per survey) | not verified | [arXiv](https://arxiv.org/abs/2410.14826); [survey](https://arxiv.org/html/2502.16923v2) |
| MetaSPO (NeurIPS 2025) | incorrect responses, then LLM failure analysis | 9 system-prompt candidates; top-k user prompts | best across tasks | not verified | [arXiv HTML](https://arxiv.org/html/2505.09666v2) |
| GEPA (ICLR 2026 Oral) | traces plus textual feedback (rubrics, errors) | reflective mutation plus merge | minibatch acceptance plus Pareto sampling | yes, Pareto versus greedy | [arXiv HTML](https://arxiv.org/html/2507.19457v2) |
| C-Evolve (ICLR 2026) | prompts; group voting score | island EA | voting-score fitness | yes, diversity via islands | [arXiv](https://arxiv.org/abs/2509.23331) |
| POLCA (2026 preprint) | numeric rewards plus text feedback, LLM summarizer | many candidates | priority queue plus ε-Net | yes, explicitly | [arXiv](https://arxiv.org/abs/2603.14769) |

### Inferences
- The proposal's "K candidates, select one, roughly 10 iterations" is greedy best-of-K hill climbing. Within this lineage that is the simplest selection scheme. GEPA's ablation directly measures it as inferior to Pareto selection on Qwen3 8B. Any "exploration/exploitation" claim by the proposal would need its own ablation over K and over selection rules.
- The defensible novelty surface is narrow. Candidates: (a) an explicit structured "action policy" intermediate, with an ablation against fused reflect-and-rewrite; (b) guardrail-constrained editing of System + User + security text; (c) the Korean industrial call-summary setting with a rubric-based LLM judge. Each needs evidence beyond an OPRO-only comparison. Baselines expected by 2025–26 standards: ProTeGi or TextGrad, GEPA, a zero-shot/no-optimization control, and ideally MetaSPO-style failure-analysis generation.

### Gaps
- ProTeGi, PromptAgent, PE2 and TextGrad were verified only at abstract level here, being outside this file's main scope. Their beam width, number of gradients and cost were not extracted.
- SPRIG's selection details are taken from the survey's classification, not from the SPRIG paper.
- Whether any paper uses a named "root cause analysis" stage producing an "action policy" was not searched specifically. A targeted search for terms like "root cause" and "prompt optimization" is recommended for the feedback-lineage researcher.
