# Evaluation standards, critiques and open gaps in black-box APO (2023–2026): what a critic-based APO paper must show

Scope note: compiled 2026-10-20 by a research subagent. The search budget was bounded, at about 28 tool calls. Venue status is marked for each paper as (a) verified in this session from arXiv comments, ACL Anthology, PMLR or AAAI pages, or (b) "venue not verified in this session". Many 2026 items are arXiv preprints that have not been peer reviewed, and their numbers are the authors' own claims. No OpenReview review thread for an APO paper was retrieved, so statements about what reviewers would require are inferences. They are labeled as such and are not quotes from reviews.

## Q1. Standard benchmarks, protocols, splits and sample sizes

### Takeaway
The canonical black-box APO setups are GSM8K and BBH (OPRO-style: a small train slice for optimization and the rest for test), Instruction Induction / BIG-Bench (APE lineage), classification sets (ProTeGi lineage), and since 2025 compound-system or agentic tasks (HotpotQA, HoVer, IFBench, PUPA, AIME) in the DSPy/GEPA lineage. I found no published APO work on Korean benchmarks or Korean dialogue summarization.

### Cited Findings
- OPRO (Yang et al., ICLR 2024, venue verified via arXiv comments) quotes: "we randomly sample 3.5% examples from the GSM8K training set" for optimization. For BBH: "For each task, we utilize a subset of 20% examples for prompt optimization, and the rest examples are for testing." The default is "200 steps", and at each step the optimizer is prompted "8 times to generate 8 instructions". Optimizers were PaLM 2-L (pre-trained and instruction-tuned), text-bison, gpt-3.5-turbo and gpt-4. Scorers were PaLM 2-L and text-bison — [OPRO arXiv HTML v3](https://arxiv.org/html/2309.03409v3); [arXiv abs](https://arxiv.org/abs/2309.03409)
- OPRO itself reports a generalization gap: "our training accuracies are often 5%-20% higher than our test accuracies". It also notes that the method "sometimes results in optimization instability and large variance" — [OPRO arXiv HTML v3](https://arxiv.org/html/2309.03409v3)
- EvoPrompt (ICLR 2024, verified via arXiv comments) evaluates on 31 datasets covering language understanding, generation and BBH, with GPT-3.5 and Alpaca as task models. It reports up to 25% improvement on BBH. The search snippet did not name SAMSum explicitly, so the claim that EvoPrompt uses SAMSum is unverified here — [EvoPrompt arXiv](https://arxiv.org/abs/2309.08532v3)
- GEPA (ICLR 2026 Oral, verified via arXiv comments) uses six benchmarks: HotpotQA, IFBench, HoVer, PUPA, AIME-2025 and LiveBench-Math. Task models are Qwen3 8B (open-weight) and GPT-4.1 Mini, under "a standard train/validation/test split". The split sizes are in an appendix I did not read — [GEPA arXiv HTML](https://arxiv.org/html/2507.19457); [GEPA abs](https://arxiv.org/abs/2507.19457)
- MIPRO (Opsahl-Ong et al., EMNLP 2024 per ACL Anthology listing) uses multi-stage LM programs. The v2 abstract reports that it beats baselines on "five of seven" programs using Llama3-8B, by up to 13% accuracy. The v1 abstract said five of six programs — [arXiv 2406.11695](https://arxiv.org/abs/2406.11695v1); [ACL Anthology author page](https://aclanthology.org/people/krista-opsahl-ong/unverified/)
- "Are LLMs Good Prompt Optimizers?" (Ma et al., arXiv 2402.02101, venue not verified) uses BIG-bench Object Counting, Navigate, Snarks and Question Selection, with GPT-4 as optimizer and GPT-3.5-Turbo and Llama-2-70B-chat as targets — [arXiv HTML](https://arxiv.org/html/2402.02101)
- CriSPO (AAAI 2025, verified via arXiv comments) is a critique-suggestion-guided APO for generation tasks. It covers 4 summarization and 5 QA datasets across 4 LLMs and reports a "3-4% ROUGE score improvement on summarization". The dataset names were not visible on the abstract page — [arXiv 2410.02748](https://arxiv.org/abs/2410.02748)
- Survey: Ramnath et al., "A Systematic Survey of Automatic Prompt Optimization Techniques" (EMNLP 2025 main per ACL Anthology preview listing 2025.emnlp-main.1681). Its evaluation-dataset table (Sec. 13.2) was not in the extracted text — [arXiv HTML](https://arxiv.org/html/2502.16923v1); [ACL Anthology preview](https://preview.aclanthology.org/credits/2025.emnlp-main.1681)
- Korean benchmarks: KMMLU is built from original Korean exams, and about one-fifth of its questions need Korean cultural knowledge. Chain-of-thought (CoT) reliably helped only HyperCLOVA X on KMMLU-Hard, while other models often lost accuracy. This suggests English prompt strategies may not transfer — [KMMLU arXiv](https://arxiv.org/pdf/2402.11548). KMMLU-Redux and KMMLU-Pro also exist — [arXiv 2507.08924](https://arxiv.org/pdf/2507.08924). The search found no APO paper evaluated on Korean benchmarks.

### Inferences
- For a GSM8K reproduction, the community default is OPRO's protocol: a small optimization slice taken from GSM8K train, with the full 1,319-item GSM8K test as the held-out test set. The test-set size is my knowledge, not re-verified here. For BBH, the default is a per-task 20/80 split. Reviewers will expect the optimization or dev data to be disjoint from the test data, and the selection data to be disjoint from both.
- The proposal's target domain is call summarization judged by an LLM. The closest public analogues are dialogue and summarization sets (SAMSum, DialogSum, XSum, CNN/DM, MeetingBank) scored with reference-based metrics. CriSPO is direct prior art for critique-guided APO on summarization. GSM8K alone does not test the summarization and rubric claim.

### Gaps
- I did not confirm exact GEPA split sizes, EvoPrompt's summarization dataset list, or CriSPO's dataset names; the relevant appendices were not read.
- I found no Korean-language APO benchmark or paper. Whether one exists (e.g., in Korean venues) is unverified.

## Q2. Baselines reviewers expect

### Takeaway
By 2025–2026 the baseline frontier has moved past OPRO. Recent papers compare against GEPA and MIPROv2, often in their strongest or heavy modes, and use APE, ProTeGi, EvoPrompt and TextGrad as older baselines. An OPRO-only comparison is below current norms.

### Cited Findings
- GEPA compares against MIPROv2, reporting over 10% better (e.g., +12% on AIME-2025). It also compares against GRPO RL fine-tuning, reporting 6% better on average and up to 20%, "while using up to 35x fewer rollouts" — [GEPA abs](https://arxiv.org/abs/2507.19457)
- The Error Taxonomy-Guided Prompt Optimization paper (arXiv 2602.00997, venue not verified) runs GEPA and MIPRO in heavy optimization mode to compare against "the strongest versions of these methods" — [arXiv 2602.00997](https://arxiv.org/pdf/2602.00997)
- ESPO (arXiv 2609.04197, preprint) uses COPRO, MIPROv2 and GEPA as baselines — [arXiv 2609.04197](https://arxiv.org/pdf/2609.04197)
- aPSF (arXiv 2604.06699) compares against DSPy under a budget-matched setup, with modest gains such as +0.20 on GSM8K — [arXiv 2604.06699](https://arxiv.org/html/2604.06699v1)
- Wan et al. (NeurIPS 2024, verified via NeurIPS virtual page): exemplar-selection strategies "as simple as random search" outperform state-of-the-art instruction-optimization methods applied to unoptimized seed instructions. The instruction-optimization baselines include APE and ProTeGi. A random-exemplar or exemplar-selection baseline is therefore a credible reviewer request — [NeurIPS 2024 poster](https://nips.cc/virtual/2024/poster/95758); [Google Research](https://research.google/pubs/teach-better-or-show-smarter-on-instructions-and-exemplars-in-automatic-prompt-optimization/)
- PromptWizard (Microsoft, arXiv 2405.18369) is feedback-driven critique and synthesis of instructions and examples, evaluated on 45 tasks. It claims fewer API calls, fewer tokens and lower cost. The arXiv page lists no peer-reviewed venue (MSR-TR) — [arXiv 2405.18369](https://arxiv.org/abs/2405.18369)
- TextGrad (arXiv 2406.07496) introduced "textual gradients". A secondary blog claims Nature publication, but I could not confirm a nature.com DOI — [arXiv](https://arxiv.org/abs/2406.07496v1); [secondary claim](https://www.morphllm.com/textgrad)
- CAPO (AutoML 2025 Methods Track, PMLR v293, verified) reports beating state-of-the-art discrete prompt optimizers in 11 of 15 cases, by up to 21 points. It is evolutionary with racing and a length penalty — [PMLR](https://proceedings.mlr.press/v293/zehle25a.html); [arXiv](https://arxiv.org/abs/2504.16005)

### Inferences
- For a critic/RCA method, reviewers are likely to expect these baselines:
  - The structurally closest reflective or critique methods: ProTeGi, TextGrad, PromptWizard, CriSPO and GEPA. All of them already turn error analysis into prompt edits, so the "critic" is not new per se.
  - A search-heavy method: OPRO and/or EvoPrompt.
  - The DSPy optimizer: MIPROv2.
  - Trivial baselines: CoT, a manual prompt, and resampling with APE or iterative APE.
- Without GEPA, ProTeGi/TextGrad and CriSPO among the baselines, a claim of a "higher-quality gradient" would likely be judged as compared against a weak, non-reflective baseline (OPRO uses scores only and no error feedback).

### Gaps
- I did not confirm venues for ProTeGi (Pryzant et al. 2023), APE (Zhou et al. 2023) or PromptWizard. My memory is EMNLP 2023 and ICLR 2023 for the first two, but this was not re-verified in this session.

## Q3. Cost and budget-matched comparison practices, and critiques of unfair comparison

### Takeaway
Budgets are increasingly reported as rollouts or calls to the task (subject) model, and recent 2026 work explicitly argues that GEPA and OPRO assume budgets that are impractical. No single canonical "unfair comparison" critique paper was found. Instead, budget-matched protocols and performance-vs-budget curves are becoming standard.

### Cited Findings
- GEPA reports rollout counts per benchmark against GRPO's 24,000. For GEPA+Merge they are, for example, HotpotQA 6,871, IFBench 3,593, PUPA 2,426 and AIME 1,839. GEPA plots performance vs. rollouts (Fig. 1; App. G) and notes that most of its budget goes to validation-set tracking rather than learning signal — [GEPA HTML](https://arxiv.org/html/2507.19457)
- BudgetAPO (arXiv 2610.05671, submitted Oct 2026, preprint) argues that GEPA and OPRO "assume hundreds to thousands of subject-model calls". It reports that at 250 calls GEPA returns the seed prompt unchanged in 86% of runs, versus 13% for BudgetAPO. On GPT-OSS-20B it reports that GEPA needs about 5x as many calls to match BudgetAPO's 100-call score. A search snippet said about 4.5x, so the figures differ across sources and versions. It uses seven benchmarks, five subject models, and Holm-corrected paired tests — [arXiv 2610.05671](https://arxiv.org/abs/2610.05671)
- The OPRO "Revisiting" paper recommends that future APO "consider both model capabilities and computational costs" — [arXiv 2405.10276](https://arxiv.org/pdf/2405.10276)
- The APEX paper (arXiv 2606.11459) sets baseline per-iteration evaluation budgets to |D| and |D|/2 — [arXiv 2606.11459](https://arxiv.org/pdf/2606.11459)
- POES (arXiv 2604.11328) reports that principled selection at k=20 evaluation examples matches naive evaluation at k=30–50, cutting tokens by 35–60% — [arXiv 2604.11328](https://arxiv.org/html/2604.11328)
- The Ramnath survey notes that LLM feedback adds inference cost through an extra LLM call. It flags system-prompt optimization (SPRIG) at about 60 hours versus about 10 minutes per task for ProTeGi — [Survey HTML](https://arxiv.org/html/2502.16923v1)
- PDO (arXiv 2510.13907) compares label-free optimizers under fixed judge-call budgets — [arXiv 2510.13907](https://arxiv.org/html/2510.13907v3)

### Inferences
- A critic/RCA agent plus K-candidate generation uses many more optimizer-side LLM calls and tokens per iteration than OPRO. Reviewers will very likely ask for comparisons at matched total budgets, counted three ways: task-model calls, optimizer/critic calls, and total tokens or dollars. They will also likely ask for quality-vs-budget curves rather than quality-vs-iteration curves. "Fewer iterations" is not a fair efficiency claim if each iteration costs more.

### Gaps
- I found no peer-reviewed paper whose sole contribution is a reanalysis showing that an APO method's advantage disappears under equal budget. I also retrieved no OpenReview review text.

## Q4. Variance and seed reporting, dev-set overfitting, and transfer across models

### Takeaway
Rankings of prompts selected on small dev sets are unstable. Train/test gaps of 5–20 points have been reported, and recent papers report mean ± std over at least 3 optimization seeds and treat within-std gaps as ties. Prompt-edit effects are task- and backbone-dependent.

### Cited Findings
- OPRO: training accuracy is often 5–20% higher than test accuracy — [OPRO HTML](https://arxiv.org/html/2309.03409v3)
- "On the Stability of Prompt Ranking in LLM Evaluation" (arXiv 2606.24381, preprint) reports that rankings shift substantially across seeds with small evaluation budgets, especially on GSM8K. At 50 evaluation examples, Spearman correlation ranges from 0.456 to 0.763 across models. It proposes lower-confidence-bound selection — [arXiv 2606.24381](https://arxiv.org/html/2606.24381)
- ESPO (preprint) reports mean ± std over 3 optimization seeds and treats within-std gaps on HotpotQA and PUPA as ties — [arXiv 2609.04197](https://arxiv.org/pdf/2609.04197)
- The GEPA tables visible to me report single values without seeds or CIs. This is an example where even an ICLR 2026 oral did not show seed variance in its main tables. The appendix was not fully read — [GEPA HTML](https://arxiv.org/html/2507.19457)
- The Ramnath survey warns that a single static evaluation set can bias selection, and that bandit or UCB selection is used to address this — [Survey HTML](https://arxiv.org/html/2502.16923v1)
- Gong & Wen (arXiv 2605.26655, preprint) find that optimizer gains often fail to carry across benchmarks and backbones. Complexity-increasing and meta-instructional edits associate negatively with math and multi-hop reasoning, while step-by-step and meta-cognitive edits associate positively with logical and sequential tasks. The analysis is observational, not causal — [arXiv 2605.26655](https://arxiv.org/abs/2605.26655)
- On transfer: GEPA prompts optimized with Qwen3 8B were transferred to GPT-4.1 Mini ("GEPA-Qwen-Opt"). GEPA's Merge step helped GPT-4.1 Mini but hurt Qwen3 8B on most tasks — [GEPA HTML](https://arxiv.org/html/2507.19457)
- MetaSPO uses a Llama 3.2 3B optimizer and evaluates on Llama 3.1 8B, Qwen 2.5 7B and GPT-4o mini. Its appendix reports that a larger optimizer (Llama 3.1 70B) scored higher — [arXiv 2505.09666](https://arxiv.org/html/2505.09666v1) **[Correction 2026-10-20, checked against arXiv HTML v2: the main-experiment optimizer is GPT-4o mini and the response (base) model is Llama 3.2 3B, not a Llama 3.2 3B optimizer.]**

### Inferences
- The proposal's evidence is 5 runs with mean/variance curves on in-house data. It needs test-set CIs or paired tests on a disjoint held-out test set, not dev curves. It also needs a cross-solver-model transfer table.

### Gaps
- I found no agreed minimum number of seeds. Three is common in recent preprints, but I found no venue guideline.

## Q5. Critiques and negative results

### Takeaway
Several studies undercut the premise that LLM reflection or critique gives a reliable "gradient". Reflection often misdiagnoses errors, and reflection on fake errors works about as well as on real ones. Resampling without reflection is competitive. Simple exemplar search beats instruction optimizers. Optimizing against an LLM judge is a known reward-hacking surface.

### Cited Findings
- Ma et al. (arXiv 2402.02101, venue not verified) found that LLM optimizers "struggle to identify the true causes of errors during reflection" and rely on prior knowledge. Even valid reflections often fail to yield good prompts in one refinement step — [arXiv abs](https://arxiv.org/abs/2402.02101). Further details:
  - "Pseudo" experiment: flipping predictions to create fake errors gave results comparable to real errors on Navigate, Question Selection and Snarks, and slightly lower only on Object Counting.
  - The average step repetition rate stays above 50% from step 2, meaning more than half of new feedback repeats earlier issues.
  - Iterative-APE, a resampling method with no reflection, is comparable to reflection-based methods on many tasks and generally beats OPRO.
  - Source: [arXiv HTML](https://arxiv.org/html/2402.02101)
- The Ramnath survey (EMNLP 2025) lists self-reflection failure modes as an open mechanism question: "incorrect error identification, prior biases, and semantic invalidity" — [Survey HTML](https://arxiv.org/html/2502.16923v1)
- Wan et al. (NeurIPS 2024): random-search exemplar selection outperforms state-of-the-art instruction optimizers — [NeurIPS 2024](https://nips.cc/virtual/2024/poster/95758)
- STEVE (arXiv 2609.23716, preprint): optimizing only on correct examples degrades below the initial baseline, which the authors read as noisy feedback acting like a random perturbation. Failure-only optimization improves at first, then degrades over many rounds, and prompts become "progressively more verbose and convoluted" — [arXiv 2609.23716](https://arxiv.org/html/2609.23716)
- R2PO (arXiv 2605.08315, preprint) is a Search-LLM + Critic-LLM design. It identifies "salience bias", where the critic fixates on one failure even when most rollouts succeed; in one variant this caused 76.6% of regressions on CartPole. This is an RL-policy setting, not text APO, and the figure comes from a search summary, not a full-paper check — [arXiv 2605.08315](https://arxiv.org/html/2605.08315v1)
- Revisiting OPRO (Findings of ACL 2024, verified via ACL Anthology) is covered in Q6.
- LLM-judge optimization risks:
  - Wahi (arXiv 2609.25848, preprint, single author) argues that optimizing against evaluator errors, including through persistent prompts, can hide flat or worsening task performance. It gives a distance-based bound on evaluator disagreement. Its specific prompt-optimization numbers were not visible — [arXiv 2609.25848](https://arxiv.org/abs/2609.25848)
  - A survey of reward hacking in agentic LLM systems notes that judge biases (position, verbosity, self-preference) become training signals inside optimization loops. It recommends testing evaluator-specific exploitation by swapping evaluators — [Springer 2026](https://link.springer.com/article/10.1007/s44163-026-01980-z)
  - A judge-calibration prompt tuned on a 15-repository subset fell from 80% to 51.9% agreement on the full 54-repository suite — [arXiv 2609.02246](https://arxiv.org/pdf/2609.02246)
  - Self-play against reference-free judges: "More Convincing, Not More Correct" — [arXiv 2607.05904](https://arxiv.org/pdf/2607.05904). Contents beyond the title and the snippet were not verified.
- Further LLM-judge APO titles found but not read: "When Gradients Collide: Failure Modes of Multi-Objective Prompt Optimization for LLM Judges" — [arXiv 2605.26046](https://arxiv.org/html/2605.26046); "Gradient-Guided Multi-Judge Prompt Optimization" (ACL 2026 long per URL) — [ACL Anthology PDF](https://aclanthology.org/2026.acl-long.1089.pdf)

### Inferences
- The proposal uses the same LLM judge as both the stopping signal (≥95) and the final metric. This is exactly the setup the reward-hacking literature flags, and reviewers will likely require several things:
  - a held-out judge from a different model family;
  - reference-based metrics, e.g., ROUGE/BERTScore on public summarization sets;
  - a human evaluation sample;
  - an analysis of judge–human agreement.
- The Ma et al. pseudo-error result is a ready-made falsification test for the "critic gives better gradient" claim. Reviewers who know it may ask whether the RCA output is grounded in the actual errors. A fake-error or shuffled-error control would answer that.

### Gaps
- I found no paper that directly measures "gains vanishing with strong solver models" as a primary result for instruction APO. The Revisiting-OPRO contrast (Gemini-Pro gains, small models do not) is the opposite direction, and the general "diminishing gains with stronger models" claim remains unverified here.

## Q6. APO with open-weight models as optimizer or solver, and how results differ from GPT-4-class

### Takeaway
The evidence is mixed. Plain OPRO with small open models (Llama-2, Mistral 7B) underperforms simple CoT baselines. Structured or guided methods (GEPA with Qwen3 8B, MIPRO with Llama3-8B, MePO, MetaSPO, PROPEL) report gains, and optimizer quality scales with model capability. Trajectory analyses show that weak optimizers drift and stagnate.

### Cited Findings
- Revisiting OPRO (Zhang, Yuan, Avestimehr; Findings of ACL 2024):
  - On GSM8K, OPRO with Llama-2-13b gets 31.24%, below Zero-shot-CoT (32.75%) and Few-shot-CoT (37.15%). Mistral 7B with OPRO gets 32.13% versus 38.13% for Few-shot-CoT. Gemini-Pro does gain (76.92% vs 71.29%).
  - Small models produce generic, CoT-like instructions. The authors say OPRO relies heavily on manual design at small scale and that clear direct instructions are a robust baseline.
  - The study excluded EvoPrompt and APO because of compute limits.
  - Sources: [arXiv 2405.10276](https://arxiv.org/pdf/2405.10276); [ACL Anthology](https://aclanthology.org/2024.findings-acl.100.pdf)
- GPO (Tang et al., AAAI 2025, verified via AAAI proceedings) reports that GPT-4 consistently finds better prompts than GPT-3.5-turbo as optimizer — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/34713); [arXiv 2402.17564](https://arxiv.org/pdf/2402.17564)
- GEPA uses open-weight Qwen3 8B as the task model and reports large gains over MIPROv2 and GRPO. Which model serves as the reflection LM was not visible in the text I read — [GEPA HTML](https://arxiv.org/html/2507.19457)
- MIPRO reports gains using Llama3-8B — [arXiv 2406.11695](https://arxiv.org/abs/2406.11695v1)
- MePO (arXiv 2505.09930, venue not verified) trains a lightweight optimizer on Qwen2.5-7B-Instruct and claims effective optimization "is not exclusive to" GPT-4-class models. For Llama3-8B it reports average 48.77 → 57.07 — [arXiv 2505.09930](https://arxiv.org/pdf/2505.09930)
- PROPEL (KnowledgeNLP workshop 2025 per ACL Anthology ID) targets 1–8B models with a responder, judge and optimizer. It found that a more powerful external LLM such as GPT-4 still helps as the feedback source, with the largest gains for Llama-3.2 1B — [ACL Anthology](https://aclanthology.org/2025.knowledgenlp-1.25.pdf)
- SPRIG uses Llama3.1-8B, Mistral-Nemo and Qwen2.5-7B for system-prompt optimization — [arXiv 2410.14826](https://arxiv.org/html/2410.14826v3)
- "What Makes an LLM a Good Optimizer?" (Zhang, Chen, Portet, Peyrard; Findings of ACL 2026, verified):
  - It collects trajectories for 15 LLMs across 8 tasks of LLM-guided evolutionary search.
  - Zero-shot problem-solving ability only partially explains final results.
  - Strong optimizers make frequent incremental improvements and localize; weak ones show semantic drift, occasional breakthroughs and then stagnation.
  - The 15 model names were not visible on the abstract page.
  - Source: [ACL Anthology](https://aclanthology.org/2026.findings-acl.1252/)
- BudgetAPO uses GPT-OSS-20B among its five subject models — [arXiv 2610.05671](https://arxiv.org/abs/2610.05671)

### Inferences
- A reproduction in which a local open-weight model serves as critic, solution generator and judge should expect weaker reflection than GPT-class models. It should also report separately the effect of the optimizer/critic model and the effect of the solver model, e.g., in a 2×2 design of a small vs. large critic crossed with a small vs. large solver. A null result with small critics would be consistent with the literature rather than a refutation of the method.

### Gaps
- I found no head-to-head study of open-weight vs. GPT-4-class models as the critic or RCA component specifically.

## Q7. Open problems from 2025–2026 surveys that a critic-based method could credibly target

### Takeaway
The surveyed open problems include task-agnostic or inference-time APO, the unclear mechanism of why prompt optimization and self-reflection work, system-prompt and multi-component agent optimization, multimodal APO, evaluation-set bias and selection noise, and low-budget operation. Of these, the "reliability of reflection" and "budgeted, noise-aware evaluation" gaps are the most natural fits for a critic method.

### Cited Findings
- The Ramnath et al. survey (EMNLP 2025) lists open problems in Sec. 9 — [Survey HTML](https://arxiv.org/html/2502.16923v1):
  - 9.1 Task-agnostic APO: "inference-time optimization of multiple unknown tasks is underexplored".
  - 9.2 Unclear mechanisms: "evil twin" prompts, and self-reflection failures through incorrect error identification, prior biases and semantic invalidity.
  - 9.3 System prompts and agents: scalability, and concurrent optimization of multiple agent components.
  - 9.4 Multimodal APO.
- Cui et al., "Automatic Prompt Optimization via Heuristic Search: A Survey" (arXiv 2502.18746) lists open challenges at the end. The search snippet says a version appeared in ACL 2025 Findings under a different title, which I did not verify. The challenge list itself was not read — [arXiv 2502.18746](https://web3.arxiv.org/abs/2502.18746)
- Low-budget regime and noise-aware evaluation are framed as open in BudgetAPO and POES — [BudgetAPO](https://arxiv.org/abs/2610.05671); [POES](https://arxiv.org/html/2604.11328)
- Task-conditioned edit selection is suggested as a direction by Gong & Wen — [arXiv 2605.26655](https://arxiv.org/abs/2605.26655)
- Error-taxonomy-guided optimization already exists as a 2026 preprint. This narrows the novelty of "root-cause categories → edits" — [arXiv 2602.00997](https://arxiv.org/pdf/2602.00997)

### Inferences
- A defensible critic-method contribution would need to show one of two things:
  - Measurably better diagnosis grounding than existing reflective optimizers (ProTeGi, TextGrad, GEPA, CriSPO), using a pseudo-error control in the style of Ma et al.
  - Better quality per unit budget.
- "Critic + candidate generation + selection" by itself overlaps ProTeGi (textual gradient → beam/bandit), PromptWizard (critique and synthesis), CriSPO (critique-suggestion for summarization) and GEPA (trace-level reflection with Pareto selection).

### Gaps
- I did not retrieve the 2026 survey literature beyond Ramnath and Cui. A 2026-specific APO survey may exist, but none was found in these searches.

## KQ-A. What reviewers would likely require for "the critic agent improves the optimization trajectory"

### Takeaway
I retrieved no reviewer text, so this section is inferred from the literature above. A credible claim needs ablations that isolate the critic, controls that test whether the diagnosis is grounded, budget-matched comparisons, an independent final evaluation, and robustness across models and seeds.

### Cited Findings
- The ablation pattern is established: GEPA ablates candidate selection, with Pareto sampling at +12.44% vs SelectBestCandidate +6.05% vs BeamSearch +5.11% on Qwen3 8B — [GEPA HTML](https://arxiv.org/html/2507.19457)
- Fake-error (pseudo) reflection and a no-reflection resampling baseline (Iterative-APE) have been used as controls showing that reflection adds little — [Ma et al. HTML](https://arxiv.org/html/2402.02101)
- Feedback-source ablations (correct-only vs. failure-only) show that feedback content matters and that long-horizon degradation can occur — [STEVE](https://arxiv.org/html/2609.23716)
- Budget-matched baselines and paired statistical tests appear in 2026 preprints — [BudgetAPO](https://arxiv.org/abs/2610.05671); [APEX](https://arxiv.org/pdf/2606.11459)
- Evaluator swapping is recommended for detecting evaluator-specific exploitation — [Springer survey](https://link.springer.com/article/10.1007/s44163-026-01980-z)

### Inferences
These are likely reviewer requirements, inferred and not quoted from reviews.
1. Critic ablations:
   - (a) No critic: raw failures and scores go straight to the solution generator, as in ProTeGi or OPRO-style feedback.
   - (b) Critic outputs diagnosis only, vs. diagnosis plus action policy.
   - (c) K=1 vs. K candidates with selection, to separate the critic's effect from best-of-K search.
   - (d) Fake or shuffled error inputs, the Ma et al. pseudo control.
2. Equal budget: performance vs. cumulative task-model calls, optimizer/critic calls and tokens. Also iterative resampling (APE) with the same number of candidates.
3. Baselines: GEPA, MIPROv2, ProTeGi/TextGrad, PromptWizard or CriSPO (for summarization), and OPRO, plus a CoT/manual prompt and a random exemplar-selection baseline.
4. Evaluation:
   - Public benchmarks with disjoint opt/dev/test splits.
   - For summarization: reference metrics plus a held-out judge from a different model family, and a human check.
   - The optimization judge must not be the only final metric.
5. Robustness: at least 3 seeds with CIs or paired tests, multiple solver models (open and closed), and multiple critic/optimizer models.
6. Mechanism evidence that the RCA is "higher quality": e.g., agreement with annotated error causes, or a measured relation between edit-type and improvement.

### Gaps
- No OpenReview reviews of accepted or rejected APO papers were retrieved within budget. Direct reviewer language remains unverified.

## KQ-B. Papers that measure convergence speed or trajectory quality as a primary metric

### Takeaway
Trajectory or efficiency measured as a function of budget (rollouts or calls) is common. GEPA, BudgetAPO and POES do this, and the Findings of ACL 2026 trajectory-analysis paper treats trajectory characteristics as a primary object of study. "Iterations to converge" alone is rarely the primary metric, and it is confounded with per-iteration cost.

### Cited Findings
- GEPA plots performance vs. rollouts — [GEPA HTML](https://arxiv.org/html/2507.19457)
- BudgetAPO measures calls-to-match and the seed-return rate at fixed budgets — [arXiv 2610.05671](https://arxiv.org/abs/2610.05671)
- "What Makes an LLM a Good Optimizer?" (Findings of ACL 2026) characterizes trajectories by incremental-improvement frequency, semantic localization or drift, breakthroughs or stagnation, and novelty — [ACL Anthology](https://aclanthology.org/2026.findings-acl.1252/)
- Ma et al. define an "Average Step Repetition Rate" of feedback across steps, staying above 50% from step 2 — [arXiv HTML](https://arxiv.org/html/2402.02101)
- STEVE documents multi-round degradation and verbosity growth — [arXiv 2609.23716](https://arxiv.org/html/2609.23716)

### Inferences
- A "higher-quality gradient" claim could be operationalized with these metrics:
  - per-step improvement probability on a held-out set;
  - regression rate;
  - feedback repetition rate (Ma et al.);
  - prompt-length growth (STEVE);
  - quality at matched cumulative budget.
- A plain "converges in fewer iterations" claim is not enough.

### Gaps
- The formal metric definitions in the ACL 2026 trajectory paper were not read.

## KQ-C. Can small or open-weight LLMs serve as prompt optimizers?

### Takeaway
Plain OPRO with small models fails to beat CoT baselines (Findings of ACL 2024). Reflection quality is questionable even with GPT-4 (Ma et al.). Guided or trained small optimizers report gains (MePO, MetaSPO, PROPEL), and stronger feedback models still help.

### Cited Findings
- Revisiting OPRO: the numbers are in Q6 — [arXiv 2405.10276](https://arxiv.org/pdf/2405.10276)
- Ma et al. (GPT-4 optimizer): reflection misidentifies causes, and the pseudo-error control is comparable — [arXiv HTML](https://arxiv.org/html/2402.02101)
- GPO: a GPT-4 optimizer is better than GPT-3.5 — [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34713)
- MePO, MetaSPO and PROPEL report gains with small or open optimizers under guidance — [MePO](https://arxiv.org/pdf/2505.09930); [MetaSPO](https://arxiv.org/html/2505.09666v1); [PROPEL](https://aclanthology.org/2025.knowledgenlp-1.25.pdf)
- Optimizer ability is only partly explained by zero-shot task ability (15 LLMs) — [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1252/)

### Inferences
- The user's plan to reproduce on GSM8K with local open-weight models faces a known risk: an OPRO baseline and small critics may both perform near CoT. A reproduction should include CoT and few-shot-CoT baselines, and ideally one stronger open-weight optimizer, e.g., a 70B-class or gpt-oss-class model, so that a null result can be attributed to critic capacity rather than to the method.

### Gaps
- The published venue of Ma et al. (2402.02101) and MePO was not confirmed.
- I found no study that reproduces critic- or RCA-style APO specifically with local open-weight critics.
