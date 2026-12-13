# Black-box APO with an explicit critique / reflection / "textual gradient" step between evaluation and rewriting (prior art for the critic-separated POC)

Scope note: primary sources were read as arXiv full text (PDFs downloaded and text-extracted on 2026-10-20). Venue status is marked "verified" only where an official proceedings or journal page was checked in this pass. Anything else is marked unverified. All quotes and numbers come from the cited paper. "Inference" bullets are my reasoning, not source claims.

## Q1. Core critique / textual-gradient APO methods: exact pipelines, evidence the critic sees, candidate selection, tasks, baselines, gains

### Takeaway
Since 2023, the leading feedback-based APO methods have put an LLM "diagnosis" call (gradient, error feedback, critique) before a separate LLM "rewrite" call. That holds for ProTeGi, PromptAgent, TextGrad, PromptWizard, ERM, CriSPO and PACE. Several of them already ask the critic for prescriptive edit suggestions, not just a diagnosis (PromptAgent, TextGrad, ERM, CriSPO, PE2). CriSPO (AAAI 2025) is the closest single match to the POC. It has a separate critique-suggestion call, an OPRO-style optimizer, conversation/meeting summarization tasks, and an ablation against OPRO.

### Cited Findings

**ProTeGi: "Automatic Prompt Optimization with 'Gradient Descent' and Beam Search"**
- Authors are Reid Pryzant, Dan Iter, Jerry Li, Yin Tat Lee, Chenguang Zhu and Michael Zeng (Microsoft Azure AI). arXiv 2305.03495 (v2 dated 19 Oct 2023). It is commonly cited as EMNLP 2023, but this pass did not check the Anthology page, so the venue is unverified. — [arXiv](https://arxiv.org/abs/2305.03495)
- The pipeline uses "a pair of static LLM prompts". The first, ∇, takes the current prompt and its errors on a minibatch and produces "a natural language summary of p0's flaws". That summary is the "gradient". The second, δ, "must always take the gradient g and current prompt p0, then perform an edit… i.e. fix the problems". A third LLM call (LLM_mc) adds paraphrase ("monte carlo") successors. — [arXiv](https://arxiv.org/abs/2305.03495)
- The gradient template is diagnosis only: "But this prompt gets the following examples wrong: {error_string} give {num_feedbacks} reasons why the prompt could have gotten these examples wrong." The edit template receives the errors plus "the problem with this prompt is that {gradient}" and writes {steps_per_gradient} improved prompts. — [arXiv](https://arxiv.org/abs/2305.03495)
- Search and selection: beam search with beam width 4 for 6 steps and a minibatch of 64. Errors are grouped 4 at a time, with 4 gradients per group, one edit per gradient and 2 MC paraphrases. Eight successors per parent are sampled before bandit selection. Candidates are selected by best-arm identification (UCB, UCB-E, Successive Rejects, Successive Halving). UCB-style selection worked best. — [arXiv](https://arxiv.org/abs/2305.03495)
- Tasks were classification only (Jailbreak, Ethos, Liar, ArSarcasm; binary F1; 50 dev and 150 test; gpt-3.5-turbo). The paper says the method "could be applied to… summarization" but ran no generative experiments. — [arXiv](https://arxiv.org/abs/2305.03495)
- Baselines were MC/APE, RL (GrIPS/TEMPERA-style) and AutoGPT. There was no OPRO baseline (OPRO is concurrent work). ProTeGi beat MC by 3.9%, RL by 8.2%, the initial prompt by 15.3% and AutoGPT by 15.2% on average. Test performance peaked at around 3 steps, after which it overfit. — [arXiv](https://arxiv.org/abs/2305.03495)

**PE2: "Prompt Engineering a Prompt Engineer"**
- Authors are Qinyuan Ye, Maxamed Axmed, Reid Pryzant and Fereshte Khani (USC/Microsoft). Findings of ACL 2024, pp. 355–385 (verified via the Anthology/DOI listing). arXiv 2311.05661. — [arXiv](https://arxiv.org/abs/2311.05661); [ACL Anthology (DOI 10.18653/v1/2024.findings-acl.21)](https://doi.org/10.18653/v1/2024.findings-acl.21)
- Diagnosis and rewrite happen inside one meta-prompt: "Step 1 Examine the prompt and a batch of examples; Step 2 Propose a new prompt based on your reasoning". A step-by-step template asks, per example, "Output is correct? / Prompt describing the task correctly? / Necessary to edit the prompt? / If yes, suggestions on prompt editing?". The output is therefore a per-example diagnosis plus prescriptive suggestions, followed by a rewrite. — [arXiv](https://arxiv.org/abs/2311.05661)
- Ablation on dev sets (MultiArith / GSM8K): PE2 scored 92.0 / 68.0. Removing the step-by-step reasoning template (the per-example diagnosis and suggestion step) gave 87.0 / 61.0. APO (ProTeGi) scored 86.0 / 60.0 and Iterative APE 89.0 / 66.0. Back-tracking and hard-negative sampling were "slightly positive". — [arXiv](https://arxiv.org/abs/2311.05661)
- The authors explicitly did not compare directly with OPRO: "Due to access and budget constraints, we are unable to make direct comparison with OPRO." They describe PE2/APO as producing explicit "gradients" and OPRO as closer to in-context RL. — [arXiv](https://arxiv.org/abs/2311.05661)
- Tasks: MultiArith, GSM8K, 14 Instruction Induction tasks, BBH, counterfactual tasks, and a production prompt of more than 5,000 tokens (hierarchical multi-label classification). Reported gains are +6.3% over "let's think step by step" on MultiArith, +3.1% on GSM8K and +6.9% on counterfactual tasks. — [arXiv](https://arxiv.org/abs/2311.05661)

**PromptAgent: "Strategic Planning with Language Models Enables Expert-Level Prompt Optimization"**
- Authors are Xinyuan Wang, Chenxi Li, Zhen Wang, Fan Bai, Haotian Luo, Jiayou Zhang, Nebojsa Jojic, Eric Xing and Zhiting Hu. arXiv 2310.16427 (v2, Dec 2023). It is commonly cited as ICLR 2024, but the venue was not verified in this pass. — [arXiv](https://arxiv.org/abs/2310.16427)
- Two meta-prompts run on the optimizer LLM (GPT-4), with GPT-3.5 as the base model.
  - Meta-prompt 1 ("Summarize errors and suggest improvements") sees the current prompt and wrong examples. It asks: "provide comprehensive and different reasons why the prompt leads to the wrong answer. At last… summarize and list all the aspects that can improve the prompt." The output is diagnosis plus improvement aspects.
  - Meta-prompt 2 (state transition) sees the current prompt, the errors, that error feedback and "the trajectory of prompts" along the MCTS path, and generates new prompt(s).
  — [arXiv](https://arxiv.org/abs/2310.16427)
- Error feedback is the MCTS "action" and the prompt is the "state". Reward is accuracy on a held-out split of the training data, and the search runs 12 MCTS iterations. Search ablation (average over 5 tasks): MCTS 0.754 vs Greedy 0.698, Beam 0.697 and MC 0.635, with the same action generation in each. — [arXiv](https://arxiv.org/abs/2310.16427)
- Tasks: 6 BBH tasks, NCBI, Biosses, MedQA, Subj, TREC and CB (classification/QA/NER). Baselines: human prompts, CoT, GPT Agent and APE. There was no OPRO baseline. On BBH the reported relative gains are 28.9%, 9.5% and 11.2% over human ZS, CoT and APE. — [arXiv](https://arxiv.org/abs/2310.16427)

**TextGrad: arXiv title "TextGrad: Automatic 'Differentiation' via Text"; Nature title "Optimizing generative AI by backpropagating language model feedback"**
- Authors are Yuksekgonul, Bianchi, Boen, Liu, Lu, Huang, Guestrin and Zou (Stanford). Nature 639, 609–616 (2025), DOI 10.1038/s41586-025-08661-4 (verified via the RePEc listing and a Stanford announcement). arXiv 2406.07496. — [RePEc/Nature record](https://ideas.repec.org/a/nat/nature/v639y2025i8055d10.1038_s41586-025-08661-4.html); [Stanford DBDS](https://dbds.stanford.edu/zou-groups-textgrad-method-for-self-improving-generative-ai-is-published-in-nature); [arXiv](https://arxiv.org/abs/2406.07496)
- There are three LLM roles. (i) The loss is an LLM evaluation, e.g. criticisms of the output. (ii) The backward/gradient call, ∇LLM, is instantiated as "Below are the criticisms on {y}: … Explain how to improve {x}", and the feedback "describes how to modify the variable", so it is prescriptive. (iii) The optimizer, TGD.step, is instantiated as "Below are the criticisms on {x}: … Incorporate the criticisms, and produce a new variable." These are separate calls. The paper adds "batch", "momentum" and "constrained" variants. — [arXiv](https://arxiv.org/abs/2406.07496)
- Prompt optimization setup: the gpt-3.5-turbo-0125 system prompt is optimized with gpt-4o as the "gradient engine", using batch size 3 for 12 iterations. A prompt update is accepted only if validation accuracy improves.
  - Object Counting: CoT 77.8, DSPy BFSR 84.9, TextGrad 91.9.
  - Word Sorting: 76.7 / 79.8 / 79.8.
  - GSM8K: 72.9 / 81.1 / 81.1.
  - Baselines were only zero-shot CoT and DSPy, with no OPRO or APE.
  — [arXiv](https://arxiv.org/abs/2406.07496)
- Trace's authors note that TextGrad's LLM calls scale "linear to the graph's size", whereas OptoPrime makes "a single call to LLM in each optimization step". — [Trace arXiv](https://arxiv.org/abs/2406.16218)

**PromptWizard: "Task-Aware Prompt Optimization Framework"**
- Authors are Eshaan Agarwal, Joykirat Singh, Vivek Dani, Raghav Magazine, Tanuja Ganu and Akshay Nambi (Microsoft Research India). arXiv 2405.18369 (v2, Oct 2024). No peer-reviewed venue was found; treat it as a preprint. Official code is at microsoft/PromptWizard. — [arXiv](https://arxiv.org/abs/2405.18369)
- Pipeline: MutateComponent (thinking-style mutations) → ScoringComponent (minibatch of 5 examples, "traditional metrics like F1 score or an LLM as an evaluator, PW supports both") → CritiqueComponent ("reviews where the prompt succeeded and failed", "identifies weaknesses and gaps") → SynthesizeComponent ("uses the critique's feedback to refine the best prompt"). The same critique/synthesize pair is also used for few-shot example synthesis. Critique and synthesize are separately counted LLM calls (hyperparameters inst_critique and synthesize). — [arXiv](https://arxiv.org/abs/2405.18369)
- Ablation (GSM8K / Ethos): full 95.4 / 89.4. Removing "Critique and Synthesize" gave 90.9 / 86.9, and the paper says critique "improves accuracy by 3-5". Removing "Mutation and Scoring" gave 95.2 / 87.1. Removing reasoning on few-shot examples gave 45.9 / 87.6. — [arXiv](https://arxiv.org/abs/2405.18369)
- Cost: 69 API calls per task, against roughly 18,600 for PromptBreeder and 5,000 for EvoPrompt. Evaluated on 45 tasks (19 BBII, 23 BBH, GSM8K, AQUARAT, SVAMP) with 25 training examples. Baselines were Instinct, InstructZero, PromptBreeder, EvoPrompt and APE. OPRO was discussed but was not a main-table baseline. — [arXiv](https://arxiv.org/abs/2405.18369)

**ERM: "Efficient and Accurate Prompt Optimization: the Benefit of Memory in Exemplar-Guided Reflection"**
- Authors are Cilin Yan, Jingyun Wang, Lin Zhang, Ruihui Zhao, Xiaopu Wu, Kai Xiong, Qingsong Liu, Guoliang Kang and Yangyang Kang (Beihang/ByteDance/ZJU). ACL 2025 main, long papers, Anthology ID 2025.acl-long.37 (verified). arXiv 2411.07446. — [ACL Anthology](https://aclanthology.org/2025.acl-long.37/); [arXiv](https://arxiv.org/abs/2411.07446)
- Pipeline:
  - An "instructive meta-prompt" first has the optimizer select representative wrong samples and write detailed solution processes for them (exemplars).
  - It then generates n_f feedbacks that "offer insights on example predictions and suggestions on modification of the prompt", i.e. diagnosis plus prescription.
  - A separate optimization meta-prompt produces a refined prompt "for each feedback". Selection uses ProTeGi-style beam search on validation.
  - Feedback Memory stores all feedbacks with priority scores, applies selective "forgetting", and periodically re-injects high-priority feedbacks.
  - An Exemplar Factory stores and filters exemplars.
  — [arXiv](https://arxiv.org/abs/2411.07446)
- Setup: GPT-4o optimizer and Doubao-Pro task model. Third-party baseline numbers (zero-shot):

  | Task (metric) | ProTeGi | OPRO | ERM |
  |---|---|---|---|
  | LIAR (F1) | 58.5 | 47.9 | 68.6 |
  | BBH-navigate (F1) | 73.6 | 75.7 | 86.1 |
  | ETHOS (F1) | 96.5 | 93.5 | 98.0 |
  | ArSarcasm (F1) | 84.1 | 84.5 | 85.1 |
  | WebNLG (generative, ROUGE-L) | 55.7 | 51.9 | 59.6 |
  | GSM8K (Acc) | 91.0 | 90.7 | 93.3 |
  | WSC (Acc) | 80.0 | 83.3 | 86.0 |

  ERM reports needing roughly half of ProTeGi's optimization steps. — [arXiv](https://arxiv.org/abs/2411.07446)
- Ablation on LIAR: the instructive reflection meta-prompt adds +4.4 F1 and the memory mechanisms add a further +5.7. Storing feedback without filtering "does not improve performance". — [arXiv](https://arxiv.org/abs/2411.07446)

**AutoHint: "Automatic Prompt Optimization with Hint Generation"**
- Authors are Hong Sun et al. (Microsoft). Published at the LLM4AI'23 workshop co-located with KDD 2023, per the paper's footer. arXiv 2307.07415. — [arXiv](https://arxiv.org/abs/2307.07415)
- The method "first instructs a LLM to deduce new hints for selected samples from incorrect predictions, and then summarizes from per-sample hints and adds the results back to the initial prompt". That is two stages: per-sample diagnosis/hint, then aggregation and append. It was evaluated on BIG-Bench Instruction Induction (classification-style). — [arXiv](https://arxiv.org/abs/2307.07415)

**CriSPO: "Multi-Aspect Critique-Suggestion-guided Automatic Prompt Optimization for Text Generation". This is the closest prior art for the POC.**
- Authors are Han He, Qianchu Liu, Lei Xu, Chaitanya Shivade, Yi Zhang, Sundararajan Srinivasan and Katrin Kirchhoff (Amazon AWS AI Labs). AAAI 2025 (verified: AAAI OJS, DOI 10.1609/aaai.v39i22.34575). arXiv 2410.02748. Code is at amazon-science/CriSPO. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/34575); [arXiv](https://arxiv.org/abs/2410.02748)
- Each iteration has these steps:
  1. Run the task LLM on the training set and compute a metric.
  2. A separate LLM_crit call applies a "multi-aspect critique-suggestion meta-prompt". It identifies aspects, compares generations with references along each aspect, writes critiques, and writes "suggestions – specific edits on the task prompt to rectify each flaw".
  3. Pick the top-K past prompts.
  4. A "receptive optimizer" (LLM_opti) generates the next candidate.
  — [arXiv](https://arxiv.org/abs/2410.02748)
- The authors frame the separation explicitly: "As opposed to Pryzant et al. (2023), we decoupled the edit suggestion module from the new prompt generation process… we pack a history of critiques and suggestions into the receptive optimizer". The optimizer "improves over the OPRO optimizer meta-prompt" by adding critiques and suggestions to the trajectory of (prompt, score). It uses CoT: compare high- and low-score prompts, "elicit general ideas", then draft a new prompt. — [arXiv](https://arxiv.org/abs/2410.02748)
- Tasks were generative: CNN/DailyMail, SAMSum (messenger-like conversation summarization), MeetingBank and ACI-Bench (clinical dialogue-to-note), plus 5 QA datasets. Models were Claude Instant, Claude 3 Sonnet, Mistral 7B and Llama3 8B. OPRO and manual prompts were the baselines. — [arXiv](https://arxiv.org/abs/2410.02748)
- Average ROUGE-1 over the summarization tasks, OPRO → CriSPO: Claude Instant 40.4 → 44.7, Claude3 Sonnet 42.2 → 46.8, Mistral 7B 38.4 → 41.4. Mistral on SAMSum was an exception (OPRO 37.9 vs CriSPO 37.6). Human evaluation on 20 SAMSum examples × 3 annotators gave Manual 0.58, OPRO 0.59, CriSPO 0.63. — [arXiv](https://arxiv.org/abs/2410.02748)
- Ablation (SAMSum, Claude Instant, ROUGE-1, 3 runs):

  | Configuration | ROUGE-1 (± sd) |
  |---|---|
  | Full | 44.4 ± 1.9 |
  | Without critique-suggestion | 42.8 |
  | Without CoT | 43.9 |
  | Without flexible template | 42.2 |
  | Without critique-suggestion and CoT | 37.4 |
  | OPRO | 38.1 |
  | Free multi-aspect critique | 44.4 |
  | "No multi-aspect" (generic comparison, "in line with… Pryzant") | 41.1 |
  | Predefined aspects (verbosity, comprehensiveness, precision, style) | 44.5 |

  — [arXiv](https://arxiv.org/abs/2410.02748)
- Cost: there are 100 iterations, and each one fully evaluates the candidate on 50–200 training examples. The paper says it "costs significant amounts of LLM API tokens and time", and RAG settings took "up to 2 days". — [arXiv](https://arxiv.org/abs/2410.02748)
- CriSPO's critic compares generations with gold references. It does not use a reference-free rubric judge. — [arXiv](https://arxiv.org/abs/2410.02748)

**OPRO, the POC's only baseline, for contrast: "Large Language Models as Optimizers"**
- Authors are Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou and Xinyun Chen (Google DeepMind). arXiv 2309.03409. — [arXiv](https://arxiv.org/abs/2309.03409)
- The meta-prompt contains the "optimization trajectory", i.e. past solutions "and their optimization scores, sorted in the ascending order", plus task exemplars. There is no explicit error analysis or critique step. — [arXiv](https://arxiv.org/abs/2309.03409)

### Inferences
- Inference: every structural element the POC claims is present in peer-reviewed prior art. That covers (a) a separate critic call that diagnoses failures in the prompt, (b) prescriptive "how to edit" output, (c) a separate rewriter that conditions on the prompt, the evaluation and the critique, (d) K candidates plus selection, and (e) iteration until a threshold or budget is reached. The clearest single precedent is CriSPO, which also targets summarization and directly shows "critique-suggestion + optimizer > OPRO" with an ablation. ProTeGi, PromptAgent, TextGrad, PromptWizard and ERM supply the other parts.
- Inference: the POC's "action policy" is functionally the same as PromptAgent's "aspects that can improve the prompt", TextGrad's "Explain how to improve", ERM's "suggestions on modification of the prompt", CriSPO's "suggestions – specific edits on the task prompt" and PE2's "suggestions on prompt editing". Renaming it does not by itself make it new.
- Inference: what the POC can plausibly claim is narrower. It optimizes against a reference-free single LLM judge with 5 rubric criteria rather than gold references. It works with fixed security/guardrail text that must be preserved. Its domain is Korean call summaries. Each of these is an application or setting difference, not a new mechanism, and each needs its own evidence.

### Gaps
- ProTeGi (EMNLP 2023) and PromptAgent (ICLR 2024) venues were not verified against official pages in this pass. PromptWizard has no confirmed peer-reviewed venue.
- PromptWizard's exact critique prompt template was not extracted. The prose says it identifies "weaknesses and gaps", but whether it explicitly asks for edit directions was not checked against the repository.
- AutoHint was read only at the abstract and intro level. Its baselines and numbers were not extracted.

## Q2. Other close relatives: self-refinement, agent reflection, compound-system optimizers, critic/actor and label-free variants

### Takeaway
Outside "pure" APO, the evaluator → reflector → actor split is old: Reflexion (2023) and Self-Refine (2023) both have it. Program optimizers (Trace/OptoPrime, GEPA, LLM-AutoDiff) generalize it. Some of them merge diagnosis and rewrite into one call (OptoPrime, GEPA), and GEPA (ICLR 2026) shows a strong system can do diagnosis and rewrite in a single reflection call. Actor-critic and reviewer-author prompt editors (PACE, Evoke) and label-free judge-driven optimizers (SPO, PDO) cover the "LLM judge instead of labels" corner.

### Cited Findings
- **Self-Refine** (Madaan et al., 2023, arXiv 2303.17651): a FEEDBACK → REFINE loop on outputs, not prompts. Feedback is prompted to be "actionable and specific", defined as containing "a concrete action that would likely improve" the output. In the ablation (SELF-REFINE feedback / generic feedback / no feedback):

  | Task | SELF-REFINE feedback | Generic feedback | No feedback |
  |---|---|---|---|
  | Code Optimization | 27.5 | 26.0 | 24.8 |
  | Sentiment Reversal | 43.2 | 31.2 | 0 |
  | Acronym Generation | 56.4 | 54.0 | 48.0 |

  — [arXiv](https://arxiv.org/abs/2303.17651)
- **Reflexion** (Shinn et al., arXiv 2303.11366): "three distinct models: an Actor… an Evaluator model… that scores the outputs… and a Self-Reflection model… which generates verbal reinforcement cues", stored in episodic memory. It optimizes agent trajectories or answers, not a reusable task prompt. — [arXiv](https://arxiv.org/abs/2303.11366)
- CriSPO's authors explicitly separate these output-revision methods from APO: "these self-reflection studies are strictly speaking not automatic prompt engineering approaches as these studies optimize output revision rather than directly on the prompts." — [CriSPO arXiv](https://arxiv.org/abs/2410.02748)
- **Trace / OptoPrime** (Cheng, Nie, Swaminathan, NeurIPS 2024 per the paper's header): OptoPrime makes a single LLM call per step that outputs a "(reasoning, answer, suggestion)" format, with reasoning over the execution-trace graph and suggested parameter changes. It compares against OPRO and argues OPRO "does not use the execution trace". — [arXiv](https://arxiv.org/abs/2406.16218)
- **GEPA: "Reflective Prompt Evolution Can Outperform Reinforcement Learning"**
  - Authors are Agrawal, Tan, Soylu, Ziems, Khare, Opsahl-Ong, Singhvi, Shandilya, Ryan, Jiang, Potts, Sen, Dimakis, Stoica, Klein, Zaharia and Khattab. "Accepted at ICLR 2026 (Oral)" per the arXiv header. arXiv 2507.19457. — [arXiv](https://arxiv.org/abs/2507.19457)
  - A feedback function µf "returns a numeric score and text feedback including details about the evaluation (like compiler error messages, failed rubrics, etc.)". A reflection LM then sees "(current prompt, language program trajectory, score, feedback)" and must "reflectively attribute successes or failures to prompt" and write a new instruction. Diagnosis and rewrite happen in one reflection call ("Your task is to write a new instruction for the assistant"). — [arXiv](https://arxiv.org/abs/2507.19457)
  - Selection is Pareto-front based. In the selection ablation (Qwen3-8B, holding the reflection harness fixed), SelectBestCandidate (TextGrad-style) gave +6.05, BeamSearch (APO-style) +5.11 and GEPA's Pareto selection +12.44 aggregate. — [arXiv](https://arxiv.org/abs/2507.19457)
  - On GPT-4.1 mini, aggregate improvement over baseline was Trace/OptoPrime +3.27, MIPROv2 +5.64, TextGrad +6.11, GEPA +12.19 and GEPA+Merge +13.33. An appendix cost line reports "GEPA costs $86, GEPA-Merge costs $67, MIPROv2 costs $76, and Trace and TextGrad cost $172 in total". The exact scope of that cost comparison was not checked. — [arXiv](https://arxiv.org/abs/2507.19457)
- **PACE: "Improving Prompt with Actor-Critic Editing for Large Language Model"** (Dong, Luo, Jiang, Jin, Li; PKU; arXiv 2308.10088, v2 May 2024; venue not verified)
  - A critic evaluates [prompt; input; actor response; reference], c = f_critic([p; X; a; Y]), with n = 4 critics. A separate update call computes p_{t+1} = f_update([p_t; c≤n]).
  - Evaluated on 24 Instruction Induction and 21 BIG-bench tasks, with APE as the comparison. It reports up to 98% relative improvement for medium- and low-quality human prompts.
  — [arXiv](https://arxiv.org/abs/2308.10088)
- **Evoke: "Evoking Critical Thinking Abilities in LLMs via Reviewer-Author Prompt Editing"** (Hu et al., Microsoft; arXiv 2310.13855)
  - "Two instances of a same LLM: one as a reviewer (LLM-Reviewer), it scores the current prompt; the other as an author (LLM-Author), it edits the prompt by considering the edit history and the reviewer's feedback". The author's memory holds (edit, score) pairs.
  - It reports scores above 80 on logical-fallacy detection while baselines stay below 20.
  — [arXiv](https://arxiv.org/abs/2310.13855)
- **SPO: "Self-Supervised Prompt Optimization"** (Xiang et al., DeepWisdom/HKUST-GZ; arXiv 2502.06855, v3 Aug 2025; venue not verified)
  - It is reference-free. Prompts are selected "through pairwise output comparisons evaluated by an LLM evaluator, followed by an LLM optimizer". The optimizer emits <analyse> ("what drawbacks exist… and how to improve them"), <modification> and <prompt> in one call.
  - Average cost per dataset was $0.15 for SPO, against OPRO $4.51, PromptAgent $2.71 and TextGrad $13.14.
  — [arXiv](https://arxiv.org/abs/2502.06855)
- **PDO: "LLM Prompt Duel Optimizer: Efficient Label-Free Prompt Optimization"** (Wu et al., Penn State/Meta; arXiv 2510.13907): label-free APO from "pairwise preference feedback from an LLM judge", using dueling bandits (Double Thompson Sampling) and top-performer-guided mutation. Evaluated on BBH and MS MARCO. It notes most APO methods "rely on reference-based supervision". — [arXiv](https://arxiv.org/abs/2510.13907)
- **PROMST: "PRompt Optimization in Multi-Step Tasks"** (Chen et al., MIT; arXiv 2402.08702 v4; venue not verified): incorporates "human-designed feedback rules to automatically offer direct suggestions for improvement" plus a learned score-prediction heuristic for sampling candidates. Evaluated on 11 multi-step agent tasks against APE, APO, PromptAgent, OPRO ("LLM-As-Optimizer"), PromptBreeder and PromptEvolution, with an average 10.6–29.3% improvement over the best method across five LLMs. — [arXiv](https://arxiv.org/abs/2402.08702)
- **LLM-AutoDiff** (Yin and Wang, arXiv 2501.16673): extends TextGrad-style gradients to multi-node and cyclic pipelines with a "frozen 'backward engine' LLM" generating feedback. It focuses gradients on error-prone samples. — [arXiv](https://arxiv.org/abs/2501.16673)
- **REVOLVE** (Zhang et al., arXiv 2412.03092): argues that TextGrad relies on "immediate feedback" and tracks how responses evolve across iterations. It reports a 7.8% improvement in prompt optimization. — [arXiv](https://arxiv.org/abs/2412.03092)
- **SAMMO** (Schnabel and Neville, Microsoft; arXiv 2404.02319): a symbolic prompt-program search framework that includes APO (Pryzant et al.) among its compared methods. Whether SAMMO itself uses a critique step was not verified. — [arXiv](https://arxiv.org/abs/2404.02319)

### Inferences
- Inference: "evaluator → critic/reflector → actor" as separate roles is older than the POC in both agent RL (Reflexion) and prompt editing (PACE's critic → update, Evoke's reviewer → author). The POC's Eval agent → RCA critic → solution generator chain is a direct instance of this pattern.
- Inference: GEPA and SPO show that strong recent optimizers often fold diagnosis into the rewriting call. So "separate call" versus "same call with explicit analysis section" is a real design choice. The literature does not settle it in favor of separation (see Q4).

### Gaps
- Exact venues for PACE, SPO, PROMST and Evoke were not verified.
- SAMMO's mutator set was not checked for a critique operator.

## Q3. 2025–2026 methods that use "root cause", "diagnosis", "action/edit directive" or "critic" language

### Takeaway
Recent work (2025–2026) uses close or identical vocabulary. MA-SAPO has a "Diagnostician" plus an "Action Synthesizer" producing "edit directives" from rubric scores. STRACE explicitly identifies the "true root-cause module". CAPO uses a separate critic LLM followed by a rewriter. "Knowing How to Edit" uses metric-specific diagnosers. These works also document failure modes of critics: salience bias, gradient dilution across multiple criteria, and prompt overfitting.

### Cited Findings
- **MA-SAPO: "Multi-Agent Reasoning for Score-Aware Prompt Optimization"** (Lee, Seo et al.; arXiv 2510.16635; "Preprint. Under review")
  - Training phase: a "Metric Explainer" interprets evaluation dimensions. A "Diagnostician" "identifies… the key causes of low-scoring dimensions, and… trade-offs across metrics (e.g., verbosity vs. coherence)". An "Action Synthesizer" "converts these enriched insights into actionable edit directives… Each directive corresponds to a concrete modification strategy", e.g. "add a constraint to …".
  - Test phase: an Analyzer and a Refiner apply the directives.
  - Evaluation uses the HelpSteer1/2 rubric scores (helpfulness, correctness, coherence, complexity, verbosity). Baselines are single-pass prompting, RAG, MAD and MARS.
  - It optimizes per-query prompts, not a fixed task or system prompt.
  — [arXiv](https://arxiv.org/abs/2510.16635)
- **STRACE: "From Noisy Traces to Root Causes: Structural Trajectory Analysis and Causal Extraction for Agent Optimization"** (Chang et al., Microsoft Research; arXiv 2607.07702)
  - It notes that "reflection-based mechanisms, where a large language model (LLM) acts as an optimizer to diagnose agent failures and improve agent policies" suffer from noisy, redundant traces.
  - It mines failure patterns at batch level and "performs causal localization over a textual dependency graph to remove non-causal steps and identify the true root-cause module for optimization".
  - VeruSAGE-Bench success rate went from 42.5% to 58.5%.
  — [arXiv](https://arxiv.org/abs/2607.07702)
- **CAPO: "Constraint-Aware Prompt Optimization for LLM Agents"** (Dong, Pryzant, Liu, Jiao; Microsoft; arXiv 2608.16068)
  - "Following Pryzant et al. [2023], a critic LLM summarizes observed task failures and constraint violations"; "the critic groups failure evidence by constraint". A rewriter, frozen in CAPO and GRPO-trained in DCAPO, rewrites the prompt.
  - It combines this with primal–dual constraint weighting (tool use, prompt length, safety and format policies).
  — [arXiv](https://arxiv.org/abs/2608.16068)
- **"Knowing How to Edit: Reliable Evaluation Signals for Diagnosing and Optimizing Prompts at Query Level"** (Chen, Wang, Almosapeeh, Wang; arXiv 2511.19829 v3, Jun 2026)
  - It argues "prompt evaluation and prompt optimization are often developed in isolation". It trains an execution-free evaluator (83.7% accuracy at predicting prompt performance) whose signals "guide prompt refinement in a targeted and interpretable manner".
  - Evaluated on 8 benchmarks with 3 backbones.
  — [arXiv](https://arxiv.org/abs/2511.19829)
- **"When Gradients Collide: Failure Modes of Multi-Objective Prompt Optimization for LLM Judges"** (Darshan and Divekar; arXiv 2605.26046)
  - It extends TextGrad to multiple criteria and varies whether the loss, gradient and optimizer stages are "Separate (per-task) or Combined". It finds "the gradient's task-focus drops by 59% (9.0 to 3.7 out of 10) when the gradient LLM must provide feedback on multiple criteria jointly".
  - Separately, naively merging single-objective instructions degrades Spearman ρ from 0.305 to 0.220.
  — [arXiv](https://arxiv.org/abs/2605.26046)
- **R2PO: "Reflective Prompted Policy Optimization: Trajectory-Grounded Revision and Salience Bias"** (Abu Hara, Murarri, Zito; arXiv 2605.08315)
  - A Search-LLM proposes candidates and a Critic-LLM "inspects the resulting rollouts and proposes targeted… revisions". Ablations attribute the gains to "a design that explicitly separates global search from behavior-grounded revision and uses selection to filter high-variance edits".
  - The paper documents "salience bias": the Critic "fixates on improving a single failure even when most trajectories succeed", explaining 76.6% of regressions on CartPole in one variant.
  - The setting is RL policy parameters, not prompt text.
  — [arXiv](https://arxiv.org/abs/2605.08315)
- **TextReg: "Mitigating Prompt Distributional Overfitting via Regularized Text-Space Optimization"** (Fu et al.; arXiv 2605.21318)
  - It observes that feedback-driven rewrites make prompts "longer, accumulate narrow sample-specific rules, and generalize poorly". Its regularized textual gradients give OOD accuracy gains of up to +11.8% over TextGrad and +16.5% over REVOLVE.
  — [arXiv](https://arxiv.org/abs/2605.21318)
- **TSGD-M: "Scaling Textual Gradients via Sampling-Based Momentum"** (Ding et al.; ACM CAIS '26 per the paper; arXiv 2506.00400)
  - It reports that naively scaling training examples in textual gradient descent hits explicit context limits and an "implicit context wall". It proposes momentum sampling over past prompts.
  — [arXiv](https://arxiv.org/abs/2506.00400)
- **MAPRO** (Zhang et al.; arXiv 2510.07475): multi-agent prompt optimization as MAP inference, with "topology-aware refinement… that integrates execution feedback and downstream blames to selectively update agent prompts". — [arXiv](https://arxiv.org/abs/2510.07475)
- **Naming collision, eARCO** (arXiv 2504.11505): applies PromptWizard to cloud-incident root cause analysis. Here "root cause analysis" is the target task, not the optimizer's critic step. Seen only via search results and the abstract page; not read in full. — [arXiv](https://arxiv.org/abs/2504.11505)

### Inferences
- Inference: the POC's vocabulary ("root cause", "action policy") is already used in recent literature, specifically MA-SAPO (diagnostician plus action synthesizer with edit directives from rubric scores), STRACE (root-cause localization) and CAPO (critic summary then rewriter). A novelty claim based on the terminology or the two-stage split would likely be rejected by reviewers who know these works.
- Inference: "When Gradients Collide" bears directly on the POC design. A single critic that diagnoses across 5 rubric criteria jointly is the configuration this paper finds dilutes gradient focus. R2PO's salience bias and TextReg's prompt overfitting are known risks for a 10-iteration RCA loop with guardrail text.

### Gaps
- MA-SAPO, CAPO, STRACE, TextReg, R2PO and "Knowing How to Edit" were read at the abstract and method-paragraph level only. Their full baselines, OPRO comparisons and costs were not extracted.
- No paper was found that uses the exact term "action policy" for a prompt-edit plan. Searches for "edit plan" and "revision plan" found related but not identical phrasing.

## Q4. Which methods separate diagnose from rewrite, which produce prescriptive directions, and which use rubric/LLM-judge feedback instead of gold labels

### Takeaway
Separate diagnose and rewrite calls are the norm in the textual-gradient family: ProTeGi, PromptAgent, TextGrad, PromptWizard, ERM, CriSPO, PACE, AutoHint, CAPO and MA-SAPO. One-call designs are PE2, OPRO (no diagnosis), OptoPrime, GEPA and SPO. Prescriptive suggestions are common. Reference-free rubric or LLM-judge feedback is the least-covered corner. TextGrad, GEPA, PromptWizard, SPO, PDO and MA-SAPO support it in some form, but the main summarization APO precedent (CriSPO) uses gold references.

### Cited Findings
The table below compiles what is described in Q1–Q3; each row cites its primary source.

| Method (status) | Diagnosis and rewrite in separate calls? | Diagnosis only vs prescriptive? | Evidence the critic sees | Candidates / selection | Feedback signal | Source |
|---|---|---|---|---|---|---|
| ProTeGi (EMNLP'23, unverified) | Yes (∇ then δ, plus MC paraphrase) | Diagnosis only ("reasons why the prompt could have gotten these examples wrong") | Current prompt plus minibatch errors (input, label, prediction) | Beam (b=4) plus UCB/SR bandits | Gold labels, F1 | [arXiv](https://arxiv.org/abs/2305.03495) |
| PE2 (Findings ACL'24) | No (one meta-prompt, two steps) | Prescriptive ("suggestions on prompt editing") | Prompt, batch with labels, context template; history/back-tracking | Several proposals, top-k with back-tracking | Gold labels | [arXiv](https://arxiv.org/abs/2311.05661) |
| PromptAgent (ICLR'24, unverified) | Yes (meta-prompt 1 feedback, then meta-prompt 2 transition) | Diagnosis plus "aspects that can improve the prompt" | Errors; transition also sees the trajectory of prompts on the path | MCTS, held-out reward | Gold labels | [arXiv](https://arxiv.org/abs/2310.16427) |
| TextGrad (Nature 2025) | Yes (LLM loss → ∇LLM → TGD.step) | Prescriptive ("Explain how to improve") | Output, criticism/loss; batch; optional momentum history | Single update, accepted only if validation improves | Gold-based or LLM evaluation | [arXiv](https://arxiv.org/abs/2406.07496) |
| PromptWizard (preprint) | Yes (Critique then Synthesize) | Diagnosis of weaknesses and gaps (template not checked) | Best mutated prompt's successes and failures on a minibatch | Mutate, score, select best | F1 or "LLM as an evaluator" | [arXiv](https://arxiv.org/abs/2405.18369) |
| ERM (ACL'25) | Yes (reflection then per-feedback refine) | Prescriptive ("suggestions on modification of the prompt") | Wrong samples plus self-written exemplar solutions, plus feedback memory | Beam on validation | Gold labels | [ACL](https://aclanthology.org/2025.acl-long.37/) |
| CriSPO (AAAI'25) | Yes (LLM_crit then receptive optimizer) | Prescriptive ("specific edits on the task prompt") | (input, reference, generation) on the training set; optimizer sees top-K (prompt, score, critique) | One candidate per iteration, top-K trajectory, dev selection | Gold references (ROUGE), multi-aspect | [arXiv](https://arxiv.org/abs/2410.02748) |
| PACE (preprint) | Yes (critic then update) | Critique (template not checked) | [prompt; input; response; reference] | n=4 critics per update | References | [arXiv](https://arxiv.org/abs/2308.10088) |
| Evoke (preprint) | Yes (reviewer then author) | Reviewer scores the prompt | Edits, prompts, task accuracy (memory) | Top-n by reviewer score | LLM reviewer score plus task accuracy | [arXiv](https://arxiv.org/abs/2310.13855) |
| OPRO (baseline) | No diagnosis step | None | Trajectory of (prompt, score) plus exemplars | Several per step | Gold-based score | [arXiv](https://arxiv.org/abs/2309.03409) |
| OptoPrime / Trace (NeurIPS'24) | No (one call: reasoning, answer, suggestion) | Prescriptive suggestion | Execution-trace subgraph plus feedback | Single update | Any feedback | [arXiv](https://arxiv.org/abs/2406.16218) |
| GEPA (ICLR'26 Oral) | No (one reflection call) | Implicit (attribute, then rewrite) | Prompt, trajectories, score, text feedback (e.g. "failed rubrics") | Pareto front | Metric plus feedback function µf (can be rubric) | [arXiv](https://arxiv.org/abs/2507.19457) |
| SPO (preprint) | No (one call with <analyse>, <modification>, <prompt>) | Prescriptive | Outputs of reference vs candidate prompts | Pairwise LLM-judge comparison | Reference-free LLM judge | [arXiv](https://arxiv.org/abs/2502.06855) |
| PDO (preprint) | Mutation guided by top performers (no explicit critic) | Not applicable | Not applicable | Dueling bandits | Reference-free pairwise LLM judge | [arXiv](https://arxiv.org/abs/2510.13907) |
| MA-SAPO (under review) | Yes (Diagnostician → Action Synthesizer → Analyzer → Refiner) | Prescriptive "edit directives" | HelpSteer rubric scores per query | Retrieval of stored assets | Rubric scores (5 attributes) | [arXiv](https://arxiv.org/abs/2510.16635) |
| CAPO (2026 preprint) | Yes (critic summary then rewriter) | Failure and constraint-violation summary | Failures grouped by constraint | Pool-based rewrites with primal–dual weights | Task metric plus constraints | [arXiv](https://arxiv.org/abs/2608.16068) |
| PROMST (preprint) | Rule-based feedback then LLM rewrite | Prescriptive "direct suggestions" | Errors in multi-step execution | Learned score predictor | Human-designed feedback rules | [arXiv](https://arxiv.org/abs/2402.08702) |

### Inferences
- Inference: the POC's specific combination is (single reference-free LLM-judge score plus 5 rubric criteria) → separate RCA critic → K-candidate generator constrained by guardrail text. The individual components all exist. I found no paper in this pass that combines exactly a reference-free 5-criterion rubric judge with a separate RCA critic for a fixed task-level summarization system prompt. That makes the combination at best an incremental, setting-level contribution, and it would need evidence beyond the 5 in-house runs.
- Inference: because the POC's judge is both the optimization signal and, presumably, the reported metric, it is exposed to the judge-overfitting and label-validity problems that reference-free APO papers (SPO, PDO) mitigate with pairwise comparison and bandit budgets. The POC needs an independent evaluation (human or a held-out different judge) to support "higher-quality gradient".

### Gaps
- Whether PromptWizard's, PACE's and PROMST's critique prompts explicitly demand edit actions was not verified at template level.
- No source found evaluates RCA-critic APO on Korean data or on call-center summarization specifically.

## Q5. Ablations: does an explicit critique step help vs raw feedback or OPRO-style optimization, and at what cost? Limitations papers

### Takeaway
Evidence is mixed. Within-method ablations favor having a critique or suggestion step. CriSPO, on summarization, reports −1.6 ROUGE-1 for removing critique alone and an OPRO-level result without critique and CoT. PE2, PromptWizard, ERM and Self-Refine report similar effects. However, controlled studies question whether the diagnosis is valid or whether the separation matters:
- Ma et al. found reflections on randomly flipped "pseudo errors" work about as well as on real errors.
- Melcer et al. (Dec 2025) found a three-call "gradient-like" pipeline does not consistently beat a one-step rewrite, and wrong labels often do not hurt.
- Third-party benchmarks sometimes rank OPRO above TextGrad and PromptAgent (SPO's table) or show OPRO beating ProTeGi on some tasks (ERM's table).
- Cost of the critique step is rarely isolated.

### Cited Findings
- **Evidence that critique helps (within-paper ablations):**
  - CriSPO, SAMSum ROUGE-1: 44.4 full vs 42.8 without critique-suggestion, 37.4 without critique and CoT, OPRO 38.1. Generic, non-multi-aspect critique gave 41.1. — [arXiv](https://arxiv.org/abs/2410.02748)
  - PE2, dev MultiArith/GSM8K: 92.0/68.0 vs 87.0/61.0 without the per-example "suggestions on prompt editing" reasoning template. — [arXiv](https://arxiv.org/abs/2311.05661)
  - PromptWizard, GSM8K/Ethos: 95.4/89.4 vs 90.9/86.9 without Critique and Synthesize. — [arXiv](https://arxiv.org/abs/2405.18369)
  - ERM, LIAR: +4.4 F1 from the instructive reflection meta-prompt. — [arXiv](https://arxiv.org/abs/2411.07446)
  - Self-Refine: specific, actionable feedback beat generic feedback and no feedback (e.g. Sentiment Reversal 43.2 vs 31.2 vs 0). — [arXiv](https://arxiv.org/abs/2303.17651)
- **Third-party head-to-heads involving OPRO:**
  - ERM's table (GPT-4o optimizer, Doubao-Pro task model): ProTeGi beat OPRO on LIAR (58.5 vs 47.9), ETHOS, GSM8K and WebNLG ROUGE-L (55.7 vs 51.9). OPRO beat ProTeGi on BBH-navigate (75.7 vs 73.6), WSC (83.3 vs 80.0) and ArSarcasm (84.5 vs 84.1). — [arXiv](https://arxiv.org/abs/2411.07446)
  - SPO's table (GPT-4o-mini executor): average OPRO 66.6 vs PromptAgent 65.0 vs TextGrad 63.9 vs SPO 66.9, with average cost $4.51 / $2.71 / $13.14 / $0.15. — [arXiv](https://arxiv.org/abs/2502.06855)
- **Ma et al., "Are Large Language Models Good Prompt Optimizers?"** (Ruotian Ma, Xiaolei Wang, Xin Zhou, Jian Li, Nan Du, Tao Gui, Qi Zhang, Xuanjing Huang; Fudan/Tencent; arXiv 2402.02101; venue not verified)
  - "LLM optimizers struggle to identify the true causes of errors during reflection, tending to be biased by their own prior knowledge rather than genuinely reflecting on the errors", and "even when the reflection is semantically valid, the LLM optimizers often fail to generate appropriate prompts for the target models with a single prompt refinement step".
  - In the pseudo-error experiment, model predictions were uniformly flipped before reflection. Results for APO and APO-Sum on Llama-2-70B-chat "show comparability" with real errors on navigate, question_selection and snarks.
  - The Average Step Repetition Rate of feedback "consistently remains above 50%" from step 2.
  - The paper proposes "Automatic Behavior Optimization" instead.
  — [arXiv](https://arxiv.org/abs/2402.02101)
- **Melcer et al., "Textual Gradients are a Flawed Metaphor for Automatic Prompt Optimization"** (Melcer, Chen, Chiang, Garg, Garg, Bock; Northeastern/AWS; arXiv 2512.13598, Dec 2025; venue not verified)
  - RQ1 compares the three-prompt "gradient-like" pipeline (evaluation → gradient → update) with a "One-step" variant that "asks the LLM to directly generate a new prompt θ′ using evaluation". Gradient-like "does not consistently outperform one-step APO". The only significant difference was Web of Lies, naive setting (p=0.0037, favoring gradient-like). Multistep Arithmetic trended the other way (p=0.030, not significant).
  - RQ2: "An incorrect evaluation function does not usually hurt performance, but a missing evaluation function may."
  - Conclusion: "Ablations that would decimate performance in a gradient-based system often have little impact".
  - Setup: Claude 3.7 Sonnet; GPQA Diamond, BBEH Web of Lies and BBEH Multistep Arithmetic; 30 naive and 5 validated trials. Statistical power was 0.79 (naive) and 0.12 (validated) for d=0.8.
  — [arXiv](https://arxiv.org/abs/2512.13598)
- **"Revisiting OPRO: The Limitations of Small-Scale LLMs as Optimizers"** (Tuo Zhang, Jinyue Yuan, Salman Avestimehr; USC; arXiv 2405.10276; venue not verified)
  - GSM8K accuracy, zero-shot CoT vs OPRO: LLaMa-2-70b 39.35% vs 27.98%, Mistral 7B 37.52% vs 32.13%, Gemini-Pro 71.29% vs 76.92%. So OPRO is "limited" for small optimizers and depends on optimizer capability.
  — [arXiv](https://arxiv.org/abs/2405.10276)
- **Failure modes specific to critics:**
  - Joint multi-criterion gradients lose task focus, 9.0 → 3.7 out of 10. — [arXiv](https://arxiv.org/abs/2605.26046)
  - Critic salience bias accounts for 76.6% of regressions in one CartPole variant. — [arXiv](https://arxiv.org/abs/2605.08315)
  - Rewrites cause prompt distributional overfitting (longer prompts, narrow rules). — [arXiv](https://arxiv.org/abs/2605.21318)
  - ProTeGi peaks at around 3 steps and then overfits. — [arXiv](https://arxiv.org/abs/2305.03495)
- **Cost reporting:**
  - PromptWizard: 69 API calls per task. — [arXiv](https://arxiv.org/abs/2405.18369)
  - CriSPO: 100 iterations, each a full evaluation on 50–200 examples; up to 2 days for RAG. — [arXiv](https://arxiv.org/abs/2410.02748)
  - TextGrad is the most expensive in SPO's comparison ($13.14 per dataset). — [arXiv](https://arxiv.org/abs/2502.06855)
  - Trace: TextGrad calls grow linearly with graph size, OptoPrime makes one call. — [arXiv](https://arxiv.org/abs/2406.16218)
  - None of these papers reports a token-matched ablation that isolates the marginal cost of the critique call itself.

### Inferences
- Inference: the POC's claim that a separate critic beats OPRO is already demonstrated in the closest setting (summarization, CriSPO), so it is not new. Its claim of a "higher-quality gradient" is exactly what Ma et al. and Melcer et al. challenge: reflections may be prior-driven guesses, and a separate gradient call is not consistently better than a one-step rewrite.
- Inference: a credible POC write-up would need several controls. Useful ones are:
  1. A cost-matched one-call baseline, where the optimizer gets the same eval and rubric feedback and is told to analyze and then rewrite in one call (PE2/SPO/GEPA style).
  2. A "raw rubric feedback to optimizer" baseline without the RCA call.
  3. A pseudo or shuffled-feedback control (Ma et al.).
  4. Stronger feedback-based baselines than OPRO (ProTeGi/TextGrad/CriSPO/GEPA).
  5. Evaluation by an independent judge or by humans.
  6. A public benchmark such as SAMSum, MeetingBank or DialogSum alongside the in-house data.

  Five runs with OPRO as the only baseline is below the evidence bar in CriSPO, which itself had 3 runs, several LLMs and a human evaluation.
- Inference: a design point the POC could turn into an actual contribution is evidence about when and why separating diagnosis from rewriting matters. Examples are per-criterion critics vs a joint 5-criterion critic (given the "When Gradients Collide" result), and validity checks of the "root cause" against interventions. A method-level novelty claim does not have that support.

### Gaps
- No study was found that, with token cost held equal, compares (a) the same model writing diagnosis and rewrite in one call with (b) two separate calls, specifically on generative summarization with a rubric judge. Melcer et al. used reasoning/QA tasks with gold labels, and CriSPO's ablation removes the critique entirely rather than merging it into the optimizer.
- No source quantified the marginal API or token cost of the critique step alone.
- Venue status of Ma et al., Melcer et al. and Revisiting OPRO was not verified. The survey "A Systematic Survey of Automatic Prompt Optimization Techniques" ([arXiv 2502.16923](https://arxiv.org/abs/2502.16923)) was downloaded but not read in this pass, so its taxonomy is not cited.

## Corrections after primary-source recheck (2026-10-20)
- CriSPO generates k=3 candidate prompts per iteration (Appendix D), runs up to 100 steps with dev evaluation every 5 steps; not one candidate per iteration. Its critique-suggestion meta-prompt is a single CoT call (dimensions → differences → responsible instruction phrases → action items). Text says removing critique and CoT is a "5 point decrease" but the table shows 44.4 → 37.4 (7 points). — https://arxiv.org/html/2410.02748v3
- PromptWizard's critique template is prescriptive: "provide feedback on how to improve the prompt instruction based on the selected examples". Models: GPT-3.5 Turbo, GPT-4; Llama-70B for prompt generation in Sec. 6.2–6.3. — https://arxiv.org/html/2405.18369v2
- ERM's reflection template (Fig. 4) asks for typical failing examples with solutions and reasons for failure; it does not explicitly request edit suggestions (the prose says feedback offers "suggestions on modification"). 8 candidates per step, best on a validation subset. — https://arxiv.org/html/2411.07446
- GEPA reports gains in "%" (6% avg / up to 20% over GRPO; abstract vs. "up to 19%" in text; >10% over MIPROv2). Venue from arXiv comment "Accepted to ICLR 2026 (Oral)". — https://arxiv.org/abs/2507.19457
- ProTeGi venue "EMNLP 2023" per arXiv comment; "all datasets peaked at around 3 steps" confirmed. — https://ar5iv.labs.arxiv.org/html/2305.03495
- MetaSPO user-prompt analysis asks to "identify the shortcomings of the current prompt and provide comprehensive suggestions for improvement"; system-prompt analysis asks reasons only. — https://arxiv.org/html/2505.09666v2
