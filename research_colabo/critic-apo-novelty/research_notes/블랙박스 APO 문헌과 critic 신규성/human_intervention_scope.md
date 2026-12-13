# Human-written instructions and constraints in APO: what prior work does

## Scope note
- Collected: 2026-12-11 (gap session, on request from main; user question of 2026-12-11).
- Question: in APO research, is it legitimate for researchers to hand-write instructions/constraints (word limits, "include the outcome", copy-words), and how do prior papers handle (a) the initial prompt, (b) human task knowledge in the meta-prompt/critic/loss/evaluator, (c) fairness of the starting point, (d) explicit length/format constraints, (e) initial-prompt sensitivity?
- Sources actually opened (arXiv PDF/HTML text, proceedings or OpenReview/ACL/PMLR/AAAI listing pages, official code), all checked 2026-12-11:
  - APE 2211.01910 v2; ProTeGi 2305.03495 v2 + microsoft/LMOps `prompt_optimization` (commit 2024-05-10); OPRO 2309.03409 v3; EvoPrompt 2309.08532 v3 + official repo (commit 94caff3, 2025-09-22); PromptBreeder 2309.16797 v1.
  - CriSPO 2410.02748 v3 + official code (local clone, commit 411864aa, 2025-01-14, checked with `git show`); TextGrad 2406.07496 v1 + zou-group/textgrad main (75e912e); MIPRO 2406.11695 v2; DSPy Assertions 2312.13382 v2; PROMST 2402.08702 v4; SPO 2502.06855 v3.
  - Revisiting OPRO 2405.10276 v2; CAPO (cost-aware) 2504.16005 v4; Ma et al. 2402.02101 v1; PromptAgent 2310.16427 v2; Ramnath et al. survey 2502.16923 v2; The Prompt Report 2406.06608 v6; Sánchez-Torrón et al. 2603.25169 v2; Chen 2611.22605 v1; CAPO (constraint-aware) 2608.16068 v2; Han & Kim 2610.13287 v1 (abstract only); Li et al. survey 2502.11560 v1; InstruSum 2311.09184 v2; Thulke et al. 2410.18624 v1; Yuan et al. 2406.17744 v1.
- Verification level: quotes were copied by research subagents from the text they opened, and I spot-checked CriSPO in the local code myself. Venue labels: "verified" = official proceedings / OpenReview / ACL Anthology / PMLR / AAAI page checked; "author-stated" = arXiv comment; "unverified" = neither. Only arXiv versions were read; camera-ready differences are unchecked.
- Not opened / tangential: MOPO 2412.12948, MOPrompt 2508.01541, MO-CAPO 2605.18869, MORL-Prompt 2402.11711 (titles only); Jie et al. 2308.12030 (TOC only, RL fine-tuning, not APO); Dual-Phase APO 2406.13443 (not read).

## 1. Initial prompts and starting-point fairness, per paper

| Paper (version, venue) | Who wrote the initial prompt | Constraints in it | Same start for all methods? | Human prompt reported separately? |
|---|---|---|---|---|
| APE (v2, ICLR 2023 verified) | No initial prompt; induced from demos by LLM (TruthfulQA: from dataset's human instructions) | none | n/a | Yes, "Human" column (Honovich et al. gold annotations) |
| ProTeGi (v2, EMNLP 2023 verified) | ML engineers, "in one quick pass" | Output-format section ("Answer Yes or No as labels"); format section is never optimized in code | Effectively yes (MC/RL edit same p0; inferred from Table 4) | Yes, p0 row |
| OPRO (v3, ICLR 2024 verified) | Researchers: empty string, or "Let's solve the problem." | none | vs EvoPrompt: same seeds stated | Yes, human/prior prompts as rows |
| EvoPrompt (v3, ICLR 2024 verified) | Collected human instructions + GPT-3.5 generated (SAMSum included) | SAMSum pool contains "Use concise language … avoiding any unnecessary details or repetition." | APE baseline: "equivalent sizes" only | Yes, "MI" manual instruction |
| PromptBreeder (v1; ICML 2024 verified) | Human one-line problem description D | Answer-format (arabic numeral, yes/no, (A)–(E)) | No; baselines are fixed prompts from other papers | Yes; the ETHOS hand prompt is both seed and baseline |
| CriSPO (v3, AAAI-25 verified) | Researchers: naive "Generate a summary for the input text" (paper); code: "Write a summary within <summary> tags for it." | none in APO seed | OPRO seed in code is similar but not identical; paper says only same hyper-parameters | Yes: hand-tuned manual prompts with length constraints, separate baseline |
| TextGrad (arXiv v1; Nature 2025 verified) | Researchers: zero-shot CoT with answer-format line | "Answer: $VALUE" format | Start = reported baseline | Yes (CoT row) |
| MIPRO (v2, EMNLP 2024 verified) | Human program signatures (e.g. `answer` desc "Yes or No"); one setting with full handwritten seed | format via signature | Yes, all vs un-optimized program | Yes |
| DSPy Assertions (v2, unverified) | Human pipelines + human constraints (e.g. length < 100 chars, tweet ≤ 280) | yes, explicit | Baselines given all constraints as instructions ("To ensure the baseline strategies are aware of the potential constraints…") | yes |
| PROMST (v4, EMNLP 2024 verified) | Human-designed task prompts, long | JSON format etc. | Yes: "For a fair comparison, all methods start the optimization from initial human-designed prompts" | Yes: "Scores for initial (human) and optimized prompts" |
| SPO (v3, unverified) | User writes starting prompt and judge "requirements" | e.g. "Must put the final answer at the end with XML …" | Yes: "we consistently provide the COT Prompt" | — |

Key quotes:
- ProTeGi App. 1.2: "our initial prompts p0 were written by professional Machine Learning engineers in one quick pass, with the engineer simply being told to write a description of the desired LLM behavior."
- EvoPrompt: "we apply available manual prompts as the initial population to leverage the wisdom of humans"; App. B: "we collect instructions for summarization and simplification from Li et al. (2023); Sanh et al. (2021); Zhang et al. (2023c) and augment them to the expected size (10 in our setting), either written manually or generated by GPT-3.5."
- PromptBreeder App. A: "The user can make their best attempt to produce an effective problem description, which is the starting point of Promptbreeder."
- MIPRO: "a limitation of the optimizers introduced in this work is their restricted ability to infer the rules governing complex tasks without a handwritten seed prompt."
- PROMST: "For a fair comparison, all methods start the optimization from initial human-designed prompts; where possible, we use the provided publicly available prompts for each method."

## 2. CriSPO in detail (our PoC's base)

- APO seed (App. D): "The initial prompts are generic and naive prompt. For example, for summarization, the starting prompt is “Generate a summary for the input text”." Table 8 "Prompt v1" and code differ slightly ("Write a summary within <summary> tags for it."). No length constraint in any seed.
- Manual baseline is where human tuning goes (Sec. 4.1): "These manual prompts are carefully tuned for each task to incorporate length constraints and task guidelines, and therefore establish a high bar of performance from manual prompt engineering (Appendix J)."
  - SAMSum manual prompt (App. J.3): "The summary should (1) be rather short with 20 to 50 words , (2) extract important pieces of information , (3) include names of interlocutors , (4) be written in the third person ." This is the SAMSum annotation guideline plus a word range — the same construction as our guide_len20.
  - Table 11 (Claude Instant, ROUGE-1): naive 29.9 vs manual 33.9 on SAMSum.
- Critic sees references and is nudged toward length (App. H.1): "Come up with several dimensions to compare its predicted summaries and reference summaries , e . g ., number of words , number of sentences , style , precision , recall , etc ." Table 8 example critique: "- Number of words: The predicted summaries tended to be longer with more details while the reference summaries were shorter and more concise." The paper still frames aspects as not predefined: "the LLM will generate multi-aspect comparison without enforcing predefined aspects." App. L ablation with human-defined dimensions: "The predefined multi-aspect approach is as effective as CriSPO but we see no significant improvement from explicit definitions of dimensions."
- Code-vs-paper difference: `summ_multi_metrics.py` can feed "The generated summary is {abs_diff} words {direction} than the ground truth summary" into the meta-prompt via `metric.get_description`, but in the official runs (commit 411864aa) every `trainer.fit` uses `Rouge1Fmeasure`; `SummMultiMetrics` appears only in test `evaluate`. The paper does not describe this feedback. So in the original setup length knowledge enters through the e.g.-list and the reference summaries, not through a word-difference message.
- Optimizer meta-prompt (App. I.1): "It should be concise , effective , and generally applicable to all examples above ."
- CriSPO notes: "Given there are no existing automatic prompting results for text generation, we adapted OPRO".

## 3. Human task knowledge in meta-prompts, losses, evaluators

- OPRO Sec. 2.2: "We can also provide customized meta-instructions as an informal regularization of the generated solutions, such as 'the instruction should be concise and generally applicable'." (Our PoC `--concise` copies this OPRO/CriSPO sentence; `--line-limit` copies ZERA's "under 5 lines". Both constrain the *prompt* the optimizer writes, not the summary.)
- ProTeGi meta-prompt: generic, "I'm trying to write a zero-shot classifier prompt. …"
- EvoPrompt: no task knowledge in meta-prompt; in code the DE template for summarization reuses the simplification demo.
- PromptBreeder re-injects human problem description D into mutation prompts.
- TextGrad: human-written evaluation prompt for Word Sorting ("Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). ..."); human role description of the optimized variable.
- MIPRO proposer tips include "Keep the instruction clear and concise."
- PROMST: "we instead use human-designed feedback rules constructed a priori that address different types of errors"; "for each task, humans just need to design 2 to 4 new error types"; scores "based on human-designed rules or functions R", preference variants hand-defined. Baselines get feedback "without the rules of human feedback" — an asymmetry declared in the paper.
- Ramnath et al. survey (EMNLP 2025 verified) treats human-designed feedback as a category and lists seed type "Manually created" for ProTeGi, CriSPO, OPRO, DSPy: "Several approaches use a seed of manually created instructions that offer interpretable and strong baselines as the basis for further improvement".

## 4. Initial-prompt sensitivity and critiques of human-driven gains

- EvoPrompt Table 6 (SST-5 only): bottom-10 47.80/48.64, random-10 49.34/50.03, top-5+var-5 49.91/49.89 (GA/DE). Authors: "Crafted design of initial prompts is not essential, as randomly selecting prompts can achieve a similar performance to selecting the top-performing ones." No SAMSum ablation.
- OPRO Sec. 5.3 (Fig. 9, curves only): text-bison scorer "the accuracies do not differ much with different starting points"; PaLM 2-L scorer "the performance differs much more with different initial instructions, especially at the beginning of the optimization" and "the instructions optimized from both (1) and (2) are worse than (3) throughout" — i.e. starting from "Let's think step by step." stays ahead.
- CAPO cost-aware (AutoML 2025 verified), Llama-3.3-70B, Table 3: EvoPromptGA AG News task-specific seeds 88.67 vs generic 23.20. Authors: "task descriptions make the algorithm robust to initial prompt quality."
- PromptBreeder App. L: removing the thinking-style re-description initialization costs −13 to −80 (proportional); ETHOS with under-specified description "Solve the Problem" 81.6% vs 89%.
- Revisiting OPRO (Findings ACL 2024 verified): "Our findings reveal OPRO's substantial reliance on manual prompt design in small-scale LLMs, suggesting that its automation advantage is minimal compared to traditional manual prompting efforts." and "Huge variance on accuracy underscores the critical influence of human-crafted elements on OPRO performance." Table 2: four meta-instructions with LLaMa-2-13B optimizer give 17.59 / 10.39 / 22.82 / 31.24%.
- Ma et al. (unverified): "LLM optimizers struggle to identify the true causes of errors during reflection, tending to be biased by their own prior knowledge rather than genuinely reflecting on the errors."
- The Prompt Report (unverified): "combining that automation with human prompt engineering/revision was the most successful approach."
- Sánchez-Torrón et al. (unverified): "the comparison is asymmetric: GEPA optimization searches programmatically over gold-standard splits, whereas expert prompts require in principle no labeled data".
- Chen 2611.22605 (unverified): "reported gains may conflate the contributions of optimizer mechanisms and larger sampling budgets"; "We recommend benchmarking prompt optimizers against generate-and-select controls".
- Not found: a dedicated study comparing human / generated / empty / bad seeds for summarization APO.

## 5. Length/format as explicit constraints

- CAPO constraint-aware 2608.16068 v2 (venue unverified; OpenReview search listing says NeurIPS 2026 poster, forum not opened): "Each cost has an explicit budget ... Real-valued costs can represent both violation indicators and normalized margins, such as excess tool use or prompt length"; "AllSat denotes the corresponding empirical criterion: every evaluation-set mean lies at or below its fixed threshold."; against scalarization: "A fixed weighted score (scalarization) assigns weights before observing this trajectory; retuning those weights often replaces one violation with another."
- Han & Kim 2610.13287 (unverified, abstract only): optimizers break unscored requirements ("net regression in citation validity reaches 10.7 to 41.6 points while exact match rises by 21 to 34 points"); "Two simple gates fail the preregistered criterion."
- Length as part of the task spec, adherence reported separately: Thulke et al. (FLLM 2024 author-stated) "Summarize the call transcript above in 50 words", adherence "around 60%"; Yuan et al. (unverified) GPT-4 violation rate "49.3%", "Llama3-8B-instruct model achieves a violation rate of 7.0%".
- InstruSum (NAACL 2024 Findings, author-stated): "LLM-based evaluation is more prone to bias from summary length compared to human evaluation."; "when the length difference is controlled, none of the LLMs we evaluated have a clear advantage over gpt-4-0314."
- Li et al. survey (unverified) Sec. 5.2 "Constrained Objectives" covers constraints on the prompt (editing budget, compression), not on outputs.

## 6. Interpretation (mine, not from sources)

1. Hand-written *task specification* in the seed is normal practice (ProTeGi, PromptBreeder, PROMST, MIPRO, TextGrad, SPO). What the field expects is that (a) all compared methods get the same seed, or the asymmetry is declared (PROMST, DSPy Assertions, Sánchez-Torrón), and (b) the human prompt is reported as its own row.
2. Knowledge obtained by looking at evaluation results or references and then written into the APO condition's seed is not what these papers do. CriSPO is the closest precedent to us and it puts the hand-tuned "20 to 50 words" into the **manual baseline**, while the APO seed is naive and the critic is the one that finds "number of words" (by seeing references).
3. Constraints stated as constraints (budget/threshold, feasibility reported separately) have a recent framing (CAPO constraint-aware, Han & Kim). Length stated in the instruction is a legitimate task spec in length-controlled summarization work if the number comes from the task definition, not tuned on results.
4. Seed sensitivity is real and model-dependent (OPRO PaLM 2-L, CAPO EvoPromptGA, Revisiting OPRO for small models), so with an 8B task model, an un-ablated hand-tuned seed can plausibly account for much of the final score.
