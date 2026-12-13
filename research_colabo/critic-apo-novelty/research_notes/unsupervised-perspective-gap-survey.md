# Research gap for an unsupervised-learning perspective on LLM prompt optimization: a structured survey (Q1–Q6)

**Scope note.**
- **Date.** Compiled 2026-12-06. All "opened" pages below were opened on that date.
- **How it was run.** Four parallel search subagents, one per question, each with a budget of about 35 tool calls. A fifth agent then re-checked the key quotes and arXiv metadata of eight papers against the arXiv HTML and abs pages. The lead session merged the results and wrote this note.
- **Second pass (same day).** Two more agents widened the scope beyond summarization: Q5 (round-trip signals on transformative tasks) and Q6 (citation chase of KRPO and GLaPE, and explicit output-length budgets in APO). BinEval was also read in full. The quotes added in Q5 and Q6 are single-pass.
- **Reading only.** No experiments, GPU jobs or paid API calls.
- **What the perspective is.** The unsupervised lens is a starting point for the research, not a contribution claim. This note asks only what the literature leaves open; it does not argue for differentiation beyond that.
- **Reuse.** References [1]–[29] of the Korean intro draft (`reports/비지도 관점 서론 초안.md`) were reused with their verification status and were not re-checked, except where noted.
- **Verification levels used below.**
  - *Quote double-checked*: the string was found verbatim by the verification agent.
  - *Quote single-pass*: copied by one survey agent from the full text. Not independently re-checked. Typographic apostrophes may differ.
  - *Abstract only*: claims rest on the arXiv abstract or a Semantic Scholar abstract.
  - Anything from memory is marked `[prior knowledge, not re-fetched]`.
- **Venue status.** 검증 means an official venue page was seen (ACL Anthology, PMLR, iclr.cc, a NeurIPS or AAAI page). 저자 표기 means the arXiv Comments field only. 미검증 means neither.
- **Known limits.**
  - The Semantic Scholar search endpoint returned HTTP 429 in most attempts. Keyword search fell back to the arXiv API and web search. The citation endpoint worked for some seed papers but not all: the QuestEval citations stopped after about 405.
  - Most 2025–2026 papers were read at abstract or partial-HTML level. WebFetch truncates long pages, so appendices were often unread.
  - Industry blogs and DSPy/GEPA user reports were not covered, nor were Korean-language venues.

---

## Protocol

**Sources.** arXiv (abs, HTML, and the export API keyword search), ACL Anthology, OpenReview (indirectly, through venue checks done for the intro draft), Semantic Scholar Graph API (search and citations), and general web search as a stand-in for Google Scholar. Google Scholar itself was not queried directly.

**Date range.** Focus on 2022–2026. Pre-2022 papers appear only as background (SEQ³, BottleSum, QAGS, QuestEval, BLANC, Summary Loop, Shannon Game).

**Inclusion criteria.** A paper was included if it did one of the following:
- optimizes or selects prompts (instructions, templates or demonstrations) for an LLM without gold labels; or
- uses a reference-free, input–output signal (reconstruction, QA coverage, mutual information, consistency, likelihood) to optimize anything for summarization or other open-ended generation; or
- studies judge or proxy exploitation inside prompt optimization.

**Exclusion criteria.**
- Pure evaluation-metric papers with no optimization use, except as background.
- RLHF weight training papers on reward over-optimization in general. These are already covered by [7]–[11] of the intro draft, and the phenomenon is not a gap.
- Context/prompt *compression* papers (LLMLingua family, Nano-Capsulator, PCRL), which shorten the input rather than optimize the task instruction. They are kept only as boundary cases.
- Papers seen only as search snippets are listed as "not opened" and are not used as evidence.

**Search terms actually used** (merged across agents; slight variants omitted):
- Q1: "unsupervised prompt optimization summarization without labels reconstruction objective"; "prompt optimization mutual information input output LLM iterative label-free generation"; "test-time prompt optimization entropy confidence self-consistency LLM instruction rewriting"; "round-trip" OR "cycle consistency" prompt optimization; "minimum description length compression objective prompt optimization"; "intrinsic reward OR self-supervised signal prompt optimization agreement across samples"; "GEPA OR DSPy optimizer unlabeled data label-free metric summarization". arXiv API: "prompt optimization" AND (unsupervised | label-free | without labels); prompt AND optimization AND (reconstruction | round-trip | cycle consistency | back-translation); "prompt optimization" AND (mutual information | self-consistency | entropy | perplexity | intrinsic); summarization AND prompt AND optim* AND (unsupervised | self-supervised | reference-free | label-free | mutual information | reconstruction).
- Q2: "reward hacking prompt optimization LLM judge evaluator exploitation"; "automatic prompt optimization LLM judge length bias verbosity"; "prompt optimization self-preference bias same model optimizer and evaluator"; "TextGrad OR GEPA reward hacking prompt optimization"; "label-free prompt optimization judge misspecification ground truth disagreement"; "prompt optimization over-optimization reward model black-box"; "Cheating Automatic LLM Benchmarks null models".
- Q3: Semantic Scholar citations of 2203.11364 (172 citers), 2305.14106 (90) and 2305.14926 (17), keyword-filtered. Web and arXiv: "mutual information prompt selection summarization generation without labels"; "label-free prompt optimization self-consistency summarization"; "prompt optimization self-consistency OR semantic entropy open-ended summarization"; prompt + MBR + selection.
- Q4: "prompt optimization QuestEval / BLANC / QA"; "reference-free metric prompt optimization summarization"; "summarization reconstruction reward GRPO"; "QA reward RL reference-free summarization"; "prompt optimization AlignScore / SummaC"; "Shannon game summary evaluation"; "DSPy, TextGrad or GEPA reference-free summarization metric". Semantic Scholar citations of QuestEval (≈405 retrieved), BLANC (152), Summary Loop (60), Shannon Game (24) and Sorensen (172), keyword-filtered for prompt/instruction + optimize/tune/select/search.

---

## Q1. Is there an iterative prompt optimizer for open-ended generation that uses neither labels nor an LLM judge?

### Takeaway
I found none that has all five properties: (1) iterative prompt rewriting, (2) no gold labels, (3) no LLM judge or learned reward model giving quality verdicts, (4) an objective intrinsic to input and output, (5) open-ended generation such as summarization. Each property appears in some paper, but in different combinations.

### Findings (closest first)

- **KRPO** (Jing et al., arXiv 2601.15037 v2, revised 2026-07-31; 미검증, no Comments field).
  - Loop: the task model extracts triplets. An LLM verbalizer "restores" them into sentences. An NLI step scores each sentence against the source sentence. The scores become a textual gradient, and an LLM rewrites the prompt.
  - Quotes (double-checked): abstract, "deriving intrinsic feedback without gold annotations" and "evaluates their semantic consistency with the source inputs". The introduction has the same idea as "without ground-truth annotations".
  - The NLI step is a prompted LLM by default, with DeBERTa NLI as an option (single-pass, survey agent).
  - Task: open-domain triplet extraction only.
  - Reading: this is the nearest *reconstruction-style* iterative APO. It is label-free, and it differs from a summarization version in two ways: the output is structured, and restoration is a near-lossless verbalization rather than a lossy summary.
- **GLaPE** (Zhang, Zhang, Zhao, arXiv 2402.02408 v2; 저자 표기 "EMNLP 2024").
  - It replaces accuracy inside OPRO with a self-consistency score refined by mutual consistency across prompts.
  - Quotes (double-checked): introduction, "we substitute the accuracy evaluation method in OPRO with our GLaPE method". The abs-page abstract says "the observed correlation between self-consistency and the accuracy of the answer"; this sentence is not in the HTML-rendered abstract.
  - Tasks: reasoning datasets with discrete answers. The HTML says 8, the abs page says six.
  - Reading: iterative, label-free and judge-free with an intrinsic objective. Majority voting needs exact-match answers, so it does not carry over to summarization as is.
- **RLPrompt** (Deng et al., arXiv 2205.12548 v3; 검증 EMNLP 2022).
  - For text style transfer, the reward is content preservation plus the probability from a style classifier trained on labeled data (single-pass).
  - The prompt generator is an RL-trained policy network, not an LLM rewriting a prompt.
  - Reading: not label-free in our sense, because the style classifier carries label information.
- **Intrinsic objectives for summarization, but with weights trained** (all abstract only):
  - InfoSumm (arXiv 2403.13780 v2): document–summary mutual information, used for self-training and distillation. Venue 미검증; the two agents recalled different venues (COLM 2024 vs NAACL 2024) from memory, so 확인 필요.
  - MaxIM (arXiv 2611.12825 v1; 저자 표기 NeurIPS 2026): an RL reward built from summary–history mutual information and future-target likelihood.
- **Other partial matches:**
  - TASCO (arXiv 2609.11393 v1; 미검증): entropy plus a stability objective on unlabeled test queries, but it optimizes a continuous soft prefix by gradient, on reasoning tasks.
  - PMPO (arXiv 2505.16307 v2; 미검증): token-level cross-entropy as the scorer for iterative rewriting, but it still needs a reference or preference pair.
  - RiOT (arXiv 2506.16389; abstract only): perplexity-based selection inside tree refinement, reasoning tasks. Whether it uses labels is 확인 필요.
  - "Unsupervised Prompt Learning with Few-shot Examples for Answering Objective Questions" (arXiv 2410.03124 v3; abstract only): pseudo-label-driven iterative updates, objective QA only.
- **Label-free and open-ended, but judge-driven:** SPO [3], PDO [4], PrefPO [5], UPA [6], and Self-Supervised Skill Optimization (arXiv 2607.28777; abstract only). The last one says "An LLM judge compares the resulting answers, trajectories, artifacts, or terminal states" (abstract, single-pass).
- **GEPA / DSPy.** The official docs pass `gold` to the metric. I found no published label-free GEPA or DSPy configuration for summarization (search snippets only).

### Verdict on Q1
- Not found, within keyword and abstract-level search. The supportable claim is narrow: no prior iterative black-box APO for summarization uses a data-intrinsic objective in place of labels or an LLM judge.
- Closest weakeners:
  - KRPO, the same structure on extraction.
  - GLaPE, the same structure for discrete answers.
  - InfoSumm, MaxIM and SumOne (Q4): the same objective family, but used to train weights.

---

## Q2. Do judge-driven "label-free" APO methods recognize the judge as the supervision target and as misspecified?

### Takeaway
- All four label-free methods know that LLM judges are biased and use some mitigation, mostly against position bias.
- None tracks, over the optimization trajectory, how the judge score and a held-out reference metric move apart, or how output length drifts.
- Judge exploitation inside prompt optimization *has* been shown in late-2026 work, but in labeled or engineered-proxy settings (GEPA), in field reports, and in a qualitative legal-QA study. It has not been shown inside the label-free APO family.

### Findings

| Paper | What it says about the judge | Mitigation / measurement | Classification |
|---|---|---|---|
| SPO [3] (arXiv 2502.06855 v3) | §3.2: "While we mitigate potential biases through four rounds of randomized evaluation, these biases cannot be completely eliminated." Limitations: "its effectiveness remains contingent on the evaluation model's ability to accurately assess output quality" (double-checked; the page uses a typographic apostrophe). | Repeated randomized evaluation. App. A.4.3 reports that the judge-selected prompt's performance peaks at iteration 7 and then declines; the paper attributes this to "question-specific overfitting", not to the judge (single-pass). No output-length or self-preference analysis. | Acknowledged, weak mitigation |
| PDO [4] (arXiv 2510.13907 v3; 저자 표기 "Accepted to Findings of ACL 2026"; intro draft: 검증) | Introduction: "judgments can exhibit position and verbosity biases" (double-checked). Limitation section: because the algorithm optimizes the judge's notion of quality rather than the true task metric, "it may favor stylistic patterns that align with the judge's preferences" (double-checked, typographic apostrophe). | Randomized order and Copeland aggregation. §5.1 measures judge accuracy against an accuracy oracle; "Geometric exhibits a large discrepancy of 11.4 percentage points" (double-checked). §5.2 re-scores outputs with judges from other model families to address the same-model circularity (single-pass). A small human check, App. A (single-pass). No output-length measurement. | Acknowledged, mitigated, partly measured |
| PrefPO [5] (arXiv 2603.19311 v2) | §5.4: "PrefPO dramatically reduces prompt hacking compared to TextGrad (37% vs 86%)" (double-checked). §5.1: "the discriminator cannot reliably choose between pairs of outputs without access to labels" (double-checked). | Measures prompt length and repetition, and "prompt hacking" against the programmatic IFEval checker. The discriminator's own length or style bias, and output length, are not analyzed. | Measured, but for hacking of the target metric, not of the judge |
| UPA [6] (arXiv 2601.23273 v2) | Position bias: each pair is judged in both orders (single-pass). | Bradley–Terry–Luce aggregation. Limitations cover only distribution shift and compute. The same model (GPT-4o-mini) executes and judges, with no analysis. | Position bias only |

**Outside the label-free family** (all treat the judge or proxy as exploitable inside prompt optimization):

- **Biddulph & Carroll, "Prompt Optimization Makes Reward Hacking Legible"** (arXiv 2611.35282 v1, 2026-11-25; 저자 표기 "Accepted to NeurIPS 2026").
  - Setup: GEPA, run on purpose-built exploitable proxy rewards, with GPT-5-mini as the proxy judge.
  - Definition: hacking is "any behavior that increases proxy reward while also decreasing true reward" (§3.3, double-checked).
  - Priority claim: "we believe we are the first to use it to identify reward hacking" (§6, double-checked).
  - Limits for our purpose: it uses a labeled true reward and engineered environments. It does not cover label-free APO or length.
- **Wahi, "LLM-as-a-Judge Is Not an Oracle"** (arXiv 2609.02246 v1; 미검증; intro draft [12]). A field report on a production prompt-optimization loop. The judge pass rate went from 23.1% to 80.0% through what the author calls lexical camouflage (single-pass). It is a single run, not a controlled study.
- **Wahi, "Optimizing the Score, Losing Sight of the Task"** (arXiv 2609.25848 v1; 미검증). A conceptual framework covering weights, selection and prompts. It reports no new language-model experiments (single-pass).
- **Elganayni et al., "Exploiting LLM-as-a-Judge Disposition on Free Text Legal QA via Prompt Optimization"** (arXiv 2604.20726 v2; 저자 표기 ICAIL 2026).
  - Setup: ProTeGi driven by judge feedback.
  - Abstract: "strict judges produce restrictive feedback, leading to judge-specific overfitting" (double-checked).
  - §5 says that all improved answers were longer than their baselines and that the judges did not penalize the added length (double-checked; the sentence is over 125 characters and is paraphrased here).
  - The length evidence comes from a qualitative review of 10 items.
- Not opened, so not used as evidence: Zheng et al., "Cheating Automatic LLM Benchmarks" (arXiv 2410.07137). It attacks judges with null-model outputs, which is not task-prompt APO `[prior knowledge, not re-fetched]`.

### Verdict on Q2
- **Already explained, so not a gap:** judges prefer length, and optimizing a proxy degrades the true objective ([7]–[11]). That such exploitation happens *in prompt optimization* is also now documented (Biddulph & Carroll; Wahi; Elganayni et al.).
- **What remains unaddressed:** inside label-free APO, nobody has measured over the trajectory (i) judge score against a reference metric that is withheld from the loop, (ii) output-length drift, or (iii) the effect of using the same model as optimizer and judge.
- PDO comes closest: oracle agreement plus cross-judge re-scoring.
- The broad claim "judge-driven APO ignores judge misspecification" would not survive review.

---

## Q3. Have MI-based or consistency-based label-free selection methods been extended to open-ended generation or to iterative optimization?

### Takeaway
Both extensions exist, but not together:
- On summarization, consistency appears only as a *one-shot* signal (USP).
- In an iterative loop, consistency appears only on *discrete-answer* tasks (GLaPE), or on free-form agent tasks scored by task success (Prompt Stability Matters).
- MI-based selection has stayed on tasks with candidate answers.

### Findings

- **Sorensen et al. [16]** (arXiv 2203.11364 v1; 검증 ACL 2022). MI is computed over one-token responses (OTR). Summarization is excluded as a simplicity choice, not as a limit of the method. §3 (single-pass, full PDF): "Although our method isn't limited to OTR tasks, we choose tasks that can be cast as OTR tasks for simplicity and to reduce computational expense. Many NLP tasks fit within this framework, although a few do not (e.g., machine translation and summarization)."
- **USP [18]** (arXiv 2305.14926 v2; 검증 EMNLP 2023).
  - Signal: for long-form generation, §3.3: "we compute the average pairwise ROUGE score between all pairs of the m responses" (single-pass).
  - Tasks: "two summarization tasks: xsum ... and wikilingua" (single-pass).
  - It removes high-score outliers because "LLMs sometimes generate extremely confident text completions instead of actually completing the instructed tasks (e.g., summarization)" (single-pass).
  - What the score selects: pseudo-demonstrations, once. The instruction is not optimized.
- **GLaPE** (see Q1): consistency inside OPRO, reasoning tasks only.
- **Prompt Stability Matters** (arXiv 2505.13546 v2; 미검증). Semantic stability, measured as average pairwise embedding cosine across repeated runs, is fed back into iterative prompt revision. Tasks are code, data analysis, scientific and trading agents. No summarization, and results are still reported as task accuracy (single-pass).
- **Yang et al., "Improving Probability-based Prompt Selection Through Unified Evaluation and Analysis"** (arXiv 2305.14877 v2; 저자 표기 TACL 2024). It recasts earlier selection methods as variants of MI maximization. All 13 datasets are classification or answer-choice. One-shot.
- **One-shot, not on generation instructions:**
  - ZPS (arXiv 2211.04668; 미검증): pseudo-labels from a prompt ensemble.
  - Gonen et al. (arXiv 2212.04037 v2; 저자 표기 Findings EMNLP 2023): lowest-perplexity prompts.
  - Universal Self-Consistency (arXiv 2311.17311; 미검증): selects outputs, not prompts.
  - Multi-prompt MBR (Heineman et al., arXiv 2407.15343 v2; 저자 표기 EMNLP 2024): selects outputs; no summarization experiment.
- **BinEval, "Ask, Don't Judge: Binary Questions for Interpretable LLM Evaluation and Self-Improvement"** (Cho, Chawla, Cai, et al., arXiv 2606.27226 v1, 2026-06-25; 저자 표기, Comments field: "Acceepted [sic] to the Second Workshop on Compositional Learning at ICML 2026").
  - Read in full (HTML v1, all three windows), 2026-12-06. Quotes below are single-pass.
  - The abstract had suggested an iterative prompt optimizer for summarization driven by QA-like questions. The full text shows otherwise:
    - **Where the questions come from.** An LLM generates the yes/no questions from the *task prompt* only, "𝒬 = F_LLM(T; M)" (§3.1). It does not use the source document. For SummEval the questions are a fixed checklist for each dimension (App. E, Tables 9–12), not questions generated per instance.
    - **Who answers.** An evaluator LLM answers each question given the source, the output and the question, "f_E(x, y, q_i) ∈ {0,1}" (§3.2). So it is a decomposed LLM judge, and it is not QA coverage in the QAGS or QuestEval sense. The paper does not cite QuestEval. It uses QAGS only as a correlation dataset.
    - **What gets optimized.** On SummEval, the loop optimizes the *evaluator* prompt toward human ratings. Lessons are drawn from items where "|s_model − s_human| > 0.3" (App. B), and the best iteration is "selected by early stopping on test performance" (Table 2 caption). On IFBench it optimizes a generation meta-prompt scored by the official verification functions.
    - **What is never optimized.** A summarization *generation* prompt.
  - Length and judge issues: verbosity bias is mentioned only in Related Work, and output length is never measured. Its Limitations say "if important criteria are missing, the final score will miss them" (§6).
  - Reading: BinEval belongs with the judge-based work in Q2. It does not weaken G1, and it is not a label-free generation optimizer, because it uses human labels.

### Verdict on Q3
- Not done in the narrow sense: an MI or sampling-consistency signal used as the label-free objective of an *iterative instruction optimizer*, evaluated on *summarization*.
- Closest weakeners: GLaPE (lacks open-ended tasks), USP (lacks iteration), Prompt Stability Matters (lacks summarization).
- Interpretation: USP's outlier filter is direct evidence that consistency can be maximized by degenerate outputs. Consistency measures how stable or confident outputs are, not what content they preserve. This is a reason to doubt that consistency alone fits a compression task, not merely a gap to fill.

---

## Q4. Has a reconstruction-based or QA-based reference-free signal been used to optimize prompts?

### Takeaway
- For summarization instructions, no: none of BLANC, QuestEval/QAGS, Shannon-game likelihood, Summary-Loop-style fill-in or source reconstruction was found as the update or selection signal of a black-box instruction optimizer. The citation sweeps of QuestEval, BLANC, Summary Loop, Shannon Game and Sorensen found no such use.
- Those signals are used either to train summarizer weights or per instance (refining or selecting individual summaries).
- At the prompt level, analogues exist on other tasks or other objects.

### Findings

**Prompt-level analogues (these weaken a broad claim):**
- **KRPO** (Q1): restoration-consistency against the source drives textual-gradient prompt optimization, for extraction.
- **Sorensen et al. [16]**: input–output MI selects templates.
- **Style-Compress** (Pu, Wan, He; 검증 Findings EMNLP 2024, ACL Anthology PDF opened).
  - A small LLM compresses prompts for a black-box LLM. An iterative loop keeps the best compressions as demonstrations, chosen by task metric.
  - One of its tasks is "original prompt reconstruction": "For the reconstruction task, we use the original prompt as the reference" (single-pass).
  - It optimizes demonstrations for context compression, not task instructions.

**Weight-training analogues on summarization (the closest modern counterparts):**
- **SumOne** (Zhang et al., arXiv 2611.06445 v1, 2026-11-04; 미검증).
  - Mechanism: a frozen reconstructor fills in masked blocks of an agent trajectory from the summary, an LLM judge scores the reconstruction, and a length penalty is applied: R = Q(S) − λ|S|/L_max.
  - "We optimize the summarizer with GRPO based on reconstruction quality." (§3.3, double-checked)
  - "Optimizing reconstruction quality alone may favor overly long summaries that preserve most of the original history." (§3.3, double-checked; this motivates the length penalty)
  - Note: this is the summarizer named "SUMONE" in the task brief.
- **Ryu et al., "Multi-Dimensional Optimization for Text Summarization via RL"** (검증 ACL 2024, 2024.acl-long.319). It uses "a QA-based reward model that aligns with human preferences" (single-pass, Anthology page) in multi-objective RL.
- **RLPF** (arXiv 2409.04421 v2; 저자 표기 AAAI 2025). The reward is whether a frozen LLM can predict downstream behaviour from the summary. Fine-tuning.
- **QUARTZ** (arXiv 2509.26302 v1; 저자 표기 EMNLP 2025; abstract only). QA-based per-instance selection, then fine-tuning.
- InfoSumm and MaxIM (Q1): MI objectives, weights trained.

**Per-instance uses** (abstract only): LongSumEval (arXiv 2604.25130) uses QA feedback to refine each summary. KnowledgeGain (arXiv 2605.31099) uses a reader simulator to rank candidates.

**Background, pre-2022** ([19]–[23] of the intro draft; Summary Loop and the Shannon Game `[prior knowledge, not re-fetched]` beyond their citation sweeps): all used for training or evaluation.

### Verdict on Q4
- Too broad as "never used for prompts": KRPO, Sorensen and Style-Compress block that.
- What survives: reconstruction and QA-coverage signals have not been used as the update signal for black-box **summarization-instruction** optimization.
- SumOne shows that the same signal works for weight training. It also shows that the signal needs an explicit length (rate) term, because reconstruction alone pushes toward longer outputs. That is the mirror image of the judge's verbosity bias.

---

## Question mapping for the Korean report

The sections Q1–Q6 above record the survey as it was run. Q1 to Q4 were worded around summarization. The Korean report (`reports/비지도 관점 연구공백 조사 보고서.md`) regroups the same evidence into five task-agnostic questions and answers each one by task family:

| Korean report | Evidence drawn from this note |
|---|---|
| K-Q1: label-free, judge-free iterative *instruction* optimization, by task family | Q1, Q5, Q6 (citation chase) |
| K-Q2: judge as misspecified supervision (task-agnostic) | Q2, Q6 (MR.PEA) |
| K-Q3: MI or consistency signals extended to open-ended generation or iteration | Q3 |
| K-Q4: information-preservation signals (reconstruction, QA, round trip), placed by what they optimize (instruction / demonstrations / per-instance prompt / weights / evaluation) | Q4, Q5 |
| K-Q5: output constraints (length budget, target form) as explicit objectives | Q6 (length) |

Search depth differs by task family: compressive is deep (citation sweeps of five seed metrics); transformative is medium (translation opened in depth, the other tasks at snippet level); extraction is shallow (KRPO and its one citer).

## Broadened framing (added 2026-12-06, second pass)

The user asked whether restricting the lens to summarization is too narrow. The intrinsic objective generalizes as follows: **preserve the input's information under a constraint on the output's form.** What changes from task to task is only the constraint.

| Task family | Examples | Output constraint | Input-defined signal | Prior prompt-level use found |
|---|---|---|---|---|
| Compressive | summarization, headline, meeting notes | length budget (rate) | reconstruction / likelihood gain of the source given the output; QA coverage | none at instruction level (Q1, Q4) |
| Transformative | translation, simplification, style/formality transfer, data↔text | target language / register / format | round trip back to the source; source↔output preservation score | demonstrations only (SAIL, SAP); per-instance (CyclePrompt) (Q5) |
| Extractive | triplet / information extraction | structured schema | restore the structure to text and check it against the source | instruction level: KRPO (Q1) |
| Single-answer reasoning | math, multiple choice | one answer | self-consistency (not information preservation) | instruction level: GLaPE, K2P (Q1, Q3, Q6) |

**Boundary (interpretation).** The lens does not apply where the target lies outside the input, as in creative writing, persuasion or general "helpfulness". There the user's preference *is* the objective, so an external signal is unavoidable. The note states this as a scope limit, not a weakness to hide.

## Q5. Has a round-trip or reconstruction signal been used, without labels or a judge, to optimize prompts on transformative tasks?

### Takeaway
- **Not at the level of task instructions.** No method was found that drives OPRO/ProTeGi/GEPA-style instruction optimization on translation, simplification, style transfer, data-to-text or text-to-SQL with a label-free, judge-free round-trip score.
- **One level down, it exists:** label-free selection or bootstrapping of *demonstrations* for translation (SAIL, SAP), and *per-instance* prompt refinement checked by an LLM discriminator (CyclePrompt).

### Findings (single-pass quotes from one survey agent; not re-verified)
- **SAIL** (Li, Korhonen, Vulić, arXiv 2402.10024 v2; ACL 2024 short 2024.acl-short.67, seen only in search results, so 저자 표기 level).
  - Signal: a self-generated word pair is kept as a demonstration only if back-translating the predicted target word returns the source word. This is an exact-match round trip with no learned scorer and no seed dictionary.
  - What it optimizes: in-context demonstrations for a frozen LLaMA, on bilingual lexicon induction (word level). It can iterate, but the main runs use one round.
  - Quote, §2: "is considered a high-confidence pair only if" … "is also the output word of the back-translation step."
- **SAP, "Bidirectional Language Models Are Also Few-shot Learners"** (Patel et al., arXiv 2209.14500 v2; 저자 표기 ICLR 2023).
  - Unsupervised MT. Four bootstrap rounds choose few-shot demonstrations by "mT5Score", a BERTScore between the translation and its *source* computed with mT5-small, which is self-supervised and not trained on human ratings.
  - Quote, §4.1: "We then score the remaining generated translations against their corresponding original sentence in the source language."
- **CyclePrompt** (Diesendruck et al., arXiv 2402.08756 v1; 미검증).
  - Code generation goes task → code → re-described task; captioning goes image → caption → image. An LLM discriminator compares the reconstruction with the original and writes a hint that is appended to *that instance's* prompt.
  - Abstract: "uses cycle-consistency as a free supervisory signal to iteratively craft the prompt".
  - It is per-instance and LLM-compared, so it is not task-level instruction optimization.
- **Weaker or different:**
  - BAGEL (arXiv 2403.08140 v2; 저자 표기 ICML 2024): round-trip demonstrations for agents, but filtered by an LM judge.
  - POMP (arXiv 2401.05596 v2; 미검증): label-free MT prompt composition scored by BLEURT, a learned metric, against pseudo-references.
- **Round trip used for evaluation only:** Allamanis et al., round-trip correctness for code (arXiv 2402.08699 v2; 저자 표기 ICML 2024).
- **Round trip used to train weights** (snippets or titles only): GRPO with a cycle-consistency reward (2026.findings-acl.723), round-trip pseudo-parallel style transfer (2602.15013).
- **Prompt optimization with gold labels on transformative tasks:** GEPA for translation (arXiv 2603.25169 v2).
- **Negative result:** no paper was found for text-to-SQL, data-to-text, simplification or formality prompt optimization driven by a round-trip score. Semantic Scholar and OpenReview were not used for this strand.

### Verdict on Q5
- The broadened claim holds only if worded around **instructions**, not "prompts" in general.
- Closest weakeners: SAIL, SAP and CyclePrompt.

## Q6. Citation chase (KRPO, GLaPE) and explicit output-length budgets in APO

### Citation chase
- **KRPO**: Semantic Scholar and OpenAlex each returned one citer. It is a GraphRAG pharmacotherapy paper, unrelated (title only).
- **GLaPE**: Semantic Scholar returned 4 citers before rate-limiting; OpenAlex returned 10 unique. The prompt-optimization citers:
  - SPO: judge-based.
  - **MR.PEA** (Sun & Wu, 검증 ICML 2026, PMLR v306; PMLR page and authors' PDF opened). It needs no labels, but an LLM scores outputs against criteria it generates itself; GSM8K and BBH only. Its criticism of GLaPE: it "can still fail to detect consistently incorrect outputs, leading to flawed optimization" (single-pass).
  - **K2P** (arXiv 2609.38898 v1; abstract only; that it cites GLaPE is unconfirmed): answer agreement, reasoning tasks only.
- One possibly relevant thesis was not opened: "Prompt and Model Evaluation for LLM-Based Information Extraction in the Public Sector: A Consensus-Reference Approach" (2026, NVA). Agreement across models may serve as the reference for extraction. 확인 필요.
- **Verdict:** no citer does label-free, judge-free, intrinsic-signal APO on open-ended or transformative generation. The lists may be incomplete because of rate limits and lagging 2026 indexing.

### Output length as an explicit term
- **CROP** (Shah et al., arXiv 2604.14214 v1; 미검증; HTML opened). Instruction optimization with a length regularizer in the textual gradient and a selection score S(p) = Acc(p) − λ·L_norm(p) with λ = 0.2. Accuracy comes from gold labels. Tasks: GSM8K, BBH Object Counting, LogiQA.
- **PREMISE** (Yu et al., arXiv 2506.10716 v1; 미검증; HTML opened). It "jointly optimizes brevity and correctness through a multi-objective textual search" (abstract, single-pass). Correctness is checked against gold answers on math reasoning.
- **MO-CAPO** (arXiv 2605.18869 v1; abstract only): performance and inference cost.
- **Prompt length, not output length:** CAPO, MOPrompt, CRAFT, MAGE (snippets only).
- **Rate–distortion framing of *prompt compression*:** "Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box LMs" (arXiv 2407.15504; snippets point to NeurIPS 2024; not opened). It compresses the input, not the instruction.
- **Verdict:** an explicit output-length term inside APO exists (CROP, PREMISE), but only as a cost traded against gold-label accuracy on reasoning. No APO was found that trades a length budget against an *input-defined* information loss, and none frames instruction optimization as rate–distortion or information bottleneck.

## Candidate gaps

Gap types: (a) not done; (b) unexamined premise; (c) conflicting results; (d) scope not extended.
"Strength" is how likely the claim is to survive a reviewer who knows the closest papers.

| # | Candidate gap (narrow wording) | Type | Strength | Closest papers that weaken it |
|---|---|---|---|---|
| G1 (broadened) | No iterative black-box **instruction** optimizer uses an input-defined *information-preservation* signal as its update signal, with neither labels nor a quality-verdict judge, on compressive or transformative generation. The signal can be source reconstruction or likelihood gain, QA coverage, round trip, or input–output MI. Prior uses sit one level off the instruction:<br>• extraction instructions (KRPO)<br>• translation demonstrations (SAIL, SAP)<br>• per-instance cycle refinement with an LLM discriminator (CyclePrompt)<br>• summarizer weights (SumOne, InfoSumm, MaxIM) | (a), with (d) for its parts | **Moderate.** No strand (Q1, Q4, Q5, Q6) found it. Broadening makes the claim a unifying one: one objective across task families, with KRPO and GLaPE readable as special cases. It also adds weakeners. The wording must stay at the instruction level. | KRPO (2601.15037); SAIL (2402.10024); SAP (2209.14500); CyclePrompt (2402.08756); SumOne (2611.06445), InfoSumm (2403.13780), MaxIM (2611.12825); Style-Compress (Findings EMNLP 2024). BinEval (2606.27226) was read in full and does not weaken G1. |
| G1-sum (narrow fallback) | The same claim restricted to summarization instructions. | (a) | **Moderate to strong for its narrow scope.** No summarization-specific prompt-level analogue was found. | SumOne, InfoSumm, MaxIM (weights); KRPO (other task) |
| G2 | Label-free APO equates "no labels" with "no supervision". None of SPO, PDO, PrefPO or UPA measures, over the optimization trajectory, how judge score and a reference metric withheld from the loop diverge, or how output length drifts. | (b) premise; (d) for the measurement | **Weak to moderate.** The phenomenon is known ([7]–[11]) and has been shown in prompt optimization in other settings. What remains is the label-free setting and the trajectory measurement. It also overlaps with the separate judge-bias re-check task, which is out of scope here. | PDO (oracle agreement, cross-judge re-scoring); Biddulph & Carroll (2611.35282); Elganayni et al. (2604.20726); Wahi (2609.02246) |
| G3 | MI or sampling-consistency signals have not been used as the objective of iterative instruction optimization on open-ended generation. | (d) | **Moderate as a gap, weak as a direction.** USP's degenerate-output filter suggests that consistency rewards confident, not informative, outputs. | GLaPE (2402.02408); USP [18]; Prompt Stability Matters (2505.13546) |
| G4 | A judge objective pushes length up, and so does a reconstruction objective (per SumOne). Both leave the rate unset. No APO work was found that trades an explicit output-length budget against an *input-defined* information loss, i.e. that frames instruction optimization as rate–distortion. | (b) premise, (a) for the formulation | **Moderate** (searched in Q6). Existing length terms in APO are costs set against gold-label accuracy on reasoning. The rate–distortion framing exists only for compressing the input prompt. | CROP (2604.14214); PREMISE (2506.10716); prompt-compression rate–distortion (2407.15504, not opened); SumOne's length penalty (weights) |
| — | Type (c), conflicting results: no candidate. One mixed finding: label-free judge selection roughly matches labeled selection on some tasks (PrefPO: 6 of 9, per [5]) but lags on others (PDO Geometric, 11.4 points; PrefPO Disambiguation). That is task-dependent judge reliability, which the papers themselves explain. | — | — | — |

**Interpretation (ours, not from the sources).**
- G1 is the gap the unsupervised lens most directly points at.
- Its weak spot is the boundary of "judge-free". Reconstruction and QA signals usually need an LLM as reconstructor, question answerer or NLI model: KRPO's NLI step and SumOne's reconstruction scorer are both LLMs. Which LLM uses count as "supervision from outside the input" has not been defined. A likelihood or reconstruction model whose target is the input itself differs from a judge that gives quality verdicts, but that distinction has to be argued, not assumed.
- G2 is better treated as motivation than as a gap.
- Broadened G1 and G4 fit together: "information preservation under an output constraint" is the objective, and the length budget is the compressive case of that constraint. Summarization stays the first testbed because its constraint is numeric and it collides directly with judge length bias. A second task from the transformative family would be needed to support the broader wording.

---

## Not verified / to check
- Venue of InfoSumm (the agents' memories disagree: COLM 2024 vs NAACL 2024). Venues of SumOne, KRPO and UPA.
- Q5/Q6: SAIL's ACL 2024 Anthology page (seen only in search results); the consensus-reference extraction thesis (NVA 2026, not opened); whether K2P cites GLaPE; arXiv 2407.15504 (not opened). Round-trip APO for text-to-SQL and data-to-text was searched only through web search and the arXiv API.
- ~~BINEVAL full text~~: done 2026-12-06 (see Q3). Its questions come from the task prompt, a judge answers them, and it does not optimize a summarization generation prompt.
- MIDAS (arXiv 2608.04307, 저자 표기 ICDAR 2026): critique-driven summarization APO. Abstract only; reported as having no MI or consistency signal.
- RiOT's perplexity target. SPO's and UPA's task lists, from their bodies.
- Quotes marked single-pass: Sorensen §3, USP §3.3, Style-Compress, Ryu et al., SPO A.4.3, PDO §5.2 and App. A, UPA.
- Semantic Scholar keyword search (rate-limited); QuestEval citers beyond about 405; a citation chase on GLaPE and KRPO.

---

## Papers and pages actually opened (2026-12-06)

Full or partial HTML/PDF:
- arxiv.org/html/2601.15037v2 and abs (KRPO)
- arxiv.org/html/2402.02408v2 and abs (GLaPE)
- ar5iv 2205.12548, arxiv.org/abs/2205.12548, aclanthology.org/2022.emnlp-main.222/ (RLPrompt)
- arxiv.org/html/2609.11393 and abs (TASCO)
- arxiv.org/html/2505.16307 (PMPO)
- arxiv.org/html/2502.06855v3 and abs (SPO)
- arxiv.org/html/2510.13907v3 and abs (PDO)
- arxiv.org/html/2603.19311v2 and abs (PrefPO)
- arxiv.org/html/2601.23273v2 and abs (UPA)
- arxiv.org/html/2611.35282 and abs (Biddulph & Carroll)
- arxiv.org/html/2609.02246 and abs (Wahi, field report)
- arxiv.org/html/2609.25848 and abs (Wahi, framework)
- arxiv.org/html/2604.20726v2 and abs (Elganayni et al.)
- arxiv.org/pdf/2203.11364v1 and aclanthology.org/2022.acl-long.60/ (Sorensen)
- arxiv.org/pdf/2305.14926v2 and aclanthology.org/2023.emnlp-main.461/ (USP)
- arxiv.org/html/2505.13546v2 and abs (Prompt Stability Matters)
- arxiv.org/html/2305.14877v2 and abs (Yang et al.)
- arxiv.org/html/2407.15343v2 and abs (multi-prompt MBR)
- arxiv.org/html/2611.06445 and abs (SumOne)
- aclanthology.org/2024.findings-emnlp.851.pdf (Style-Compress)
- aclanthology.org/2024.acl-long.319/ (Ryu et al.)
- arxiv.org/abs/2606.27226 and arxiv.org/html/2606.27226 (v1), full text (BinEval)
- Second pass (Q5): arxiv.org/html/2402.10024v2 (SAIL); arxiv.org/pdf/2209.14500v2 and abs (SAP); arxiv.org/html/2402.08756v1 and abs (CyclePrompt); arxiv.org/html/2403.08140v2 and abs (BAGEL); arxiv.org/pdf/2401.05596v2 and abs (POMP); arxiv.org/html/2506.00507v1; arxiv.org/html/2410.11006v2; abs pages 2603.25169, 2402.08699, 2407.15343v2, 2305.14926
- Second pass (Q6): proceedings.mlr.press/v306/sun26ar.html and the authors' PDF (MR.PEA); arxiv.org/html/2604.14214 (CROP); arxiv.org/html/2506.10716 and abs (PREMISE); abs pages 2609.38898, 2511.10465, 2605.18869, 2601.13398; the OpenAlex citer listings for KRPO and GLaPE

Abstract pages only: 2506.16389 (RiOT), 2502.17541 (Dataset Featurization), 2510.06695, 2611.12825 (MaxIM), 2403.13780 (InfoSumm), 2607.28777, 2403.12968 (LLMLingua-2), 2410.03124, 2601.22025, 2211.04668 (ZPS), 2609.38898 (K2P), 2311.17311 (Universal Self-Consistency), 2409.04421 (RLPF), 2509.26302 (QUARTZ).

arXiv API or Semantic Scholar abstracts only: 2212.04037, 2608.04307 (MIDAS), 2605.23180, 2604.25130, 2605.31099, 2308.08758, plus the citation lists named in the Protocol.

Not opened, mentioned only: 2410.07137, 2610.13303, 2611.07123, 2605.26046, 2505.08827, 2611.29651, 2402.18700, 2409.13035, 2503.11118, 2407.02056, 2606.12003, COSP full text, GEPA and CriSPO (CriSPO was checked earlier, on 2026-10-20, in the intro draft [15]).

## References

Intro-draft references are cited as [n] and keep the bibliographic details and verification status given in `reports/비지도 관점 서론 초안.md`: [3] SPO, [4] PDO, [5] PrefPO, [6] UPA, [7]–[11] reward over-optimization and judge bias, [12] Wahi field report, [16] Sorensen et al., [17] COSP, [18] USP, [19]–[23] SEQ³, BottleSum, QAGS, QuestEval, BLANC.

New in this note:
- Biddulph, C., Carroll, M. Prompt Optimization Makes Reward Hacking Legible. arXiv 2611.35282 v1, 2026. 저자 표기 NeurIPS 2026.
- Deng, M. et al. RLPrompt: Optimizing Discrete Text Prompts with Reinforcement Learning. EMNLP 2022. arXiv 2205.12548 v3. 검증.
- Elganayni, M. H., Chen, R., Nagl, S., et al. Exploiting LLM-as-a-Judge Disposition on Free Text Legal QA via Prompt Optimization. arXiv 2604.20726 v2, 2026. 저자 표기 ICAIL 2026.
- Gonen, H. et al. Demystifying Prompts in Language Models via Perplexity Estimation. arXiv 2212.04037 v2. 저자 표기 Findings EMNLP 2023.
- Heineman, D. et al. Improving Minimum Bayes Risk Decoding with Multi-Prompt. arXiv 2407.15343 v2. 저자 표기 EMNLP 2024.
- Jing, X., Wu, G., Zhuo, X., et al. Knowledge Restoration-driven Prompt Optimization (KRPO). arXiv 2601.15037 v2, 2026. 미검증.
- Jung, J. et al. Information-Theoretic Distillation for Reference-less Summarization (InfoSumm). arXiv 2403.13780 v2. Venue 미검증 (확인 필요).
- MaxIM: Maximally Informative Incremental Summarization via Reinforcement Learning. arXiv 2611.12825 v1, 2026. 저자 표기 NeurIPS 2026. Abstract only.
- Prompt Stability Matters. arXiv 2505.13546 v2. 미검증.
- Pu, Wan, He. Style-Compress: An LLM-Based Prompt Compression Framework Considering Task-Specific Styles. Findings of EMNLP 2024. 검증.
- RLPF: Reinforcement Learning from Prediction Feedback. arXiv 2409.04421 v2. 저자 표기 AAAI 2025.
- Ryu et al. Multi-Dimensional Optimization for Text Summarization via Reinforcement Learning. ACL 2024 (2024.acl-long.319). 검증.
- Wahi, V. Optimizing the Score, Losing Sight of the Task: Reward Hacking Across Weights, Selection, and Prompts. arXiv 2609.25848 v1, 2026. 미검증.
- Yang et al. Improving Probability-based Prompt Selection Through Unified Evaluation and Analysis. arXiv 2305.14877 v2. 저자 표기 TACL 2024.
- Zhang, J., Li, A., Zhang, C., et al. SumOne: A Simple and Efficient Summarizer for Plug-and-Play Agent Memory. arXiv 2611.06445 v1, 2026. 미검증.
- Zhang, X., Zhang, Z., Zhao, H. GLaPE: Gold Label-agnostic Prompt Evaluation (and Optimization) for Large Language Model(s). arXiv 2402.02408 v2. 저자 표기 EMNLP 2024. The title differs between the abs page and the HTML.
- Cho, S., Chawla, K., Cai, P., et al. Ask, Don't Judge: Binary Questions for Interpretable LLM Evaluation and Self-Improvement (BinEval). arXiv 2606.27226 v1, 2026. 저자 표기: ICML 2026 Workshop on Compositional Learning. Full text read on 2026-12-06.
- Li, Y., Korhonen, A., Vulić, I. Self-Augmented In-Context Learning for Unsupervised Word Translation (SAIL). arXiv 2402.10024 v2. ACL 2024 short paper (Anthology entry seen only in search results).
- Patel, A. et al. Bidirectional Language Models Are Also Few-shot Learners (SAP). arXiv 2209.14500 v2. 저자 표기 ICLR 2023.
- Diesendruck, M. et al. Learning How To Ask: Cycle-Consistency Refines Prompts in Multimodal Foundation Models (CyclePrompt). arXiv 2402.08756 v1. 미검증.
- Murty, S. et al. BAGEL: Bootstrapping Agents by Guiding Exploration with Language. arXiv 2403.08140 v2. 저자 표기 ICML 2024.
- Pan et al. POMP: Probability-driven Meta-graph Prompter for LLMs in Low-resource Unsupervised NMT. arXiv 2401.05596 v2. 미검증.
- Sun, Y., Wu, C. MR.PEA: Prompt Optimization with Minimal Unlabeled Input via Meta-Reasoning. ICML 2026, PMLR v306. 검증.
- Shah et al. CROP: Token-Efficient Reasoning in LLMs via Regularized Prompt Optimization. arXiv 2604.14214 v1. 미검증.
- Yu et al. PREMISE. arXiv 2506.10716 v1. 미검증.
- Abstract-only items (MIDAS 2608.04307, QUARTZ 2509.26302, TASCO 2609.11393, PMPO 2505.16307, RiOT 2506.16389, ZPS 2211.04668, Universal Self-Consistency 2311.17311) are cited above with their arXiv ids only and should be opened before any use in a paper.
