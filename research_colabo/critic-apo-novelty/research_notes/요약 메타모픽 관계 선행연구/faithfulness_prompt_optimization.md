# Faithfulness-oriented prompt optimization and metamorphic / counterfactual signals (gap check 3)

## Scope note
- Collected: 2026-12-09. All PDFs opened on 2026-12-09.
- Question: does 2023–2026 prior work (a) optimize NL prompts for context faithfulness with label-free objectives, (b) use metamorphic relations (MRs) or counterfactual input edits as the signal for prompt optimization or as an RL reward for summarization/RAG, (c) what GC2PO, CE-PO and Causal Rewards (2501.09620) actually do.
- Searches run: 10 web searches (listed under "Search log"). Papers opened as full text (PDF -> pdftotext): 9.
- PDFs and text dumps: `<session scratchpad, not kept>/<arxiv-id>.pdf` (and `.txt`). Every quote below is single-line greppable in the `.txt` with `grep -F "<string>"` (each string checked: exactly 1 hit). Some quotes break mid-word at a PDF line end; the hyphen is kept as in the text.
- Venue check: arXiv abs-page comment field fetched for all 9; one ACL Anthology page opened (Roit et al.). Labels: "verified" = official proceedings page opened; "author-stated" = arXiv comment; "unverified" = neither.
- Already-covered papers (PGO, GPO, KRPO, GLaPE, SPO, Crome, SRT, Co-rewarding, Harmful Factuality, Zhou et al. 2023, Longpre 2021, FaithEval, ConflictBank, Summary Loop, Keep it Simple, SEQ3) were not re-opened.
- Search results' AI summaries were used only to find candidates; nothing below relies on them unless marked "(search snippet only, not opened)".

## Papers opened

| arXiv id (version read) | Title (short) | Venue | Type |
|---|---|---|---|
| 2511.02108v1 | Cho, Ruberto, Terragni — Metamorphic Testing of LLMs for NLP | unverified (arXiv comment empty; cs.SE) | MR testing study |
| 2602.06475v3 | GC2PO — Group Causal Counterfactual Policy Optimization | unverified (PDF header "Preprint. Under review.") | RL reward (reasoning) |
| 2509.23095v1 | CE-PO — Causally-Enhanced Reinforcement Policy Optimization | unverified (arXiv comment only gives page count) | RL reward shaping (reasoning) |
| 2501.09620v2 | Beyond Reward Hacking: Causal Rewards for LLM Alignment | unverified (arXiv comment empty) | Reward-model regularizer |
| 2602.01711v1 | Causal Prompt Optimization (CPO), Chen et al. | unverified | APO with causal (DML) reward model |
| 2503.11118v1 | UMB@PerAnsSumm 2025 (DSPy MIPRO + SFT, summarization) | author-stated: "CL4HEALTH NAACL" | APO for summarization |
| 2504.18827v3 | MMT4NL — Test It Before You Trust It | unverified | MR testing of ICL prompts |
| 2306.00186v1 | Roit et al. — RL with Textual Entailment Feedback (RLEF) | verified: ACL 2023 long (aclanthology.org/2023.acl-long.344, opened 2026-12-09) | RL, reference-free NLI reward, summarization |
| 2604.25313v2 | Faithfulness-QA — counterfactual entity substitution dataset | unverified | Data construction for context-faithful RAG |

---

## (a) Prompt optimization for faithfulness/grounding with label-free objectives

### Takeaway
In 10 searches (4 aimed squarely at (a): searches 4, 5, 9, 10 below) I did not find an APE/OPRO/TextGrad/ProTeGi/DSPy-style method whose optimization objective is a label-free faithfulness signal (NLI, QA-consistency, self-verification, counterfactual context) for summarization or RAG. The closest items either (i) optimize prompts against reference-based metrics and only report faithfulness metrics at evaluation, or (ii) use label-free faithfulness rewards for weight training (RL), not prompt search. This is an absence claim from a bounded search, not proof.

### Cited findings
- **UMB@PerAnsSumm 2025 (2503.11118v1)** — DSPy 0-shot MIPRO over a Llama-3 summarizer. The optimization metric is reference-based relevance: "weight (0.25) to each of four sub-metrics in the" (followed by ROUGE-L, BLEU, Meteor, BERTScore). AlignScore/SummaC are evaluation metrics only, and in this paper they are computed against references ("SummaC measures factual consistency between the generated and reference summaries", paraphrased from lines ~153–160; not quoted). Labels needed: yes (references in the optimization metric and in evaluation). Degenerate guard: none described. Closeness to ours: low (same "APO for summarization" framing, but supervised objective).
- **Roit et al., RLEF (2306.00186v1, ACL 2023 verified)** — RL (not prompt optimization) on XSum etc. with T5 policies; reward = NLI entailment of summary given document, described as "reference-free" in the abstract. Labels: the anchor/initial policy is supervised ("supervised anchor policy"), so references are used to build the starting model; the reward itself needs no reference. Degenerate guard: explicitly discussed — "only on entailment raises the risk of degenerate so-" (lutions: highly extractive or less informative summaries); guard = KL regularization to the anchor policy. Closeness: medium on the "label-free faithfulness reward + degenerate-solution guard" axis; but weight training, and the signal is a single-input NLI score, not a relation between input variants.
- **Faithfulness-QA (2604.25313v2)** — automated counterfactual entity substitution for training context-faithful RAG: "replace it with a type-consistent alternative". Labels: uses the gold answer-bearing entity of SQuAD/TriviaQA to choose what to swap. Not prompt optimization. Closeness: the edit operator resembles our DIR "B1" swap (replace a decided fact, new value must appear), but it is a dataset for fine-tuning with gold answers.
- **CPO (2602.01711v1)** — an APO method, but "causal" refers to Double Machine Learning on logged prompt/query outcomes ("causal reward model by applying Double Machine Learning (DML)"); tasks are math reasoning, visualization, data analytics. Labels: yes (outcomes in historical logs). No counterfactual input edits, no faithfulness objective. Closeness: low; cite only to pre-empt the name collision "causal prompt optimization".

### Inferences (labeled)
- Inference: In the opened literature, label-free faithfulness signals (NLI) appear as RL rewards with KL-to-anchor as the degenerate guard; in black-box APO there is no weight anchor, so our explicit guards (empty / copy / constant / fact-listing) play the role that KL plays in RLEF. This is a usable framing for related work, and RLEF's "degenerate solutions" passage is the most direct citation for why a guard is needed.
- Inference: A reviewer will likely ask "why not just optimize the prompt against NLI/AlignScore/MiniCheck?". The search did not find that baseline published as an APO method, so it is a missing baseline we should run ourselves rather than a prior method we must beat.

### Gaps
- Not opened: "Verifier Exploitation in NLI-Guided Iterative Refinement" (Research Square preprint; search snippet only, not opened) — described as a training-free NLI-guided summarization refinement pipeline; it may be per-instance output refinement rather than prompt optimization. Worth one more check because it reportedly discusses verifier exploitation (a degenerate-solution analogue).
- Not opened: UCSC at SemEval-2025 Task 3 (2505.03030) — prompt optimization for hallucination *detection* (search snippet only); objective/labels unknown.
- TextGrad/DSPy application papers on RAG faithfulness (e.g., RAGAS-faithfulness as DSPy metric) are likely to exist as blog posts or workshop papers; none surfaced as an arXiv paper in these searches.

---

## (b) Metamorphic relations / counterfactual input edits as an optimization signal

### Takeaway
No opened or surfaced paper uses MRs (INV/DIR) or counterfactual source edits as the *objective for prompt search*, nor as an RL reward for summarization/RAG. MR work on LLMs (Cho et al. 2511.02108, MMT4NL 2504.18827) is testing-only: it detects failures and, in MMT4NL's framing, "bugs in the designed prompts", but does not close the loop into prompt optimization. Backed by 4 searches aimed at (b) (searches 1, 6, 7, 8) plus 2 incidental ones.

### Cited findings
- **Cho, Ruberto, Terragni (2511.02108v1)** — catalog of 191 MRs from the literature; 36 implemented; ~560K tests on GPT-4, Llama 3(.1), Hermes 2. Label-free claim: "MT can expose faulty behaviors" (without explicit oracles). Summarization appears only in the catalog (task row "Condensing text while retaining key information", 17 MRs); the experiments use four other tasks: "We selected four tasks from" (Table III: QA with context, NLI, sentiment, relation extraction). Labels: not needed for MR verdicts; labelled data used in RQ2 to measure true/false positives. Output relation computed with a sentence-embedding similarity threshold (0.8 equivalence / 0.4 difference; paraphrased from lines ~447–460). No optimization, no degenerate guard (a constant output would pass INV MRs — Inference, not stated by the paper). Closeness: provides the MR vocabulary (INV-style equivalence and difference relations) but not the use as a prompt-selection signal.
- **MMT4NL (2504.18827v3)** — metamorphic adversarial examples (INV/DIR in CheckList sense) to test ICL prompts on sentiment and QA (50 items each); framed as "bugs in the designed prompts of ICL". Testing only; no optimizer. Closeness: nearest in spirit ("prompts have bugs that MRs reveal") but stops at diagnosis.
- **MRSQLGen, CodeMetaAgent, METAMON, MetaReJ, 2512.00556** — search snippets only, not opened. All are code/SQL/bias MR applications; CodeMetaAgent (2511.18249) reportedly uses MRs as mutation operators in an agent loop for coding — the only snippet suggesting MRs inside an iterative improvement loop; domain is code, not summarization.
- RL side: the counterfactual-reward papers found (GC2PO, CE-PO, Causal Rewards; see (c)) target reasoning or reward-model debiasing, and none edits the *source document* with a known fact swap and checks the output for the new value.

### Inferences (labeled)
- Inference: The specific combination "DIR relation with a programmatically known expected change (swap decided day/time; new value must appear, old must be absent)" turns MR testing into a quasi-verifiable signal without references. None of the opened MR-testing papers implement a DIR relation whose expected output is a specific string; their DIR/difference relations are checked by embedding dissimilarity. This looks like the most defensible novel element.
- Inference: INV-only signals are trivially satisfied by constant/empty outputs; Cho et al. do not discuss this because they test fixed prompts, not optimized ones. Our guard set addresses a failure mode that only arises once MRs become an optimization target.

### Gaps
- Not opened: CodeMetaAgent 2511.18249 (closest "MR in a loop" item, coding domain). One check would settle whether it is prompt optimization.
- Not searched: Semantic Scholar/ACL Anthology directly for "metamorphic" + "summarization" + 2025–2026 (web search only).

---

## (c) GC2PO, CE-PO, Causal Rewards

### Takeaway
All three are weight-training RL / reward-modeling methods for reasoning or preference alignment. None perturbs the source context with a known fact change; none is label-free overall (all combine with outcome correctness or preference labels). GC2PO contains an explicit anti-degeneracy term analogous to our guards. None threatens the prompt-optimization novelty directly; GC2PO is the best citation for "invariance alone rewards degenerate outputs".

### Cited findings
- **GC2PO (2602.06475v3, "Preprint. Under review.")**
  - Signal: an "episodic causal counterfactual reward" over reasoning steps; perturbations are in latent space: "construct local perturbations in the representation space". Robustness = stability of the induced answer distribution under these perturbations; effectiveness = representation does not collapse.
  - Degenerate guard: explicit — "robustness alone can favor degenerate or" (uninformative steps that remain trivially stable); effectiveness term added to prevent it.
  - Labels: yes. Combined with GRPO outcome reward: "the binary outcome reward evenly distributed across episodes" (verifier-based correctness on math/code).
  - Task/model: reasoning benchmarks; Qwen2.5-7B-Instruct appears in the analysis.
  - Counterfactual relation as reward: yes, but invariance-type over internal representations, not input text edits with an expected change.
  - Closeness: low on mechanism, high on the conceptual point "invariance needs a non-triviality counterweight" (mirrors our INV + DIR + guards design).
- **CE-PO (2509.23095v1)**
  - Signal: Jacobian-based sensitivities along prompt -> rationale -> answer, "counterfactually hardened"; hardening is done by breaking links: "we break semantic links (reshuffle/mismatch) and remove" nuisance directions.
  - Labels: yes — the coherence score is fused with accuracy: "fuses the resulting coherence score with task-accuracy feedback via a Minkowski (power-mean) combiner". Needs white-box gradients.
  - Degenerate guard: the counterfactual hardening is itself motivated as an anti-reward-hacking device (length hacking shown in their Fig. 2; paraphrased).
  - Task/model: reasoning (BBEH causal, math, etc.); Llama-3-8B-Instruct, Llama-3.2-3B, Phi-3.5-mini, Qwen3-1.7B/4B-Thinking.
  - Closeness: low (white-box, weight training, accuracy-labelled). The abstract mentions "light counterfactual edits" only as a robustness evaluation, not as reward.
- **Causal Rewards / CRM (2501.09620v2)**
  - Signal: reward-model training with an MMD regularizer for counterfactual invariance to a spurious factor Z (length, sycophancy, concept, discrimination): "Our method enforces counterfactual invariance, ensuring reward predictions" (remain consistent when irrelevant variables are altered). No counterfactual texts are generated; invariance is approximated by independence across bins of Z.
  - Labels: yes — Bradley–Terry preference pairs: "T is the prompt-response pair, R is the reward and L is the preference label". Z must be known/annotated per sample.
  - Task/model: Llama-3 8B base SFT + RLHF; HH-RLHF, Alpaca, semi-synthetic sycophancy, Yelp/IMDB concept-bias sets.
  - Degenerate guard: the method is itself a guard against reward hacking (length bias etc.).
  - Closeness: low; only the INV idea ("should not change under irrelevant variation") overlaps, applied to the reward model, not to task outputs.

### Inferences (labeled)
- Inference: The common pattern in 2025–2026 RL work is "counterfactual robustness term + outcome reward". Our proposal drops the outcome reward entirely and replaces it with a DIR relation whose expected change is constructed, which is the distinguishing point to state explicitly against this line.

### Gaps
- GC2PO perturbation operators (Appendix, Pearl-style) not read in detail; benchmark/model list skimmed only.
- No official venue confirmed for any of the three.

---

## Search log (10 searches, 2026-12-09)
1. arXiv 2511.02108 metamorphic prompt optimization
2. GC2PO prompt optimization counterfactual context faithfulness
3. CE-PO prompt optimization counterfactual faithfulness arXiv
4. prompt optimization faithfulness hallucination reference-free NLI reward summarization instruction optimization
5. automatic prompt optimization RAG context faithfulness counterfactual context label-free
6. metamorphic relations reward reinforcement learning LLM summarization consistency perturbation
7. "metamorphic" prompt optimization LLM prompt repair metamorphic relations feedback
8. unsupervised prompt optimization input perturbation consistency invariance objective without labels arXiv (surfaced Flip-Flop Consistency 2510.14242 and Prompt Consistency 2205.00049 — training-time consistency over *prompt* variations, not opened; both are weight training)
9. prompt optimization summarization factual consistency AlignScore OR SummaC objective instruction search
10. optimizing prompts for knowledge conflict context faithfulness LLM prompt search counterfactual passages instruction (surfaced only Zhou et al. 2023, already covered; FaithfulRAG 2506.08938, Context-DPO 2412.15280 — training/architecture methods, not opened)

## Overall gaps / next checks
- Open CodeMetaAgent (2511.18249) and the NLI-guided refinement preprint (Research Square rs-10187492) — the two unopened items that could narrow (b) and (a).
- Search Semantic Scholar for "prompt optimization" + "MiniCheck"/"AlignScore" as objective (2025–2026) to back the absence claim in (a) with a non-web-search source.
