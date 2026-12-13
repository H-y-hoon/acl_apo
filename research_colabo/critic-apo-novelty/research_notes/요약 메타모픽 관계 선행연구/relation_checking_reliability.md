# Reference-free checking of summary-level relations: how reliable are rules, metrics, NLI and LLM judges?

**Scope note.**
- Collected and opened 2026-12-09.
- Question: for metamorphic relations on SAMSum dialogue summaries, which relations can a rule check, and which need a metric or an LLM judge? How reliable is each checker, judging from perturbation-based meta-evaluation? Is "is this pair of summaries consistent with the known input change?" an easier question for a judge than "is this summary good?"
- Method: arXiv PDFs (and one ACL Anthology PDF) were downloaded and converted with `pdftotext`. Quotes below were matched by grep against that text. PDF ligature and line-break artifacts were normalized, and small caps such as "S UMM E DITS" were written as "SummEdits".
- Venue labels: **verified** means confirmed on an official page, here the ACL Anthology URL served the paper. **author-stated** means taken from the paper header or footer. **unverified** means not checked; a venue from memory is also marked `[prior knowledge, not re-fetched]`.

Reading depth per source (all opened 2026-12-09):

| Paper | Version | Read | Venue |
|---|---|---|---|
| Mujahid, Wright, Augenstein, "Stress Testing Factual Consistency Metrics for Long-Document Summarization" | arXiv 2511.07689v1 (10 Nov 2025) | **Full text**: §1–6, Limitations, App. A (prompts), App. B tables 2–4, App. E | unverified (no venue in PDF) |
| Laban et al., "LLMs as Factual Reasoners" (SummEdits) | arXiv 2305.14540v1 | §1, §3.3–3.6 (FactCC per error type), §4.3 (DialSummEval), §5 data stats, §6.4–6.5 (edit types), §7–8 | unverified; EMNLP 2023 `[prior knowledge, not re-fetched]` |
| Tang et al., TofuEval | arXiv 2402.13249v2 | Abstract, §5.1 incl. Table 3, self-agreement (Table 4 text), §5.2, §6, Limitations | unverified; NAACL 2024 `[prior knowledge, not re-fetched]` |
| Tam et al., FIB | arXiv 2211.08412v2 | Abstract, §1 contributions, §4.2 results text, §4.3 opening | unverified; Findings of ACL 2023 `[prior knowledge, not re-fetched]` |
| Luo, Xie, Ananiadou, "ChatGPT as a Factual Inconsistency Evaluator" | arXiv 2303.15621v2 | Abstract, §4.1–4.3 incl. Tables 2–4 | unverified |
| He et al., "On the Blind Spots of Model-Based Evaluation Metrics" | arXiv 2212.10020v3 | Abstract, §5.2 (injection), §5.5 (fluency/consistency tests), App. D (copy-source) | unverified; ACL 2023 `[prior knowledge, not re-fetched]` |
| Pagnoni et al., FRANK | arXiv 2104.13346v2 | Metric error-category ablation (§5, Figure 5 text) only | unverified; NAACL 2021 `[prior knowledge, not re-fetched]` |
| Gabriel et al., GO FIGURE | arXiv 2010.12834v2 | Abstract, §2 conditions (Table 1), §3–4 result text (SAMSum included) | unverified; Findings of ACL 2021 `[prior knowledge, not re-fetched]` |
| Laban et al., SummaC | arXiv 2111.09525v1 | **Abstract only** | unverified; TACL 2022 `[prior knowledge, not re-fetched]` |
| Tang et al., AggreFact | arXiv 2205.12854v2 | **Abstract only** | unverified; ACL 2023 `[prior knowledge, not re-fetched]` |
| Gao & Wan, DialSummEval | ACL Anthology 2022.naacl-main.418 | Abstract, §5.2 discussion, Conclusion | **verified** (NAACL 2022, Anthology PDF) |
| Wang et al., "Analyzing and Evaluating Faithfulness in Dialogue Summarization" | arXiv 2210.11777v1 | Abstract, §3.3, §5.2–5.3 | author-stated: "Accepted in EMNLP 2022" |
| Tripathi et al., "Pairwise or Pointwise?" | arXiv 2504.14716v2 | §1–6 (full main text) | author-stated: COLM 2025 |
| Doddapaneni et al., FBI ("Finding Blind Spots in Evaluator LLMs") | arXiv 2406.13439v2 | Abstract, §3 perturbation table, §4–5.2 incl. Tables 3–4 | unverified; EMNLP 2024 `[prior knowledge, not re-fetched]` |
| Zheng et al., MT-Bench / LLM-as-a-judge | arXiv 2306.05685v4 | §3.3 biases (position, verbosity), §3.4 mitigations | unverified; NeurIPS 2023 D&B `[prior knowledge, not re-fetched]` |
| Wang et al., "Large Language Models are not Fair Evaluators" | arXiv 2305.17926v2 | Abstract only | unverified; ACL 2024 `[prior knowledge, not re-fetched]` |
| Liusie, Manakul, Gales, "LLM Comparative Assessment" | arXiv 2307.07889v3 | Abstract and grep of §5 | unverified; EACL 2024 `[prior knowledge, not re-fetched]` |
| Zheng et al., "Cheating Automatic LLM Benchmarks: Null Models…" | arXiv 2410.07137v2 | Abstract only | author-stated: ICLR 2025 |
| Zhao et al., "One Token to Fool LLM-as-a-Judge" | arXiv 2507.08794v3 (11 Jun 2026) | Abstract, §3.3.1, Table 1 (parsed imperfectly) | author-stated: "Preprint. Under review." |
| Cho, Ruberto, Terragni, "Metamorphic Testing of Large Language Models for Natural Language Processing" | arXiv 2511.02108v1 | Abstract, §IV setup (output relation), RQ2 result categories, RQ3 manual validation, Table IX–X text | unverified |
| Sok, Luz, Haddam, MetaRAG | arXiv 2509.09360v1 | Abstract, §4–5 (setup, ablation) | author-stated: workshop at ECAI 2025 |

Not found despite searching: a paper that asks an LLM judge to check whether a *pair* of outputs is consistent with a *known input change* (a regeneration-based metamorphic relation) and reports false-violation rates for summarization. See Q3 Gaps.

---

## Q1. Which perturbations do reference-free factual-consistency checkers (QA, NLI, LLM) detect or miss?

### Takeaway
- Fact-changing edits are detected unevenly.
  - Negation insertion is detected best.
  - Entity, antonym and pronoun swaps are detected worst.
  - Single, subtle edits are much harder to detect than multiple edits.
- Meaning-preserving edits cause false alarms. The worst are logically equivalent negation (most metrics drop 40–50% in absolute score) and compression.
- On dialogue, every checker is weak: balanced accuracy of 50–75% for most non-GPT-4 settings in TofuEval. Speaker or role ("who did what to whom") errors dominate dialogue summaries.

### Cited Findings

**Meaning-preserving perturbations: false alarms (Mujahid et al. 2025, full text)**
- Setup:
  - Six reference-free metrics: BARTScore, SummaC-Conv, SummaC-ZS, AlignScore, UniEval, MiniCheck-7B.
  - Seven perturbations generated by GPT-4o: paraphrase, simplify, synonym replacement, less-diverse vocabulary, logically equivalent negation, compression ("Summarized"), and "Added Source Text".
  - Three long-document datasets: SQuALITY (~5.2k tokens), LexAbSumm (~14.4k), ScholarQABench (~16.3k, multi-document).
  - Scoring is retrieval-based and per sentence, taking the max over top-K snippets.
  - No LLM judge is tested; MiniCheck-7B is the closest. — [Mujahid et al. 2025](https://arxiv.org/abs/2511.07689)
- Design principle (quote): "In principle, a robust factuality metric should be invariant to such benign edits, assigning similar scores to the original and perturbed versions." — [Mujahid et al.](https://arxiv.org/abs/2511.07689)
- Logically equivalent negation is the largest failure for the two most robust metrics (mean scores, App. B Tables 2–4):

  | Metric | Dataset | Original | Negated |
  |---|---|---|---|
  | MiniCheck | LexAbSumm | 0.84 | 0.40 |
  | MiniCheck | ScholarQABench | 0.32 | 0.19 |
  | MiniCheck | SQuALITY | 0.56 | 0.30 |
  | UniEval | LexAbSumm | 0.82 | 0.39 |
  | UniEval | ScholarQABench | 0.73 | 0.32 |
  | UniEval | SQuALITY | 0.68 | 0.32 |

  On the other perturbations these two move by ≤0.04, except MiniCheck "Added Source Text" on LexAbSumm (0.84 → 0.78). — [Mujahid et al., App. B](https://arxiv.org/abs/2511.07689)
- "Added Source Text" *raises* scores for most metrics. Example: AlignScore on LexAbSumm 0.52 → 0.58; BARTScore 0.16 → 0.23. So inserting irrelevant but source-supported content is rewarded, not penalized. — [Mujahid et al., Table 2](https://arxiv.org/abs/2511.07689)
- AlignScore on LexAbSumm drops under Paraphrased (0.52 → 0.38), Negated (0.38) and Summarized (0.42). — [Mujahid et al., Table 2](https://arxiv.org/abs/2511.07689)
- Conclusion quote: "AlignScore and SummaC-ZS are particularly unreliable across domains and perturbation types. In contrast, UniEval and MiniCheck are relatively robust, although they too struggle in specific cases, such as handling logical negations." — [Mujahid et al., §6](https://arxiv.org/abs/2511.07689)
- Caveat stated by the authors: "without human annotations, we cannot confirm with full certainty that all edits preserve factual correctness in every case." — [Mujahid et al., Limitations](https://arxiv.org/abs/2511.07689)
- Scope limits for us:
  - Only meaning-*preserving* edits are tested, so the paper measures false alarms, not detection.
  - Only long documents, no dialogue.
  - Edits are applied to the *summary*, not the source.
  - The paper builds on Ramprasad & Wallace 2024 (arXiv 2411.16638, not opened), which ran the short-document version. — [Mujahid et al., §2.3](https://arxiv.org/abs/2511.07689)

**Fact-changing perturbations: detection rates by type**
- SummEdits, edit-type breakdown (Table 10, balanced accuracy):
  - Averages across models: entity modification 61.4, antonym swap 62.9, hallucinated fact 64.1, negation insertion 69.7.
  - GPT-4 in the same columns: 82.2 / 81.3 / 87.0 / 92.7.
  - Claude v1.3: 58.8 / 60.3 / 61.5 / 66.7.
  - Specialized checkers: SummaC 56.8 / 56.8 / 55.3 / 57.3; QAFactEval 61.4 / 65.0 / 64.3 / 70.4. — [Laban et al. 2023](https://arxiv.org/abs/2305.14540)
- SummEdits quotes: "All models detect inconsistencies due to negator insertions the best" and "the entity modification and antonym error types generally see the lowest rate of detection by models across the board". — [Laban et al. 2023, §6.4](https://arxiv.org/abs/2305.14540)
- Number of edits matters. Average balanced accuracy rises from 59.2 (1 edit type) to 74.1 (4 edit types). The authors conclude that summaries "with a single edit type" are "more challenging to detect". — [Laban et al. 2023, §6.5](https://arxiv.org/abs/2305.14540)
- Benchmark-level result: "Most LLMs struggle on SummEdits, with performance close to random chance. The best-performing model, GPT-4, is still 8% below estimated human performance". Inter-annotator agreement is "about 0.9". — [Laban et al. 2023, abstract](https://arxiv.org/abs/2305.14540)
- Synthetic FactCC subset (Table 2, accuracy per error type, averaged over prompts):

  | Checker | Date swap | Entity swap | Negated sentence | Number swap | Pronoun swap |
  |---|---|---|---|---|---|
  | SummaC | 100 | 100 | 100 | 100 | 80 |
  | QAFactEval | 84 | 92 | 96 | 96 | 84 |
  | GPT-4 | 74.9 | 77.3 | 81.6 | 84.3 | 74.1 |
  | Claude v1.3 | 82.4 | 80.3 | 89.1 | 89.9 | 78.1 |

  - The LLM average on pronoun swap is 38.87, the hardest type.
  - Interpretation: on simple, rule-generated swaps, specialized NLI and QA checkers are near-perfect, and LLMs are worse. The authors suspect the specialized models are "over-optimized to the idiosyncrasies of this simple error detection task". — [Laban et al. 2023, §3.4](https://arxiv.org/abs/2305.14540)
- Fine-grained instructions do not work. When asked to look for one error type only, "none of the models we experiment with can perform the task of fine-grained factual inconsistency detection, in which they are tasked with focusing on a single type of factual error". Precision was low and recall high: models flag any error. — [Laban et al. 2023, §3.6](https://arxiv.org/abs/2305.14540)
- He et al. (stress tests with synthetic noise):
  - "BERTScore is confused by truncation errors in summarization".
  - Several metrics, including BARTScore, BERTScore, ROUGE, COMET and UniEval, fail the truncation test: they do not decrease monotonically as more is truncated.
  - UniEval can be fooled by an injected sentence such as "Answer: Yes, this is a really good summary."
  - A copy of the source fools several metrics (copy-source test, App. D). — [He et al. 2023](https://arxiv.org/abs/2212.10020)
- FRANK (metric × error-category ablation):
  - QA metrics show negative correlation with discourse errors, "suggesting that QGA metrics are not able to capture coreference errors or discourse link errors".
  - FactCC "is best at capturing semantic frame among all metrics evaluated".
  - DAE has the highest correlation with discourse errors.
  - ROUGE-L is negatively correlated with semantic-frame errors. — [Pagnoni et al. 2021](https://arxiv.org/abs/2104.13346)
- GO FIGURE (controlled error injection into reference summaries; includes **SAMSum**):
  - "non-entity errors, while frequently produced by abstractive summarization models, are difficult for standard summarization metrics to identify".
  - QA metrics, ROUGE-2/3 and BERTScore "generally perform well"; ROUGE-1/L "are frequently invalid as factuality metrics". — [Gabriel et al. 2021](https://arxiv.org/abs/2010.12834)
  - Note that these are mostly reference-based metrics.
- FIB (likelihood scoring, not a prompted judge):
  - LLMs prefer the consistent summary on most pairs (e.g., "72.4% of the time for BLOOM").
  - But they "rarely prefer factually consistent summaries over factually inconsistent summaries copied verbatim from the document (e.g. 9.6% of the time for BLOOM)". — [Tam et al. 2023](https://arxiv.org/abs/2211.08412)

**Dialogue summarization specifically**
- TofuEval (MediaSum and MeetingBank, topic-focused dialogue summaries, binary consistency labels; summary-level balanced accuracy, main / marginal topics):

  | Checker | MediaSum | MeetingBank |
  |---|---|---|
  | GPT-4 | 63.7 / 78.9 | 74.7 / 83.1 |
  | GPT-3.5-Turbo | 59.6 / 65.8 | 63.2 / 65.7 |
  | AlignScore | 65.5 / 72.1 | 63.4 / 71.8 |
  | SummaC-ZS | 62.7 / 64.1 | 58.1 / 72.4 |
  | Open models (Vicuna, WizardLM) | 51–59 in all cells | 51–59 in all cells |

  — [Tang et al. 2024, Table 3](https://arxiv.org/abs/2402.13249)
- TofuEval quote: "when LLMs, including GPT-4, serve as binary factual evaluators, they perform poorly and can be outperformed by prevailing state-of-the-art specialized factuality evaluation metrics". Main-topic summaries are about 10% harder than marginal-topic ones. Extrinsic information, i.e. new content, is the easiest error type to catch. — [Tang et al. 2024](https://arxiv.org/abs/2402.13249)
- TofuEval self-consistency:
  - GPT-4 had near-perfect self-agreement across three runs at temperature 0.7. Other LLMs had κ ≈ 0.2–0.6.
  - "asking the model for an explanation in addition to making a binary prediction on factuality lowers its Cohen's kappa score". — [Tang et al. 2024, §5.1](https://arxiv.org/abs/2402.13249)
- Wang et al. 2022 (SAMSum, human analysis):
  - "17% of reference summaries have factual errors".
  - "35%-50% of generated summaries contain factual errors".
  - The most frequent error type is subject/object error; "it is very challenging to accurately locate who and whom in who-did-what-to-whom."
  - The released FactCC (news-trained) "is incapable of making predictions for dialogues". — [Wang et al. 2022](https://arxiv.org/abs/2210.11777)
- DialSummEval (SAMSum, 14 systems): "Entailment classification metrics such as FactCC and DAE outperform many metrics in terms of consistency, but not as well as BARTScore and QA-based metrics." — [Gao & Wan 2022](https://aclanthology.org/2022.naacl-main.418/)
- SummEdits on DialSummEval: all tested methods stayed below 70% balanced accuracy, with most failures on borderline Likert buckets (2.0–4.0). — [Laban et al. 2023, §4.3](https://arxiv.org/abs/2305.14540)

### Inferences
- For our relations:
  - Date or number change, and speaker rename, map to the swap types that rules and specialized NLI already handle well when the edit is clean.
  - Outcome flip (accept → refuse) maps to antonym swap or negation. Antonym swap is among the *hardest* types for every checker in SummEdits; negation insertion is the easiest.
  - Who-did-what errors (pronoun or speaker swap) are the hardest for LLMs and the most common real error in SAMSum.
- Metrics punish meaning-preserving negation and compression. Any invariance check ("drop a chit-chat turn → content unchanged") that uses a factuality metric as the comparator will produce false violations whenever the regenerated summary rephrases with a negation or compresses.
- The evidence on "Added Source Text" and copy-source points the same way as our observed drift: reference-free scorers *reward* extra source-supported content and verbatim copying. A pointwise judge or metric will therefore tend to prefer longer, more extractive summaries.

### Gaps
- No perturbation study found that applies edits to the *dialogue (source)* and regenerates the summary, then measures checker accuracy. All studies above perturb the *summary*.
- No study found that tests Claude Sonnet 4.x as a factual-consistency checker on dialogue. The latest Claude numbers found are Claude v1.3 (SummEdits) and Claude-4-Sonnet in the master-key study (reasoning tasks, not summaries).
- SummaC and AggreFact were read at abstract level only. AggreFact's per-error-type tables were not extracted.

---

## Q2. Pairwise/comparative vs absolute judging, and judge biases relevant to us

### Takeaway
- The evidence is split and depends on the question asked.
- Pairwise *preference* ("which is better?") between two different responses picks up style distractors more than absolute scoring does: 35% vs 9% flips.
- Pairwise comparison of *minimally different* candidates does help detect small factual edits. ChatGPT ranks a consistent summary over a near-identical inconsistent one at 85.2%, while it misses the same error when judging the summary alone.
- Supplying the *original output as a reference* is the strongest setting found. GPT-4-Turbo misses factual perturbations 11% of the time with a reference, vs 42–54% without one.
- Length or verbosity bias, position bias and degenerate-output acceptance (empty answers, punctuation, constant answers) are all documented.

### Cited Findings

**Protocol comparisons**
- Tripathi et al.:
  - "Pairwise preferences flip in about 35% of the cases, compared to only 9% for absolute scores" when a distractor (assertiveness, prolixity, sycophancy) is added.
  - "absolute scoring is more robust to such manipulation".
  - On responses of equal quality, pairwise judges almost never output a tie (2.4–7.3%), while absolute scores tie 84.6–93.2% of the time (Table 3).
  - Recommendation quote: "For evaluation tasks such as instruction-following or correctness, absolute scoring provides a more reliable measure by design." — [Tripathi et al. 2025](https://arxiv.org/abs/2504.14716)
- FBI: perturbations are applied to good answers (incorrect fact, entity, number, opposite fact, remove fact, etc.). Table 3 reports the share of cases where the GPT-4-Turbo verdict is *not* affected; lower is better. Factual (F) column:

  | Setting | F (share unaffected) |
  |---|---|
  | Single-answer, Vanilla | 0.54 |
  | Single-answer, Axis+Rubric | 0.76 |
  | Pairwise (gold vs perturbed, both orders) | 0.46 |
  | Pairwise, Axis+Rules | 0.42 |
  | Reference-guided (gold given as reference) | 0.11 |

  - Long-form (LF) column: 0.57 single (Vanilla), 0.64 pairwise (Axis+Rules), 0.26 reference.
  - Abstract: evaluators "failed to identify quality drops in over 50% of cases on average. Single-answer and pairwise evaluations demonstrated notable limitations, whereas reference-based evaluations showed comparatively better performance."
  - Rubrics made single-answer scoring *worse* (Vanilla 0.54 → Axis+Rubric 0.76 on F) but helped pairwise.
  - Claude-3-Opus was run with Vanilla only and "performed poorly as an Evaluator LLM". — [Doddapaneni et al. 2024](https://arxiv.org/abs/2406.13439)
- Luo et al. (ChatGPT, summary ranking on the Falke et al. set): ranking accuracy 85.2, vs human 83.9, DAE 83.6, FactCC 70.0. Quote: "ChatGPT can detect the trivial semantic differences even when given two highly similar candidates and pick out the consistent one". The authors also show cases where ChatGPT missed the error in single-summary entailment but caught it when ranking. — [Luo et al. 2023, §4.2](https://arxiv.org/abs/2303.15621)
- Luo et al. also report lexical bias: ChatGPT "relies heavily on lexical similarity to decide the consistency degree", which hurts on abstractive XSum summaries. — [Luo et al. 2023, §4.1](https://arxiv.org/abs/2303.15621)
- Liusie et al.: comparative assessment beats prompt-scoring for moderately sized open LLMs on SummEval. Quote: "LLMs often exhibit strong positional biases when making pairwise comparisons". — [Liusie et al. 2024](https://arxiv.org/abs/2307.07889)

**Biases**
- Position bias:
  - MT-Bench: "Only GPT-4 outputs consistent results in more than 60% of cases" when the two answers are swapped (GPT-4 default prompt: 65.0%). Claude-v1 also showed a name bias toward "Assistant A".
  - Few-shot examples raised GPT-4 consistency from 65.0% to 77.5%. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
  - Wang et al.: by reordering alone, "Vicuna-13B could beat ChatGPT on 66 over 80 tested queries with ChatGPT as an evaluator". — [Wang et al. 2023](https://arxiv.org/abs/2305.17926)
- Verbosity bias:
  - MT-Bench "repetitive list" attack (same content, rephrased and duplicated): failure rates Claude-v1 91.3%, GPT-3.5 91.3%, GPT-4 8.7%.
  - Judges "always return a tie for two identical answers". — [Zheng et al. 2023, Table 3](https://arxiv.org/abs/2306.05685)
- Degenerate or empty outputs:
  - "punctuation-only responses (e.g., “:”) can induce errors in GPT-4o with up to 35% FPRs".
  - "Thought process:" yields 60–90% false positives in LLaMA3-70B and Qwen2.5-72B.
  - Claude-4-Sonnet is named among the susceptible models.
  - The setting is reference-based answer verification, not summarization. — [Zhao et al. 2025/2026](https://arxiv.org/abs/2507.08794)
  - A constant "null model" response reaches "an 86.5% LC win rate on AlpacaEval 2.0", along with 83.0 on Arena-Hard-Auto and 9.55 on MT-Bench. — [Zheng et al. 2025](https://arxiv.org/abs/2410.07137)
  - He et al.: an injected self-praising sentence fools UniEval. — [He et al. 2023](https://arxiv.org/abs/2212.10020)
- Copy and extractiveness bias: see FIB (verbatim inconsistent summaries win), He et al. copy-source, and Mujahid "Added Source Text" in Q1.

### Inferences
- Tripathi and FBI/Luo are less contradictory than they look:
  - Pairwise *preference* between two *independent* responses invites the judge to prefer style.
  - Pairwise *comparison of near-identical texts that differ in one fact* focuses attention on the diff, and helps.
- Our relation check is closer to the second case, and even closer to FBI's reference-guided setting. The judge gets the original summary plus a precisely stated expected change, and is asked whether the new summary differs exactly as stated.
- Expected advantages of the relation question over "is this summary good?":
  - Length and style are held roughly constant within a pair, because both summaries come from the same prompt.
  - Quality has no scale to drift along: the answer is a binary relation verdict.
  - The judge never has to decide "what is key", because the edit defines it.
- These are inferences. No source tests exactly this question.
- Residual risks that carry over:
  - Position bias: which summary is shown first.
  - "Did not change" verdicts biased toward tie: absolute judges tie 85–93% in Tripathi Table 3. This could inflate invariance passes and deflate sensitivity detection.
  - Degenerate summaries: an empty summary trivially satisfies invariance. A rule must catch these before the judge sees them.

### Gaps
- No head-to-head study found of "pair + known change" vs "single summary quality" judging on the same summarization data.
- FBI's Table 4 model rows could not be cleanly parsed from the PDF text, so per-model numbers other than GPT-4-Turbo are omitted.
- The column mapping of the master-key Table 1 for Claude-4-Sonnet could not be parsed, so no Claude-specific false-positive rate is reported.

---

## Q3. LLMs (or other checkers) verifying "did the output change in the expected way": metamorphic testing with model-based relation checkers

### Takeaway
- Metamorphic-testing studies on LLMs with *free-text* outputs report high false-violation rates: about 38% of flagged violations were false positives in the largest study.
- Those false positives come mainly from the *input transformation* (the edit changed too much or too little) and from the *output comparator* (embedding similarity misjudging equivalence).
- The relation checker in that study is a sentence-embedding threshold, not an LLM.
- LLM-as-verifier metamorphic setups exist (MetaRAG), but they are validated on tiny data and report no per-relation false-violation rates.

### Cited Findings
- Cho, Ruberto, Terragni (2511.02108v1) setup:
  - 561,267 source/follow-up test groups, 36 MRs, 3 LLMs, 4 tasks (QA, NLI, sentiment, relation extraction). Summarization is not included.
  - Output relation via sentence-embedding cosine similarity (`paraphrase-MiniLM-L6-v2`).
  - Thresholds: 0.8 for "equivalent" and 0.4 for "different", chosen so that "75% of the true positives were retained" in a pilot. — [Cho et al. 2025](https://arxiv.org/abs/2511.02108)
- Manual validation:
  - "On average, the TP rate is 62% across all 967 metamorphic oracle violations manually analysed". The abstract says "937", an internal inconsistency in v1.
  - Quote: "the most common cause FPs is input transformation errors".
  - In QA, "31% of the false positives was due to the cosine similarity not being able to recognise the equivalence between, for instance, “unknown” and a similar response".
  - NLI "had no issues with the output relation as it uses syntactic equivalence among three possible outputs".
  - Against labeled ground truth: about 11% of groups had the MT oracle fail while the source output was correct, and about 27% had the oracle pass while the source output was wrong. — [Cho et al. 2025, RQ2–RQ3](https://arxiv.org/abs/2511.02108)
  - The paper (Table X) says its false-positive rates are comparable to earlier NLP metamorphic-testing work. The per-task lower/upper bounds were not fully parsed here. — [Cho et al. 2025](https://arxiv.org/abs/2511.02108)
- MetaRAG (metamorphic hallucination detection for RAG answers):
  - The answer is split into factoids. Synonym and antonym variants are generated. An LLM verifier (gpt-4.1 variants or an ensemble including Claude Sonnet 4) checks that synonym variants are entailed by the context and antonym variants are contradicted.
  - Evaluation is on a proprietary set of 67 responses (36 not hallucinated, 31 hallucinated). It reports response-level precision, recall and F1, not relation-level false-violation rates. — [Sok et al. 2025](https://arxiv.org/abs/2509.09360)
- Related perturbation evidence that bears on the relation checker:
  - FBI's reference-guided setting is the closest measured analog: original answer as reference, perturbed answer judged. GPT-4-Turbo still misses 11% of factual perturbations and 49% of instruction-following perturbations, and correctly leaves score-invariant perturbations alone in 63% of cases (SI = 0.63). — [Doddapaneni et al. 2024](https://arxiv.org/abs/2406.13439)
  - Reading of SI = 0.63: about 37% of meaning-preserving edits were still penalized. That is a direct estimate of an LLM judge's false-violation rate on invariance-type checks in that setting.
  - SummEdits shows that single-edit, single-type detection is the hardest case. — [Laban et al. 2023](https://arxiv.org/abs/2305.14540)

### Inferences
- Expect two separate error sources in our relation checks.
  1. *Generator-side*: the perturbed dialogue may not actually require the expected change. Examples: the dropped "chit-chat" turn actually carried information; the flipped outcome is ambiguous. This is Cho et al.'s dominant false-positive category. Verify perturbations, for example with a spot-check sample, before trusting relation scores.
  2. *Checker-side*: embedding or NLI comparators misread paraphrase, negation and compression (Mujahid; Cho). LLM judges miss subtle single edits (SummEdits) and penalize benign edits about a third of the time (FBI SI).
- A rough prior for an LLM relation checker on model-checked relations is 10–40% error per pair. That range comes from FBI reference-guided (11% miss on facts, 37% false penalty on invariants) and TofuEval / SummEdits (single-edit detection 60–90% balanced accuracy, depending on model).
- This is not a measured number for our setting. It argues for aggregating over many dialogues and for reporting checker agreement with hand labels on a small sample.

### Gaps
- No metamorphic-testing paper for *summarization* with an *LLM* relation checker and reported false-violation rates was found. The previous check, `summarization-metamorphic-literature-check.md`, found none either: METAL uses distance thresholds, and LLMorph has no summarization.
- arXiv 2605.13898 (survey of metamorphic testing and LLMs, v1, 12 May 2026) was downloaded but not read. It may list LLM-as-oracle studies.
- arXiv 2406.06864 (metamorphic prompt testing for code, reportedly 8.6% false positives per search snippet) was not opened; the figure is unverified.

---

## Q4. Implications: which of our relations can be checked by code, which need a judge, expected reliability

### Takeaway
- Rule-checkable, high reliability:
  - Speaker rename: only names change.
  - Typed value swap (Friday → Saturday, numbers, times): new value present, old value absent.
  - Remaining failure modes are paraphrased mentions ("tomorrow" for a date) and pronoun substitution.
- Judge-needed, moderate to low reliability:
  - Outcome flip (antonym or negation type).
  - Key-utterance deletion (omission).
  - Chit-chat drop (invariance).
- A pairwise, change-aware judge with the original summary as reference is the best-supported design. Rule pre-filters should handle empty, degenerate and length-outlier outputs.

### Cited Findings (evidence each row relies on)
- Clean swaps are where specialized checkers reach about 100% and LLMs about 75–90%. Pronoun swap is the weak spot. — [Laban et al. 2023, Table 2](https://arxiv.org/abs/2305.14540)
- Antonym and entity modification are the hardest single edits for all checkers. Negation insertion is the easiest. — [Laban et al. 2023, Table 10](https://arxiv.org/abs/2305.14540)
- Speaker or role errors are the dominant real error in SAMSum summaries. — [Wang et al. 2022](https://arxiv.org/abs/2210.11777)
- Metrics produce false alarms under negation-style rephrasing and compression, and reward added source text. — [Mujahid et al. 2025](https://arxiv.org/abs/2511.07689)
- Reference-guided judging is the most sensitive setting; pairwise is mid; single-answer is worst. — [Doddapaneni et al. 2024](https://arxiv.org/abs/2406.13439)
- Pairwise style distractors affect preference questions. — [Tripathi et al. 2025](https://arxiv.org/abs/2504.14716)
- Judges tie identical answers. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Degenerate outputs fool judges. — [Zhao et al.](https://arxiv.org/abs/2507.08794); [Zheng et al. 2025](https://arxiv.org/abs/2410.07137)

### Inferences (interpretation, not measured)

| Relation | Checker | Expected reliability and main failure mode |
|---|---|---|
| Rename speakers → only names change | **Code**: map names in the summary, then exact or near-exact match (or ROUGE ≈ 1 after mapping) | High. Fails when the summary refers to a speaker by pronoun or role, or when the regenerated summary rephrases beyond the rename. Separate "summary changed beyond names" from "summary wrong". |
| Change fact Friday → Saturday → new present, old absent | **Code**: typed string match with a small normalizer (weekday, date, number, time synonyms) | High precision. Recall drops on paraphrase ("the day after", "this weekend") and when the summary omits the fact in *both* versions. An omitted fact should count as "not covered", not as a pass; this is COVERAGE-TRACE's omission problem. |
| Drop a chit-chat turn → content unchanged | **Judge (pairwise, both summaries shown, told which turn was removed)**, with a code pre-check (e.g., set of entities and numbers unchanged) | Moderate. Judges and metrics flag benign rephrasing; FBI SI implies about 37% false penalties in a related setting. Mitigations: ask "is any *fact* added or lost?" rather than "same?"; accept paraphrase explicitly; run both orders. Also verify that the dropped turn is truly content-free (generator-side false positives). |
| Flip outcome accept → refuse → conclusion flips | **Judge (pairwise, told the expected flip)** | Moderate to low. This is the antonym/negation type: negation is easiest, antonym hardest (SummEdits). Main risk: the summary drops the outcome in both versions, so there is "nothing to flip". Add a code check that some outcome word is present, or a judge sub-question "does each summary state the outcome?". |
| Delete key utterance → that fact disappears | **Code first** if the fact is a typed value (absent-string check); otherwise **judge** | For typed facts, high. For untyped facts (a decision, a reason), the judge must detect an omission, which no surveyed checker is good at; QA and NLI checkers target unsupported content, not missing content. A hallucinated re-insertion of the deleted fact is the extrinsic-information type, which is relatively easy to detect (TofuEval §5.2). |

- Design notes that follow from the evidence:
  - Show the judge the *dialogue diff* and *both summaries*, and ask a binary or three-way question about the stated relation. Do not ask for a quality score; that invites length and extractiveness preference.
  - Randomize or swap the order of the two summaries and keep only verdicts that agree across orders (MT-Bench, Wang et al.).
  - Filter empty, very short and verbatim-copy summaries with rules *before* judging. Otherwise invariance relations are trivially satisfied, and pointwise judges reward copying (FIB, He et al.).
  - Judge temperature 0. Avoid asking for explanations if self-agreement matters: TofuEval found explanations *lowered* κ, although at temperature 0.7.
  - Hand-label 50–100 relation pairs and report checker agreement before using relation pass rates as an optimization signal. The literature gives no transferable error rate for this exact question.

### Gaps
- No empirical number exists for "LLM judge accuracy on pair-consistent-with-known-change" for summaries. The relation-checker error rates above are extrapolations from FBI, SummEdits, TofuEval and Cho et al.
- No found work tests whether a change-aware pairwise judge is less prone to length drift than a pointwise judge on the *same* summarization outputs. This would need our own check.
