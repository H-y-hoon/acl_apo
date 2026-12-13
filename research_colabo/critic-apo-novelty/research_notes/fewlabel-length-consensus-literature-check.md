# Few-label length + label-free content selection: literature check

**Scope note.** Collected 2026-12-07 for the experiment session's spec 10.36 ("fix output length L* from the mean length of 5 gold summaries, truncate every output at L*, then rank by consensus = mean ROUGE-1 F1 against the other real-prompt summaries"). Sources actually opened as full text (PDF → text, grep against original wording) on 2026-12-07: Sun et al. 2019 (ACL Anthology W19-2303), Dubois et al. 2024 (arXiv 2404.04475v2), Zhang et al. 2024 GLaPE (EMNLP 2024 main, ACL Anthology 2024.emnlp-main.121), Retkowski & Waibel 2025 (arXiv 2501.00233v2), Schumann et al. 2020 (ACL 2020, 2020.acl-main.452), CriSPO (arXiv 2410.02748), OPRO (arXiv 2309.03409v3), SPO (arXiv 2502.06855), Zhang et al. UFPL (arXiv 2410.03124v3), Zhen et al. 2025 (ACL 2025 Industry, 2025.acl-industry.67). Heineman et al. 2024, Louis & Nenkova 2013, Müller & Sennrich 2021, Zero-Label Prompt Selection and Sorensen et al. 2022 were verified earlier in `consensus-score-literature-check.md` and are not re-fetched here. Search used web search (standard + extended); items seen only in search snippets are marked "snippet only, not opened".

Venue labels: **verified** = official proceedings page/PDF; **author-stated** = arXiv comment; **unverified**.

---

## 1. Short answers

| Question | Answer |
|---|---|
| Q1. Prior work that uses a few labels only for length/format and selects content label-free, in prompt optimization/selection? | **Not found as a combination.** Each half exists: label-free prompt selection by consistency/consensus (GLaPE, Heineman 2024, ZPS) and length fixed from reference statistics with content chosen by an unsupervised objective (Schumann 2020, at decoding level, not prompts). CriSPO's own worked example shows that much of what reference-based critiques tell the optimizer is length. |
| Q2. Length-controlled summary evaluation/selection? | **Well established.** Truncate-to-target is the pre-neural ROUGE best practice; Sun et al. 2019 show ROUGE F1 is non-linear in length and normalize by a same-length random system; LC AlpacaEval regresses length out of judge preferences. LLaMA-3 does not follow length instructions exactly (Retkowski & Waibel 2025), which bears on "truncate vs instruct" in the loop. |
| Q3. Better than plain few-label APO (ROUGE on 5–10 golds)? | **Not shown yet; the decisive baseline is missing.** The plausible advantage is coverage: labels set one scalar, while content is judged on all unlabeled inputs instead of 5. Must be compared at equal label budget against "ROUGE on the same 5 golds (truncated at L*)", over many label draws. |
| Q4. G1 contribution? | **No, baseline/control only.** Consensus = Heineman 2024; fixed length = DUC practice / Sun 2019; the decomposition mirrors Schumann 2020. Its value is (a) a mandatory control for any later label-free score, and (b) a diagnostic finding (length explained the 10.33–10.35 failures). |

---

## 2. Evidence

### 2.1 Length-controlled evaluation

**Sun, Shapira, Dagan, Nenkova 2019.** "How to Compare Summarizers without Target Length? Pitfalls, Solutions and Re-Examination of the Neural Summarization Literature." NAACL 2019 Workshop on Methods for Optimizing and Evaluating Neural Language Generation (venue: verified, ACL Anthology W19-2303). Opened 2026-12-07.
- Quote (abstract): "summaries of different length produced by the same system have a clear non-linear pattern of quality as measured by ROUGE F1 scores: initially steeply improving with summary length, then starting to gradually decline."
- Quote (abstract): "possibly confounding improvements of summarization techniques with potentially spurious learning of optimal summary length."
- Quote (intro): "Best practices for using ROUGE call for truncating the summaries to the desired length (Hong et al., 2014)."
- Method: ROUGE "normalized by those of a random system producing summaries of the same length."
- Relevance: 10.36's truncation-at-L* step is the classical fix, and "spurious learning of optimal summary length" names exactly what an APO loop scored by ROUGE F1 can learn. The paper is about evaluating systems, not selecting prompts.

**Dubois, Galambosi, Liang, Hashimoto 2024.** "Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators." arXiv 2404.04475v2; COLM 2024 per search snippet (venue: unverified here). Opened 2026-12-07.
- Method: a regression (GLM) on judge preferences, predicting the preference "with a zero difference in lengths"; the counterfactual question is what the preference would be if "model m had the same length as those of the baseline b".
- Result quote: length control raises the Spearman correlation with Chatbot Arena "from 0.94 to 0.98".
- Relevance: this is post-hoc statistical control, not truncation. It could be applied to the PoC's judge scores (regress score on log length), which is the judge-side counterpart of 10.36. Not used for prompt optimization in the paper.

**Retkowski & Waibel 2025.** "Zero-Shot Strategies for Length-Controllable Summarization." arXiv 2501.00233v2 (venue: unverified). Opened 2026-12-07.
- Quote (abstract): "Large language models (LLMs) struggle with precise length control, particularly in zero-shot settings."
- Quote (abstract): "experiments with LLaMA 3 reveal stark differences in length adherence across measures and highlight inherent biases of the model."
- Their fixes: length approximation (convert to a measure the model follows well), target adjustment, sample filtering, automated revisions.
- Relevance: if the loop replaces truncation with a length instruction (the untested case in 10.36), Llama-3.1-8B will not hit L* exactly, so the length confound partly returns. Sample filtering (generate several, keep the one closest to L*) is a cheap middle ground.

**Müller & Sennrich 2021** (verified earlier): MBR with an overlap utility inherits the utility's length bias. Under truncation this is neutralized by construction, which is why 10.36's length baselines are weak (as the experiment session already noted).

Search snippets only, not opened: Napoles et al. 2011 (sentence compression should be compared at matched compression rate; cited inside Sun 2019); a 2026 legal-QA study reporting that ProTeGi optimized against LLM judges produced longer answers (arXiv 2604.20726). Do not cite these without opening them.

### 2.2 Length from reference statistics, content from an unsupervised objective

**Schumann, Mou, Lu, Vechtomova, Markert 2020.** "Discrete Optimization for Unsupervised Sentence Summarization with Word-Level Extraction." ACL 2020 (venue: verified, 2020.acl-main.452). Opened 2026-12-07.
- Quote: "our approach is able to explicitly control the length of a summary as a hard constraint. In all previous work, the summary length is weakly controlled by length embeddings or a soft length penalty."
- Quote: "the generated summaries by different systems vary considerably in average length, for example, ranging from 9 to 15 on a headline corpus."
- Setup: "the reference has 8 words on average"; one experiment "sets the desired target length as 8 words".
- Relevance: the same decomposition as 10.36 (length from reference statistics, content from a label-free objective), at the level of generating a summary rather than choosing a prompt. The length came from a corpus-level average, not from 5 samples.

### 2.3 Label-free prompt selection/optimization (content side)

**GLaPE, Zhang, Zhang, Zhao 2024.** "GLaPE: Gold Label-agnostic Prompt Evaluation for Large Language Models." EMNLP 2024 main (venue: verified, 2024.emnlp-main.121). Opened 2026-12-07.
- Method: "self-consistency evaluation and mutual-consistency refinement"; they "substitute the accuracy evaluation method in OPRO with" GLaPE.
- Tasks: 8 reasoning sets (AddSub, AQuA, Big-Bench Date, GSM8K, MultiArith, SVAMP, StrategyQA, MATH), all with discrete answers.
- Relevance: a direct label-free APO precedent (OPRO loop), which further narrows G1. Its mutual-consistency step, which compares answers across prompts, is a consensus signal. It needs exact-match answers, so it does not cover free-form summaries. Heineman 2024 (verified earlier) covers free-form generation via output similarity. **This paper should be added to the G1 counterexample list if it is not already there.**

**Heineman et al. 2024, Zero-Label Prompt Selection, Sorensen et al. 2022.** See `consensus-score-literature-check.md`.

### 2.4 Few labels plus unlabeled data in prompt optimization

**Zhen et al. 2025.** "Enhancing LLM-as-a-Judge through Active-Sampling-based Prompt Optimization." ACL 2025 Industry (venue: verified, 2025.acl-industry.67). Opened 2026-12-07.
- Quote: "our method starts with no labeled data and iteratively selects and labels a small, diverse, and informative subset of samples to guide prompt refinement."
- Relevance: a few labels used for everything (content included), chosen actively. This is the "few-label APO" family that 10.36 must beat or complement.

**Zhang et al. UFPL.** "Unsupervised Prompt Learning with Few-shot Examples for Answering Objective Questions." arXiv 2410.03124v3 (venue: unverified). Opened 2026-12-07.
- It uses pseudo-labels and requires consistent answers; restricted to "objective question answering". Not applicable to summaries.

### 2.5 What labels actually teach an APO optimizer: length

**CriSPO** (arXiv 2410.02748; this repo's base). Opened 2026-12-07.
- In its worked SAMSum example, the reference-based critique reads: "Number of words: The predicted summaries tended to be longer with more details while the reference summaries were shorter and more concise."
- The suggestion is "Specifying the expected length of the summary (e.g. 1-2 sentences)".
- Relevance: an interpretation, not a claim of the paper. A large share of the label signal in reference-based summary APO is length and format. This supports 10.36's premise that "labels → length" captures much of what labels contribute, and it also means plain few-label APO already gets length "for free".

**Sample-size statements.**
- OPRO (5.4) does not hold out a validation set by default. It argues that overfitting "is less harmful when each candidate solution ... overfits to a similar extent", and it optimizes on "3.5% examples from the GSM8K training set".
- SPO's abstract claims comparable results with "fewer samples (e.g., three samples)".
- Neither paper studies summarization with 5 labels, so neither settles Q3.

---

## 3. Judgment

### Q3. Length-only vs few-label APO
1. **Same budget, different use.**
   - Few-label APO spends 5 golds on both length and content, but judges content on only those 5 inputs.
   - 10.36 spends them on one scalar (L*) and judges content on every unlabeled input (818 here).
   - The case for 10.36 is therefore lower selection noise on content. That is a testable claim, not an established one.
2. **The weakness is shared.** L* itself ranged from 16 to 32 across draws of 5 golds. A noisy L* moves every truncated score, so the label noise has moved, not gone.
3. **A stronger framing.** Length can be stated by a user without any labels ("about 25 tokens"; DUC-style budgets). Framed as "length is a spec", the setting becomes label-free again. It is then simply length-budgeted consensus selection, which is Heineman 2024 plus classical truncation.
4. **Decisive comparison** (no model calls; reuses `summaries.csv`). Draw many 5-gold subsets and, for each draw, select a prompt by each of:
   - (a) ROUGE-1 on those 5 golds, truncated at their L*;
   - (b) consensus at L*;
   - (c) (a) and (b) combined;
   - (d) consensus at a fixed spec length without labels.

   Compare the distribution of test ROUGE of the selected prompt. This resamples labels on fixed outputs; it is not a multi-seed rerun.

### Q4. G1
- None of the three parts is new: consensus selection (Heineman 2024), fixed-length truncation for fair comparison (DUC practice; Sun 2019), and the length/content decomposition (Schumann 2020).
- The yardstick is circular: consensus is ROUGE-1 among summaries, and the target is ROUGE-1 against the gold at the same length. The agreement is partly an artifact of using the same overlap measure.
- Consensus measures typicality: R < P0 is still true.
- Discrimination among near-duplicate candidates is weak (0.20). That is exactly the regime of a real APO loop.
- **Verdict: baseline and control.** Any later label-free score should be reported against "length-fixed consensus". The finding that length explains the earlier failures belongs in the analysis section, not the contribution list.
