# QA ("quiz") score as a judge-free, reference-free summary signal: literature check

## Scope note
- Collected 2026-12-06, after the information-gain diagnostic failed (jiyul-poc-repro `구현 명세.md` §10.33). The request came from the main session.
- Purpose:
  - (1) Find out what QA-based summarization metrics measure and their known weaknesses.
  - (2) Find out whether QA scores were already used as a reward, a prompt-optimization objective or a selection signal. This tests the narrowed gap G1.
  - (3) Inform the Korean design `reports/질의응답 검증 실험 설계안.md`.
- Sources:
  - Two subagents opened the originals.
    - Most were read as ACL Anthology PDFs extracted with pdftotext. So arXiv versions do not apply unless stated.
    - arXiv-only items: Shannon Score 2103.10918v2, QAPyramid 2412.07096v2, Cmprsr 2511.12281 (current HTML, v2 dated 2026-01-08 per the subagent), RECOMP 2310.04408 and others.
  - Their full per-paper notes are kept verbatim as Appendix A and Appendix B. They include venue status and quotes marked "verbatim, checked" (grepped against pdftotext output).
  - Venue labels follow the project convention: verified / author-stated / unverified.
  - In addition, I fetched the Cmprsr arXiv HTML myself on 2026-12-06 and grepped the three passages the G1 verdict depends on (see §2.1).
- Not opened in full: SummEval (TACL 2021), GO FIGURE, PROMST, LLMLingua/LongLLMLingua, TACO-RL, PCRL, ConSUM, Nano-Capsulator page, FeedSum (snippets only). Nothing was found that measures the length bias of QA metrics specifically.

## 1. What QA-based metrics measure (summary of Appendix A)

| Metric | Questions from | Answered on | Matching | Targets |
|---|---|---|---|---|
| APES (NAACL'19) | reference (entity cloze) | summary | accuracy | content recall |
| SummaQA (Scialom et al., EMNLP'19) | **source** (cloze) | summary | F1 / confidence | content recall, reference-free |
| QAGS (ACL'20), FEQA (ACL'20), QAFactEval (NAACL'22) | summary | source (+ summary) | F1 / LERC | faithfulness |
| QuestEval (EMNLP'21) | both; recall part = **source** questions | summary | answerability (recall), F1 (precision) | both; query weighter trained on references |
| QAEval (TACL'21) | reference | summary | EM/F1 (+ learned) | content |
| QAPyramid, FineSurE, RoSE ACU | reference / human keyfacts | summary | human or LLM | content |

Closest to our quiz: SummaQA's reference-free mode and the QuestEval recall part (source questions answered from the summary).

### Known weaknesses that matter for the design
- **Weak at the summary level, especially on dialogue.**
  - DialSummEval (SAMSum, 14 systems), Pearson for Relevance at system / summary level:
    - QuestEval 0.83 / 0.37.
    - SummaQA-conf 0.67 / 0.39.
    - BLANC-help 0.60 / 0.50.
    - ROUGE-1 0.40 / 0.30.
  - RoSE on SamSum, summary-level Kendall against ACU: SummaQA .102, QAEval .384, ROUGE-1 .439.
  - Interp.: per-dialogue rankings from a source-question score may be noisy. System-level (prompt-level) agreement is the more promising use, which matches how APO selects.
- **Length.** All recall-type content measures are length-biased:
  - Sun et al. 2019: ROUGE recall rises with length even for a random system.
  - RoSE adds a length penalty (nACU).
  - BLANC correlates with length at 0.47.
  - Shannon Score correlates with length at 0.43 and Info Diff at 0.54 on SummEval; that paper's information-difference score is the closest relative of our failed information gain.
  - QAPyramid notes that recall gives a perfect score to a copy of the source.
  - Interp.: fixing the length budget is necessary. A QA score without it would repeat the §10.33 failure.
- **Question quality and answer matching dominate the error.**
  - QAGS: 8.75% of questions are nonsensical, 32.5% are answered wrongly on the article, and F1 misses 8% of correct paraphrased answers.
  - FEQA: 16% of errors come from F1 penalising correct answers phrased with different spans.
  - QAEval calls EM/F1 "noisy answer verification methods" (Appendix A).
  - QAFactEval: question generation, answerability filtering and a learned matcher (LERC) matter most.
  - EM is the weakest choice.
- **Entity bias.** APES focuses on "a relatively easy type of questions" (entities). With uniform weighting, trivial facts count as much as the gist. QuestEval's weighter exists because "a summary necessarily has a constrained length", but it is trained on references.
- **No penalty for hallucination.** Source questions answered from the summary do not penalise added false content. QAFactEval says source-side questions "may confound factual consistency with relevance".
- **Correction to the request's premise.** Deutsch & Roth (CoNLL'21) do not show that QAEval is driven by lexical overlap. QAEval is the exception, with 42% of its score explained by content-unit matches, against 25% for ROUGE and 15% for BERTScore. They call this preliminary.

## 2. Has a QA score been used as a reward or a prompt objective? (summary of Appendix B)

### 2.1 Instruction level: Cmprsr is the closest prior work
Cmprsr (Zakazov et al., arXiv 2511.12281; venue unverified) uses TextGrad to optimize the compressor's **system prompt**. The objective is QA accuracy on question–answer pairs derived from MeetingBank transcripts, so the score is source-derived and reference-free. I grepped the arXiv HTML on 2026-12-06:
- Grading uses an LLM judge. Verbatim, checked: "We evaluate QA performance using a 10-point LLM judge that grades each answer."
- On length. Verbatim, checked: "longer outputs (weaker adherence) retain more relevant information, boosting the LLM-Judge score."
  - Length is handled by a target compression rate in the prompt and a second objective, with prompts forming a Pareto front. The score itself is not made robust to length.
- On gaming. A QA reward was tried and dropped in the GRPO weight-training stage. Verbatim, checked: "the model exploited this reward by outputting many possible answers instead of compressing effectively."

How Cmprsr differs from our setting:
- It uses an LLM judge for answer matching.
- Length is constrained rather than built into the score's robustness.
- Its task is prompt compression for downstream use, not summarization.
- The optimizer is TextGrad with judge feedback.

### 2.2 Weight level (adjacent)
- **Scialom et al. 2019 (EMNLP-IJCNLP, verified)**: an RL reward from questions generated from the source and answered on the summary. It is reference-free and judge-free.
  - Verbatim, checked: "questions and answers are generated from the source article text rather than from the reference summary."
  - The subagent's grep found no analysis of length or reward hacking.
- Arumae & Liu 2019 and Gunasekara et al. 2021: QA rewards that need references.
- QUALS 2021: faithfulness via QA likelihood.

### 2.3 Per-output level
- Wan et al. 2023 rerank beam candidates with a composite score that includes QuestEval.
- RECOMP selects among prompt outputs per example using the gold answer, so it needs references.

### 2.4 Instruction level, not QA
CriSPO's AST extension adds AlignScore, which is reference-free and judge-free but measures faithfulness. SPO and GRAD-SUM use LLM judges. GEPA uses a task metric plus textual feedback. These were checked at abstract or search level.

### 2.5 Searched with no hit
- Prompt or instruction optimization with QuestEval, QAFactEval or answerability as the objective.
- DSPy with a QA metric.
- QAFactEval as an RL reward.
- GRPO summarization with a source-QA reward.

## 3. Consequences for gap G1 (interpretation)
- The narrowed wording sent by the main session was: "no method makes an input-preservation score robust to length and gaming and uses it to optimize an instruction."
  - It **survives only as a conjunction**. Cmprsr already optimizes an instruction with a source-derived QA score, and Scialom et al. 2019 already used a reference-free, judge-free QA reward at weight level.
- What remains is all four of the following together:
  - (i) the instruction level,
  - (ii) a source-only QA score,
  - (iii) mechanical answer matching with no LLM grading,
  - (iv) a score whose length and gaming robustness is tested by pre-registered controls (length baselines, empty, name-only and copy summaries).
- Strength: **weak to moderate**, down from moderate.
  - Relative to Cmprsr, the difference is mainly (iii) and (iv) plus the task.
  - That is an incremental difference, so it should be stated as such.
- Cmprsr's GRPO observation (the model learned to list many candidate answers) is direct evidence for the gaming risk in stage 2 of our design. A fixed token budget limits it but does not remove it.

## 4. Consequences for the experimental design (interpretation)
- Make the fixed length budget primary, and require the score to beat both length baselines. Report per-token forms only, without using them for decisions.
- Use token F1 as the primary score and EM as secondary. Add a lenient match (all gold content tokens appear in the answer) as a report-only check against paraphrase misses. Do not use LLM grading, since it would reintroduce a judge.
- Filter questions with a round-trip check (answerable from the full dialogue). Subtract the empty-summary accuracy.
- Tag questions whose answer is a speaker name (name control). Record answer positions (copy control).
- Expect noisy per-dialogue correlations, given DialSummEval and RoSE. Weight prompt-level (kind-level) agreement accordingly, but keep the per-dialogue comparison against length baselines as the guard against the §10.33 failure mode.
- Information-gain variants left untested after §10.33 are out of scope here. Two are worth noting:
  - Score only content tokens, excluding speaker tags and function words.
  - Normalize by the full-dialogue gain, as in the Shannon Score family; that family still shows length correlation 0.43–0.54 (Appendix A §9).
- Monitor stage-2 outputs for answer-listing or keyword-stuffing. Hallucination is not penalised by recall QA, so track a separate faithfulness monitor (not used for selection).

## References
See Appendices A and B for full bibliographic entries, venue status and quotes.

---

# Appendix A — QA metrics (subagent notes, 2026-12-06, kept verbatim)


Scope note
- Collected 2026-12-06. All checks dated 2026-12-06.
- Sources opened: the ACL Anthology abstract page for papers 1-8 (title, authors, venue). Full text read from the official PDFs: the ACL Anthology camera-ready PDF for papers 1-8, RoSE, FineSurE, BLANC, SummaQA and Sun et al. 2019, and arXiv PDFs for Shannon Score (2103.10918v2) and QAPyramid (2412.07096v2). I extracted text with pdftotext and grepped it.
- Version caveat: for papers 1-8 I read the **Anthology camera-ready**, not an arXiv version, so no arXiv version number applies to them.
- Venue labels:
  - "verified" = I saw the Anthology page or the proceedings header in the Anthology PDF.
  - "author-stated" = taken from arXiv metadata or the PDF header only.
- Quotes marked "verbatim, checked" were copied from the extracted PDF text. Line breaks and hyphenation were rejoined, and nothing else was changed.
- Not opened: SummEval (Fabbri et al. 2021 TACL) full text; Gabriel et al. 2021 (GO FIGURE); a "length as confound" paper for QA metrics specifically (I found none). Also not opened: QAEval's later LERC variant (the TACL paper uses EM/F1 only).
- Labels in this note: "Paper says" = the paper's own content. "Interp." = my interpretation for our quiz-score design.

---

## 1. APES. Eyal, Baumel, Elhadad (2019)
- **Title:** "Question Answering as an Automatic Evaluation Metric for News Article Summarization"
- **Venue:** NAACL-HLT 2019, Vol. 1, pp. 3938-3948. Verified (Anthology N19-1395).
- **Paper says:**
  - **Question source:** the **reference summary**. Questions are fill-in-the-blank (cloze) items made by masking named entities: on CNN/DM these come from the dataset; on TAC they are generated with spaCy NER.
  - **Answerer:** a reading-comprehension model (Chen et al. 2016) that answers from the candidate summary.
  - **Score:** the percentage of questions answered correctly (accuracy).
  - **Target property:** content selection (recall of salient entities).
- **Human correlation:**
  - Data: TAC 2011 AESOP, only the "Investigations and Trials" topic (204 docs), because the other topics average 0.65 entities per summary.
  - Summary-level Pearson against Pyramid / Responsiveness: APES 0.608 / 0.576; ROUGE-1 0.590 / 0.540; ROUGE-L 0.599 / 0.537.
  - APES correlates about 0.6 with ROUGE, while ROUGE variants correlate about 0.9 with each other.
- **Weaknesses the paper reports:**
  - The method is restricted to entity-dense genres.
  - The paper says it focuses "on a relatively easy type of questions" (verbatim, checked).
  - Adding entities is not a free win: "mentioning too many entities causes a decrease in the QA accuracy, as the number of possible answers increases" (verbatim, checked).
- **Criticism by QAEval (paper 5):**
  - APES "may fail to accurately score summaries that do not have a sufficient number of named entities" (verbatim, checked).
  - APES's own evaluation used only 8 TAC'11 inputs.

## 2. QAGS. Wang, Cho, Lewis (2020)
- **Title:** "Asking and Answering Questions to Evaluate the Factual Consistency of Summaries"
- **Venue:** ACL 2020, pp. 5008-5020. Verified (2020.acl-main.450).
- **Paper says:**
  - **Question source:** the **summary**. Answer candidates are 10 named entities and noun phrases (spaCy). The question generator is BART fine-tuned on NewsQA; it produces 100 candidates and keeps K=20 after filtering.
  - **Answerer:** BERT-large trained on SQuAD2.0, which can output "unanswerable". It answers from both the source and the summary.
  - **Answer comparison:** token-level F1.
  - **Target property:** faithfulness (precision).
- **Human correlation:** summary-level Pearson with consistency judgments is 54.53 on CNN/DM (235 summaries; ROUGE-2 is 17.72) and 17.49 on XSUM (239). With EM instead of F1: 45.97 / 18.10.
- **Error analysis** (400 triplets, XSUM):
  - 8.75% of questions are nonsensical.
  - 32.50% of questions are answerable from the article but answered incorrectly, which the paper reads as poor QA transfer.
  - In 8.00% of cases both answers are correct, but the "answers have high lexical variation such that F1 score fails to detect their similarity" (verbatim, checked).
  - Because answer candidates are mostly entities and noun phrases, QAGS is strongest on entity errors.
- **Stated limits:**
  - QAGS does not measure "fluency, readability, or factual recall" (verbatim, checked).
  - Extractive summaries "may obtain nearly perfect QAGS scores".

## 3. FEQA. Durmus, He, Diab (2020)
- **Title:** "FEQA: A Question Answering Evaluation Framework for Faithfulness Assessment in Abstractive Summarization"
- **Venue:** ACL 2020, pp. 5055-5070. Verified (2020.acl-main.454).
- **Paper says:**
  - **Question source:** **summary sentences**. Noun phrases and entities are masked, then a fine-tuned BART turns each masked sentence into a question.
  - **Answerer:** BERT-base QA trained on SQuAD2.0, answering from the source.
  - **Answer comparison:** F1 against the masked span; "unanswerable" counts as unfaithful.
  - **Target property:** faithfulness.
- **Human correlation** (sentence-level faithfulness annotations; Pearson / Spearman): CNN/DM 32.01 / 28.23, XSum 26.31 / 21.34. Overlap and embedding metrics are near zero or negative on XSum.
- **Content-selection ROUGE does not imply faithfulness:** on XSum, ROUGE against the reference correlates only 4.6-8.3 (Pearson) with faithfulness. The paper concludes content selection and faithfulness "should be measured separately" (verbatim, checked).
- **Error analysis** (100 QA pairs):
  - About 94% of questions are grammatical.
  - The QA model behaves correctly on 78% of questions.
  - 14% of errors involve unanswerability detection.
  - 16% involve F1 penalising correct answers with different spans ("Donald Trump" vs "the President of the United States Donald Trump").
  - QA errors increase when the article is long.

## 4. QuestEval. Scialom, Dray, Lamprier, Piwowarski, Staiano, Wang, Gallinari (2021)
- **Title:** "QuestEval: Summarization Asks for Fact-based Evaluation"
- **Venue:** EMNLP 2021, pp. 6594-6604. Verified (2021.emnlp-main.529).
- **Paper says:**
  - **QG and QA:** both are T5 trained on SQuAD-v2, plus synthetic unanswerable questions. Answers are the named entities and nouns of the text. Questions the QA model gets wrong on their own text are filtered out.
  - **Precision part:** questions come from the summary and are answered on the source; comparison by F1 (as in QAGS).
  - **Recall part:** questions come from the **source** and are answered on the summary. It is scored by **answerability**, 1 − P(unanswerable), not F1. The reason given is that F1 is 0 for "ACL" vs "Association for Computational Linguistics". The paper admits answerability "does not take into account possible model hallucinations, i.e. the summary could answer the question incorrectly" (verbatim, checked).
  - **Query weighter W:** a question counts as "important" if the human reference summary of training documents answers it. The paper motivates this as: "since a summary necessarily has a constrained length, an effective summary should contain the most important information from the source" (verbatim, checked).
  - **Final score:** the harmonic mean of precision and recall.
  - **Reference-free use:** "QuestEval does not require any ground-truth reference" (verbatim, checked). The learned W still needs reference summaries from training data (here CNN/DM).
- **Human correlation** (SummEval, summary-level Pearson for Consistency / Coherence / Fluency / Relevance / Average):

  | Metric | Cons. | Coh. | Flu. | Rel. | Avg |
  |---|---|---|---|---|---|
  | QuestEval, W=learned | 42.0 | 24.0 | 28.4 | 39.2 | 33.5 |
  | Recall only | 30.5 | 22.6 | 19.2 | 37.6 | 27.5 |
  | Precision only | 46.5 | 14.0 | 30.9 | 22.2 | 28.4 |
  | SummaQA (source-question recall) | 8.3 | 8.0 | -2.9 | 26.2 | 9.9 |
  | ROUGE-1, 11 references | - | - | - | - | 22.2 |
  | ROUGE-1, 1 reference | - | - | - | - | 11.8 |

  - On QAGS-XSUM consistency: 29.0 (Recall only 13.9).
  - The learned weighter raises Relevance from 37.5 to 39.2.
- **Length:** the paper has no length analysis. Length is mentioned only in the weighter motivation quoted above.
- **Interp.:** QuestEval's recall part is the closest published analogue of our quiz score, which also asks questions from the source and answers from the summary. Our use of EM/F1 instead of answerability is the trade-off the paper discusses: it catches wrong answers but penalises paraphrases.

## 5. QAEval. Deutsch, Bedrax-Weiss, Roth (2021)
- **Title:** "Towards Question-Answering as an Automatic Metric for Evaluating the Content Quality of a Summary"
- **Venue:** TACL vol. 9, pp. 774-789. Verified (2021.tacl-1.47).
- **Paper says:**
  - **Question source:** the **reference summary**, one question per noun-phrase chunk, from a learned question generator.
  - **Answerer:** a QA model that answers on the candidate summary and can return null.
  - **Answer comparison:** EM and F1.
  - **Target property:** content (information overlap with the reference, recall-like).
- **Human correlation:**
  - TAC'08 / '09 responsiveness: summary-level correlations are lower or comparable. For example, TAC'08 Pearson is QAEval-EM 0.33, QAEval-F1 0.46, ROUGE-2 0.48.
  - System level is state of the art: Kendall τ 0.76 on TAC'08, versus 0.70 for Pyramid.
  - The authors attribute the gap to noisy individual QA pairs that average out, given about 110 questions per summary and more than 5,000 per system.
- **Weaknesses:**
  - Answerability detection drops from IsAns-F1 92.0 on SQuAD to 52.4 on TAC'08 and 75.3 on CNN/DM.
  - EM/F1 fall far below human-judged accuracy, so they are "noisy answer verification methods" (verbatim, checked).
  - The paper notes this is worse when the gold and predicted answers come from different texts.
  - The CNN/DM results may be inflated because generated and reference summaries share many tokens with the questions.
- **Length:** not analysed. The TAC data use fixed-budget summaries [prior knowledge, not re-fetched].

## 6. QAFactEval. Fabbri, Wu, Liu, Xiong (2022)
- **Title:** "QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization"
- **Venue:** NAACL 2022, pp. 2587-2601. Verified (2022.naacl-main.187).
- **Paper says:**
  - **Question source:** the summary. Components were ablated; the best setup uses NP-chunk answers, BART-large QA2D question generation and Electra-large QA, with answer overlap scored by **LERC** (a learned 1-5 answer-similarity model).
  - **Two answerability steps:**
    - IsAnsweredSumm filter: drop questions that the summary itself cannot answer.
    - Answerability penalty: a question unanswerable on the source scores 0.
  - **Target property:** faithfulness.
- **Results:** SummaC average balanced accuracy is QAFactEval 77.8 vs QuestEval 68.2.
- **Findings on components:**
  - EM is much worse than the other overlap metrics.
  - Question generation and answerability matter more than QA model size.
  - More extractive, longer questions (about 17 tokens, about 20% novel unigrams) work better than fluent abstractive ones (T5-SQuAD, about 47% novel unigrams, which sometimes hallucinates).
- **Critique of source-side questions:** "generating questions from the source may confound factual consistency with relevance" (verbatim, checked).

## 7. Deutsch & Roth (2021), CoNLL
- **Title:** "Understanding the Extent to which Content Quality Metrics Measure the Information Quality of Summaries"
- **Venue:** CoNLL 2021. Verified only weakly: I downloaded the Anthology PDF for 2021.conll-1.24 and the title matches, but I did not open its abstract page.
- **Paper says:**
  - ROUGE and BERTScore mostly measure **topic similarity, not information overlap**. On TAC'08, topic, stopword and information matches explain 70.6%, 54.6% and 2.2% of ROUGE.
  - Only 25% of ROUGE's alignment weight and 15% of BERTScore's is explained by matches between summary content units (SCUs).
  - Most other metrics correlate about 0.2 more with ROUGE-1 than with Pyramid.
- **Correction to the premise in the request:** the paper finds QAEval is the **exception**, not lexical-overlap-driven.
  - QAEval-F1's correlation gap between ROUGE and Pyramid is only 0.02.
  - On average 42% of QAEval-F1 is explained by SCU matches.
  - 46% of summaries have at least 50% of their score explained by SCU matches, versus under 4% for ROUGE and 0% for BERTScore.
  - The authors call this "preliminary evidence".

## 8. DialSummEval. Gao & Wan (2022): QA metrics on SAMSum
- **Title:** "DialSummEval: Revisiting Summarization Evaluation for Dialogues"
- **Venue:** NAACL 2022, pp. 5693-5709. Verified (2022.naacl-main.418).
- **Setup:** 100 SAMSum test dialogues × 14 systems, 3 expert annotators. Dimensions: coherence, consistency, fluency, relevance. QuestEval is run in its reference-less mode.
- **Table 3, Pearson r (system-level / summary-level):**

  | Metric | Coherence | Consistency | Fluency | Relevance |
  |---|---|---|---|---|
  | QuestEval | 0.50 / 0.15 | **0.85 / 0.39** | 0.75 / 0.20 | **0.83 / 0.37** |
  | FEQA | 0.82 / 0.27 | 0.32 / 0.16 | 0.84 / 0.26 | 0.25 / 0.10 |
  | SummaQA-conf | -0.08 / -0.03 | 0.64 / 0.39 | 0.03 / -0.01 | 0.67 / 0.39 |
  | SummaQA-F1 | -0.26 / -0.11 | 0.58 / 0.26 | -0.06 / -0.06 | 0.62 / 0.29 |
  | BLANC-help | -0.32 / -0.21 | 0.54 / 0.45 | -0.13 / -0.08 | 0.60 / 0.50 |
  | BARTScore (source→hypothesis) | 0.09 / 0.08 | 0.62 / 0.44 | 0.24 / 0.15 | 0.60 / 0.42 |
  | ROUGE-1 | 0.59 / 0.30 | 0.42 / 0.33 | 0.58 / 0.27 | 0.40 / 0.30 |

  System level has only 14 points.
- **Paper says:**
  - BARTScore and QA-based metrics perform best overall.
  - FEQA, though designed for consistency, does best on coherence and fluency and poorly on consistency and relevance. From this the paper suggests "generating questions from the original dialogue may be more reliable in measuring consistency" (verbatim, checked).
  - ROUGE's ability to reflect relevance is "questionable".
  - Extractive LONGEST-3 scores high on relevance because SAMSum dialogues are short.
  - No length analysis of the metrics.
- **Interp.:** source-question recall metrics (SummaQA, QuestEval recall) track relevance on SAMSum at the system level. At the summary level, which is the regime used to rank candidate prompts on a single dialogue, correlations are only about 0.3-0.4.

## 9. Length bias of recall-type and reference-free content metrics
- **Sun, Shapira, Dagan, Nenkova (2019)**, "How to Compare Summarizers without Target Length? Pitfalls, Solutions and Re-Examination of the Neural Summarization Literature", NeuralGen workshop, pp. 21-29. Verified via the Anthology PDF header (W19-2303).
  - "ROUGE recall keeps increasing as the summary becomes longer" (verbatim, checked). Even a random system gains recall when allowed more length.
  - ROUGE F1 rises steeply with length, then declines slowly, so it does not penalise lengths in the typical neural range.
  - They propose normalising by a random system of equal length.
  - A pilot human study also shows perceived quality rising with length.
- **RoSE / ACU. Liu, Fabbri, et al. (2023)**, "Revisiting the Gold Standard: Grounding Summarization Evaluation with Robust Human Evaluation", ACL 2023. Verified via the proceedings header (2023.acl-long.228).
  - Atomic content units (ACUs) come from the **reference** summary. Annotations cover CNNDM, XSum **and SamSum**.
  - The ACU score is recall, so they add nACU = ACU × e^{min(0, (1 − |s|/|r|)/α)}, where α is set by decorrelating the score from length.
  - Reference-free human protocols (Prior, Ref-free) correlate strongly with summary length: "annotators may favor longer summaries" (verbatim, checked).
  - Table 6, Kendall τ against ACU on **SamSum**, system / summary level:
    - SummaQA (source-question QA): .643 / **.102**
    - QAEval: .929 / .384
    - ROUGE-1: .929 / .439
    - Lite3Pyramid: 1.00 / .467
    - G-Eval-4: .929 / .405
  - The paper recommends treating length as a separate quality aspect, and cites the DUC "summary budget" practice.
- **QAPyramid** (paper 10) states explicitly: "This metric is essentially a recall, i.e., a longer summary with more information usually gets a higher score. In an extreme case, when the summary is the same as the source document, it receives a perfect score." (verbatim, checked). It therefore also reports a length-normalised nQAPyramid.
- **BLANC. Vasilyev, Dharnidharka, Bohannon (2020)**, "Fill in the BLANC: Human-free quality estimation of document summaries", Eval4NLP workshop, pp. 11-20. Verified via the proceedings header (2020.eval4nlp-1.2); arXiv 2002.09836v2 also exists.
  - The metric is the gain in BERT's masked-token unmasking accuracy on the document when the summary is available.
  - Correlation with summary length (CNN/DM): BLANC-help Pearson 0.47, humans 0.41. Correlation with compression ratio: BLANC-help 0.75.
  - The paper says "both humans and BLANC will estimate longer summary better" (verbatim, checked), and suggests normalising by compression if length must be excluded.
  - The paper compared systems at "on average of the same length".
- **Shannon Score. Egan, Vasilyev, Bohannon (AAAI 2022)**, arXiv 2103.10918v2, author-stated venue AAAI 2022 (the AAAI page appeared only in search results and was not opened).
  - Information Difference ID = I(D) − I(D|S): the document's log-likelihood gain under GPT-2 when the summary is given as a prompt.
  - Shannon Score = (I(D) − I(D|S)) / (I(D) − I(D|D)). The document itself is the upper reference: "the summary that best preserves the information of a document is the document itself" (verbatim, checked).
  - Spearman correlation with length on SummEval's 1700 summaries: Info Diff 0.54, Shannon Score 0.43. Human Relevance is only 0.21 and Consistency 0.09.
  - The paper says: "Both of our metrics have significant positive correlation with summary length, which is expected since longer summaries can contain more information" (verbatim, checked).
  - Shannon Score is biased against highly compressed summaries (ρ = −0.61 with compression).
  - Sanity checks: shuffled-word and wrong-document references score below the true references.
  - The paper does not test the trivial "copy the source" case beyond defining I(D|D) as the upper bound.
- **SummEval (Fabbri et al. 2021 TACL):** not opened. I make no claim about its length analysis.

## 10. Newer question- and keyfact-based content evaluation
- **QAPyramid**
  - Citation: Zhang, Wan, Cattan, Klein, Dagan, Bansal. arXiv 2412.07096v2. Author-stated venue COLM 2025 (from the PDF header).
  - The **reference** summary is decomposed into QA-SRL question-answer pairs (one per predicate-argument relation), about 17 per CNN/DM reference versus about 11 ACUs.
  - Presence of each pair is judged in the system summary, giving a recall score; nQAPyramid adds the length penalty.
  - The authors also propose automated versions.
- **FineSurE**
  - Citation: Song, Su, Shalyminov, Cai, Mansour. ACL 2024, pp. 906-922. Verified via the proceedings header (2024.acl-long.51).
  - Keyfacts are human-written by default. When none exist, FineSurE "can be automatically derived from the reference summary" (verbatim, checked).
  - An LLM aligns keyfacts to summary sentences:
    - completeness = keyfact recall
    - conciseness = share of summary sentences aligned to keyfacts, a precision-like term that counters length
    - faithfulness = sentence-level fact checking against the source
- **Pattern across 1-10:** content-selection metrics take their units from the reference (APES, QAEval, ACU/RoSE, QAPyramid, FineSurE). Source-side question generation appears in SummaQA's unsupervised mode and in QuestEval recall. QAFactEval criticises it for mixing relevance into consistency, and RoSE finds SummaQA weak at summary level.

---

## Interp.: implications for a source-question quiz score on SAMSum
1. **Closest prior:** SummaQA (unsupervised) and QuestEval-recall. Ours differs in using an LLM question generator and answerer and EM/F1 rather than answerability, but the published evidence for this family is mixed. It works at system level and on relevance. At the summary level it is weak: QuestEval r=0.37 for relevance, and SummaQA τ=.10 against SamSum ACUs.
2. **Length:** every recall-type metric here is length-biased: ROUGE recall, ACU, QAPyramid, BLANC, Shannon. A fixed length budget is the classic DUC/TAC remedy and is the right control. Even inside a budget, putting more entities into the summary may game the score. APES observed the opposite for a weak QA model, so the effect probably depends on the model and is untested for LLM answerers.
3. **Answer matching:** papers measured 8-16% false negatives from F1 on paraphrases (QAGS, FEQA), and QAEval found a large gap between EM/F1 and human-judged accuracy. QAFactEval found EM clearly worst and a learned matcher (LERC) best. Normalised or LLM-judged matching deserves consideration; EM alone is the weakest choice.
4. **Question quality and weighting:**
   - Generated questions skew toward entities and noun phrases (QAGS, QAFactEval answer selection).
   - Uniform weighting rewards anecdotal facts. QuestEval's weighter, which learns importance from references, improved Relevance.
   - With an LLM question generator, importance and spread across the dialogue need to be controlled explicitly.
5. **Not measured:** source→summary QA does not penalise hallucinated extra content, apart from crowding the length budget. QAGS, FEQA and QuestEval-precision cover that direction.

---

# Appendix B — QA as reward / prompt objective (subagent notes, 2026-12-06, kept verbatim; Cmprsr quotes re-grepped in §2.1)


Scope note
- Collected 2026-12-06. All checks dated 2026-12-06.
- Sources actually opened: ACL Anthology pages (N19-1264, D19-1320, 2021.acl-long.536, 2021.findings-emnlp.47, 2023.acl-long.344); full PDF text (pdftotext) of arXiv 1904.02321, 1909.01610v1, 2105.04623, findings-emnlp.47 PDF, 2309.04269v1, 2310.04408v1; arXiv HTML of 2511.12281 (Cmprsr, current v2), 2410.02748v1 (CriSPO), ar5iv 2303.03278 (Wan et al.); arXiv abs pages of 2511.15719, 2411.06524, 2503.19114. Others are from search snippets only and marked so.
- Verification level: WebFetch answers come through a summarizing model; quotes marked "verbatim, checked" were either grepped by me in pdftotext output or returned as explicit quotes by the fetch tool (marked "fetch-quoted" when not grepped myself).
- Venue: "verified" = saw ACL Anthology / official page; "author-stated" = arXiv comment; else "unverified".

## (a) QA score as training REWARD for summarizers (weights)

1. Arumae & Liu, "Guiding Extractive Summarization with Question-Answering Rewards", NAACL-HLT 2019, pp. 2566–2577 (verified, ACL Anthology N19-1264). Read: arXiv 1904.02321 PDF.
   - QA signal: Cloze questions made from HUMAN ABSTRACTS (entity/chunk blanked); system's extractive summary is used as the context a QA model answers from. Reference-dependent.
   - Optimized: extractive summarizer weights via RL (REINFORCE-style).
   - Length: reward explicitly includes a length term. Verbatim, checked (pdftotext): "promote summaries that are adequate, fluent, restricted in length, and competent in question answering." No gaming analysis found.

2. Scialom, Lamprier, Piwowarski, Staiano, "Answers Unite! Unsupervised Metrics for Reinforced Summarization Models", EMNLP-IJCNLP 2019, pp. 3246–3256 (verified, D19-1320). Read: arXiv 1909.01610v1 PDF.
   - QA signal: QAf-score / QAconf. Supervised variant: questions from the reference by masking named entities. Unsupervised variant: verbatim, checked: "questions and answers are generated from the source article text rather than from the reference summary". A QA model reads the generated summary. Reference-free and LLM-judge-free (extractive QA model, 2019).
   - Optimized: abstractive summarizer weights via RL; unsupervised samples (TL;DR, CNN-DM without references) contribute only QA rewards.
   - Length/gaming: grep of full text found no analysis of summary length growth, copying, or reward hacking. (Closest prior source-derived, reference-free QA reward — but at weight level.)

3. Nan et al., "Improving Factual Consistency of Abstractive Summarization via Question Answering" (QUALS + CONSEQ), ACL-IJCNLP 2021, pp. 6881–6894 (verified, 2021.acl-long.536). Read: arXiv 2105.04623 PDF.
   - QA signal: QAGen model generates q-a pairs FROM THE SUMMARY; score = log-likelihood of same pairs given the document minus given the summary. Reference-free, judge-free, but measures faithfulness (precision), not input preservation/coverage.
   - Optimized: weights via contrastive seq2seq learning (CONSEQ) on positive/negative candidates scored by QUALS.
   - Length: decoding lengths fixed by constraint; verbatim, checked: "generated summaries are limited to 55-140 and 10-60 tokens in lengths for CNNDM" (and XSUM). No hacking analysis found.

4. Gunasekara, Feigenblat, Sznajder, Aharonov, Joshi, "Using Question Answering Rewards to Improve Abstractive Summarization", Findings of EMNLP 2021, pp. 518–526 (verified, 2021.findings-emnlp.47). Read: Anthology PDF.
   - QA signal: questions from generated summary answered on GROUND-TRUTH summary (precision) and questions from ground-truth summary answered on generated summary (recall); T5 QG + SQuAD extractive QA; Levenshtein similarity. Reference-dependent, judge-free.
   - Optimized: weights via RL. Length capped in config (max_target_length=80, seen in appendix text). No hacking analysis found.

5. Roit et al., "Factually Consistent Summarization via RL with Textual Entailment Feedback", ACL 2023, pp. 6252–6272 (verified, 2023.acl-long.344). NOT QA (NLI reward) — included because it names the gaming direction. Abstract (fetch-quoted): "improved consistency may come at the cost of less informative or more extractive summaries."

6. Song et al., "Learning to Summarize from LLM-generated Feedback" (FeedSum / SummLlama3), NAACL 2025 (Anthology ID 2025.naacl-long.38 seen in search; page not opened -> unverified). Keyfact-level completeness/conciseness feedback by LLM, DPO. Uses LLM judge -> not judge-free. Not QA. From search snippets only.

7. Cmprsr GRPO stage (see 9 below): QA-based reward tried for GRPO weight training and abandoned because of hacking.

## (b) QA score as objective for PROMPT / INSTRUCTION optimization

8. CriSPO (He et al., arXiv 2410.02748, AAAI-2025 per search/AAAI OJS listing; OJS page not opened -> author-stated/unverified). Read: arXiv HTML v1.
   - Objectives: ROUGE-1 F (reference-based); AST extension adds AlignScore (source-grounded, reference-free, NLI/alignment model, not QA) for multi-metric optimization. No QA-based objective.
   - Length: critiques like (fetch-quoted) "Predicted summaries tend to be longer than reference summaries" — length handled via reference-based critique, not via a preservation score.
   - Relevance to G1: AlignScore is a reference-free, judge-free, source-derived score already used at INSTRUCTION level — but it is faithfulness (precision), not preservation (coverage).

9. **Cmprsr: Abstractive Token-Level Question-Agnostic Prompt Compressor** — Zakazov, Argin, Gabouj, Charaf, Sharipov, Semiz, Drudi, Baldwin, West. arXiv 2511.12281 (v1 15 Nov 2025, v2 8 Jan 2026; no venue comment -> unverified). Read: arXiv HTML current (v2).
   - What is optimized: the compressor's SYSTEM PROMPT via TextGrad (gpt-4.1-mini, 60 iters; Qwen3-4B, 20 iters). Instruction level, black-box usable.
   - QA signal: QA pairs derived from the uncompressed MeetingBank transcripts (fetch-quoted, section 3: "We construct a dataset of question–answer pairs derived from MeetingBank transcripts"; appendix text described as synthetic QA pairs from the uncompressed transcript — wording of that sentence not double-checked). Answerer gpt-4.1-mini reads compressed text; a gpt-4.1-mini **LLM judge** grades the answer against the generated gold answer on a 10-point scale. So: source-derived, reference-free (no human summaries), but NOT judge-free (LLM judge of answer correctness).
   - Length: target compression rate inserted as token count in the prompt; CR adherence tracked as a second objective; Pareto front. Fetch-quoted: "longer outputs (weaker adherence) retain more relevant information, boosting the LLM-Judge score." No dedicated robustness mechanism beyond the CR objective.
   - Gaming: at GRPO (weights) stage, fetch-quoted: "However, the model exploited this reward by outputting many possible answers instead of compressing effectively." -> replaced by a summary-based reward.
   - Task is prompt compression (question-agnostic), evaluated also on LongBench/GSM8K, not summarization per se.
   - **This is the nearest counterexample to G1(b).**

10. SPO (Self-Supervised Prompt Optimization, arXiv 2502.06855, v3): pairwise LLM comparison of outputs; reference-free but LLM-judge; no QA (search snippets + abstract-level).
11. GEPA (arXiv 2507.19457): task metric + textual feedback; no QA-based summarization objective found (search-level only).
12. GRAD-SUM (arXiv 2407.12865): user-criteria LLM evaluation; no QA (search snippet only).
13. RAGalyst (arXiv 2511.04502): optimizes the instruction of an answerability JUDGE prompt (DSPy), not a generator instruction with QA reward (search snippet only).

## (c) Per-output selection / test-time reranking

14. Wan, Liu, Shiue, Wang, Bansal? (authors not re-checked), "Faithfulness-Aware Decoding Strategies for Abstractive Summarization", EACL 2023 (Anthology 2023.eacl-main.210 seen in search; page not opened -> unverified). Read: ar5iv 2303.03278.
   - Ranking of beam candidates by a composite of FactCC, BS-Fact, DAE and QuestEval (QA-based, reference-free); lookahead uses BS-Fact only.
   - Fetch-quoted: "more faithful models tend to be more extractive"; length not analysed.
15. Spinoso-Di Piano & Cheung, "Does This Summary Answer My Question? ... Rational Speech Acts", arXiv 2411.06524 v1 (unverified venue). Answer-reconstruction objective to rerank candidate QFS summaries; abstract mentions reference alignment; reference-free status "확인 필요".
16. RECOMP (Xu, Shi, Choi, arXiv 2310.04408 v1; ICLR 2024 [prior knowledge, not re-fetched]). Weights trained by distillation; also per-example selection among summaries from several prompts by gold-answer log-likelihood (pdftotext: "choose the one which leads to the lowest perplexity", "Score(M, yi , [sj ; xi ]) = logpM (y| ...)"). Reference (gold answer) dependent. Empty summary allowed (selective augmentation).
17. Chain of Summaries (Brach, Košťál, Galke Poech, arXiv 2511.15719 v2): per-document iterative refinement via questioning; downstream QA used as evaluation. Not instruction-level.
18. Nano-Capsulator (Chuang et al., NAACL 2024, Anthology 2024.naacl-long.429 seen in search, not opened): compressor weights trained with semantic-preservation loss x downstream reward with length constraint (snippet only).

## Evaluation-only (not optimized)
- QuestEval (Scialom et al. 2021, arXiv 2103.12693): source-derived questions both directions, reference-free [snippet + prior knowledge].
- QAFactEval (Fabbri et al., NAACL 2022, 2112.08542): QA-based factual consistency.
- APES (Eyal et al. 2019, 1906.00318): questions from reference summaries.
- Łajewska et al., "Understanding and Improving Information Preservation in Prompt Compression", arXiv 2503.19114 v2, comment "Accepted to EMNLP 2025 (Findings)" (author-stated); entity-preservation framework; whether used as training signal not determined from abstract.
- NOIR length-aware reference-free metric (arXiv 2507.07653; snippet only).
- Chain of Density (Adams et al., arXiv 2309.04269 v1, comment "preprint"): no QA. pdftotext of full paper contains the word "question" once ("how dense is an open question"); iteratively adds entities at fixed length; evaluated by human preference.

## Classification table

| Work | Level | QA questions from | Reference-free | Judge-free | Length/gaming reported |
|---|---|---|---|---|---|
| Arumae & Liu 2019 | weights (RL) | human abstracts | No | Yes | length term in reward |
| Scialom et al. 2019 (unsup) | weights (RL) | source | Yes | Yes | none found |
| Nan et al. 2021 QUALS | weights (contrastive) | summary (faithfulness) | Yes | Yes | lengths constrained at decoding |
| Gunasekara et al. 2021 | weights (RL) | gen + gold summaries | No | Yes | max len 80 |
| Roit et al. 2023 (NLI) | weights (RL) | n/a (NLI) | Yes | Yes (NLI model) | more extractive |
| FeedSum 2025 | weights (DPO) | n/a (keyfact LLM feedback) | partly | No | — |
| CriSPO 2024/25 | instruction | n/a (ROUGE; AlignScore) | AlignScore yes | Yes | verbosity via critique |
| **Cmprsr 2025/26 (TextGrad)** | **instruction** | **source (synthetic QA)** | **Yes** | **No (LLM judge grades answers)** | longer = higher score; CR as 2nd objective |
| Cmprsr GRPO | weights | source | Yes | No | QA reward hacked ("many possible answers") |
| SPO / GEPA / GRAD-SUM | instruction | n/a | SPO yes | No | — |
| Wan et al. 2023 | per-output rerank | QuestEval (source+summary) | Yes | Yes | more extractive |
| RSA QFS 2024 | per-output rerank | answer reconstruction | 확인 필요 | — | — |
| RECOMP 2023 | weights + per-example selection | gold QA answers | No | Yes | variable length, empty allowed |
| Chain of Summaries | per-output (iterative) | questions on summary | likely | No | — |
| Nano-Capsulator 2024 | weights | downstream task | No | — | length constraint in reward |
| QuestEval/QAFactEval/APES/CoD/NOIR/Łajewska | evaluation-only | various | various | various | — |

## Verdict
- Yes, one hit optimizes an instruction with a source-derived QA score: Cmprsr (arXiv 2511.12281) uses TextGrad to optimize a compressor's system prompt against QA accuracy on synthetic QA pairs generated from the uncompressed transcript, with compression-rate adherence as a second objective. It differs from G1 in that (i) answers are graded by an LLM judge (not judge-free), (ii) length is handled only by an explicit CR target / Pareto trade-off, not by a length-robust score, (iii) no anti-gaming design at instruction level (gaming reported only at GRPO stage), (iv) task framed as prompt compression, not summarization.
- No hit found that combines: instruction-level optimization + source-only QA score + no LLM judge + explicit length/gaming robustness of the score. G1 must be narrowed to that combination, and Cmprsr cited as closest prior work. Scialom 2019 is the closest reference-free judge-free QA reward (weights level); CriSPO-AST shows reference-free source-grounded (AlignScore, non-QA) objectives already used at instruction level.

## Searched, found nothing
- "prompt optimization summarization QA objective without references"; "automatic prompt optimization summarization reference-free reward question generation from source"; "prompt optimization QuestEval/QAFactEval/QA-based metric objective"; "prompt optimization question generation answerability instruction 2025/2026"; "DSPy summarization metric questions answerable from summary"; "prompt optimization information preservation/coverage reference-free length bias".
- "QAFactEval reward RL PPO" (no QAFactEval-as-reward paper found); "GRPO summarization QA reward source coverage hacking length" (only topic-F1 GRPO, Findings EMNLP 2025, arXiv 2509.09852, non-QA, with length reward); "RL LLM summarization QA reward source questions hacking 2025/2026".
- "rerank summaries by QuestEval/QAFactEval best-of-n" (only Wan 2023 composite; ConSUM 2026 Findings ACL uses source consistency + consensus, not checked in detail).
- Not checked in full text: PROMST, OPRO/ProTeGi variants for summarization, LLMLingua/LongLLMLingua (known QA-evaluated, not instruction-optimized [prior knowledge, not re-fetched]), TACO-RL, PCRL.
