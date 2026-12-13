# Reference-free tools for content parity of equal-length dialogue summaries

## Scope note
- Collected: 2026-12-10. Purpose: main's question after H21. The pairwise judge (F19) could not separate equal-length summary sets, and the regex fact extractor failed on format. Which reference-free tool can measure content (coverage, outcome, consistency) at equal length, and how should its sensitivity be checked first?
- Sources opened via arXiv API abstracts; full PDFs read for QuestEval, DialSummEval, DiaSumFact, TofuEval, FacEval, FineSurE, UniSumEval, Sai et al. ACL Anthology pages opened to confirm titles and IDs. Done by a delegated agent; quotes are its verbatim copies from those sources. The Afantenos survey quote (last section) was checked by me with `pdftotext`.
- Venue: "verified" = Anthology/official page opened; "author-stated" = arXiv comment.

## Main finding
- No off-the-shelf method is fully reference-free for coverage.
  - FineSurE's automatic key facts come from the reference: "This prompt generates up to 16 key facts from the reference summaries".
  - QuestEval's question weighter was trained with labels derived from human summaries.
- A key-fact or question list built from the dialogue alone has to be built by us. UniSumEval shows LLM source-side key-fact drafting is feasible, but it validated the facts with humans. It does not report how the raw LLM key facts perform.

## Per method
| Method | Venue | What it measures | Dialogue evidence |
|---|---|---|---|
| QAGS, Wang 2020 (2004.04228) | ACL 2020, verified | Consistency (precision) | None (CNN/DM, XSum) |
| QuestEval, Scialom 2021 (2103.12693) | EMNLP 2021, verified | Source-question recall + precision; "does not require any ground-truth reference" | DialSummEval/SAMSum: best at system level (consistency r=0.85, relevance r=0.83), weak at summary level (0.39 / 0.37) |
| SummaC, Laban 2022 (2111.09525) | TACL 2022, verified | NLI consistency | TofuEval: 52–73% balanced accuracy, summary level |
| QAFactEval, Fabbri 2022 (2112.08542) | NAACL 2022, verified | QA consistency | TofuEval: 55–74% |
| DialSummEval, Gao & Wan 2022 (2022.naacl-main.418) | NAACL 2022, verified | Meta-evaluation on 100 SAMSum dialogues × 14 systems | "generating questions from the original dialogue may be more reliable in measuring consistency"; summary-level Pearson ≤0.50 for every metric (BLANC-help 0.45/0.50) |
| DiaSumFact, Zhu 2023 (2305.16548) | ACL 2023, verified | Fine-grained factual errors, SAMSum/QMSum | "macro-averaged F1 score of around 0.25 over 6 error classes" |
| TofuEval, Tang 2024 (2402.13249) | NAACL 2024, verified | Factuality, completeness, relevance (MediaSum, MeetingBank) | LLMs as binary factual evaluators "perform poorly" |
| FacEval, Wang 2022 (2210.11777) | EMNLP 2022, verified | Model-level, via MC likelihoods | Not applicable to a black-box summary set |
| FineSurE, Song 2024 (2407.00908) | ACL 2024, verified | Key-fact alignment: completeness, faithfulness, conciseness | Not on dialogue; REALSumm completeness r=0.688 (human key facts), 0.571 (GPT-4 key facts from reference) |
| UniSumEval, Lee 2024 (2409.19898) | Findings EMNLP 2024, verified | Source-side key facts (LLM-drafted, human-validated) | G-Eval+ completeness 0.56 on DialogSum-type data |
| OLDS, Zou 2023 (2211.07145) | ACL 2023, author-stated | Utterance-level omission labels incl. SAMSum | Possible ground truth for coverage sensitivity |

## Sensitivity checks before use
- Sai et al. 2021, "Perturbation CheckLists for Evaluating NLG Evaluation Metrics" (2109.05771; EMNLP 2021, author-stated). It perturbs outputs along one criterion: "perturb the output such that the quality gets affected only along this specific criteria (e.g., the coverage drops)". Perturbations include "Drop phrases" and "Drop named entities". Summarization is one of its six tasks.
- FBI, Doddapaneni 2024 (2406.13439; EMNLP 2024, author-stated). Evaluator LLMs "failed to identify quality drops in over 50% of cases on average. Single-answer and pairwise evaluations demonstrated notable limitations". This matches our F19.
- SummEdits (2305.14540) and FRANK (NAACL 2021, verified) cover inconsistency only, not omission.

## Indicative vs informative summaries (basis for a no-"discuss" instruction)
- Afantenos, Karkaletsis, Stamatopoulos, "Summarization from Medical Documents: A Survey" (arXiv cs/0504061; venue not checked). Checked 2026-12-10 with pdftotext:
  - "An indicative summary does not claim any role of substituting the source document(s). Its purpose is merely to alert its reader in relation to the contents of the original document(s)"
  - "The purpose of an informative summary, on the other hand, is to substitute the original document(s) as far as coverage of information is concerned."
- Interpretation (mine): "X and Y discuss Z" is an indicative sentence. An instruction to write an informative summary follows a textbook distinction, not anything read off the gold summaries.

## Takeaway (interpretation)
1. Best fit: a dialogue-only key-fact checklist with an explicit outcome/decision slot, scored by per-fact binary alignment. This avoids position bias and ties, and matches facts by meaning rather than regex.
2. A QuestEval-style recall from LLM questions on the dialogue is a set-level signal only.
3. NLI tools (AlignScore, SummaC) serve only as a secondary consistency check.
4. Validate any of these on controlled equal-length pairs first, Sai-style: drop the outcome clause, drop an entity, plus a same-prompt rerun as a null pair.

## Addendum (2026-12-10): combining label-free signals against hacking (for H26, C4)
Abstracts fetched via the arXiv API on 2026-12-10. Venues are author-stated (arXiv comment) unless noted; no proceedings page opened.
- Coste et al., "Reward Model Ensembles Help Mitigate Overoptimization" (2310.02743v2; "Accepted at ICLR 2024"). Worst-case and uncertainty-weighted objectives: "conservative optimization practically eliminates overoptimization and improves performance by up to 70% for BoN sampling."
- Eisenstein et al., "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking" (2312.09244v3; "Published at the 2024 Conference on Language Modeling (CoLM)"). Quote: "even pretrain reward ensembles do not eliminate reward hacking … because all reward models in the ensemble exhibit similar error patterns."
- "Evaluator Ensembles Under Reward Hacking: Covariance Geometry and Finite-Search Guarantees" (2608.08002v1; no venue). Quotes: "cross-judge disagreement captures only orthogonal error" and "common-mode error is not identifiable from internal judge scores alone."
- EST, "Detecting Proxy Gaming in RL and LLM Alignment via Evaluator Stress Tests" (2507.05619v2; no venue). It is invariance-based: "using controlled perturbations with semantic validity audits". It reports "early warning signals that precede quality decline."
- PROCTOR, "LLM-as-a-Judge Is Not an Oracle" (2609.02246v1; no venue). It gates prompt-optimization loops with deterministic guardrails: "hermetic sandboxes, capability-disjoint roles, acceptance checks that outrank the Teacher, frozen holdouts, and canary cases".
- Interpretation (mine):
  - Using judge–NLI disagreement as a hacking detector has a narrow gap. Theory (2608.08002) limits it, and EST already covers perturbation-based gaming detection.
  - The useful takeaway is design: combine heterogeneous signals conservatively, as AND-gates over an LLM item check, NLI, and rule-based length/speaker checks.

## Addendum 2 (2026-12-10): gate tolerances and NLI extractiveness bias (for H27)
- Walker & Nowacki, "Understanding Equivalence and Noninferiority Testing", J Gen Intern Med 26(2), 2011. The PDF was opened from a course mirror; the PMC page refused automated fetch, so the venue is from the search record. Quotes:
  - "The determination of the equivalence margin, δ, is the most critical step in equivalence/noninferiority testing."
  - The paper says a study's value depends on "how well the equivalence margin can be justified in terms of relevant evidence".
- Dror et al., "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing", ACL 2018, P18-1128 (Anthology page verified). It recommends the paired bootstrap for metrics like ROUGE.
- Sclar et al. 2310.11324 (ICLR 2024, author-stated) and Mizrahi et al. 2401.00595 (TACL, author-stated): prompt-format variance is large; both recommend reporting ranges across prompts.
- Ladhak et al. 2108.13684v3 (ACL 2022). Figure 1 caption: "automated metrics of faithfulness are positively correlated with extractiveness" (Entailment, FactCC, DAE; Gigaword).
- Dreyer et al. 2108.02859v2 ("Accepted at EACL 2023 (Findings)"). It proposes "new factuality metrics that adjust for the degree of abstractiveness".
- MiniCheck, Tang et al. 2404.10774v2 ("EMNLP 2024"). It notes a claim "may require making inferences that span multiple sentences". I found no report specific to conclusion or outcome sentences in dialogue.
- Interpretation (mine): set gate tolerances as non-inferiority margins δ on paired item-level bootstrap CIs, not as rerun noise. A rerun changes 31/300 items, while a candidate changes 272–292. The paired CI grows with the number of changed items on its own.

## Addendum 3 (2026-12-10): errors in SAMSum gold summaries; inference vs fabrication
- FacEval: Wang et al., 2210.11777 (PDF header says "Accepted in EMNLP 2022"; the Anthology page was confirmed earlier as 2022.emnlp-main.325).
  - Setup: 150 SAMSum test dialogues, each with 1 human reference and 4 model summaries.
  - Quotes:
    - "we found that 17% of reference summaries have factual errors"
    - "the dialogue annotation process for SAMSum only involved one annotator per sample, and no further verification process was executed"
    - Model summaries: "35%-50%"
    - NegE: "makes wrong conclusions when contradictory or unconfirmed events are presented in the dialogue"
  - The paper gives no figure for outcome-statement errors specifically.
- Maynez et al., "On Faithfulness and Factuality in Abstractive Summarization", 2005.00661 (ACL 2020 [prior knowledge, not re-fetched]). Quotes:
  - "hallucinations in summarization are acceptable if they lead to better summaries that are factual with respect to the document and the associated background knowledge"
  - "BBC gold summaries often have extrinsic hallucinations"
- Interpretation (mine): human references also infer outcomes that are not explicit in the source. A fabrication margin for the outcome slot is best anchored to the gold-example (ex5) rate measured by the same reading procedure. Fix it before the H27 result is seen.
