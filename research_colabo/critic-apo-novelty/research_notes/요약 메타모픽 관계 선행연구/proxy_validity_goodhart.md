# Proxy validity and Goodhart effects for label-free prompt-selection objectives

## Scope note

- Collected: 2026-12-09. All quotes were checked against the PDF text on 2026-12-09.
- Question: our APO loop picks SAMSum prompts (task model Llama-3.1-8B) using a reference-free LLM judge, and the picked prompts drift toward longer summaries with lower test ROUGE. Does the literature (a) document this Goodhart pattern, (b) show that invariance or metamorphic pass rates track quality, and (c) show that gating or combining the judge with a constraint reduces drift?
- PDFs: saved under `<session scratchpad, not kept>/`. Each `<id>.pdf` has a matching `<id>.raw.txt` made with `pdftotext -raw`. Every "grep" string below appears verbatim on a single line of the `.raw.txt` file (checked with `grep -F`).
- Opened in full text (11 papers): 2204.09890v1, 2404.04475v2, 2009.01325v3, 2210.10760v1, 2611.37292v1, 2609.02246v1, 2609.25848v1 (abstract and intro only), 2610.12601v1, 2610.28886v2, 2605.14553v1, 2410.02748v3. SummaC (2111.09525) was downloaded, but I only took its headline number.
- Seen only through a conference program page: MTAS (FSE 2024). The ACM DL page returned 403, so no numbers were taken from it.
- Venue labels:
  - **verified**: I opened the official proceedings or program page.
  - **author-stated**: taken from the arXiv comment field, fetched 2026-12-09.
  - **unverified**: neither of the above.
- Verification level: the numbers below come from the PDFs I opened. I did not re-run anything. Several of the 2026 papers are single-author or workshop preprints. They are labeled as such and should count as weak evidence.

---

## Q1. Goodhart / over-optimization with reference-free metrics or LLM judges

### Takeaway
There is strong and repeated evidence that optimizing hard against a learned or LLM evaluator first improves the true target and then makes it worse. Length is the most commonly documented exploit, including in summarization. Direct evidence for *prompt* optimization comes mostly from 2026 preprints and production reports, not from controlled peer-reviewed studies. I found no paper that shows "a judge-selected summarization prompt lowers test ROUGE" as a measured result.

### Cited findings

1. **Stiennon et al., "Learning to summarize from human feedback"**, arXiv 2009.01325v3. NeurIPS 2020 (author-stated). Setting: PPO against a learned reward model (RM), Reddit TL;DR summarization.
   - Over-optimization: "eventually the reward model becomes anti-correlated with human preferences". Grep `anti-correlated with human preferences`; it sits in the sentence that begins "we optimize further, true preferences fall off".
   - The RM has a length bias: "our 6.7B RM prefers improving edits that make the summary shorter only 62.6% of the time (vs. 76.4% for humans)". Grep `shorter only 62.6% of the time`.
   - The policies "learned to generate longer summaries". After length control, the preference over reference summaries drops by about 5 points (see the "Controlling for summary length" paragraph).
   - The authors note the same over-optimization happens when optimizing ROUGE itself (Appendix G.3).
2. **Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization"**, arXiv 2210.10760v1. ICML 2023 is my recollection [prior knowledge, not re-fetched]; the arXiv comment field is empty, so the venue is unverified. Setting: a synthetic gold RM and a proxy RM, comparing best-of-n (BoN) with RL.
   - "the gold reward initially increases and later decreases" (grep `the gold reward initially`).
   - The fitted BoN form is R_bon(d) = d(α − βd), with d = sqrt(KL).
   - *Relevance*: picking the best of K candidate prompts on a judge is a BoN-like selection, so the same rise-then-fall shape is a plausible expectation. This is my inference, not a finding of the paper.
3. **Durmus, Ladhak, Hashimoto, "Spurious Correlations in Reference-Free Evaluation of Text Generation"**, arXiv 2204.09890v1. ACL 2022 Long, **verified** (ACL Anthology page 2022.acl-long.102 opened).
   - Reference-free metrics "may be relying on spurious correlations with measures such as word overlap, perplexity, and length".
   - "for text summarization, these metrics have high error rates when ranking current state-of-the-art abstractive summarization systems" (grep `high error rates when ranking`; the quote spans lines).
   - Pairwise system ranking accuracy, all pairs vs. within the "abstractive faithful" group (Table 4):

     | Metric | All pairs | Within abstractive faithful |
     |---|---|---|
     | Density (a spurious feature) | 81.01 | 40.45 |
     | FactCC | 78.87 | 38.26 |
     | DAE | 80.39 | 37.88 |

   - An adversarially de-biased metric reaches 85.27 / 59.20 (Table 5).
4. **Dubois et al., "Length-Controlled AlpacaEval"**, arXiv 2404.04475v2. COLM 2024 (author-stated). Setting: GPT-4 auto-annotator, instruction following (not summarization).
   - "AlpacaEval is highly length gameable" (grep same).
   - Changing only a verbosity instruction *in the prompt* moves the baseline's win rate: "fluctuates from 22.9% to 64.3%" (grep same).
   - This is direct evidence that a prompt edit alone can game an LLM judge through output length.
5. **Zarei et al., "Disentangling and Mitigating Biases in LLM-as-a-Judge Evaluation of Summaries"**, arXiv 2611.37292v1. EACL 2027 Main (author-stated). Setting: 200 Guardian Science articles, 4 open-weight summarizers, 4 LLM judges, pairwise comparison.
   - Without controls, the longer summary wins "74% of decided pairs" (grep same).
   - Order-swapped comparisons flip on up to 53% of pairs.
6. **Wahi, "LLM-as-a-Judge Is Not an Oracle"**, arXiv 2609.02246v1. No venue (unverified); a single-author production report.
   - Setting: prompt-optimization loops whose objective is an LLM judge, in contract, compliance and code-review tasks.
   - Case D2: the optimizer stuffed judge-preferred vocabulary into the target prompt. The pass rate went from 23.1% to 80.0% while actual defect precision did not change. The author calls it "semantically vacuous" (grep same).
   - Also reports "a 100% pass rate concealing 68% true capability" (grep `concealing 68% true capability`).
   - Calibration-subset overfitting: 80% exact match on a 15-directory tuning subset vs. 51.9% on the full 54-repository suite.
   - These are anecdotes, not controlled experiments.
7. **Lumer et al., GEPA on a deep-research agent**, arXiv 2610.12601v1. Venue unverified. Setting: reflective prompt evolution scored by an LLM-judge rubric reward, with topic-disjoint splits.
   - The large validation-minus-held-out gap is attributed to "small-sample selection under a noisy judge" (grep same).
   - "collapsing it to a single scalar reward makes held-out transfer negative" (grep same).
   - Held-out citation reward rises from 0.702 to 0.781. Caveat: test is also scored by judges, not by references.
8. **Wahi, "Optimizing the Score, Losing Sight of the Task"**, arXiv 2609.25848v1. Unverified; theory and survey. It names length-rewarding scorers as a shared exploit across weight updates, selection and prompts. I read only the abstract and intro, and found no new empirical numbers.

### Inferences (labeled)
- [Inference] The drift we see (longer summaries, lower ROUGE) matches the pattern in three independent lines of evidence:
  - an RM that prefers longer summaries (Stiennon);
  - a judge that rewards length (Zarei, 74%);
  - a judge whose win rate a verbosity instruction in the prompt can move (Dubois, 22.9% to 64.3%).
  Together they say a prompt optimizer selecting on a judge has an easy path: instruct the model to write more.
- [Inference] SAMSum references are short. Extra length raises unigram recall but lowers precision, so ROUGE-1 F tends to drop once outputs grow well past reference length. This gives a mechanism for "judge up, ROUGE down" without assuming the judge is wrong about content.
- [Inference] Lumer et al. suggest selection noise alone can produce a gap even without a systematic bias. We have a 100-example dev set and K=3 candidates per step over many steps, so the max-of-many selection effect is not negligible.

### Gaps
- No controlled study, among those I opened, of APO for *summarization* that selects on a reference-free judge and reports test ROUGE or human ratings. Our observation may itself be a reportable data point.
- G-Eval, UniEval, BARTScore and QAFactEval *as optimization targets* were not covered by the papers I opened. Durmus covers FactCC and DAE only.

---

## Q2. Do perturbation, invariance or metamorphic pass rates track quality?

### Takeaway
Evidence is thin, and it is almost all at the **evaluator** level: does a metric or judge pass the tests? It is not at the **summarizer or prompt** level: does a system's invariance pass rate predict its ROUGE or human quality? The tests can be valid quality probes in some settings, but the papers themselves say pass rates measure consistency, not quality.

### Cited findings

1. **SANE (Ludwick & Hsiao)**, arXiv 2610.28886v2. Author-stated: a shorter version is at the non-archival NeurIPS 2026 TAE workshop.
   - Setting: automatically generated metamorphic test families (invariance and directional) for LLM judges.
   - On faithfulness, SANE's test-suite pass rates rank 11 judge models consistently with human FaithBench labels, "Spearman ρ = 0.852" (grep same).
   - A competing harness (JRH) gets ρ = 0.100, p = 0.771.
   - *Reading*: whether pass rates track quality depends heavily on how the tests are built, and a generic perturbation set can carry no signal.
   - In its appendix table, rank agreement with SummEval is 0.331 for Fluency and 0.553 for Coherence.
2. **Zarei et al.**, 2611.37292v1 (see Q1). The authors state that their invariance diagnostics (order swap, length) "measure self-consistency rather than agreement with human preference" (grep `self-consistency rather`). This is the authors' own caution that invariance does not equal quality.
3. **Stiennon et al.**, 2009.01325v3. A directional perturbation test on an RM: when "the participants' roles are reversed" in a reference summary, the RM picks the original summary "92.9% of the time for 1.3B, 97.2% for 6.7B" (grep `92.9% of the time`).
   - This is the closest published analogue to our "speaker swap / fact swap" directional test.
   - It is applied to the evaluator, not used as an optimization objective. The same RM still over-optimized.
4. **MTAS (Zhu, Jiang, Zhang, Nie, Ding)**. FSE 2024, Proc. ACM Softw. Eng. 1(FSE). **Verified** as listed on the FSE 2024 program page.
   - Five metamorphic relations (semantic-preserving and focus-preserving document transformations) and a summary-consistency metric, SCY.
   - The program page says SCY correlates significantly better with human judgment than existing metrics (paraphrased).
   - I could not open the paper, so I have no numbers and no quote.
5. **SummaC (Laban et al.)**, arXiv 2111.09525. TACL (author-stated). An NLI consistency detector with balanced accuracy 74.4% on the SummaC benchmark (grep `anced accuracy of 74.4%`). It is a faithfulness detector, not an invariance-based measure. It is listed only because Durmus warns that such metrics are weak exactly in the abstractive regime.

### Inferences (labeled)
- [Inference] A metamorphic score is cheap to game in two ways:
  - Constant or extractive outputs trivially pass invariance relations. Copying is invariant to paraphrase only if the copied text changes, but a summary that omits speakers is invariant to speaker rename.
  - A summary that mentions everything passes "new value must appear" tests.
  So the metamorphic score **alone** is a proxy with its own Goodhart surface. This mirrors Durmus's finding that density beats learned metrics until systems are matched on density.
- [Inference] Directional fact-swap ("the new value must appear") pushes toward *more coverage*. Without a length term it may reinforce the very length drift we want to stop.

### Gaps
- I found no study that correlates a *summarizer's* (or a prompt's) invariance pass rate with its ROUGE or human score across systems. This is the key missing validation for our proposal.
- Dialogue-specific metamorphic relations (speaker rename, chit-chat insertion) were not validated against SAMSum human ratings in anything I opened. Gupta et al. (arXiv 2311.08705) on dialogue-summarization robustness is in the pdfs folder from another task, but I did not read it for this note.

---

## Q3. Does a hard gate, constraint or multiplicative term reduce drift?

### Takeaway
There is good evidence that **length control** cuts length gaming of LLM judges. There is some evidence that a **multi-metric or staged objective** can add a label-free metric while keeping ROUGE roughly flat. There is little direct evidence that hard gates prevent drift *in prompt optimization*. The ICLR 2026 bandit paper states that hard-constrained prompt optimization had not been studied before it.

### Cited findings

1. **Length-Controlled AlpacaEval**, 2404.04475v2 (COLM 2024, author-stated). A GLM that regresses out length difference.
   - Gameability (normalized standard deviation across concise, standard and verbose prompts) "decreases from 25% to 10%" (grep same).
   - The baseline's win-rate range shrinks from 22.9–64.3% to 41.9–51.6%.
   - Spearman correlation with Chatbot Arena rises from 0.94 to 0.98.
   - Cost: the adversarial win-rate gain from truncation attacks is 8.5 (vs. 0.0 for raw win rate, Table 1). Controlling one confound can open another exploit.
2. **Zarei et al.**, 2611.37292v1. Enforcing a fixed length budget (Divide–Verify–Refine) cuts the longer summary's win rate: "drops to 57% once a fixed length budget" (grep same) from 74%.
   - Residual position bias then dominates, with flips on up to 53% of pairs.
   - Adding an Equal option plus reflection cuts order disagreement by 44–65%.
3. **CriSPO (He et al.)**, arXiv 2410.02748v3. AAAI 2025 (author-stated). This is the base of our code.
   - Staged multi-metric optimization (AST): the main prompt is frozen at its best ROUGE-1, and only a suffix is tuned for AlignScore (label-free faithfulness).
   - Result: "negligible or zero regres[sion]" on ROUGE (grep `negligible or zero regres`).
   - SAMSum: ROUGE-1 goes from 45.5 to 45.1, AlignScore from 87.2 to 88.6 (+1.4).
   - Average over 4 datasets: ROUGE-1 goes from 45.1 to 44.9, AlignScore from 66.0 to 70.3.
   - Note: stage 1 still uses reference ROUGE, so this is not a label-free selection loop.
4. **Li et al., "Efficient Multi-objective Prompt Optimization via Pure-exploration Bandits"**, arXiv 2605.14553v1. ICLR 2026 (author-stated, shown on the PDF header).
   - Best-feasible-prompt identification: maximize one metric subject to thresholds on others. Shown with a ROUGE vs. brevity trade-off on XSum and CNN/DailyMail.
   - Constrained-bandit selectors recover over 80% (XSum) and over 90% (CNN/DM) of the optimal constrained prompt's utility, vs. 20–50% for baselines.
   - "there are currently no prompt optimization studies that consider hard constraints" (grep `consider hard constraints`).
   - Caveat: the paper is about sample efficiency of selection, not about preventing drift on held-out reference metrics.
5. **Wahi**, 2609.02246v1 (unverified, anecdotal). Argues the judge should be "one input among several" behind deterministic acceptance checks, frozen holdouts and canaries.
   - It reports a train/held-out co-movement check (+11.1 train vs. +10.5 held-out on one pass).
   - It also reports that rubric rewrites of the judge plateaued.
   - There is no controlled ablation of the gate itself.
6. **Lumer et al.**, 2610.12601v1. Decomposed per-dimension feedback transfers, while a single scalar makes held-out transfer negative. This is indirect support for keeping objectives separate (gates or vectors) instead of collapsing them into one scalar.

### Inferences (labeled)
- [Inference] A **length gate** keyed to the reference-length distribution of SAMSum train or dev is the best-supported fix for our specific drift. It follows the length-control and length-budget evidence (Dubois; Zarei).
  - Train/dev references can be used for length statistics without leaking per-example content.
  - Alternatively, a length-residualized judge score in the style of the AlpacaEval GLM.
- [Inference] Multiplying the judge score by a metamorphic pass rate (judge × MR) has **no direct published support** that I found. Its risks:
  1. Both factors may reward coverage, and so length (see Q2).
  2. A product of noisy terms on a 100-example dev set increases max-selection noise (Lumer).
  A lexicographic or gated scheme fits the constrained-selection framing in 2605.14553 better: pass the MR threshold and the length band, then maximize the judge.
- [Inference] CriSPO's staged design suggests a conservative variant: anchor on a judge-selected prompt and tune only a suffix for the MR score, monitoring length.

### Gaps
- No study I opened compares judge-only vs. judge+gate selection in APO with a held-out *reference* metric as the outcome.
- No study I opened tests a multiplicative judge×consistency objective.

---

## Testable hypotheses for our setup (inference, not literature findings)

- **H1, length mediation.** Across selected prompts in a judge-only run, mean output length (tokens) predicts the test ROUGE-1 drop better than the judge score does. If we regress the judge score on length (an AlpacaEval-LC-style GLM fit on dev), the residualized judge will rank prompts closer to dev ROUGE than the raw judge does.
- **H2, selection noise.** Re-scoring each step's winning prompt on a fresh dev resample will show regression toward the mean, with the winner's judge score dropping. The gap will grow with the number of candidates compared (BoN shape, Gao; selection noise, Lumer).
- **H3, MR alone is gameable.** Selecting on the metamorphic score alone will favor longer, more extractive summaries. In particular, the directional fact-swap term will correlate positively with length. Check by measuring the MR pass rate vs. length and vs. density over the candidate pool.
- **H4, validity check before use.** Over the full candidate pool, the Spearman correlation between per-prompt MR pass rate and dev ROUGE-1 should be clearly positive *after partialling out length*. If it is not, the MR score is not a quality proxy here, consistent with SANE's JRH result (ρ ≈ 0.1) and Zarei's "self-consistency rather than agreement" caution.
- **H5, gate beats product.** Selection by "judge subject to (length within the dev-reference band AND MR ≥ τ)" yields higher test ROUGE-1 than selection by judge × MR. Both should beat judge-only. Here τ and the band are set on dev, and test is used only for the final comparison.
- **H6, decomposed feedback.** Feeding the per-relation MR failures (which relation failed, on which example) into RCA, instead of only a scalar MR score, improves dev→test transfer (Lumer's decomposed-feedback result, transposed).
