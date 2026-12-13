# Metamorphic (sensitivity / invariance) checks for summarization: literature check

**Scope note.** Collected 2026-12-07. Question: is there prior work that uses metamorphic relations on the *source* of a summary as a label-free signal for summary quality, and in particular for selecting or optimizing summarization prompts?
- Sensitivity: change a key fact in the dialogue, and the summary should change.
- Invariance: insert chit-chat or rename speakers, and the summary should stay the same.

The idea came from the user's metamorphic-failure research plan PDF (2026-12-03, arithmetic and sentiment tasks).

**Opened as full text 2026-12-07** (PDF → text, wording grepped):
- Karkehabadi et al. 2026, COVERAGE-TRACE (arXiv 2611.25539v1).
- Xie et al. 2021, CoCo (arXiv 2108.13134v2).
- Hyun et al., METAL (arXiv 2312.06056).
- Cho et al., LLMorph (ASE 2025 tool paper PDF from the author's site).
- Wang et al. 2022, faithfulness in dialogue summarization (arXiv 2210.11777v1).
- Jing et al., KRPO (arXiv 2601.15037v2).
- Shi et al., PGO / PertBench (arXiv 2412.18196v3).
- Mujahid et al. 2025, stress-testing factual-consistency metrics (arXiv 2511.07689v1), skimmed only.

**Search snippets only, not opened:** an MDPI *Mathematics* 2022 study applying metamorphic testing to Chinese summarization (doi 10.3390/math10081276); Generalized Prompt Optimization (arXiv 2305.13954).

Venue labels follow the project convention:
- **verified**: confirmed on an official page.
- **author-stated**: taken from an arXiv comment or the paper header.
- **unverified**: not confirmed.

---

## 0. Origin of the term (background)

- **Software testing origin.** Metamorphic testing is a software-testing technique for the *oracle problem*, i.e. cases where the correct output is hard to know.
- **The 1998 report.** Segura et al.'s survey (White Rose eprint of the TSE article; opened 2026-12-07) says: "The introduction of metamorphic testing can be traced back to a technical report by Chen et al. [5] published in 1998". The survey also notes that identity relations were used earlier to test numerical programs. The report is Chen, Cheung & Yiu, "Metamorphic testing: a new approach for generating next test cases", HKUST-CS98-01; it was re-posted as arXiv 2002.12543, and its existence was confirmed through search results only.
- **Prototypical example** (survey): "sin(x) = sin(π − x), and we can use this to test whether sin(12) = sin(π − 12) without knowing the concrete values of either sine calculation."
- **NLP adoption.** CheckList (Ribeiro et al., ACL 2020; opened 2026-12-07) defines three test types:
  - Invariance test (INV): "perturbations that should not change the output of the model".
  - Directional Expectation test (DIR): "perturbations to the input with known expected results".
  - Minimum Functionality test (MFT): simple templated cases.
- **Mapping to the user's plan.** In the user's 2026-12-03 plan, the "condition sensitivity" check is DIR-like and the "invariance" check is INV. The plan's step is to use these relations as an optimization signal rather than as tests.

## 1. Short answer

| Piece | Status |
|---|---|
| Invariance relations for summarization (typos, paraphrase, perturbed input → similar output) | **Exists.** METAL includes summarization under robustness. PGO/PertBench optimizes prompts to be robust to input perturbations on summarization, but scores with ROUGE against gold. |
| Sensitivity of a summary to a source fact, as a label-free quality signal | **Exists, white-box.** COVERAGE-TRACE swaps one designated source fact, keeps the summary fixed, and measures the likelihood change to detect omissions. CoCo measures the causal effect of the source on summary likelihood, for factual consistency. |
| Black-box, regeneration-based sensitivity + invariance used to **select or optimize summarization prompts** without labels | **Not found.** The closest label-free APO precedents use other consistency signals: KRPO (restoration consistency, triplet extraction), GLaPE, Heineman 2024. |

Verdict:
- There is a narrow possible gap: regenerate the summary with each candidate prompt on perturbed dialogues, and score the prompt by whether the summaries change when they should and stay the same when they should.
- Strength: weak to moderate. COVERAGE-TRACE (Nov 2026) already establishes source-side counterfactuals as an omission signal. The user's PDF itself is a metamorphic-failure APO plan, so this would be that plan's logic carried over to summarization.
- Novelty against arXiv as a whole is not established. This was a two-hour search.

---

## 2. Evidence

### 2.1 Sensitivity side

**COVERAGE-TRACE.** Karkehabadi, Hassanpour, Banchs. arXiv 2611.25539v1 (19 Nov 2026).
- Venue (author-stated, paper footer): NeurIPS 2026 Workshop on Long-Context Foundation Models.
- Quote: "Omissions are difficult to verify because missing information leaves no output span to inspect."
- Quote (method): "replaces only the target fact with type-matched alternatives, holds the candidate summary fixed, and measures the resulting change in its teacher-forced, length-normalized likelihood. A summary covering the target should respond more strongly than one omitting it."
- Data: "80 matched covered–omitted QMSum pairs".
- Result quote: "Multi-CF achieves 0.764–0.825 AUROC, compared with 0.640 for the strongest evaluated text-only baseline."
- Limitation quote: "adjustment for meaning-preserving paraphrases reduces AUROC to 0.591–0.624."
- Self-assessment quote: "not a wording-invariant semantic coverage probability."
- How it differs from the proposed use:
  - It needs model likelihoods (white-box) and a designated target fact for each pair.
  - It scores one summary, not a prompt.
  - It is an evaluation method, not an optimization signal.
  - It never regenerates the summary on the edited source.
- What it shows for us:
  - Source-side intervention carries a real omission signal: shuffled counterfactual assignments drop AUROC to 0.533.
  - Wording invariance is the open problem.

**CoCo.** Xie, Sun, Deng, Li, Ding. arXiv 2108.13134v2 (venue not checked).
- Formulates "the causal relationship among the source document, the generated summary, and the language prior", and removes the effect of the language prior.
- White-box. Targets factual consistency (hallucination), not omission or prompt choice.

**Wang et al. 2022.** "Analyzing and Evaluating Faithfulness in Dialogue Summarization." arXiv 2210.11777v1 (venue not checked).
- Speaker Swap: "spot the name of speakers from the source text by colon symbol and then swap the names at the target text".
- This perturbs the *summary* to build unfaithful negatives for testing metrics. It does not perturb the source.
- Useful as evidence that speaker attribution is a weak point in dialogue summaries.

### 2.2 Invariance side

**METAL.** Hyun, Guo, Babar. arXiv 2312.06056 (venue not checked here).
- Covers six tasks "including information retrieval, text summarization, Q&A, sentiment analysis, toxicity detection, and news classification".
- Summarization is tested for robustness with a "Distance MRT" (the output distance under perturbation should stay below a threshold) and for non-determinism.
- Testing only. No sensitivity relation for summarization.

**LLMorph.** Cho, Ruberto, Terragni, ASE 2025 tool paper.
- Implements "36 of the 191 MRs across four tasks".
- Per the search snippet, the four tasks are QA, NLI, sentiment and relation extraction, so summarization is not among them. Testing only. The study's main MR catalog (191 MRs over 24 tasks) was not opened, so whether it lists summarization MRs is unchecked.

**PGO / PertBench.** Shi et al., "Auto-Prompt Generation is Not Robust: Prompt Optimization Driven by Pseudo Gradient." arXiv 2412.18196v3 (venue not checked).
- The benchmark "spans three representative natural language processing tasks, text simplification, summarization, and classification".
- PGO "leverages perturbation types as pseudo-gradient signals to guide LLMs in producing more robust prompts".
- This is the nearest prompt-optimization neighbour. Its perturbations are noise (character- and word-level), its quality is measured by ROUGE against references, and its goal is robustness, not a label-free quality signal.

### 2.3 Label-free consistency signals in prompt optimization (context)

**KRPO.** Jing et al. arXiv 2601.15037v2 (venue not checked).
- A "framework for label-free target-corpus adaptation".
- It restores extracted triplets into text and checks consistency with the source, which drives prompt updates without gold labels.
- The task is open-domain relational triplet extraction, not summarization.
- This is another G1 counterexample of the "label-free APO with a self-check" type.

**GLaPE and Heineman 2024.** See `fewlabel-length-consensus-literature-check.md` and `consensus-score-literature-check.md`.

---

## 3. Risks specific to using this for summary prompt selection (interpretation)

1. **"What is key" comes back.**
   - Sensitivity only makes sense for facts a good summary *should* carry. Swapping a trivial detail should not change a good summary.
   - COVERAGE-TRACE sidesteps this with a hand-designated target fact.
   - A label-free version needs a task-level rule, as in the PDF: for example, "decisions, times, places, quantities, who does what".
   - That rule is human knowledge at task level, which is the same framing as "length as a spec" for spec 10.36.
2. **Length returns.**
   - A longer summary carries more facts, so it reacts to more swaps.
   - Verbatim copying maximizes sensitivity, and a constant, generic summary maximizes invariance.
   - The two must be scored jointly under a fixed length budget, such as the 10.36 truncation.
3. **Measuring "changed" without a judge.**
   - With type-matched swaps (a number, time, name or place), the check can be mechanical: does the new value appear and the old value disappear?
   - Paraphrased mentions ("at noon" vs "12") will be missed. This is the same wording problem COVERAGE-TRACE reports.
4. **Invariance edits must look natural.**
   - Wang et al. and related self-supervised work note that inserted utterances can be obviously foreign.
   - For example, a turn from another dialogue that keeps that dialogue's speaker names is easy to spot as foreign. An insertion like that makes invariance trivially easy to pass.
5. **Cost.**
   - Unlike 10.33–10.36, this requires new Llama generations: candidate prompts × dialogues × perturbations.
   - Example: 7 prompts × 818 dialogues × 2 relations ≈ 11k calls, before repeats.

## 4. Suggested minimal diagnostic (not run; for the experiment session)

Use the same frame as 10.33–10.36: rank the 7 real prompt types plus fakes against truncated ROUGE-1, with pre-registered criteria.
- **Sensitivity.** For each dialogue, swap one type-matched fact chosen by a task-level rule from the dialogue alone (a time, number, place or name). Do not use the gold summary to pick it. Regenerate, then count whether the new value appears in the summary.
- **Invariance.** Insert one chit-chat turn spoken by an existing speaker, regenerate, and measure ROUGE-1 between the original and new summaries.
- **Score and controls.** Sensitivity × invariance under the L* length budget. Compare against the length-fixed consensus baseline from 10.36. Include a "copy the source" fake to check that copying does not win.
