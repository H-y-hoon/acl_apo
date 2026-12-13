# Anti-gaming evidence for label-free summarization objectives

## Scope note
- Collected 2026-12-09. Reading only: no experiments, no paid APIs.
- Searches run (2): "reference-free reward GRPO summarization reward hacking length copying arXiv 2025"; "unsupervised summarization reinforcement learning reward hacking list of entities / keyword stuffing coverage reward".
- Papers opened (PDF downloaded to a session scratchpad (not kept), converted with pdftotext, wording grepped). There are 11 in total:
  1. Laban et al., *The Summary Loop*, ACL 2020, Anthology 2020.acl-main.460
  2. Laban et al., *Keep it Simple (KiS)*, ACL-IJCNLP 2021, Anthology 2021.acl-long.498
  3. Baziotis et al., *SEQ³*, NAACL-HLT 2019, Anthology N19-1071
  4. Schumann et al., *Discrete Optimization for Unsupervised Sentence Summarization*, ACL 2020, Anthology 2020.acl-main.452
  5. Scialom et al., *Answers Unite!*, EMNLP-IJCNLP 2019, Anthology D19-1320
  6. Arumae & Liu, *Guiding Extractive Summarization with QA Rewards*, NAACL-HLT 2019, Anthology N19-1264
  7. Grusky et al., *Newsroom*, NAACL-HLT 2018, Anthology N18-1065
  8. Roit et al., *Factually Consistent Summarization via RL with Textual Entailment Feedback (RLEF)*, arXiv 2306.00186v1
  9. Ladhak et al., *Faithful or Extractive?*, arXiv 2108.13684v3
  10. Li et al., *Topic-Guided RL with LLMs for Multi-Document Summarization*, arXiv 2509.09852v1
  11. Tang et al., *URLComSum (unsupervised dual-agent RL)*, arXiv 2306.03415v1 (skimmed only; it reports no hacks)
- Venue labels: for items 1–7, the venue is the proceedings footer printed in the Anthology PDF. I opened the Anthology PDFs but not the Anthology landing pages, so these are **author-stated/Anthology PDF**, which is close to verified. For items 8–11, the PDF header does not name a venue. I recall that 8 is in ACL 2023 and 9 in ACL 2022, but these are **unverified** `[prior knowledge, not re-fetched]`. Items 10 and 11 are **unverified**.
- Search-snippet-only (not opened, not quoted): DeRa (arXiv 2402.02992). Per the snippet, under a length-only toy reward the model could copy the query and truncate it. Also snippet only: a Catalan simplification RL paper (arXiv 2609.04823) that adds a copy penalty and a multiplicative length penalty.
- Verification level: every quote below is verbatim and was checked by grep against the pdftotext output. pdftotext hyphenation artifacts such as "guard rails" across a line break were normalised to a single space.

---

## Cited Findings

### Q1. The Summary Loop (Laban, Hsi, Canny, Hearst; ACL 2020, 2020.acl-main.460)
**Objective.**
- **Coverage.** The top-k=15 tf-idf keywords of the document are masked. A frozen, finetuned BERT "Coverage model" fills the blanks given [summary; masked doc]. The score is the fill-in accuracy, *normalized* by subtracting the accuracy obtained with an empty summary. Quote: "we modify the raw coverage score by computing how much information the model can guess without the summary present, using an empty string summary" (verbatim, checked). This is an explicit guard so that guessable keywords give no credit.
- **Fluency.** A GPT-2 LM finetuned on the target domain. Its log-probability is linearly scaled to [0, 1]. Motivation: "A model solely trained to optimize coverage has no incentive to write in good English, use punctuation, determinants or pronouns, as these are not words removed by the masking procedure." (verbatim, checked)
- **Combined score.** `SummaryScore = α·NormCov + β·Fluency`, with "α = 5, β = 1 in all our experiments" (verbatim, checked).
- **Length.** The Summarizer is conditioned on a target length. Generation "halts either when the summary reaches a length constraint, or when" END is produced. The model "quickly learns to use its word budget" (verbatim, checked; Appendix D).
- **Frozen scorers.** "allowing Fluency and Coverage models to evolve could enable the models to coordinate and cheat." (verbatim, checked)

**Guardrails (Sec. 4.2).** Each is binary. A detected pathology subtracts δ = 2 from the score.
- "During training, the Summarizer model learns pathological summarization strategies. We build training guard rails to detect the pathological behavior and penalize the model during training." (verbatim, checked)
- **No-repetition:** "raises a penalty on a summary when it contains any repeated 3-gram." (verbatim, checked)
- **Finish-your-sentence:** "if the model does not produce the END token, it often generates partial sentences ... raises a penalty if a summary has no END token." (verbatim, checked)
- **No-frame-filling (observed hack):** "the model learns to produce summaries solely of the form: 'X talks with Y about the Z'. The model uses this frame, filling in the X, Y and Z slots with relevant keywords and entities to achieve a small but positive coverage. This form of frame-filling is undesirable, as the model often produces inaccurate information to fit the entities to the pattern." (verbatim, checked)
  - Detector: track the last 100 summaries. "If any word appears more than 50% of the time at a specific word position, we raise the 'No-frame-filling' penalty." (verbatim, checked)
- **Residual rates:** "very few summaries exhibit penalized behavior: 2% for no-repetition, 5% for finish-your-sentence, and 2.5% for no-frame-filling." (verbatim, checked)

**Copying as a phase.** Appendix D: "During a first phase which occurs in the first 2 days of training, the model learns to copy content from the news article, which helps it achieve high Fluency and Coverage." (verbatim, checked)
- In a second phase, coverage rises while fluency stays flat.
- No explicit copy guardrail exists. Copying is bounded only by the length budget (10–46 words against long news articles).
- Extractiveness is *measured* afterwards as copied-span length (Fig. 4). It is not penalized.

### Q2. Other unsupervised or reference-free summarization training
**Keep it Simple (Laban et al., ACL 2021, 2021.acl-long.498)** uses a simplification reward = fluency × simplicity × salience (the Summary Loop coverage model) × guardrails. It is multiplicative: "the triggering of a single guardrail leads to the zeroing of the total reward." (verbatim, checked)
- Hacks reported in ablations:
  - Without fluency, "learns it can boost the simplicity score by generating short phrases with excessive punctuation" (verbatim, checked).
  - Without salience, "can improve the simplicity score by learning to remove facts (e.g., not mentioning planet Mars by name)" (verbatim, checked).
  - Appendix A.5: without fluency, "the model learns to concatenate high-scoring phrases together, which can boost automatic metrics artificially." (verbatim, checked)
  - A static LM fluency score can be exploited: "the generator can learn during training how to adapt and exploit flaws in the language model (e.g., learning to alter capitalization)." (verbatim, checked; pdftotext reads "languagemodel")
  - The fix is a dynamic discriminator trained alongside the generator.
  - Copy tendency: "the KiS model easily learns to copy (using attention heads)" (verbatim, checked).
- Guardrails:
  - **Brevity:** the compression ratio must stay in [0.6, 1.5]. This is a two-sided length window, calibrated so it is not triggered on 98% of the references.
  - **Inaccuracy:** NER entities in the output must be a subset of the input entities: "We trigger the guardrail if an entity present in E2 is not in E1." (verbatim, checked)

**SEQ³ (Baziotis et al., NAACL 2019, N19-1071)** is a differentiable compress→reconstruct autoencoder. It uses an LM-prior loss, a tf-idf "topic loss", and a length penalty (target length sampled in U(0.4N, 0.6N)).
- Observed degeneracy: "The model tends to copy the first words of the input sentence in the compressed text" (verbatim, checked). The authors attribute this to error cascades in the autoregressive reconstructor. They did not fix it; it is left as future work.
- Removing the topic loss: "the model failed to converge and results were extremely poor" (verbatim, checked).
- Removing the LM prior hurts word order (ROUGE-2/L drop).

**Schumann et al. (ACL 2020, 2020.acl-main.452)** use hill-climbing word extraction with objective = LM fluency × embedding similarity, plus a *hard* length constraint.
- No hacks are reported. The ablation (Table 4) shows fluency-only or similarity-only scoring is worse than the product, e.g. R-1 20.31 with fSIM alone vs 27.52 for the full product.
- The main methodological point is that "ROUGE F1 is unfortunately sensitive to summary output length, in general favoring models that produce longer summaries" (verbatim, checked). Comparisons should therefore be made at equal length.

**RLEF (Roit et al., arXiv 2306.00186v1)** uses a reference-free NLI entailment reward with KL regularization to a supervised anchor.
- Stated risk: "a reward that is based only on entailment raises the risk of degenerate solutions, leading to either highly extractive (Ladhak et al., 2022) or less informative summaries ('reward hacking'...)" (verbatim, checked).
- Observed: "summaries get shorter with less regularization, as the policy learns to mention fewer details as a way to alleviate generating inconsistencies." (verbatim, checked)
- Observed for T5-Base: "the Base model completely degenerates, 'hacking' the NLI reward by generating summaries that are half as short as the reference." (verbatim, checked)
- Guard: KL to the anchor policy. The authors monitored extractiveness with Grusky Coverage/Density: "the Density metric suggests that RL policies do not resort to copying text" (verbatim, checked).

**Topic-guided GRPO (Li et al., arXiv 2509.09852v1)** uses a reference-free topic-F1 reward plus a token-level length penalty.
- Observed: without token-level length control, summaries became "excessively long (up to five times the target length observed in initial trials)" (verbatim, checked).
- They name the keyword hack: "overusing specific reward-triggering words without producing coherent or consistent summaries" (verbatim, checked).
- They manually checked 200 samples and did not find it. They credit the length penalty only partly: it "appears to mitigate such behavior to some extent" (verbatim, checked). They leave "guard rewards" as future work.

**Answers Unite! (Scialom et al., EMNLP 2019, D19-1320)** uses a QA reward (QAconf / QA F-score) in RL. The unsupervised variants ask questions about source entities rather than reference entities.
- No hack is reported.
- The claim is a *defence*, not tested adversarially: "QA-based metrics also account to some extent for readability. They indeed require that the considered QA system, trained on natural language, be able to find the answer" (verbatim, checked).
- Note: all their RL runs mix the reward with an ML (supervised) loss (γ < 1), so the run is not purely label-free.

**Arumae & Liu (NAACL 2019, N19-1264)** use a QA reward for *extractive* summarization with explicit adequacy, fluency (fewer 0/1 switches) and length-ratio terms.
- The adequacy term and the questions come from the reference abstract, so this is not label-free.
- It is included only as an example of QA reward + length + fluency combined by design. No hack analysis was found in the grepped text.

**URLComSum (arXiv 2306.03415v1)** uses a semantic-coverage (Wasserstein) reward plus a SLOR fluency reward with a fixed length budget. It reports no hacks; it mentions only a "trade-off between informativeness and fluency" (verbatim, checked).

### Q3. Entity/keyword listing and extractiveness as hacks; detectors
- **Closest reported instance of entity listing:** Summary Loop's frame-filling. Entities and keywords are slotted into a fixed template to gain coverage ("filling in the X, Y and Z slots with relevant keywords and entities to achieve a small but positive coverage", verbatim, checked).
  - The detector is *cross-sample positional word frequency* (>50% at one position over the last 100 outputs). It is not a per-summary extractiveness check.
- KiS: phrase concatenation ("concatenate high-scoring phrases together") appears when fluency is removed. This is the nearest to "keyword stuffing", and it was prevented by the fluency term.
- Li et al. 2025 name keyword overuse as a known hack but did not observe it.
- **Extractiveness as a hack of a reference-free reward:**
  - Ladhak et al. (2108.13684v3): "one straightforward way of improving faithfulness of generated summaries is to copy a larger amount of content from the source article (i.e. more extraction). Thus, any methods that increase the level of extractiveness, whether intentionally or not, would improve faithfulness." (verbatim, checked)
  - Their Figure 1 caption: "automated metrics of faithfulness are positively correlated with extractiveness." (verbatim, checked)
  - Guard: compare systems at matched extractiveness ("effective faithfulness"), measured by Grusky coverage.
- **Detectors (Grusky et al., N18-1065):**
  - "COVERAGE(A, S) measures the percentage of words in the summary that are part of an extractive fragment with the article"
  - "DENSITY(A, S) as the average length of the extractive fragment to which each word in the summary belongs" (both verbatim, checked)
  - Worked example: "a 10-word summary made of two extractive fragments of lengths 3 and 4 would have COVERAGE(A, S) = 0.7 and DENSITY(A, S) = 2.5." (verbatim, checked)
  - Grusky also notes that a summary can contain "many individual words from the article and therefore have a high coverage" yet arrange them anew. This is the reason density is added (verbatim, checked).
  - Used as hack monitors by RLEF and Ladhak. Summary Loop reports copied-span length histograms.
- I found no paper that reports a "list every date/number/name" hack against a QA-type reward specifically.

### Q4. Do length budgets alone fail? Was coverage combined with fluency or a judge?
- Summary Loop: the length budget was present from the start, yet copying (phase 1), repetition, unfinished sentences and frame-filling all still appeared. Each needed its own guardrail on top of coverage + fluency.
- KiS: a two-sided brevity window was in place, yet removing fluency still produced punctuation-heavy phrase lists, and removing salience produced fact dropping. The authors conclude that all three components are necessary.
- SEQ³: a length penalty and an LM prior were present, yet the model still copied the first input words. This was unresolved.
- Li et al. 2025: the length penalty "appears to mitigate such behavior to some extent". The authors themselves call for targeted guard rewards.
- RLEF: under an entailment-only reward, the hack is *shortening*. KL regularization and model scale (Large/XXL vs Base) were what held length near the supervised level.
- Schumann: a hard length constraint plus fluency × similarity. The product beats either term alone.

---

## Summary table (Cited)

| Paper | Hack observed | Guard used | Did it work (as reported) |
|---|---|---|---|
| Summary Loop 2020 | Copying source early in training | Length budget only (no copy guard) | Partly: the model moved past copying in phase 2; post-hoc copied spans were shorter than in prior systems, but copying was never penalized |
| Summary Loop 2020 | Repeated 3-grams | No-repetition penalty (δ=2) | Residual 2% |
| Summary Loop 2020 | Unfinished sentences at the budget limit | Finish-your-sentence (END token) penalty | Residual 5% |
| Summary Loop 2020 | Frame-filling: "X talks with Y about the Z" with keyword/entity slots | Positional word-frequency over the last 100 outputs (>50%) | Residual 2.5% |
| Summary Loop 2020 | Guessable keywords inflate coverage | Subtract empty-summary coverage | Used by design (no ablation shown) |
| Summary Loop 2020 | Scorer collusion | Freeze coverage and fluency models | By design |
| KiS 2021 | Short phrases plus punctuation; concatenated high-scoring phrases | Fluency term (LM + dynamic discriminator), multiplicative reward | Yes (ablation) |
| KiS 2021 | Exploiting a static LM (capitalization) | Discriminator retrained during training | Reported as motivation; no separate ablation |
| KiS 2021 | Dropping facts | Salience (coverage) term | Yes (ablation) |
| KiS 2021 | Length drift; hallucinated entities | Brevity ratio window; NER subset check | Used; the authors say the inaccuracy guard is "rudimentary" |
| SEQ³ 2019 | Copying the first input words | None effective (length penalty + LM prior present) | No; listed as a limitation |
| RLEF 2023 | Shorter, less informative summaries (NLI hack) | KL to anchor; larger model | Yes for Large/XXL; Base "completely degenerates" |
| RLEF 2023 / Ladhak 2022 | Extractiveness inflates faithfulness | Monitor Grusky coverage/density; compare at matched extractiveness | Monitoring only |
| Topic-GRPO 2025 | Length blow-up (up to 5×); feared keyword overuse | Token-level length penalty | Length controlled; keyword hack not seen; "to some extent" |
| Schumann 2020 | ROUGE favors longer outputs | Hard length constraint; compare within length brackets | Yes for comparison fairness |

---

## Inferences (ours, not stated in the papers)
1. **A length budget is necessary but has never been sufficient on its own.** Every paper with a budget (Summary Loop, KiS, SEQ³, Topic-GRPO) still needed a second term (fluency/LM, KL, salience) or pattern guards. Our plan of length budget + rule pre-filters + weak judge matches the shape of what worked.
2. **The "list every date/number/name" prompt is our analogue of Summary Loop's frame-filling and KiS's phrase concatenation.** In both papers the fix was a fluency term (LM likelihood or a discriminator), not a copy filter.
   - Our weak judge plays the role of that fluency term, so it should be scored *jointly* with the metamorphic pass rate, ideally multiplicatively or as a gate, as in KiS. Otherwise a list that is merely "well formatted" passes.
   - A cheap rule analogue that needs no model: penalize outputs with a low ratio of finite verbs or sentences to entities, or bullet/comma-list structure. Treat this as a hypothesis to test, not an established guard.
3. **Detect copying with Grusky Density, not Coverage alone.**
   - An entity list has high Coverage but low Density, because its fragments are short.
   - A near-copy has high Coverage and high Density.
   - So a "near-copy" filter on Density will *not* catch listing. Listing needs a separate structural or fluency check. This follows from the definitions and is not reported as an experiment.
4. **The normalized-coverage trick carries over.** Summary Loop subtracts the empty-summary score. For our directional relation B1, the analogue is to credit only fact changes the summary reflects *beyond* what a trivial or empty baseline output would.
   - Also report the pass rates of the empty, copy and list baselines on the same items as the "control curve", in the spirit of Ladhak's effective-faithfulness framing.
5. **Expect shortening as a hack of invariance.** RLEF's NLI reward drove summaries shorter. Invariance (rename speakers) similarly rewards saying less. A *two-sided* length window (KiS's [0.6, 1.5] of a reference-free target such as a dev-set median) is better supported than a max-only budget.
6. **Population-level detectors matter for prompt search.** Summary Loop's frame-filling guard looks across the last 100 outputs. One optimized prompt applied to many dialogues can collapse to one template, so a positional or template-frequency check across a candidate's outputs is cheap and directly relevant.
7. **Gap.** None of the opened papers studies metamorphic or perturbation-consistency rewards, or reports QA-reward gaming by entity listing. Our expected "list every fact" exploit is plausible by analogy (frame-filling, phrase concatenation) but has no direct prior report.
