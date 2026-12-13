# Catalog of metamorphic / INV / DIR relations for (dialogue) summarization

**Scope note.**
- Collected 2026-12-09. This note deepens `../summarization-metamorphic-literature-check.md` (2026-12-07) and does not repeat it. COVERAGE-TRACE, CoCo, PGO/PertBench, KRPO and CheckList were opened in that earlier check and were **not reopened** here; anything said about them below comes from that note.
- Goal: for every prior paper that perturbs the *source* of a summary and states an expected output relation, record the transformation, the expected relation (INV or DIR), how the relation is checked, the validity problems the authors report, and what they found. Then map our draft candidates A1–A3 and B1–B4 onto those relations.
- **Opened as full-text PDFs on 2026-12-09** (converted with pdftotext; every quote below was grepped against that text). The sections actually read are listed per paper.
  - Jin, Ding & Zhou, "Evaluation of Chinese Natural Language Processing System Based on Metamorphic Testing", *Mathematics* 10(8):1276, published 12 Apr 2022. PDF from mdpi.com. Venue **verified** (publisher PDF). Read: abstract, §3.1 (MR patterns), §4.2 (summarization MRs), §5.1 (MR checking procedure), §5.3 (datasets), §6.1.2 and §6.2.2 (summarization results), Table 8. Skimmed: §6.3 and related work.
  - Jia, Tang & Zhu, "Reducing Sensitivity on Speaker Names for Text Generation from Dialogues", arXiv 2305.13833**v2** (20 Aug 2023). Venue **author-stated**: arXiv comment "findings of ACL'23". Read: abstract, §1, §2.1, §4.1, Table 2(a) and Table 4(a), Limitations. Not read: §3 loss details, §5.3–5.5, appendices.
  - Gupta et al., "Evaluating Robustness of Open Dialogue Summarization Models in the Presence of Naturally Occurring Variations", NLP4ConvAI 2024, ACL Anthology 2024.nlp4convai-1.4**v2**. Venue **verified** (ACL Anthology PDF). Read: abstract, §1–§7 and Limitations. Not read: appendices (A.1–A.3, B.1–B.4). The arXiv v1 (2311.08705v1, titled without "Open") was downloaded but not compared line by line.
  - Hyun, Guo & Babar, METAL, arXiv 2312.06056**v1**. Venue **author-stated**: ICST 2024. Read: Table I, MR templates (§III), RQ1 results (§IV-B), threats to validity. Not read in detail: RQ2 and the perturbation-function table.
  - Cho, Ruberto & Terragni, "Metamorphic Testing of Large Language Models for Natural Language Processing" (the LLMorph study), arXiv 2511.02108**v1**. Venue **unverified**: no arXiv comment found. Read: abstract, Table II (the 191-MR catalog), Table III (tasks), the task-selection paragraph, RQ3 label definitions, the false-positive discussion.
  - Song et al., "Entity-level Factual Adaptiveness of Fine-tuning based Abstractive Summarization Models", arXiv 2402.15162**v1**. Venue **author-stated**: EACL 2024. Read: abstract, §1, §2.1–2.2.2, Algorithm 1, Limitations. Not read: results tables.
  - Chen et al., "Improving the Robustness of Summarization Systems with Dual Augmentation" (SummAttacker), arXiv 2306.01090**v1**. Venue **author-stated**: ACL 2023 main. Read: abstract, Table 1, Table 2 (human evaluation of perturbed inputs). Not read: results tables.
  - Khalifa, Ballesteros & McKeown, "A Bag of Tricks for Dialogue Summarization", arXiv 2109.08232 (latest version served on 2026-12-09). Venue **author-stated**: EMNLP 2021 short. Read: §3.3 (name substitution) only.
  - Wang et al., "Analyzing and Evaluating Faithfulness in Dialogue Summarization", arXiv 2210.11777**v1**. Venue **author-stated**: EMNLP 2022 long. Read: §3 findings, §4 transformation list, correlation discussion.
  - Khatib, Pu, Vasilescu & Nagappan, "Using Mutation-Analysis to Examine an LLM's Ability to Summarize Code", arXiv 2602.17838**v2** (25 Jun 2026). Venue **unverified**. Read: abstract, §4.3 (how summaries are compared), result paragraphs. This is a code-summarization analog, not text.
  - Zheng et al., "Bidirectional Empowerment of Metamorphic Testing and LLMs: A Systematic Survey", arXiv 2605.13898v1. Searched for "summar" only; it is the source that pointed to Khatib et al.
  - Srinivasan & Kanewala, arXiv 2411.09171. Downloaded and grepped. It contains no summarization MRs, so it is excluded.
- **Search snippets only, not opened:** CONFIT (arXiv 2112.08713), whose snippet says it builds negatives by negation, number masking and "randomly deleting dialogue sentences"; CS-Sum (2505.13559), which is not relevant; Jung et al. 2019 on sentence shuffling and position bias in news. All are down-weighted.
- **Verification level:**
  - All numbers and quotes below were matched against the PDF text.
  - Table cells were read from pdftotext `-layout` output. For the MDPI Table 8 the row and column alignment was checked by eye.
  - Items marked [prior knowledge, not re-fetched] come from memory.

---

## Q1. Which source-side relations for summarization already exist (news and dialogue)?

### Takeaway
Source-side relations for summarization already exist for these transformations:
- **INV:** name/pronoun replacement, other same-type entity replacement, synonyms, punctuation, sentence reordering, typos and grammar, dialect/register, inserted non-informative turns (greeting, closing, wait/hold, repeat request), and split/merged turns.
- **DIR:** only entity replacement in news (Song et al. 2024) and white-box fact swaps (COVERAGE-TRACE, from the earlier note).

No summarization paper we found defines source-side **negation/outcome flip**, **key-utterance deletion with an expected disappearance**, or **added-decision insertion with an expected appearance**. Those exist only for other tasks (NER, QA, NLI, dialogue systems) or for code summarization.

### Cited Findings

#### 1a. Jin, Ding & Zhou 2022 (MDPI *Mathematics*): the only summarization-specific MR set we found
Setting: Chinese news short texts (LCSTS). Systems under test: the Ali, Tencent and Baidu cloud summarization APIs. More than 310,000 source/follow-up groups. Metric: violation rate (VR) = violating groups / total groups. — [MDPI](https://www.mdpi.com/2227-7390/10/8/1276)

| MR | Transformation of source Ts | Expected relation | How checked | VR found (Ali / Tencent / Baidu) |
|---|---|---|---|---|
| MR1.2 | Replace a name or pronoun with another of the same property | INV modulo substitution: `sum(Ts) = Replace_{X1->X2}(sum(Tf))` | String rule: apply the same replacement to the source output and check whether "the resulting text is the same as the text expressed by the relevant follow-up output" | 8.89 / **38.29** / 11.75 % |
| MR2.2 | Replace a country | same | same | 15.33 / 18.84 / 14.65 % |
| MR3.2 | Replace an occupation (word list from BiasFinder) | same | same | 11.04 / 7.05 / 10.32 % |
| MR4.2 | Replace punctuation | same | same | 17.42 / 0.45 / 10.42 % |
| MR5.2 | Replace nouns with synonyms (Chinese Synonyms toolkit) | same | same | 8.96 / 9.76 / 6.97 % |
| MR6.2 | Replace verbs with synonyms | same | same | 7.37 / 7.05 / 6.27 % |
| MR7.2 | Shuffle sentence order (sentences split by punctuation) | INV: `sum(Ts) = sum(Tf)` | same | **60.94 / 77.84 / 60.63 %** |

- Quote on the relation: "sum (Ts ) and sum (Tf ) should satisfy: sum (Ts ) = ReplaceX1->X2 (sum (Tf ))". — [MDPI §4.2](https://www.mdpi.com/2227-7390/10/8/1276)
- Precondition issue the authors note: "MR may not be suitable for certain source inputs because of its preconditions. For example, MR3 is used to replace occupations, so it cannot be used for source inputs where the sentences do not contain occupations." — [MDPI §5.3](https://www.mdpi.com/2227-7390/10/8/1276)
- The authors on sentence reordering: "From the perspective of the NLP system, the semantics has changed a lot, which leads to big differences in the outputs. The VRs of the three systems are all greater than 60%." They still keep the MR, arguing from the user's view that "the text content of the disordered sequence is not much different, and the summarization results should be similar." — [MDPI §6.1.2](https://www.mdpi.com/2227-7390/10/8/1276)
- In the sections we read there is no false-positive analysis, no threats-to-validity section and no human check of the follow-up inputs (grep for "threat", "validity" and "false positive" returned nothing). — [MDPI](https://www.mdpi.com/2227-7390/10/8/1276)

#### 1b. LLMorph study (Cho, Ruberto & Terragni, arXiv 2511.02108v1): catalog view
- The study collects 191 MRs over 24 NLP tasks. Table III lists "SM Summarisation … 17" MRs. — [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)
- The 17 summarization MRs are MR-1–4 and 7–10 (group Ga, from METAL), MR-11–12 (group Gc = summarization + IR, from METAL) and MR-13–19 (group Gd, from Jin et al.). All are "Equivalence" except MR-10, "Antonyms substitution → Difference", which comes from METAL's group Ga. In other words, **every summarization MR in this catalog comes from METAL or from Jin et al. 2022.** — [arXiv 2511.02108v1, Table II](https://arxiv.org/abs/2511.02108)
- Specifically: MR-11 "Remove sentences → Equivalence" and MR-12 "Replace sentences → Equivalence" are listed for summarization. The expectation is that deleting arbitrary sentences leaves the summary equivalent. — [arXiv 2511.02108v1, Table II](https://arxiv.org/abs/2511.02108)
- The experiments did **not** include summarization: "We selected four tasks from Table III—question answering with context (QAc), natural language inference (NLI), sentiment analysis (SA), and relation extraction (RE)". — [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)
- Relations relevant to our DIR candidates appear in the catalog only for other tasks:

  | ID | Task | Relation |
  |---|---|---|
  | MR-34 | DS (dialogue system) | "Remove keywords" → Difference |
  | MR-35 | DS | "Replace keywords with unrelated terms" → Difference |
  | MR-36 | DS | "Change order of actions" → Difference |
  | MR-48 | FN (fake news) | "Add/remove negation" → Difference |
  | MR-61–63 | NER | "Add sentence…" → "Union of individual inputs" |
  | MR-65–67 | NER | "Remove sentence from paragraph" → "x1 minus removed output" |
  | MR-108/109 | QAc | "Add/Remove irrelevant sentences (in context)" → Equivalence |
  | MR-76, 97, 133, 152 | NLI, QA, SA | "Add negation" → Opposite/Difference |

  — [arXiv 2511.02108v1, Table II](https://arxiv.org/abs/2511.02108)

#### 1c. METAL (Hyun, Guo & Babar, arXiv 2312.06056v1, ICST 2024 author-stated)
- Text summarization is tested for robustness with a "Distance MRT" (Table I).
- The perturbations are character-, word- and sentence-level noise produced by an LLM. The sentence-level ones are `RemoveSentences()` and `ReplaceSentences()`.
- The summarization prompt was "Please summarize the given text in 5 sentences".

— [arXiv 2312.06056](https://arxiv.org/abs/2312.06056)

- Check: Universal Sentence Encoder similarity, extended into an "A-STS metric that calculates the contextual similarity average for each summarized sentence. We set the threshold value as 0.6". — [arXiv 2312.06056 §IV-B](https://arxiv.org/abs/2312.06056)
- Finding: "Even in the TS task, Llma2 exhibits 0.99 ASR, indicating that almost all perturbations produced different outputs from Llama." [sic: "Llma2"] — [arXiv 2312.06056 §IV-B](https://arxiv.org/abs/2312.06056)
- METAL did not examine false positives. The LLMorph study notes: "Notably, prior MT research on LLMs [20] did not evaluate FPs", where [20] is METAL. — [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)

#### 1d. Song et al. 2024 (EACL, author-stated): source-side entity swap as a DIR-like relation for news
- Transformation: "counterfactual samples obtained by replacing a single named entity (i.e., original entity) with another named entity (i.e., counterfactual entity)". The entity must appear in both the document and the reference summary. Datasets: XSum and CNN/DM. Models: PEGASUS and BART. — [arXiv 2402.15162v1](https://arxiv.org/abs/2402.15162)
- Expected relation: the summary should follow the edited document, so the counterfactual entity appears. The reference is edited the same way: `Sc ← REPLACE(So, Eo, Ec)`. — [arXiv 2402.15162v1, Alg. 1](https://arxiv.org/abs/2402.15162)
- Checks:
  - M_CL is a likelihood difference on the reference-summary prefix. It is white-box and needs the reference.
  - M_FC = f(Do, S(Do)) − f(Dc, S(Dc)), with f a factual-consistency scorer "such as QuestEval". It regenerates the summary, needs no reference and is metric-based.
  - [arXiv 2402.15162v1 §2.1](https://arxiv.org/abs/2402.15162)
- Validity choice that matters directly for B1: "we exclude numerical categories such as QUANTITY, DATE, and TIME concerning that numerical entities can easily be paraphrased (e.g. 15:00 / 3:00 PM, 1970s / 70's)." — [arXiv 2402.15162v1 §2.2.2](https://arxiv.org/abs/2402.15162)
- Finding (abstract): "factual adaptiveness is not strongly correlated with factual consistency on original datasets." — [arXiv 2402.15162v1](https://arxiv.org/abs/2402.15162)

#### 1e. SummAttacker (Chen et al., ACL 2023 author-stated)
- Perturbations: word-level synonym substitution generated by a language model, plus noise and typos. Data: Gigaword and CNN/DM.
- Expected relation: implicit INV against the reference. Robustness is measured as the ROUGE drop against the gold summary, so it is **not label-free**.
- Finding: "state-of-the-art summarization models have a significant decrease in performance on adversarial and noisy test sets."

— [arXiv 2306.01090v1](https://arxiv.org/abs/2306.01090)

- Perturbation validity was checked by humans. Semantic score for adversarial vs. original inputs: 4.1 vs. 4.4 on Gigaword and 4.0 vs. 4.4 on CNN/DM. Automatic similarity: 0.96 and 0.94 (Table 2). — [arXiv 2306.01090v1, Table 2](https://arxiv.org/abs/2306.01090)

#### 1f. Dialogue-specific relations (detailed under Q4)
- **Speaker renaming (INV):** Jia et al. 2023 on SAMSum.
- **Natural-variation insertions and edits (INV):** Gupta et al. 2024, 6 dialogue-level and 3 utterance-level families, on SAMSum, TweetSumm and TODSum.

— [arXiv 2305.13833v2](https://arxiv.org/abs/2305.13833); [ACL Anthology 2024.nlp4convai-1.4v2](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)

#### 1g. Summary-side perturbations (not source-side relations; listed to avoid confusion)
- Wang et al. 2022 perturb the **summary** to build unfaithful negatives for evaluating metrics:
  - "Speaker Swap (SS): We first spot the name of speakers from the source text by colon symbol and then swap the names at the target text".
  - Entity, pronoun, date and number swaps.
  - Negation by rules: "positive verbs are negated by adding not or n't".

  These are not input relations. — [arXiv 2210.11777v1 §4](https://arxiv.org/abs/2210.11777)

#### 1h. Code-summarization analog of DIR (Khatib et al. 2026)
- "Our approach generates a summary, injects a targeted mutation into the code, and checks if the LLM updates its summary to reflect the new behavior." 624 mutation–summary evaluations over 62 programs. — [arXiv 2602.17838v2](https://arxiv.org/abs/2602.17838)
- Detection rates:
  - GPT-4 on synthetic programs: from 76.5% (single function) down to 17.3% (multi-threaded).
  - On the LBPP programs: GPT-4 49.3%, GPT-5.2 85.3%.
  - By mutation type, value mutations are detected most often: 58.0% on LBPP.

  — [arXiv 2602.17838v2](https://arxiv.org/abs/2602.17838)

### Inferences
- For text summarization, the *invariance* side is well populated (8+ transformation families across 4 papers). The *directional* side is thin: one news paper (Song et al., entity swap, numbers and dates excluded) plus the white-box COVERAGE-TRACE from the earlier note.
- The MDPI "Replace X1→X2 in both input and output" relation is formally an **equivariance**. With a decision-relevant attribute it is the same check as our B1 code rule (new value appears, old value vanishes, rest unchanged). They applied it to "neutral" attributes (names, countries, occupations) and treated it as invariance.
- METAL/LLMorph MR-11 ("Remove sentences → Equivalence") assumes deletion is harmless. That is the opposite expectation to our B3. Which expectation is right depends on whether the deleted sentence is salient, and none of these catalogs condition on saliency.

### Gaps
- No summarization paper was found with source-side negation or outcome flip, key-content deletion → disappearance, or added-decision → appearance. This rests on targeted searches plus the LLMorph 191-MR catalog. It is not an exhaustive review of 2025–2026 arXiv.
- Jung et al. 2019 (news sentence shuffling) and CONFIT were not opened.

---

## Q2. How were the relations checked without references, and how reliable were the checks?

### Takeaway
Checks range from exact string equality after substitution (MDPI) through embedding-similarity thresholds (METAL: USE ≥ 0.6; Gupta: BERTScore 1 − F1; Jia: ROUGE-2/BERTScore after mapping names back) to likelihoods and QuestEval (Song) and manual comparison (Khatib).

The only systematic reliability evidence is from tasks other than summarization: LLMorph found roughly 60% true positives among 937 violations. The most common false-positive cause was the input transformation changing too much or too little. Gupta validated the *perturbations* with humans (97.5% valid) and the *consistency trend* with human similarity ratings, but not individual violations.

### Cited Findings
- **Exact string (MDPI):** the follow-up and transformed source outputs must be "the same" text. The paper gives no tolerance and does not estimate false positives. — [MDPI §5.1](https://www.mdpi.com/2227-7390/10/8/1276)
- **Name mapping + metric (Jia et al.):**
  - Pairwise sensitivity S-* = mean of 1 − Score(ô₁, ô₂) over the T = 5 renamings, where "ôti is the generation where replaced names are changed back for evaluation". Score is ROUGE-2 F1 or BERTScore (deberta-xlarge-mnli).
  - The reference-based Range (R-*) and Deviation (D-*) also need gold summaries.
  - Name-sampling safeguards: "We avoid changing names mentioned during the conversation in case they are grounded entities" and "We consider genders to be consistent when switching names".
  - [arXiv 2305.13833v2 §4.1](https://arxiv.org/abs/2305.13833)
- **Embedding similarity (Gupta et al.):**
  - Consistency is ∆z_c = 1 − SCORE(f(x), f(x′)) with BERTScore F1; this part is reference-free.
  - Faithfulness ∆z_f uses BERTScore-precision against the *original dialogue*, also reference-free.
  - Saliency ∆z_s uses the reference.
  - Trends were rechecked with ROUGE-L and SummaC and reported as similar.
  - [ACL Anthology 2024.nlp4convai-1.4v2 §4–5.1](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- **Gupta on the limits of their own measure:** "Note that consistency is sufficient but not necessary for robustness: a good summary can be expressed in diverse ways, which leads to high robustness but low consistency." — [ACL Anthology 2024.nlp4convai-1.4v2 §4](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- **Gupta's validation of perturbations:**
  - 20 dialogues per dataset, 480 perturbed dialogues in total, two annotators plus a tie-breaker. "The annotators marked 97.5% of the perturbed dialogues as being reasonably summarized by the summary of the original dialogue".
  - A human similarity study (Likert 1–4; 160 pairs, 3 annotations each, 314 kept after filtering) gave different absolute ∆z_c, "the relative impact of different perturbations on the model is similar".
  - [ACL Anthology 2024.nlp4convai-1.4v2 §3.3, §5.5](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- **Gupta's three dimensions correlate:** "a strong correlation of > 84% across datasets and models". The authors suggest "the consistency or faithfulness dimension can serve as reference-free measures of robustness". — [ACL Anthology 2024.nlp4convai-1.4v2 §5.6](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- **LLMorph false-positive analysis** (QA, NLI, SA and RE; not summarization):
  - Abstract: "a manual analysis of 937 metamorphic oracle violations showed an average true positive (FP) rate of around 60%" [sic: "(FP)" in the source]. RQ3: "True positives are the most common (62%), but some MRs have significant false positives."
  - Main cause: "the most common cause FPs is input transformation errors … (i) the transformation changes too little even though the MR expects a different outcome, or (ii) it changes too much while the MR still expects an equivalent result".
  - Why NLP MRs are fuzzy: "in NLP, the MR serves more as a guideline; there may be many possible implementations of the same MR."
  - [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)
- **LLMorph's label taxonomy for false positives:** FPi (input transformation), FPo (output comparison, e.g. "BERT's semantic similarity misidentifying equivalence or difference"), FPMR (MR nonsensical for the input), and FPother ("e.g., empty LLM output"). — [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)
- **Khatib et al. rejected automatic comparison.** They rejected BLEU-style metrics and regeneration-based execution checks: "we compared the summaries manually, and checked whether we could identify the mutation by comparing the two summaries". Inter-rater agreement was 96.6%. — [arXiv 2602.17838v2 §4.3](https://arxiv.org/abs/2602.17838)
- **Song et al. on paraphrase:** they avoided dates and times precisely because string-level checks would break: "numerical entities can easily be paraphrased (e.g. 15:00 / 3:00 PM, 1970s / 70's)". — [arXiv 2402.15162v1](https://arxiv.org/abs/2402.15162)
- **Wang et al. on swap-based negatives:** entity, date and number swap negatives showed lower correlation with human factuality, "because these samples are more related to particular errors which appear in various formats and are more challenging to simulate". — [arXiv 2210.11777v1](https://arxiv.org/abs/2210.11777)

### Inferences
- For our code-checkable relations:
  - A1 (rename speakers) has a direct precedent for the string check: MDPI's replace-then-compare. Jia's softer version maps names back and then uses ROUGE or BERTScore. A strict string-equality check would mostly measure sampling noise for an LLM at temperature > 0. Jia and MDPI targeted deterministic or fixed systems; Gupta used beam search ("Nucleus sampling omitted to avoid sampling variance").
  - B1 (date/day swap) hits the exact problem Song et al. flagged: surface variation of dates and times. "Friday→Saturday" is a closed vocabulary, which is easier than free-form times. But "this weekend" or "tomorrow" paraphrases will produce false violations.
- The LLMorph FPi categories map onto our risks:
  - B-type edits that "change too little", e.g. flipping a fact the summary never needed.
  - A-type edits that "change too much", e.g. a "chit-chat" turn that actually carries information.

### Gaps
- No summarization-specific false-positive rate was found. MDPI and METAL did not measure one, and LLMorph excluded summarization.
- Gupta's appendix (annotation guidelines, per-perturbation examples) was not read.

---

## Q3. Do any of them note degenerate outputs (empty or copied summaries) passing relations?

### Takeaway
No paper we opened discusses empty or copy-the-source summaries *passing* relations. The closest points:
- LLMorph lists empty LLM output only as a false-positive *violation* category.
- Gupta notes that consistency is "sufficient but not necessary", the reverse problem.
- Khatib's DIR check treats an unchanged summary as a failure, which is exactly what defeats constant outputs.

### Cited Findings
- LLMorph: "FPother Uncategorized cases (e.g., empty LLM output)". Empty outputs appear as noise in violation analysis, not as a way to game invariance. — [arXiv 2511.02108v1](https://arxiv.org/abs/2511.02108)
- Gupta: "consistency is sufficient but not necessary for robustness". — [ACL Anthology 2024.nlp4convai-1.4v2 §4](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- Khatib: when the summaries of original and mutated code cannot be told apart, "the model generated the same summary and as a result, we conclude that it did not accurately summarize the code." — [arXiv 2602.17838v2 §4.3](https://arxiv.org/abs/2602.17838)
- METAL's internal-validity threat is about the reverse effect, context carry-over that makes outputs identical: "a threat that the LLMs would consistently return the same output from the first given input to other similar inputs". They mitigated it with fresh sessions. — [arXiv 2312.06056](https://arxiv.org/abs/2312.06056)

### Inferences
- **Why prior work did not meet the problem.** Every paper here *tests a fixed system*, and none *optimizes against* the relation. Degenerate solutions only matter when an optimizer can search toward them. Our APO loop is such an optimizer, so the empty-summary and copy-the-dialogue concerns are, as far as we found, specific to using MRs as an optimization signal.
- **How to guard against them.** INV relations need to be paired with DIR relations, as in Khatib, or with a coverage/length constraint, as suggested in the earlier note.
- **Exact-string checks are especially exposed.** Under MDPI's replace-then-compare rule, an empty summary or a near-copy passes every MR1.2–6.2 trivially: copy survives substitution exactly.

### Gaps
- Not checked: whether PGO/PertBench or other prompt-optimization-for-robustness work observed collapse. PGO scores against ROUGE references, so collapse would be penalized there anyway [inference, PGO not reopened].

---

## Q4. Dialogue-summarization-specific robustness work: relations and findings

### Takeaway
Two papers define source-side relations on SAMSum:
- **Speaker renaming (Jia et al. 2023):** strongly violated by fine-tuned BART. About 74% of outputs change, and about 70% of those changes are content changes.
- **Non-informative insertions and noisy edits (Gupta et al. 2024):** the largest effects come from greetings, repetitions and time delays, which reveal lead, repetition and length biases. Zero-shot and LLM summarizers were more affected than fine-tuned ones.

Neither defines DIR relations.

### Cited Findings

#### 4a. Jia, Tang & Zhu 2023: speaker-name sensitivity (SAMSum, Molweni)
| Transformation | Expected | Check | Reported validity notes | Finding |
|---|---|---|---|---|
| One-to-one consistent remapping of speaker names, sampled from a name pool, T = 5 per test dialogue | INV modulo names ("The two summaries are expected to be the same modulo the speaker names") | Map names back, then 1 − ROUGE-2 or 1 − BERTScore pairwise (S-*); plus reference-based range and deviation | Names mentioned inside the conversation are not changed ("grounded entities"); gender kept consistent; Limitations note only binary genders and four racial groups | Pilot, vanilla BART fine-tuned on SAMSum: "around 74.00% of generations are changed by switching speaker names and 69.82% among them are due to distinct contents" |

- Table 2(a), in-distribution names, vanilla BART:
  - ROUGE-2 27.66, S-R2 31.24, R-R2 13.98, D-R2 5.51.
  - BERTScore 74.90, S-BS 11.80.
  - Their Ins method lowers S-R2 to 21.36. — [arXiv 2305.13833v2](https://arxiv.org/abs/2305.13833)
- Abstract framing: "Changing speaker names consistently throughout a dialogue should not affect its meaning and corresponding outputs for text generation from dialogues." — [arXiv 2305.13833v2](https://arxiv.org/abs/2305.13833)
- Jia et al. also cite prior mitigations (Khalifa et al. 2021: replace names with frequent ones; Liu & Chen 2021: name-swap augmentation). They say these "only attempted to attack this problem subjectively, without quantitive analysis". — [arXiv 2305.13833v2 §1](https://arxiv.org/abs/2305.13833)
- Khalifa et al. 2021 used name substitution as preprocessing, not as a relation: "replace each speaker name with a randomly sampled same-gender name", with the original name "replaced back into the generated summary before evaluation". ROUGE improved, with larger gains for dialogues with more speakers. — [arXiv 2109.08232 §3.3](https://arxiv.org/abs/2109.08232)

#### 4b. Gupta et al. 2024: naturally occurring variations (SAMSum, TweetSumm, TODSum)

| Level | Transformation | Expected | SAMSum ∆z_c (fine-tuned, mean of BART/Pegasus/T5, BERTScore) |
|---|---|---|---|
| Utterance | Typographical errors (regex, keyboard-adjacent misspellings; proper nouns protected) | INV | 16.27 % |
| Utterance | Grammatical errors (drop determiners, subject–verb disagreement) | INV | 16.93 % |
| Utterance | Language use (adjective synonyms, inflection, synthetic AAVE dialect) | INV | 17.78 % |
| Dialogue | Repetition (repeat request + paraphrased repeat) | INV | 27.32 % |
| Dialogue | Time delay (wait request / ack / thanks) | INV | 22.19 % |
| Dialogue | Greeting inserted first | INV | **32.89 %** |
| Dialogue | Closing remark inserted last | INV | 16.29 % |
| Dialogue | Split utterance (every 5 words) | INV | 11.63 % |
| Dialogue | Combine consecutive same-speaker utterances | INV | 7.80 % |

— [ACL Anthology 2024.nlp4convai-1.4v2, Tables 2–3](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)

- Bias interpretation: "Models are most susceptible to repetitions and time delays (repetition bias), greetings (lead bias), and split utterances (long bias)." — [ACL Anthology 2024.nlp4convai-1.4v2, Table 3 caption](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- Zero-shot models on TweetSumm, ∆z_c utterance / dialogue:
  - DIAL-BART0: 30.37 / 34.30 %.
  - FLAN-T5: 38.23 / 44.12 %.
  - Llama-2-70B: 47.10 / 54.53 %.
  - Fine-tuned models averaged 17.36 / 16.82 %.

  The authors note they "leave detailed human evaluation of the outputs of this model [Llama-2-70B] for future work". — [ACL Anthology 2024.nlp4convai-1.4v2 §5.4](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- Model size: "robustness issues cannot be mitigated by scaling the model size" (BART-base/large, T5-small/base). — [ACL Anthology 2024.nlp4convai-1.4v2 §5.3](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)
- Training on perturbed data "does not yield consistent performance improvements". — [ACL Anthology 2024.nlp4convai-1.4v2 §6](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf)

#### 4c. Dialogue factual-error context (Wang et al. 2022)
- "35%-50% of generated summaries contain factual errors. The most frequent error types are SubObjE and ParE". SubObjE is attributed to difficulty locating "who and whom in who-did-what-to-whom". — [arXiv 2210.11777v1 §3](https://arxiv.org/abs/2210.11777)

### Inferences
- Gupta's 32.89% greeting effect and 27.32% repetition effect on SAMSum show that "irrelevant-turn" invariance is *not* trivially satisfied, even by fine-tuned models. That makes A2-type relations informative rather than ceiling-bound.
- Their measures use BERTScore without a noise floor, and their models were deterministic (beam search). With a sampled LLM, a same-input re-generation baseline is needed to separate perturbation effects from sampling variance. METAL's "non-determinism" MR (same input repeated, 1 − STS) is the precedent for measuring that floor.
- Jia's 74% figure for BART fine-tuned on SAMSum suggests A1 will also carry signal. Whether instruction-tuned Llama-3.1-8B behaves similarly is untested. Jia only showed a ChatGPT example in a figure.

### Gaps
- No DialogSum-specific source-relation study was found.
- No LLM-era (2025–2026) SAMSum source-perturbation study was found in the searches run.

---

## Q5. Mapping our candidates A1–A3 and B1–B4 to prior relations

### Takeaway
- A1 and A3 are **already defined**: A1 in Jia 2023 and MDPI MR1.2; A3 in Gupta 2024, MDPI MR5.2/6.2, METAL and SummAttacker.
- A2 is defined in its **insertion** form (Gupta 2024). The **deletion** form is defined for summarization only as arbitrary-sentence deletion, without a relevance condition (METAL, LLMorph MR-11).
- B1 is **partly defined**: entity swap with the summary following the edit, in news (Song 2024), and the equivariance check in MDPI. Date/time swaps were deliberately excluded by Song.
- B2, B3 and B4 are **not found for summarization**. Their closest relatives are negation-DIR in NLI/SA/QA/fake news, "remove sentence → output minus removed" and "add sentence → union" in NER, keyword removal in dialogue systems, and code-mutation summaries.

### Cited Findings (mapping table)

| Ours | Closest prior relation(s) | Status | Check used there | Reported validity issue |
|---|---|---|---|---|
| **A1** rename speakers (INV modulo names) | Jia et al. 2023 speaker-name sensitivity (SAMSum) — [arXiv](https://arxiv.org/abs/2305.13833); MDPI MR1.2 name/pronoun replacement — [MDPI](https://www.mdpi.com/2227-7390/10/8/1276); LLMorph MR-13 (cataloged from MDPI) | **Already defined** (dialogue: Jia; string-checked: MDPI) | Jia: map back + ROUGE-2/BERTScore. MDPI: replace-then-exact-match | Grounded in-text names must be skipped; gender consistency; demographic bias of name pools |
| **A2** delete an irrelevant chit-chat turn (INV) | Insertion: Gupta 2024 greetings / closing / time delay / repetition — [ACL](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf). Deletion: METAL `RemoveSentences` = LLMorph MR-11 "Remove sentences → Equivalence" (summarization, no relevance condition) — [arXiv](https://arxiv.org/abs/2511.02108); MR-109 "Remove irrelevant sentences (in context)" for QA only | **Insertion form defined for dialogue; relevance-conditioned deletion not found for summarization** | Gupta: 1 − BERTScore. METAL: USE A-STS ≥ 0.6 | Gupta: 97.5% of perturbations judged meaning-preserving. LLMorph: "changes too much" false positives |
| **A3** paraphrase / typo / register (INV) | Gupta typos, grammar, synonyms, inflection, AAVE dialect; MDPI MR5.2/6.2 synonyms, MR4.2 punctuation; METAL char/word noise; SummAttacker LM synonyms — [ACL](https://aclanthology.org/2024.nlp4convai-1.4v2.pdf), [MDPI](https://www.mdpi.com/2227-7390/10/8/1276), [arXiv](https://arxiv.org/abs/2306.01090) | **Already defined** | Embedding similarity or exact match; SummAttacker uses ROUGE vs. reference | Gupta protects proper nouns from typos; SummAttacker human semantic score 4.1 vs 4.4 (Gigaword) |
| **B1** change a decided fact (Fri→Sat; new appears, old vanishes) | Song et al. 2024 single named-entity swap, summary should follow (news) — [arXiv](https://arxiv.org/abs/2402.15162); MDPI MR2.2/3.2 equivariant replacement `sum(Ts)=Replace(sum(Tf))` (treated as INV of neutral attributes); COVERAGE-TRACE white-box fact swap (earlier note); Khatib "value mutation" in code (58.0% detected by GPT-4 on LBPP) — [arXiv](https://arxiv.org/abs/2602.17838) | **Partly defined** (entity swap in news; not decision facts in dialogue; dates excluded by Song) | Song: QuestEval difference / likelihood. MDPI: string. Khatib: manual | Song: "numerical entities can easily be paraphrased"; Wang 2022: date/number swaps "appear in various formats" |
| **B2** flip outcome (accept→refuse) | Negation-DIR in other tasks: LLMorph MR-48 (fake news), MR-76 (NLI), MR-97/133 (QA), MR-152 (SA) — [arXiv](https://arxiv.org/abs/2511.02108). Summary-side negation negatives (Wang 2022) — [arXiv](https://arxiv.org/abs/2210.11777). METAL MR-10 antonym substitution → Difference lists summarization in its group | **Not found for summarization as a source-side outcome flip** (only generic antonym substitution) | Label change in classification; not applicable to free text | Rule-based negation can be ungrammatical (no paper quantified this for dialogue) |
| **B3** delete the key utterance (fact must disappear) | NER MR-65–67 "Remove sentence … → x1 minus removed output"; DS MR-34 "Remove keywords → Difference" — [arXiv](https://arxiv.org/abs/2511.02108); Khatib statement mutations. **Contrary expectation** in METAL MR-11 (remove sentences → Equivalence, summarization) | **Not found for summarization** (and the existing summarization MR assumes the opposite) | n/a for summarization | LLMorph: transformation may "change too little" |
| **B4** add a new decision line (must appear) | NER MR-61–63 "Add sentence … → Union of individual inputs" — [arXiv](https://arxiv.org/abs/2511.02108). Gupta's insertions are deliberately non-informative (INV), the opposite case | **Not found for summarization** | n/a | Inserted lines can look foreign (earlier note, risk 4) |
| (extra) turn reordering | MDPI MR7.2 sentence shuffle → INV, VR > 60% for all three systems; LLMorph MR-19 | Defined for news (INV) | Exact match | The authors themselves note the semantics "has changed a lot" |

### Inferences
- **Where novelty can still be claimed.** Novelty does not lie in the individual relations; A1, A3 and the insertion form of A2 are established. What remains open:
  - (i) DIR relations for dialogue summaries tied to *decision content*: B1 with dates/days, B2, B3, B4.
  - (ii) Using INV and DIR jointly as a **label-free optimization signal for prompts**. No opened paper does this; all of them test fixed models, and PGO's signal is reference-based.
  - (iii) Explicit handling of degenerate optima, which prior testing work never faced.
- **B3 vs. METAL MR-11.** Our B3 directly contradicts the expectation in METAL's summarization MR-11. A write-up should say that the expectation depends on saliency, and that our relation is conditioned on a task-level rule ("decisions, times, places, who does what") rather than on random sentence deletion.
- **Turn reordering.** For dialogues, turn order carries meaning (question→answer, proposal→acceptance). The MDPI INV assumption is weaker for dialogue than for news, and the >60% VR may partly be false violations. This is our reading; the paper does not test it.

### Gaps
- Not verified: whether any 2025–2026 LLM-based dialogue-summarization evaluation (e.g. "contrast sets" or counterfactual dialogue benchmarks) defines B2–B4-type relations. We found none in five targeted searches, but coverage is not exhaustive.
- CONFIT's "randomly deleting dialogue sentences" (search snippet only) may be a summary-side negative construction rather than a source relation. It was not opened.
