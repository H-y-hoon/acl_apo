# Label-free reward signals for summaries: discrimination/retrieval signals and QA-based signals (prior art for the DISCRIMINATION + QUESTION reward design)

## Scope note
- Collected 2026-12-11 by a research subagent. Every paper listed under "opened" was read as arXiv full text: the PDF was downloaded, text-extracted and keyword-searched on 2026-12-11. I did not read every section of every paper. Details come from the passages I located (method, distractor/question construction, failure-mode passages). Abstract-only items are marked.
- **Full text opened (2026-12-11):** BLANC 2002.09836v2; Shannon Game 2103.10918v2; Wu et al. 2010.01781v1; RISE 2212.08775v2; RLCF 2309.17078v2; Shen et al. 1904.01301v2; GLIMPSE 2406.07359v1; Luo et al. 1803.04376v2; Dai & Lin 1710.02534v1; Liu et al. 1803.08314v3; TrueMatch/BagCurri 2409.03025; Cho et al. 2205.13115v2; InfoSumm 2403.13780v2; Answers Unite/SummaQA 1909.01610v1; QAGS 2004.04228v1; FEQA 2005.03754v1; QuestEval 2103.12693v2; QAFactEval 2112.08542v2; APES 1906.00318v1; QAEval 2010.00490v3; Arumae & Liu 2019 1904.02321v1; Arumae & Liu 2018 1805.10392v2; QUALS 2105.04623v1; Summary Loop 2105.05361v1; ASGARD cloze reward 2005.01159v1; Gunasekara et al. (ACL Anthology PDF 2021.findings-emnlp.47); RLPF 2409.04421v2; MQAG 2301.12307v2; Topic-guided GRPO 2509.09852v1.
- **Venue labels.** "verified" means I opened the ACL Anthology landing page on 2026-12-11 and the title matched. "author-stated" means the arXiv comment field or the PDF header. "unverified" means neither.
- **Searches.** Several web searches looked for an LLM-judge "pick the true source among K nearest-neighbour distractors" reward, and for any APO (prompt-optimization) paper that uses a discrimination or QA-coverage reward. None turned up such a paper. That is a search result, not proof of absence.
- Quotes are copied from the extracted PDF text. Everything else is paraphrase. "Interpretation" marks my own reasoning. `[prior knowledge, not re-fetched]` marks claims I did not re-check.

---

## Topic A. Discriminative / contrastive / retrieval-based signals

### A-table

| Paper (id, version) | Venue | Signal | Use | Gold summary needed? | Distractor / negative source | Reported failure modes |
|---|---|---|---|---|---|---|
| BLANC (2002.09836v2) | Eval4NLP 2020, verified | Gain in masked-token reconstruction of document sentences when the summary is prepended (BLANC-help) or fine-tuned on (BLANC-tune), versus a filler of the same length | eval | No | none (it compares against a filler, not distractors) | An extractive summary helps trivially on the sentences it copied. The authors add an optional "no-copy-pair" guard |
| Shannon Game / Shannon Score (2103.10918v2) | AAAI 2022, author-stated | ID(D,S)=I(D)−I(D\|S) from GPT-2 log-likelihood of the document given the summary, normalised by I(D\|D) | eval | No | Sanity check only: a shuffled summary and "a reference summary for a different document in the dataset" | No hacking analysis found |
| Wu et al. contrastive (2010.01781v1) | EMNLP 2020, verified | BERT doc–summary similarity trained with a ranking loss against perturbed negatives | eval (learned) | Trains on existing summaries, scores reference-free | Perturbations of the summary (aspect-specific negatives), not other documents | – |
| RISE (2212.08775v2) | Findings ACL 2023, verified | T5 dual-encoder dot product (document, summary), trained as summary↔document retrieval | eval (learned) | Training needs gold (doc, summary) pairs. Scoring is reference-free | In-batch negatives; lexical negatives (entity swap, word drop); "model negatives" = nearest summaries mined with a first-round model | – (SAMSum is among its training sets) |
| RLCF (2309.17078v2) | SIGIR 2024, author-stated | Group-wise reciprocal rank of the true document when the generated summary is the query, using a Contriever embedding | **train (PPO)** | No | **Top-similar documents from the same corpus by Contriever embedding**; group size 32 | Not reported. A KL penalty to the initial policy is used. The paper measures distinctiveness with "Rouge-diff" and human preference |
| Shen et al. "Pragmatically Informative Text Generation" (1904.01301v2) | NAACL 2019, verified | RSA listener L(i\|o) over {true input, distractor}; pragmatic decoding | decoding (no training) | No | Previous extracted sentence of the same document | – (+0.2–0.5 ROUGE on CNN/DM) |
| GLIMPSE (2406.07359v1) | unverified | RSA "uniqueness" score in a reference game among reviews of the same paper | extractive selection/eval | No | Other reviews of the same submission | – |
| Luo et al. Discriminability objective (1803.04376v2) | CVPR 2018, author-stated | Hinge contrastive loss of a frozen image–caption retrieval model, used as an RL reward added to CIDEr | **train (RL)** | Retrieval model trained on gold captions; CIDEr part uses references | Other images in the minibatch | Fluency loss at high λ; degenerate caption shown in the paper |
| Dai & Lin, Contrastive Learning for captioning (1710.02534v1) | NIPS 2017, author-stated | Likelihood contrast against a reference model on matched vs mismatched pairs | train | Yes (MLE-style) | Mismatched image–caption pairs | not checked in detail |
| Liu et al. Show, Tell and Discriminate (1803.08314v3) | ECCV 2018, author-stated | Text-to-image self-retrieval reward (VSE++ hardest-negative triplet) via REINFORCE | **train (RL)** | CIDEr on labelled data; self-retrieval alone on unlabelled data | Minibatch plus "moderately hard" negatives mined from unlabelled images (rank 100–1000, not top-100) | Hardest negatives hurt (see details) |
| Cho et al. CLIP reward (2205.13115v2) | Findings NAACL 2022, verified | CLIP-S image–text similarity as RL reward, plus a learned grammar head | **train (RL)** | No reference at reward time | Implicit (CLIP is contrastively trained). The grammar head uses synthetic corrupted negatives | Ungrammatical, repeated-word captions |
| TrueMatch / BagCurri (2409.03025) | TMLR (01/2025), author-stated | Self-retrieval within "bags" of highly similar images; curriculum over bag difficulty | eval + train | Partly (anchored to GT captions) | Nearest-neighbour bags of similar images, then a manual filter | SR fine-tuning lowers faithfulness and can hallucinate |
| InfoSumm (2403.13780v2) | COLM 2024, author-stated (PDF header) | PMI-style critics: MLM reconstruction of the masked document given the summary (saliency), the reverse direction (faithfulness), and a compression ratio | train (expert iteration / filtering) | No | none (reconstruction, not discrimination) | Length trade-off built into the threshold |

### A-details

**BLANC** (Vasilyev, Dharnidharka, Bohannon; arXiv 2002.09836v2; Eval4NLP 2020, verified)
- Fact: BLANC-help is the difference in masked-token unmasking accuracy on document sentences with the summary versus a same-length filler. The filler is used "to avoid any effect of the length of input on the action of the model." Neither variant needs a reference.
- Fact: BLANC-help on a purely extractive summary can pair a summary sentence with its own source copy. The guard: "We may exclude any pairing of exact copy sentences from the calculation of the measure." The authors say they do not use it except in a random-sentences corner case.
- Interpretation: this is a coverage/reconstruction signal, not discrimination. Its known exploit is copying, which the guard only partly addresses.

**Shannon Game / Shannon Score** (Egan, Vasilyev, Bohannon; 2103.10918v2; "To appear at AAAI 2022", author-stated)
- Fact: Information Difference ID(D,S) = I(D) − I(D|S) under GPT-2. The Shannon Score normalises by I(D) − I(D|D). As a sanity check it scores a shuffled reference and "a reference summary for a different document in the dataset". Both score below the true summary on every one of 100 CNN/DM documents.
- Interpretation: the "wrong document's summary" check is the reverse of our DISCRIMINATION game (fixed document, swapped summary). It is only a sanity test, not a ranking among nearest neighbours.

**Wu et al. 2020** (2010.01781v1; EMNLP 2020, verified)
- Fact: a reference-free BERT evaluator trained with a ranking loss on negatives "created by modifying the existing summaries" (linguistic and semantic perturbations). Negatives are corrupted summaries, not other documents.

**RISE** (Uthus & Ni; 2212.08775v2; Findings ACL 2023, verified)
- Fact: it frames evaluation as retrieval. A dual encoder scores (source, summary). Training needs gold pairs. Negatives "can be either in-batch negatives, lexical negatives (via augmenting the original summary), or model negatives (via mining for similar negatives with a trained model)". SAMSum is among the training sets.
- Interpretation: this is the closest published "summary ↔ source retrieval as evaluation" metric. It is a trained encoder, not an LLM judge, and its training uses gold summaries, which our premise forbids.

**RLCF: Reinforcement Learning from Contrastive Feedback** (Dong et al.; 2309.17078v2; SIGIR 2024, author-stated)
- Fact: the motivation is that "off-the-shelf FLAN-T5 generates the same summary for three different documents". For each document, a group of similar documents is formed by Contriever embedding similarity (average pooling). The LLM summarises each document. The reward is a group-wise reciprocal rank (GRR) of the true document under the similarity S(summary, document_j), with λ=10 and |G|=32. It is optimised with PPO plus a KL penalty to the initial model. Evaluation uses Rouge-diff (overlap with tokens unique to the document versus its group), GRR and human preference. Tasks: LCSTS and Gigaword summarisation, plus document expansion and data augmentation for retrieval.
- Not found: any discussion of reward hacking, length growth or faithfulness loss in the passages I searched.
- Interpretation: **this is the closest prior work to our DISCRIMINATION reward.** It is label-free, uses nearest-neighbour distractors from the same corpus, and ranks the true source by summary. The differences: the judge is an embedding model, not an LLM picking from K; it is weight training (PPO), not black-box prompt optimisation; and it covers news and headlines, not dialogue.

**Shen et al. 2019 Pragmatically Informative Text Generation** (1904.01301v2; NAACL 2019, verified)
- Fact: speakers are reranked or decoded so that a listener "can use to correctly identify the original input". For summarisation, "we use the previous extracted sentence ... from the same document as the distractor input". This happens at decoding time and improves ROUGE by 0.2–0.5 on CNN/DM.
- Interpretation: it is the same reference-game idea, applied at inference with a weak in-document distractor.

**GLIMPSE** (2406.07359v1; venue unverified)
- Fact: casts review summarisation as a reference game. RSA "uniqueness" scores pick sentences that distinguish one review from the others of the same paper. Human evaluation finds the summaries "more discriminative".

**Luo et al. 2018 Discriminability objective** (1803.04376v2; CVPR 2018, author-stated)
- Fact: the reward comes from a frozen retrieval model's contrastive hinge loss, computed over the minibatch, and is combined with CIDEr through a weight λ. "For small λ, the solutions seemed stuck in a local minimum; but increasing λ would abruptly make output less fluent." Higher λ gives more distinct and slightly longer captions. A shown output at λ=10: "a sunset of a sunset with a sunset in the sunset". Discriminability was evaluated on 300 randomly selected validation image pairs, plus human AMT judgements.
- Interpretation: discrimination reward alone degrades fluency and pushes keyword repetition. It needs a quality anchor (CIDEr there; a judge or NLI in our case).

**Liu et al. 2018 Show, Tell and Discriminate** (1803.08314v3; ECCV 2018, author-stated)
- Fact: the self-retrieval reward uses VSE++ with hardest negatives in the minibatch. Unlabelled distractor images are mined as "moderately hard" negatives. "choosing the hardest negatives may impede training. This is because images and captions do not always follow strictly one-to-one mapping." In the ablation, the rank-100–1000 index range beat both top-100 and no hard mining.
- Interpretation: this is the most direct evidence for our distractor choice. Taking the true top-K nearest neighbours risks near-duplicates and false negatives (SAMSum has many near-identical chit-chat dialogues). Sample from a band of neighbours, not just the top ones.

**Cho et al. 2022 Fine-grained Image Captioning with CLIP Reward** (2205.13115v2; Findings NAACL 2022, verified)
- Fact: "the captioning model trained with the CLIP-S reward often generates grammatically incorrect captions (e.g., repeated words". The fix is a grammar head trained on synthetic corrupted captions. The final reward is R = CLIP-S·λ + g(c), with λ=2.

**TrueMatch / BagCurri** (2409.03025; TMLR 01/2025, author-stated)
- Fact: "we find that SR fine-tuning has a tendency to reduce caption faithfulness and even hallucinate." Bags of similar images come from nearest-neighbour search, followed by a manual filter (bag size 3: 680 reduced to 254). The paper contrasts this with "random distractors (Dessì et al., 2023)". Dessì et al. was not opened.
- Interpretation: discrimination rewards can be gamed by inventing distinguishing details. That is the reason our design needs a faithfulness gate.

**InfoSumm** (Jung et al.; 2403.13780v2; COLM 2024, author-stated in PDF header)
- Fact: the saliency critic measures how well a masked LM recovers the masked document given the summary, normalised by recovery without the summary. The threshold includes the compression ratio because "a longer summary should better preserve the information of the document". The faithfulness critic is the reverse direction. Brevity is a compression-ratio threshold. The critics filter pairs for expert iteration and distillation.

---

## Topic B. QA-based reference-free signals

### B-table

| Paper (id) | Venue | Direction | Question source | Answered on | Gold summary needed? | Use | Notes / failure modes |
|---|---|---|---|---|---|---|---|
| APES (1906.00318v1) | NAACL 2019, verified | recall | Cloze questions on entities of the **reference** summary (CNN/DM) | candidate summary | **Yes** | eval + a model that maximises APES | – |
| SummaQA / "Answers Unite!" (1909.01610v1) | EMNLP-IJCNLP 2019, verified | recall | Masked named entities. Supervised: from the reference. Unsupervised: "generated from the source article text" | summary | No (unsup variant) | **eval + RL reward** | The metric mixture was fit on human ratings |
| QAGS (2004.04228v1) | ACL 2020, verified | precision (factual consistency) | **summary** | summary and source; compare answers | No | eval | Extractive QA assumes facts are spans |
| FEQA (2005.03754v1) | ACL 2020, verified | precision (faithfulness) | **summary** | source | No | eval | Reports an abstractiveness vs faithfulness trade-off |
| QuestEval (2103.12693v2) | EMNLP 2021, verified | precision + recall | summary (precision) and **source** (recall) | the other text | No at scoring. **The weighter is trained using human summaries** | eval | Recall uses answerability, which "does not take into account possible model hallucinations" |
| QAFactEval (2112.08542v2) | NAACL 2022, verified | precision | summary | source | No | eval | QG choice and answerability classification are "critical to performance" |
| QAEval (2010.00490v3) | TACL (pre-MIT-Press version), author-stated | recall vs reference | **reference** summary | candidate | **Yes** | eval | QA and answer verification are the bottlenecks |
| MQAG (2301.12307v2) | IJCNLP-AACL 2023, verified | consistency (distributional) | Multiple-choice questions from the summary (MQAG-Sum) or the **source** (MQAG-Src) | both; compares answer distributions | No | eval | Answerability filter via the entropy of the option distribution |
| Arumae & Liu 2018 (1805.10392v2) | ACL SRW 2018, verified | recall | Cloze questions from **human abstracts** | extractive summary | **Yes** | **RL reward** | – |
| Arumae & Liu 2019 (1904.02321v1) | NAACL 2019, verified | recall | Questions from **human abstracts** | summary | **Yes** | **RL reward** | – |
| ASGARD cloze reward (2005.01159v1) | ACL 2020, verified | recall | Multiple-choice cloze questions from the **human summary** | summary | **Yes** | **RL reward** | – |
| QUALS / CONSEQ (2105.04623v1) | ACL 2021, verified | precision | Q-A pairs generated from the **summary** (QAGen) | log-likelihood on the document vs the summary | No for the metric; MLE training uses gold | contrastive training | – |
| Gunasekara et al. (Findings EMNLP 2021) | verified | precision + recall | Generated summary (precision); **ground-truth summary** (recall) | the other | **Yes** | **RL reward** | – |
| Summary Loop (2105.05361v1) | ACL 2020, verified | recall (cloze coverage) | tf-idf keywords masked in the **source** | coverage model fills in the masks using the summary | **No** | **RL (unsupervised)** | **Pathologies + guard rails** (see details) |
| RLPF (2409.04421v2) | AAAI 2025, author-stated | downstream utility | Closed-ended prediction questions about future user activity | summary only (LLM picks among options) | No gold summaries (uses future-activity labels) | **RL reward** | Length reward and KL added "to mitigate reward hacking" |
| Topic-guided GRPO (2509.09852v1) | Findings EMNLP 2025, verified | coverage + precision (topic-F1) | LLM-extracted topics from the **source** | semantic match with the summary | No | **RL (GRPO)** | Summaries grew to "up to five times the target length" before a length reward was added |

### B-details

**SummaQA / "Answers Unite!"** (Scialom et al.; 1909.01610v1; EMNLP-IJCNLP 2019, verified)
- Fact: the supervised variant masks named entities of the reference summary. The unsupervised variant extends this "at the document level (i.e., questions and answers are generated from the source article text rather than from the reference summary)". Scores: QA F1 and QA confidence. The RL reward is a linear combination of metrics whose weights were fit to human readability and relevance ratings ("learned" version), or uses equal weights. It is mixed with MLE (ML+RL, γ=0.9984). Human evaluation reports gains in relevance, especially in the in-domain unsupervised setup.
- Interpretation: this is the earliest QA-from-source reward used for RL in summarisation. It uses entity cloze questions, not free-form LLM questions, and its "learned" mixture used human ratings.

**QuestEval** (Scialom et al.; 2103.12693v2; EMNLP 2021, verified)
- Fact: precision uses questions from the summary, answered on both texts and compared with F1. Recall uses questions from the source and the summary's answerability (1 − QA(ε|S,q)). The authors note that answerability recall "does not take into account possible model hallucinations". The query weighter labels a source question important "if the corresponding human summary contains the answer". The weighter is therefore trained with human summaries, although scoring needs none.
- Interpretation: our QUESTION signal (fraction of source-derived questions answerable from the summary alone) is essentially **QuestEval-recall without the weighter**, with an LLM in place of the T5 QG/QA. The hallucination blind spot the authors flag is exactly why our faithfulness gate is needed.

**QAGS / FEQA / QAFactEval / MQAG** (all eval, precision/consistency direction)
- Fact: QAGS generates questions "based on the summary" and answers them on source and summary. FEQA does the same and finds "outputs with less word overlap with the source document are more likely to be unfaithful". QAFactEval shows that QG and answerability components dominate quality and adds an "IsAnsweredSumm" question filter. MQAG uses multiple-choice questions and compares answer distributions, with an answerability filter. MQAG-Src (questions from the source) is the recall-like variant.
- Interpretation: these are mainly candidates for the faithfulness side, alongside NLI/MiniCheck. They are not substitutes for the coverage reward.

**APES / QAEval / Arumae & Liu / ASGARD / Gunasekara**
- Fact: all of them derive questions from human reference summaries or abstracts. APES: "questions about entities that appear in the reference summary". Arumae & Liu: QA pairs "can be conveniently obtained from human abstracts". ASGARD: cloze questions from entities that "co-occur in a human summary sentence". Gunasekara et al.: recall questions "from the ground truth summaries".
- Interpretation: QA rewards for RL are old (2018–2021), but most use reference-derived questions. The label-free variants are SummaQA-unsup, Summary Loop, Topic-GRPO and RLPF (which uses task labels).

**Summary Loop** (Laban et al.; 2105.05361v1; ACL 2020, verified)
- Fact: this is unsupervised RL. The top-k tf-idf keywords of the source are masked. A BERT coverage model fills them in using the summary. The reward is a weighted sum of coverage and fluency (α=5, β=1) under a fixed length budget. "During training, the Summarizer model learns pathological summarization strategies." The guard rails (penalty δ=2 each) are: no repeated 3-gram ("No-repetition"), no missing END token ("Finish-your-sentence"), and "No-frame-filling". The last is triggered when any word occupies the same position in more than 50% of the last 100 summaries. It targets a "one size fits all" template whose slots are filled with keywords and which "often produces inaccurate information to fit the entities to the pattern". Manual error analysis on CNN/DM found 24% of Summary Loop summaries inaccurate, versus 11% for Pointer-Generator+Coverage and 31% for Bottom-Up.
- Interpretation: this is the best documented case of hacking a source-derived coverage reward. Its frame-filling pattern is the coverage analogue of the keyword-stuffed captions in discriminative captioning.

**RLPF** (Wu et al.; 2409.04421v2; AAAI 2025, author-stated)
- Fact: the reward is the accuracy of an LLM that answers closed-ended downstream prediction questions from the summary alone (multiple choice including the ground truth). A length reward r_len = min[C, β(L − l)] sets the target length to the average zero-shot summary length. A KL term is added "to preserve the LLM's original summarization capability and mitigate reward hacking". "Generally, longer summaries led to improved task performance but decreased" the AutoEval score.
- Interpretation: this is a "summary-only answering" reward. It shows the length–utility trade-off directly, and it anchors the target length to zero-shot outputs rather than to gold.

**Topic-guided GRPO** (2509.09852v1; Findings EMNLP 2025, verified)
- Fact: the reward is topic-F1 (coverage + precision) between LLM-extracted source topics and the summary, with GRPO and a 0.5B policy. Without token-level length control, summaries became "excessively long (up to five times the target length observed in initial trials)". L_exp is computed "on a small validation set". I did not check whether that uses reference lengths.

---

## Closest prior work to our design (ranked)
1. **RLCF** (arXiv 2309.17078v2, SIGIR 2024 author-stated). Label-free; nearest-neighbour distractors from the same corpus; reward = rank of the true source given the summary. Differences: embedding judge, PPO weight training, news/headlines.
2. **QuestEval recall / SummaQA-unsup** (2103.12693v2, EMNLP 2021; 1909.01610v1, EMNLP 2019; both verified). Questions generated from the source, scored by answerability from the summary. SummaQA was already used as an RL reward. Differences: entity/T5 QG, not LLM free-form; QuestEval's weighter uses human summaries.
3. **Summary Loop** (2105.05361v1, ACL 2020, verified). Fully unsupervised source-cloze coverage + fluency + fixed length, used as RL. It documents the hacks and guards.
4. **Liu et al. 2018 / Luo et al. 2018 / Cho et al. 2022 / TrueMatch 2409.03025** (captioning). Self-retrieval rewards; distractor-hardness evidence; fluency, repetition and hallucination failure modes.
5. **RISE** (2212.08775v2, Findings ACL 2023, verified). Retrieval-framed reference-free evaluation, evaluated on SAMSum among others; trained on gold pairs.
6. **RLPF** (2409.04421v2) and **Topic-guided GRPO** (2509.09852v1). Recent LLM RL with summary-only answering or coverage rewards plus explicit length control.
7. **Shen et al. 2019 / GLIMPSE**. Reference-game (RSA) framing for summaries at decoding or selection time.

## Already done vs open
**Already done (fact, per the papers above):**
- Summary→source retrieval/discrimination as an evaluation metric (RISE, trained) and as an RL reward with nearest-neighbour distractors (RLCF, embedding-based).
- Source-derived QA/cloze coverage as an evaluation metric (SummaQA-unsup, QuestEval-recall, MQAG-Src) and as an RL reward (SummaQA in "Answers Unite", Summary Loop, Topic-GRPO). Reference-derived QA rewards are also common.
- The failure modes of both families are documented in weight-training settings: fluency loss and repetition (Luo; Cho), hallucinated distinguishing details (TrueMatch), template/frame-filling and inaccuracy (Summary Loop), length blow-up (Topic-GRPO; RLPF trade-off; InfoSumm's length-aware threshold).

**Not found in my searches (open, with search caveats):**
- An **LLM judge** doing K-way source identification (summary + K dialogues) as the reward.
- Either signal used as the objective of **black-box prompt optimisation** (APO) rather than weight training.
- Either signal on **dialogue** summarisation (SAMSum) as an optimisation reward. RISE only evaluates on SAMSum.
- The **combination** of discrimination + source-QA coverage + NLI/MiniCheck gate + length penalty, with a check of whether label-free optimisation matches a gold-ROUGE-optimised baseline.
- Interpretation: the novelty claim should be framed as "LLM-judge discrimination + LLM-QA coverage as label-free APO objectives for dialogue summarisation". The underlying reward ideas themselves are not new.

## Design recommendations (interpretation, grounded in the facts above)
1. **Distractor choice.** Use nearest neighbours from the same split by embedding (as RLCF does), but **not only the top-1..K-1**. Following Liu et al. 2018 (moderately hard beat hardest), sample from a rank band such as 5–50, or mix one hard neighbour with others drawn from that band. Deduplicate near-identical dialogues (cosine threshold, or same-template check) to avoid false negatives. Report accuracy at several K or difficulty levels (the TrueMatch bag-size idea), not one K.
2. **Discrimination judge hygiene.** Randomise candidate order, and score with the judge's probability of the true source (or reciprocal rank as in RLCF) rather than 0/1 to reduce variance. Hide speaker names or replace them with placeholders in the candidates. Otherwise a summary that just lists names (SAMSum names are highly distinctive) wins the game. This is the dialogue analogue of keyword stuffing (Luo; Summary Loop frame-filling). Consider an embedding retriever (RLCF-style) as a cheap second judge and check agreement.
3. **QUESTION signal.** Generate questions from the dialogue only, then filter: drop questions the dialogue itself cannot answer (QAFactEval/MQAG answerability filters) and drop questions answerable without any summary (a no-summary baseline, analogous to BLANC's filler and InfoSumm's normalisation). Score answers against the dialogue-derived answer, not only answerability. QuestEval notes that answerability recall ignores hallucination. A weighter for "important" questions cannot be trained without gold summaries, so use uniform weights or LLM-rated importance and state that choice.
4. **Length.** Both signals reward longer summaries (InfoSumm, RLPF, Topic-GRPO). Use the λ·word-count penalty, or a target-band penalty anchored on zero-shot output length as RLPF does (not gold length). Report reward against length curves.
5. **Copy and extractive guard.** Copying dialogue turns trivially helps both games (BLANC's copy issue). Add an n-gram-copy or novel-n-gram check, or an extractive-fragment density cap.
6. **Faithfulness gate.** It is essential, because discrimination rewards hallucinated distinguishing details (TrueMatch) and coverage rewards inaccurate frame-filling (Summary Loop: 24% inaccurate). Gate rather than add, so a fluent but unfaithful summary cannot buy reward back.
7. **Fluency anchor.** Keep a light fluency/readability check (judge rubric or LM perplexity), following Luo (CIDEr anchor) and Cho (grammar head). Discrimination-only optimisation degraded fluency in every captioning paper above.
8. **Monitoring for prompt-level hacks.** Prompts can encode a template that games the reward directly (for example, "list every name, number and date"). Port Summary Loop's frame-filling detector (position-wise word frequency across recent outputs) to flag templated summaries.

## Could not verify / gaps
- Venues for Shannon Game (AAAI 2022), Luo (CVPR 2018), Dai & Lin (NIPS 2017), Liu (ECCV 2018), InfoSumm (COLM 2024), TrueMatch (TMLR), RLCF (SIGIR 2024) and RLPF (AAAI 2025) are author-stated only. GLIMPSE's venue is unverified. The QAEval TACL venue is author-stated.
- Dessì et al. 2023 (discriminative captioning with random distractors) and Vedantam et al. 2017 were only seen as citations, not opened.
- I did not confirm whether RLCF or any other paper here reports reward hacking in sections I did not search. For RLCF, "not reported" means not found by keyword search.
- 2025–2026 LLM-judge-based work could exist under other terms ("informativeness reward", "reference game", "self-retrieval for text"). These searches found none, but coverage is not exhaustive.
