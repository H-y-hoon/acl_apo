# Consensus (cross-output agreement) as a judge-free, reference-free prompt-selection signal: literature check

## Scope note
- Collected 2026-12-06. This follows the failed information-gain diagnostic (§10.33) and the failed quiz-score diagnostic (§10.34) in jiyul-poc-repro `구현 명세.md`.
- Request: the main session asked whether "score a summary by its average overlap with other prompts' summaries" has prior work. It also asked whether the idea contributes to gap G1 or is only a baseline.
- Sources:
  - A subagent downloaded the originals into `scratchpad/lit_dl/` (session scratchpad, not kept) and grepped the pdftotext output. Its notes are kept verbatim as the Appendix.
  - I re-grepped the Heineman et al. 2024 passage myself (arXiv 2407.15343 text, 2026-12-06).
- Venue labels: "verified" means the ACL Anthology page was fetched on 2026-12-06. Most arXiv-only papers carry no venue.
- Items not opened:
  - TAC AESOP papers.
  - Kobayashi 2018, known only through Bertsch et al.
  - The Wightman 2023 prompt-agreement paper (snippet only: multiple-choice QA).
  - Kamigaito arXiv 2410.15021.
  - Jinnai's diverse-MBR paper.
  - arXiv 2610.13303.
  - The ConSUM Anthology landing page (the PDF was fetched from the Anthology).
- The Model-based MBR venue (ICML 2024) is `[prior knowledge, not re-fetched]`.

## 1. Findings
- **Instruction or prompt selection by cross-prompt output agreement already exists.** The nearest match is Heineman, Dou, Xu, "Improving MBR Decoding with Multi-Prompt", EMNLP 2024 main (verified; arXiv 2407.15343v2). It estimates each prompt's probability as follows. Verbatim, checked by me: "the proportion of times that prompt generates the highest scoring output on a separate training set". The training set is an unlabeled held-out split.
  - Per the subagent, an appendix uses the single prompt with the highest usage as a baseline.
  - Tasks are simplification, MT and code. Similarity is LENS, COMET or execution. There is no summarization, no ROUGE and no length analysis.
- **Summarization, per input.**
  - GPS (arXiv 2511.21714v1; venue unverified) selects outputs per input by MBR with averaged ROUGE on SAMSum: R-1 rises from 38.00 to 40.03. Prompts are per input, not one fixed instruction.
  - Bertsch et al. 2023 (verified): ROUGE-1 MBR beat beam search on CNN/DM, and outputs came out near reference length.
- **Evaluation by system consensus.** Louis & Nenkova 2013, Computational Linguistics (verified), use the pooled word distribution of all systems' summaries as a pseudo-model.
  - System-level correlation with pyramid scores is 0.93. Per input the method is weaker (pairwise accuracy 65.2 vs 70.5).
  - Length was capped at 100 words, so it was never tested.
  - Pool makeup matters: in their pseudo-reference experiments, adding the worst systems hurt.
- **Classification and demonstrations.**
  - Zero-Label Prompt Selection (Liao et al. 2022; arXiv, venue unverified): agreement with an ensemble pseudo-label, classification only. Its margin shrinks as bad prompts are mixed into the pool.
  - Sorensen et al. ACL 2022 (verified): mutual information, not agreement. They say summarization and translation do not fit their setup.
  - USP (Wan et al.) is EMNLP 2023 main, not Findings as the request said (verified).
    - It uses pairwise ROUGE among 6 samples of one prompt to choose pseudo-demonstrations for XSum and WikiLingua, not instructions.
    - It reports high-agreement outputs that were "confident text completions instead of actually completing the instructed tasks (e.g., summarization)" (verbatim, checked by the subagent). These are removed with an IQR outlier filter.
- **LLM-judged consistency** (not judge-free):
  - Universal Self-Consistency. Its ablation found that asking for the "most detailed" summary beat "most consistent" by about 2 ROUGE-1.
  - SPO uses an LLM pairwise judge.
- **Length.**
  - Müller & Sennrich ACL 2021 (MT): consensus selection inherits its metric's length bias. Precision-like metrics give short outputs and recall-like metrics give long outputs; even harmonic-mean metrics stayed "shorter than references on average".
  - Jain et al. 2023 leave n-gram overlap unnormalized, which favours longer outputs.
  - ConSUM (Findings ACL 2026) says metric bias in summarization "remains largely unexplored".
  - Nothing measures consensus behaviour among summaries of very different lengths, such as our P3 vs P1 contrast.

## 2. Verdict for G1 (interpretation)
- The consensus candidate is **not a G1 contribution**.
  - Heineman et al. 2024 already select prompts by unlabeled cross-prompt agreement.
  - Louis & Nenkova 2013 already use other systems' summaries as pseudo-references.
- What remains is narrow: summarization, ROUGE as the similarity, one fixed instruction, and pre-registered length and pool controls.
- Its value is as a **baseline**: any future label-free score should beat simple consensus.

## 3. Design consequences (interpretation)
- **Length baselines.** Add a "closeness to the pool's median length" baseline (L-mid) next to L−/L+. F1-based consensus is expected to reward central length.
- **Pool composition.** O1–O3 come from one OPRO run and are near-duplicates. Add a family-collapsed pool check (Q-D) and random sub-pools.
- **Fake summaries stay out of the pool.** This follows the Louis & Nenkova pool-quality finding.
- **Loop use.**
  - A pool made only of loop candidates would let the incumbent's family select itself. Use a fixed anchor pool.
  - Consensus has a majority ceiling: it finds the most typical output, not necessarily the best.

---

# Appendix — subagent notes (2026-12-06, kept verbatim)


Scope note
- Collected 2026-12-06. All checks dated 2026-12-06.
- Method: PDFs downloaded with curl into `scratchpad/lit_dl/`, converted with pdftotext, grepped. Quotes marked "verbatim, checked" were grepped from that text. Some quotes contain pdftotext line-break artifacts (e.g. "selfconsistency"); these are kept as extracted.
- Venue: "verified" means the ACL Anthology page title was fetched on 2026-12-06 (curl of aclanthology.org/<id>/). "author-stated" means the arXiv comments field. Otherwise "unverified".
- Not read in full; targeted grep of method, tasks, length, and limitations passages.

---

## 1. Zero-Label Prompt Selection (ZPS)
- Liao, Zheng, Yang. arXiv 2211.04668v1 (2022). Venue: unverified (no arXiv comment, no Anthology page found).
- Signal: agreement of each prompt's predictions with an ensemble pseudo-label. "We ensemble all available prompts to obtain a pseudo label for each sample. ... we obtain a “pseudo accuracy” by calculating the agreement between model predictions and pseudo labels" (verbatim, checked). Similarity = exact match (facc, "proportion of identical predictions").
- Selects: one prompt (template) out of human-written candidates. Prompt filtering removes low performers before ensembling.
- Tasks: classification/multiple choice only: NLI (RTE, CB, ANLI), coreference (WSC, Winogrande), sentence completion (COPA, StoryCloze, Hellaswag), WSD (WiC). No generation.
- Pool composition: Sec. 4.3.3 replaces 10–80% of candidates with adversarial low-performing prompts; ZPS still beats the candidate mean, but the margin shrinks (62.20 vs 59.95 at 0.1; 51.45 vs 50.93 at 0.8).
- Length: N/A (classification).

## 2. Sorensen et al. 2022, "An Information-theoretic Approach to Prompt Engineering Without Ground Truth Labels"
- ACL 2022 long (2022.acl-long.60, verified). arXiv 2203.11364v1 read.
- Signal: mutual information between input and output distribution of a template. This is not cross-prompt agreement.
- Selects: template. Tasks: 8 datasets cast as "One-token Response". The paper says summarization and MT do not fit: "Many NLP tasks fit within this framework, although a few do not (e.g., machine translation and summarization)." (verbatim, checked). It calls SQuAD, LAMBADA and ROCStories "open-ended", but they are scored through the first token.
- Length: N/A.

## 3. MBR (consensus over sampled outputs)
### 3a. Bertsch, Xie, Neubig, Gormley, "It's MBR All the Way Down" (2023)
- Venue: Big Picture Workshop 2023 (2023.bigpicture-1.9, verified). arXiv 2310.01387v1 read.
- Shows self-consistency, range voting and output ensembling are MBR. Also shows that Post-Ensemble (Kobayashi 2018, summarization) is MBR over the outputs of multiple models with embedding similarity: "computing pairwise sentence embedding similarity between all pairs of outputs, and yielding the output with greatest average similarity" (verbatim, checked).
- Summarization: CNN/DM; MBR with ROUGE-1 beats beam search.
- Length: "MBR also inherits the weaknesses and biases of the gain metric used. MBR has been shown to suffer from length and token frequency biases brought on by the metric, i.e. MBR with BLEU prefers shorter sentences" (verbatim, checked). Also: "MBR without length correction generates outputs relatively close in length to the references, more so than length-normalized beam search. This suggests that MBR may be to some extent immune from length biases, when they are not introduced by the MBR metric" (verbatim, checked). Length-corrected MBR underperformed vanilla MBR.
### 3b. Müller & Sennrich 2021, "Understanding the Properties of MBR Decoding in NMT"
- ACL 2021 (2021.acl-long.22, verified). arXiv 2105.08504v1.
- Length (key evidence): sentence-BLEU utility gives translations that are too short. chrF-2 and METEOR (recall-heavy) overestimate length. chrF-0.5 gives the shortest. A symmetrized (harmonic-mean) utility is still short: "even symmetric utility functions lead to translations that are shorter than references on average. Based on these observations we conclude that MBR inherits length biases associated with its utility function." (verbatim, checked). Task: MT, not summarization.
### 3c. Freitag et al., "High Quality Rather than High Model Probability: MBR with Neural Metrics"
- TACL 2022 (2022.tacl-1.47, verified). arXiv 2111.09388v3. MT only. MBR with BLEURT improves human ratings, and its outputs "are less favored by surface metrics like BLEU" (abstract). No length analysis found by grep.
### 3d. Suzgun, Melas-Kyriazi, Jurafsky, "Follow the Wisdom of the Crowd" (crowd sampling)
- Findings ACL 2023 (2023.findings-acl.262, verified). arXiv 2211.07634v1.
- MBR over temperature samples from one few-shot prompt (Codex). Utility is BLEURT or BERTScore, with others surveyed in the appendix. Tasks include summarization (XSum, CNN, DailyMail), data-to-text, MT, style transfer and captioning. Reports 3–7 ROUGE/BLEU gains. Grep found no analysis of output length. Also frames Prompt-and-Rerank (style transfer) as MBR.
### 3e. Jinnai et al.
- Model-Based MBR (arXiv 2311.05263v2; venue unverified, [prior knowledge, not re-fetched]: ICML 2024). Uses model probability as the evidence weight, which makes it "directly subject to the length bias". They add length normalization. Cites Bertsch for vanilla MBR being close to reference length.
- Hyperparameter-Free MBR (AMBR). Findings ACL 2024 (2024.findings-acl.505, verified). Uses SAMSum and XSum for speed experiments. No length analysis found.
### 3f. ConSUM: Soetedjo et al., "Enhancing Factuality through Consensus and Consistency in Summarization Using MBR Decoding"
- Findings ACL 2026 (aclanthology.org/2026.findings-acl.2071.pdf fetched. The PDF is on the Anthology, but I did not open the landing page, so treat the venue as near-verified).
- Reranks candidate summaries by source consistency plus MBR consensus. Says metric bias "has been extensively researched in NMT ... its impact within the summarization task remains largely unexplored" (verbatim, checked). Finds that its NLI utility (MENLI) "shows a slight positive correlation with the summary length" (verbatim, checked; candidate-length correlation 0.32 in their Fig. 4 matrix).

## 4. Universal Self-Consistency (USC)
- Chen et al., arXiv 2311.17311v1 (2023). Venue unverified (no comment).
- "USC simply calls the LLM to select the most consistent response among them" (verbatim, checked). This uses an LLM judge, not a lexical score. Tasks include long-context summarization (GovReport, SummScreen). It selects a per-input output from samples, not a prompt.
- Length-related: the ablation shows that asking the LLM to "choose the most detailed response (rather than the most consistent one) results in gains of about 2 ROUGE-1 and ROUGE-Lsum points" (verbatim, checked). Plain consistency may under-select detail. The related-work section notes that candidates "can also come from different prompt variants" (Zhou 2022; Wightman 2023; Yue 2023) and cites Jain 2023's n-gram consistency.

## 5. Reference-free summary evaluation with system consensus as pseudo-references
### 5a. Louis & Nenkova 2013, "Automatically Assessing Machine Summary Content Without a Gold Standard"
- Computational Linguistics 39(2) (J13-2002, verified).
- Consensus (Sec. 6): pool all systems' summaries for an input into one word distribution. Score each summary by JS divergence to the pool. No human summaries are used.
- Result (TAC'09, 53 systems, 44 inputs): macro correlation with pyramid 0.93, comparable to ROUGE-SU4 with 4 human models (0.92). Micro (per-input) pairwise accuracy is lower: 65.2 vs 70.5 (pyramid). Abstract: "This method of comparison with the consensus of systems produces impressively accurate rankings of system summaries, achieving correlation with human rankings above 0.9." (verbatim, checked).
- Length: the setting is fixed-length by design: "The maximum length for summaries is 100 words." (verbatim, checked). So length bias is not tested.
- Pool composition (Sec. 5, pseudo-references with one human model): using only the best systems works best. Adding the worst systems hurts: "when a candidate summary is similar to a worst system summary, it may either be a worse summary or it may be a good summary with different content" (verbatim, checked). Discussion: the consensus measures are "only indicative of summary content quality" (verbatim, checked).
### 5b. SUPERT (Gao, Zhao, Eger)
- ACL 2020 (2020.acl-main.124, verified). arXiv 2005.03724v1. Its pseudo-reference is salient source sentences, not other systems' outputs. Multi-document. So it is not consensus-based. Cites Louis & Nenkova.
- TAC AESOP: not opened.

## 6. Prompt/instruction selection for generation via output agreement
### 6a. COSP (Wan et al., "Better Zero-Shot Reasoning with Self-Adaptive Prompting")
- Findings ACL 2023 (2023.findings-acl.216, verified). arXiv 2305.14106v1. Reasoning tasks. Uses answer entropy/majority over samples plus diversity and repetition criteria. Selects pseudo-demonstrations, not instructions.
### 6b. USP (Wan et al., "Universal Self-Adaptive Prompting")
- EMNLP 2023 Main (2023.emnlp-main.461, verified; arXiv comment also says "EMNLP 2023 (Main)"). Not Findings as assumed in the brief. arXiv 2305.14926v2.
- For long-form generation (LFG, incl. XSum and WikiLingua summarization), the confidence of an unlabeled query is the average pairwise ROUGE among m=6 samples from the same prompt: "we compute the average pairwise ROUGE score between all pairs of the m responses" (verbatim, checked). Pairwise BLEU or embedding cosine are named as alternatives.
- Selects which queries become pseudo-demonstrations (the response is then regenerated greedily). It does not select or optimize the instruction. The agreement is within a prompt (self-consistency), not across prompts.
- Degenerate-consensus failure noted: "LLMs sometimes generate extremely confident text completions instead of actually completing the instructed tasks (e.g., summarization); selecting these outputs as pseudodemos ... can significantly degrade performance. Given that these outputs often feature an abnormally high FLFG score, we apply a simple but canonical outlier filtering technique to remove queries with score > upper quartile + 1.5×interquartile range (IQR)" (verbatim, checked). There is no explicit length analysis.
### 6c. Heineman, Dou, Xu, "Improving MBR Decoding with Multi-Prompt" — closest prior art for cross-prompt consensus
- EMNLP 2024 main (2024.emnlp-main.1255, verified). arXiv 2407.15343v2.
- Generates candidates from a bank of prompts and runs MBR across all prompts' outputs. Utility: LENS (simplification), COMET (MT), MBR-Exec (code). These are trained metrics, not LLM judges, with other hypotheses used as pseudo-references. Cross-metric checks also cover BLEU, BERTScore and reference-free QE metrics.
- Prompt weighting by consensus: "we first calculate the probability of each prompt p(ρ) as the proportion of times that prompt generates the highest scoring output on a separate training set" (verbatim, checked). The train set is "small unlabeled" and is a held-out 20% split. In App. C they also choose a single prompt as "the highest usage p(ρ) on the held-out dataset" (verbatim, checked). This amounts to selecting a prompt by how often its output wins cross-prompt MBR.
- Tasks: text simplification, MT, code. No summarization. No length analysis found by grep. Also notes MBR overfitting to the utility metric (Sec. 5.4).
### 6d. GPS: Batorski & Swoboda, "General Per-Sample Prompter"
- arXiv 2511.21714v1 (2025). Venue unverified.
- An RL-trained prompt generator (trained on math, logic and code) writes N per-input prompts. Each prompt's output is scored and the best is chosen by MBR with "a reference-free consensus utility u(y, y′) = 1/3 (ROUGE-1 + ROUGE-2 + ROUGE-L)" (verbatim, checked; fraction typeset). Evaluated on SAMSum.
- Selects a per-input output, and so implicitly a per-input prompt. It does not select one fixed instruction. Ablation: SR-0.1 with MBR scores 40.03/14.36/35.91 vs no-MBR 38.00/12.97/33.66 (R-1/2/L). No length analysis found.
### 6e. Others
- SPO (Xiang et al., arXiv 2502.06855v3): uses an LLM judge. "SPO selects superior prompts through pairwise output comparisons evaluated by an LLM evaluator" (verbatim, checked). Not judge-free.
- Wightman, DeLucia, Dredze, "Strength in Numbers: Estimating Confidence of LLMs by Prompt Agreement". TrustNLP 2023 (2023.trustnlp-1.28, verified). Agreement across prompts for confidence on multiple-choice QA (from search snippet; PDF not opened).
- Jain et al., "Lightweight reranking for language model generations" (arXiv 2307.06857v3; venue unverified). Uses n-gram consistency (UCS/WUCS) among samples, including XSum summarization. Explicit length-related design: "we don't normalize the inner product by the norm of the vectors. This is a deliberate design choice that encourages more diverse sequences" (verbatim, checked). An unnormalized overlap rewards outputs with more distinct tokens, i.e. longer ones.
- K2P (arXiv 2609.38898v1): label-free prompt distillation with teacher agreement. Reasoning tasks. Only the abstract was read; it warns that "agreement with the teacher can reward shared mistakes" (verbatim, checked).

## 7. Consensus and blandness/length
- TTRL (Zuo et al., arXiv 2504.16084v3): majority-vote reward on unlabeled math. Exact-answer voting only; no free-form use found by grep.
- Direct evidence on length is in MBR for MT: the utility's precision/recall balance sets the length bias (Müller & Sennrich). Bertsch adds that MBR is roughly length-neutral when the metric is neutral (CNN/DM). ConSUM finds that an NLI utility mildly favors longer summaries. USP observes that high-agreement outliers can be degenerate non-summaries. USC finds that "most detailed" beats "most consistent" for summarization. I found no paper that measures "consensus → generic/bland summaries" on SAMSum.
- Kamigaito et al. "Theoretical Aspects of Bias and Diversity in MBR" (arXiv 2410.15021): search snippet only, not opened. Bias–diversity decomposition, not length.

---

## Summary table

| Work | Consensus signal | Similarity | What is selected | Task | Ref-free | Judge-free | Length handling |
|---|---|---|---|---|---|---|---|
| ZPS (Liao 2022) | prompt vs ensemble pseudo-label | exact match | prompt | classification | yes | yes | N/A |
| Sorensen 2022 | none (MI) | — | template | classification-style | yes | yes | N/A |
| Bertsch 2023 | sample vs samples (MBR) | ROUGE-1, BERTScore, etc. | per-input output | summ. (CNN/DM), MT | yes | yes | length-correction hurt; MBR ≈ reference length |
| Müller & Sennrich 2021 | MBR | BLEU/chrF/METEOR | output | MT | yes | yes | bias inherited from utility; symmetric still short |
| Suzgun 2023 | MBR over samples of 1 prompt | BLEURT/BERTScore | output | summ. (XSum, CNN/DM) etc. | yes | yes (trained metric) | none reported |
| ConSUM 2026 | MBR + source consistency | NLI (MENLI) etc. | output | summarization | yes | yes | MENLI mildly favors longer |
| USC 2023 | LLM picks most consistent | LLM | output | incl. summarization | yes | **no** | "most detailed" > "most consistent" |
| Louis & Nenkova 2013 | summary vs pool of all systems | JS divergence | system ranking (eval) | multi-doc summ. | yes | yes | fixed 100 words |
| USP 2023 | pairwise among samples of same prompt | ROUGE | queries for pseudo-demos | incl. XSum, WikiLingua | yes | yes | IQR filter on high-agreement outliers |
| Heineman 2024 | MBR across outputs of many prompts; prompt "usage" | LENS/COMET/exec | prompt subset / single prompt by usage + output | simplification, MT, code | yes | yes (trained metrics) | none reported |
| GPS 2025 | MBR across per-sample prompts' outputs | avg ROUGE-1/2/L | per-input output | SAMSum + others | yes | yes at inference (generator RL-trained on other tasks) | none reported |
| Jain 2023 | n-gram consistency among samples | unnormalized unigram overlap | output | code, XSum, MT | yes | yes | deliberately unnormalized (favors more tokens) |
| SPO 2025 | pairwise output comparison | LLM | prompt | various | yes | **no** | — |

## Verdict
- I found no paper that selects or optimizes a single fixed instruction for summarization by cross-prompt output agreement with a lexical or embedding similarity.
- Nearest neighbours:
  1. Heineman et al. 2024 (EMNLP). Cross-prompt MBR with prompt weights equal to how often a prompt's output wins MBR on unlabeled data, and a single-prompt choice by that "usage". This is essentially the proposed signal at prompt level. It uses trained metrics (LENS/COMET) on simplification, MT and code, not summarization or ROUGE.
  2. GPS 2025. Cross-prompt ROUGE-consensus MBR on SAMSum, but per input (picks an output/prompt per sample, not one instruction).
  3. USP 2023 (EMNLP main). ROUGE pairwise agreement on summarization, but within a single prompt's samples, used to pick pseudo-demonstration queries, not the instruction.
  4. Louis & Nenkova 2013. Consensus-to-pool scoring of summarization systems (evaluation, fixed length).
- Length: nobody tested consensus selection under variable summary length for summarization. The MT evidence says the bias follows the utility's precision/recall balance, so ROUGE-1 F1 should be roughly neutral but not guaranteed (symmetric utilities were still short in MT). Known failure modes: high-agreement degenerate outputs (USP), majority-similarity penalizing good-but-different content (Louis & Nenkova), consensus under-rewarding detail (USC ablation), and metric overfitting (Bertsch, Heineman).

## Searches with nothing found / not opened
- No hit for "MBR prompt selection summarization", "consistency-based instruction selection summarization", or "label-free prompt selection summarization ROUGE agreement" beyond GPS and Heineman.
- Not opened: TAC AESOP papers, Kobayashi 2018 (known only via Bertsch), Wightman 2023 PDF, Kamigaito 2410.15021, Jinnai diverse-MBR, "Agreement Without Alignment" (arXiv 2610.13303, judge-consensus; snippet only), PRL. ConSUM Anthology landing page not opened (PDF fetched from the Anthology).
