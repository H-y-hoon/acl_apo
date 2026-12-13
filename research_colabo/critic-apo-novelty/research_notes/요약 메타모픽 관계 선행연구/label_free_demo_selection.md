# Label-free signals for selecting / generating few-shot demonstrations (2022–2026)

## Scope note
- Collected: 2026-12-10. All quotes below were checked against `pdftotext` output of the arXiv PDF on 2026-12-10.
- PDF/text directory: `<session scratchpad, not kept>/` (`<arxiv-id>.pdf` / `<arxiv-id>.txt`). Each quote gives the file and a grep-able string.
- Sources opened (arXiv version = the one downloaded): USP 2305.14926v2, COSP 2305.14106v1, Auto-CoT 2210.03493v1, Self-ICL 2305.15035v2, Z-ICL 2212.09865v2, SG-ICL 2206.08082v1, vote-k 2209.01975v1, Many-shot ICL 2404.11018v3, DSPy 2310.03714v1, MIPRO 2406.11695v2, "Teach Better or Show Smarter" 2406.15708v2, MAPLE 2505.16225v2, Semi-supervised ICL / "Scaling laws ... self-generated annotations" 2503.03062v2, UFPL 2410.03124v3, PDO 2510.13907v3. Plus 2 web searches.
- Verification level: I did **not** open any official proceedings page, so no venue is marked "verified". "author-stated" = the arXiv comment field or the PDF's own header/footer. Venues I know only from memory are marked `[prior knowledge, not re-fetched]`, "unverified".
- I read selected sections (abstract, method, main tables, analysis paragraphs), not every paper in full. Numbers are copied from the tables I read. Table cells were extracted with pdftotext, so I re-checked column order against the table captions.

## Paper table

| Paper (arXiv, ver.) | Venue | Label-free signal | Where labels are needed | Tasks (gen./summ.?) | Models |
|---|---|---|---|---|---|
| COSP, Wan et al. (2305.14106v1) | Findings ACL 2023, author-stated | Self-consistency (answer entropy), diversity, repetition penalty on zero-shot CoT outputs | None | Arithmetic/commonsense reasoning only | PaLM-62B/540B, GPT-3 |
| USP, Wan et al. (2305.14926v2) | EMNLP 2023 Main, author-stated | Task-dependent: CLS logit entropy; SFG consistency; **LFG = average pairwise ROUGE among m sampled outputs**, plus an outlier filter | None (unlabeled queries only) | CLS, short-form gen., **long-form gen.: XSum, WikiLingua (en)** | PaLM-62B/540B |
| Auto-CoT, Zhang et al. (2210.03493v1) | ICLR 2023, unverified `[prior knowledge, not re-fetched]` | Clustering diversity + length heuristics (question ≤60 tokens, rationale ≤5 steps) | None | Reasoning only | GPT-3 / Codex |
| Self-ICL, Chen et al. (2305.15035v2) | EMNLP 2023 long, author-stated | The model generates pseudo-inputs, then pseudo-labels | None | 23 BBH multiple-choice tasks | text-davinci-003, text-bison, gpt-3.5-turbo-instruct |
| Z-ICL, Lyu et al. (2212.09865v2) | ACL 2023, unverified `[prior knowledge, not re-fetched]` | Nearest-neighbour raw text + random labels, with anti-copying tricks | None | 9 classification datasets | GPT-J etc. |
| SG-ICL, Kim et al. (2206.08082v1) | NAACL 2022 workshop (LPLM), author-stated | The model generates demonstrations conditioned on a label | None | Classification | GPT-J |
| vote-k, Su et al. (2209.01975v1) | ICLR 2023, unverified `[prior knowledge, not re-fetched]` | Graph diversity/representativeness + model confidence (avg log-prob) choose **which inputs to annotate** | Humans label the M selected inputs (18 or 100) | 10 datasets incl. **XSum** | GPT-J, Codex |
| Many-shot ICL, Agarwal et al. (2404.11018v3) | NeurIPS 2024 Spotlight, author-stated | "Unsupervised ICL" = inputs only; "Reinforced ICL" = model rationales | Reinforced ICL filters by correct final answer; Unsupervised ICL needs none | MATH, GPQA, BBH, MT; summarization (XSum/XLSum) **only with gold demos** | Gemini 1.5 Pro |
| DSPy, Khattab et al. (2310.03714v1) | ICLR 2024, unverified `[prior knowledge, not re-fetched]` | BootstrapFewShot keeps traces that pass a metric, which can be label-free | Only if the metric uses labels | GSM8K, HotPotQA (no summarization) | GPT-3.5, Llama2-13b-chat, T5 |
| MIPRO, Opsahl-Ong et al. (2406.11695v2) | EMNLP 2024, author-stated | Joint instruction + bootstrapped demo search, scored by a metric | Metric on a trainset (gold labels in the experiments I saw) | Multi-stage LM programs (HotPotQA, HoVer, etc.) | Llama-3-8B etc. |
| Teach Better or Show Smarter, Wan et al. (2406.15708v2) | NeurIPS 2024, author-stated (PDF footer) | Reuses **model-generated** I/O pairs from validation as exemplars | Only validation items the model answered **correctly**, so labels are used | BBH, MMLU (no summarization) | PaLM 2, Gemini 1.0/1.5, GPT-3.5 |
| MAPLE, Chen et al. (2505.16225v2) | ICML 2025, author-stated (PDF header) | Graph-based choice of which unlabeled items to pseudo-label, then adaptive demo selection | Small labeled set D_L (20) + pseudo-labels | 8 datasets incl. **XSum (ROUGE-L)** | Gemini 1.5 Flash/Pro |
| Naive-SemiICL / IterPSD, Gu et al. (2503.03062v2) | unverified | Verbalized / other confidence on self-generated annotations | A few ground-truth demos used to annotate | Classification, low-resource MT, reasoning (no summarization) | GPT-4o, GPT-4o-mini, etc. |
| UFPL, Zhang et al. (2410.03124v3) | unverified | High-confidence pseudo-labeled demos + prompt learning with textual feedback | None | Objective (single verifiable answer) QA | — (not checked) |
| PDO, Wu et al. (2510.13907v3) | Findings ACL 2026, author-stated | LLM-judge pairwise duels between prompts on unlabeled inputs | None | BBH, MS MARCO (no summarization) | Llama-3.3-70B-Instruct |

---

## Q1. Selecting or generating demonstrations without gold labels

**Takeaway.** There are many label-free demo methods. Almost all use **agreement or confidence** signals (self-consistency, logit entropy, verbalized confidence, avg log-prob) or **structure** signals (diversity, clustering, nearest neighbours). Almost all are tested on classification, multiple choice or reasoning with a short answer. In the papers I opened, **no LLM-judge-scored demo selection** is reported. DSPy and MIPRO allow it through an arbitrary metric, but I saw no experiments with a judge metric. Invariance and metamorphic signals do not appear as a demo-selection criterion in any of these papers.

**Cited findings**
- COSP selects zero-shot CoT outputs as pseudo-demos with "designed criteria that combine consistency, diversity and repetition" (`2305.14106.txt`, grep `combine consistency, diversity and repetition`). Its Figure 1 notes that a "correct but repetitive demo (Demo2) leads to repetitive outputs" (grep `correct but repetitive`). In other words, the demo's surface form transfers to outputs even when the demo's answer is right.
- USP extends COSP to generation. For long-form generation, "we compute the average pairwise ROUGE score between all pairs of the m responses" (`2305.14926.txt`, grep `average pairwise ROUGE score`). It uses this only to rank queries. The demo outputs are then re-decoded greedily ("we decode the LLM again with argmax decoding", grep `argmax decoding`).
- Auto-CoT selects one question per cluster and keeps "question qj with no more than 60 tokens and a rationale rj with no more than 5 reasoning steps" (`2210.03493.txt`, grep `no more than 60 tokens`). This is an explicit length prior on pseudo-demos.
- vote-k is unsupervised only at the **selection** step. It uses "the average log probability over the generation output as the model's confidence score" (`2209.01975.txt`, grep `average log probability over the generation output`) and discards the most-confident buckets. Humans then label the selected inputs.
- DSPy: "Labels for the pipeline steps are not required, unless they need to be used in the metric" (`2310.03714.txt`, grep `Labels for the pipeline steps are not required`).
- Agarwal et al. define Unsupervised ICL as prompting "only with inputs" (`2404.11018.txt`, grep `prompt the model only with inputs`). Reinforced ICL "assume[s] access to ground truth final answers or correctness checks" (grep `assume access`).
- SG-ICL: a self-generated demo "is generally worth approximately 0.6 gold training samples" (`2206.08082.txt`, grep `worth approximately`).
- Z-ICL: pseudo-demos are built by "finding the nearest neighbors to the test input from the corpus and pairing them with random task labels" (`2212.09865.txt`, grep `pairing them with random task labels`). Self-ICL warns that "the copying effect would potentially hurt the ICL performance" (`2305.15035.txt`, grep `copying effect would potentially hurt`).
- PDO is label-free selection of **instructions** (not demos) by an LLM judge. It notes that "judgments can exhibit position and verbosity biases" (`2510.13907.txt`, grep `position and verbosity biases`).

**Inferences (labeled: inference)**
- In this literature, the label-free signal mostly decides **which inputs** become demos. The **outputs** come from the model's own greedy decode. The demos therefore cannot carry style or length information the model does not already produce, unless a hand-set prior such as Auto-CoT's length cap or USP's 5–90 word filter is added.

**Gaps**
- No paper I opened selects demos for summarization with an LLM judge or an invariance criterion. I did not check DSPy community reports with judge metrics.

## Q2. Summarization / open-ended generation results; label-free vs gold demos; degenerate behaviour

**Takeaway.** Three papers I opened report summarization: USP (XSum, WikiLingua), vote-k (XSum, labels still used), and MAPLE (XSum, partly labeled). Agarwal et al. also run XSum, but only with gold demos. The evidence for **label-free** demos on summarization is thin and mixed. On XSum, USP's pseudo-demos stay below a single gold demo. Both USP and Agarwal et al. explicitly report degenerate or abnormal generations, and USP has to add filters for them, including a length filter.

**Cited findings**
- USP, Table 4 (PaLM-540B, ROUGE-1 / ROUGE-Lsum / BLEURT; 1 pseudo-demo vs 1 gold demo because of context length):
  - XSum: 0-shot 18.4; AutoCoT 20.5; Random demo 18.0; **USP 19.3**; **1-shot gold 23.6** (ROUGE-1).
  - WikiLingua (en): 0-shot 20.1; AutoCoT 14.1; Random demo 21.2; **USP 30.5**; **1-shot gold 29.7**.
  - Caption: "we generate 1 pseudo-demo under zero-shot setting (if applicable), and use 1 demonstration under few-shot setting" (`2305.14926.txt`, grep `we generate 1 pseudo-demo`). Column meaning was checked against the Table 2 caption and the baseline list (grep `Random demo, where`).
- USP degenerate behaviour: "LLMs sometimes generate extremely confident text completions instead of actually completing the instructed tasks (e.g., summarization); selecting these outputs as pseudodemos ... can significantly degrade performance" (grep `extremely confident text completions`). The fix: "remove queries with score > upper quartile + 1.5×interquartile range" (grep `upper quartile`). The appendix also adds a length rule: "retain answers whose number of words is between 5 and 90 (to prune out overly short and overly long summaries" (grep `between 5 and`).
- vote-k (labels used after selection), Table 2, XSum ROUGE-L: random 15.3 vs vote-k 17.2 at budget 100; 13.6 vs 15.2 at budget 18 (`2209.01975.txt`, grep `^Table 2: In-context learning results`).
- Agarwal et al. (gold XSum demos): "XSum performance declines with more than 50 in-context examples" and the model was "occasionally generating summaries with fabricated dates and times" (`2404.11018.txt`, grep `fabricated dates`). On Unsupervised ICL: "it may not perform well, for example, when outputs are critical for specifying the task" (grep `outputs are`). Fig. A.11 adds: "Unsupervised ICL does not work for low-resource machine translation" (grep `does not work for low-resource`).
- MAPLE: "For datasets like Tracking7 and XSum, the limited benefits can be attributed to low-quality pseudo-labeled samples" (`2505.16225.txt`, grep `low-quality pseudo-labeled samples`).

**Inferences (labeled: inference)**
- Across USP, MAPLE and Agarwal, summarization is the task where self-generated outputs help least. The likely reason is that the reference style (for example, XSum's one-sentence summaries) is not what the model produces on its own, so pseudo-demos reproduce the model's own default style and length. This matches our observation that gold demos act as a style/length anchor.
- USP's need for explicit word-count bounds is direct prior evidence that confidence-selected summary pseudo-demos drift in length. The paper reports no ablation number for the 5–90 rule that I saw.

**Gaps**
- None of these papers compares label-free demos against **5 random gold demos** on summarization. USP uses a 1-shot gold baseline, and MAPLE always mixes in 20 gold demos. I found no SAMSum or dialogue-summarization results. I found no length statistics of the selected pseudo-demos.

## Q3. Combined instruction + exemplar optimization with exemplars from unlabeled data

**Takeaway.** Joint instruction+exemplar optimization is well studied: MIPRO, "Teach Better or Show Smarter", EASE (not re-opened here), and DSPy. It is almost always run with labels, either through the metric or through a correctness filter on model-generated exemplars. The fully label-free joint variants I found (UFPL; PDO for instructions only) target single-answer tasks. I found none on summarization.

**Cited findings**
- Teach Better or Show Smarter: "intelligently reusing model-generated input-output pairs obtained from evaluating prompts on the validation set as exemplars, consistently improves performance on top of IO methods" and "how we select exemplars can outweigh how we optimize instructions, with EO strategies as simple as random search outperforming state-of-the-art IO methods with seed instructions" (`2406.15708.txt`, grep `intelligently` / `can outweigh how we optimize`). The reused pairs come from the validation set that "the model has answered correctly" (grep `answered correctly`), so labels are used. Fig. 1, PaLM 2 average over >20 tasks: initial instr. + no exemplars 60.3; optimized instr. + no exemplars 68.1; optimized instr. + random exemplars 70.8; initial instr. + optimized exemplars 72.9; both optimized 76.1.
- MIPRO jointly optimizes instructions and bootstrapped demos for multi-stage programs, scored by a metric. In the HoVer setup it uses "gold labels for the documents to be retrieved" (`2406.11695.txt`, grep `gold labels for the docu`).
- UFPL "learn[s] the prompt with pseudo-labeled demonstrations and iteratively refines predictions across the dataset" (`2410.03124.txt`, grep `with pseudo-labeled demonstrations and iteratively refines`). It is restricted to "objective question answering ... where each example has a single verifiable" answer (grep `single verifiable`).
- PDO is a label-free **instruction** selector (LLM-judge duels) on BBH and MS MARCO. It "use[s] Llama-3.3-70B-Instruct ... for prompt generation, preference judging, and final evaluation" (`2510.13907.txt`, grep `preference judging, and final evaluation`).

**Inferences (labeled: inference)**
- The Teach-Better ranking (exemplars > instructions, synergy when combined) is a labeled-setting result on BBH/MMLU. It agrees in direction with our gold-demo results. It says nothing about whether a label-free signal can drive the instruction part once exemplars are fixed.

**Gaps**
- I found no paper that combines (a) exemplars from unlabeled data with pseudo-outputs, (b) instruction optimization, and (c) an open-ended generation task such as summarization. EASE (2405.16122) is in the PDF folder but I did not re-read it for this note.

---

## Implications for our setup (all inference)
1. Our negative result for label-free loops on SAMSum fits the literature. Where label-free demo methods are tested on summarization (USP on XSum, MAPLE on XSum), gains are small or below gold. Agarwal et al. state that output-free signals fail "when outputs are critical for specifying the task". Summary length and style are exactly such output properties.
2. Our drift to longer summaries resembles USP's reason for the IQR outlier filter and the 5–90 word filter, and PDO's note on judge verbosity bias. The literature handles this with **hand-set length priors**, not with a better label-free signal. A fair label-free baseline for us would therefore include an explicit length prior. We could take the prior from a handful of gold summaries (only length statistics, not content); this would be a "weak label" condition and should be labeled as such.
3. Our "5 gold demos dominate; judge-driven instruction optimization adds ~0 on top" is consistent with Teach-Better's exemplar > instruction finding. That paper does not test a label-free instruction signal on top of fixed exemplars, so our result (0.451→0.456 judge vs 0.480 gold-ROUGE) looks like an under-reported data point rather than a contradiction.
4. Closest prior baselines to reproduce cheaply: (a) USP-LFG (pairwise-ROUGE self-consistency + IQR filter) to pick pseudo-demos for Llama-3.1-8B on SAMSum, compared against 5 random gold demos; (b) Teach-Better-style reuse of model outputs as exemplars, ranked by our judge instead of by correctness. As far as I found, (b) with a judge would be new, but it is likely to inherit the judge's length bias.
5. If we claim novelty for "label-free signal on top of few-shot demos for summarization", the gap is real in the papers I checked. The claim should be scoped: one seed, one dataset, and DSPy/EASE community results not exhaustively checked.
