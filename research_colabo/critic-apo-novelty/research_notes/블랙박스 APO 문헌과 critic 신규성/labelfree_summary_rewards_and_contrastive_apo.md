# Label-free summarization rewards and contrastive / reference-free APO

## Scope note

- Collected and checked: 2026-12-11.
- Purpose: prior work for the planned design (label-free prompt optimization on SAMSum; task model Llama-3.1-8B; optimizer does RCA then proposes prompts; rewards = (1) discrimination of the true dialogue among K embedding-nearest distractors given the summary, (2) QA coverage from dialogue-only questions, (3) MiniCheck NLI gate, (4) λ·word-count penalty; failure cases shown to the RCA). Central question: do SAMSum conventions (outcome/decision focus, ~20 words, copying dialogue words) emerge without gold?
- Out of scope here (covered by another note/agent): BLANC, QuestEval, QAGS and other QA/discriminative *metrics* as metrics. SPO follow-ups and label-free prompt *selection* methods (PDO, UPA, GLaPE, KRPO, etc.) are already in `spo_followups_label_free.md`; only re-checked where relevant. Seed-prompt contents of summarization APO papers are in `summarization_apo_seed_prompts.md`.
- Sources actually opened on 2026-12-11 (full PDF text via arXiv, grepped and read around the relevant passages):
  - Topic C: Summary Loop arXiv 2105.05361v1; Zhou & Rush 1907.13337v1; Schumann et al. 2005.01791v1; BottleSum 1909.07405v2; Wang & Lee 1810.02851v1; SEQ3 1904.03651v2; Böhm et al. 1909.01214v1; Answers Unite 1909.01610v1; Shen et al. 1904.01301v2; Stiennon et al. 2009.01325v3; Ghalandari et al. 2205.08221v1; Referee 2210.13800v1; MSRP (Hyun et al.) 2212.10843v1; Roit et al. 2306.00186v1; RLAIF 2309.00267v3; InfoSumm 2403.13780v2; GLIMPSE 2406.07359v1; RLPF 2409.04421v2; FeedSum 2410.13116v2; Topic-guided RL 2509.09852v1; captioning analogues Luo et al. 1803.04376v2, Dessì et al. 2304.01662v1 (Liu et al. 1803.08314v3 header only). Blog: Applied Compute "Neural Cheat Sheets" (2026-06-26), raw HTML grepped for every quote below.
  - Topic D: ProTeGi 2305.03495v2; TextGrad 2406.07496v1; CriSPO 2410.02748v3; SPO 2502.06855v3; PACE 2308.10088v2; PromptWizard 2405.18369v2; StraGo 2410.08601v1; LCP 2409.15199v1; CRPO 2509.02093v2; ContraPrompt 2604.17937v1; Contrastive Reflection 2606.30840v1; Feedback Descent 2511.07919v2; PDO 2510.13907v3; USP 2305.14926v2; GLaPE 2402.02408v2; PMPO 2505.16307v2; ProRefine 2506.05305v3; GEPA 2507.19457v2. (COSP 2305.14106v1 downloaded, only title/venue used.)
  - Venue checks: ACL Anthology pages opened (title matched) for Zhou & Rush (P19-1503), Schumann (2020.acl-main.452), BottleSum (D19-1389), Wang & Lee (D18-1451), SEQ3 (N19-1071), Ghalandari (2022.acl-long.90), Böhm (D19-1307), Answers Unite (D19-1320), Shen (N19-1410), Roit (2023.acl-long.344), Referee (2022.emnlp-main.655), GLIMPSE (2024.acl-long.688), Summary Loop (2020.acl-main.460), ProTeGi (2023.emnlp-main.494), COSP (2023.findings-acl.216), SPO (2025.findings-emnlp.479), Topic-guided RL (2025.findings-emnlp.662). Others use the arXiv comment field (fetched 2026-12-11).
- Not opened / not resolved: TED (Yang et al.; my arXiv id guess returned PEGASUS, so TED was not checked); "SEAL" (could not identify a label-free summarization reward paper by that name); WikiTransfer (Fabbri et al. 2021) is cited only through InfoSumm's description; RepSum (unsupervised dialogue summarization, ACL 2021) not opened.
- Verification level: every English quote below was copied from the extracted PDF text or raw blog HTML. Venue labels: "verified" = official proceedings page seen; "author-stated" = arXiv comment or PDF header; "unverified" = neither. Searches were broad but not exhaustive; "not found" means "not found in these searches", not "does not exist".

---

## Topic C. Label-free / self-supervised summarization rewards

### C-table

| Paper | Version / venue | Signal (how computed) | Gold summaries needed? | What is optimized | Length handling | Emergence / hacking findings |
|---|---|---|---|---|---|---|
| Summary Loop (Laban et al.) | arXiv 2105.05361v1; ACL 2020 (verified) | Coverage = BERT fills tf-idf-masked keywords of the document given the summary, minus fill rate with empty summary; Fluency = GPT-2 log-prob scaled to [0,1]; score = 5·Cov + 1·Flu | No (coverage model trained on doc + first 50 words as pseudo-summary; fluency LM fine-tuned on news text) | Summarizer weights (RL) | Hard budget (10/24/46 words) chosen to match Headline/Newsroom/CNN-DM averages | Pathologies → binary guard rails: repeated 3-gram, no END token, frame-filling ("X talks with Y about the Z"); copies shorter spans than prior systems but not human level |
| Schumann et al. | arXiv 2005.01791v1; ACL 2020 (verified) | Fluency (fwd+bwd LM inverse perplexity) × sent2vec cosine to source | No | Discrete word selection by hill climbing (no training) | Hard constraint; argue ROUGE F1 favours longer outputs, compare within length brackets | — |
| Zhou & Rush | arXiv 1907.13337v1; ACL 2019 (verified) | Contextual matching + domain LM fluency, beam search | No | Decoding | Length-normalization penalty α∈[-0.1,0.1] tuned "for desired output length" | — |
| BottleSum (West et al.) | arXiv 1909.07405v2; EMNLP 2019 (verified) | Information bottleneck: shorter subsequence that best predicts the *next sentence* | No | Extractive search; then self-supervised abstractive model | Iteratively shorter deletions | — |
| Wang & Lee | arXiv 1810.02851v1; EMNLP 2018 (verified) | Reconstruction + GAN discriminator vs human-written sentences | Unpaired summaries (SEQ3 calls one variant "weakly supervised") | Weights | — | — |
| SEQ3 (Baziotis et al.) | arXiv 1904.03651v2; NAACL 2019 (verified) | Reconstruction through a word-sequence bottleneck + LM prior + tf-idf topic loss + EOS length loss | No | Weights | Target length M from compression ratio, length vector to decoder | Copies first words of input; can become ungrammatical |
| Answers Unite! (Scialom et al.) | arXiv 1909.01610v1; EMNLP 2019 (verified) | QA metrics with questions generated from the *source article* (QA_f, QA_conf "unsup") as RL reward | Not for the reward; the ML part of the mixed loss is supervised | Weights (ML+RL mix, γ) | — | — |
| Böhm et al. | arXiv 1909.01214v1; EMNLP 2019 (verified) | Reward model on (doc, summary) learned from human ratings | No gold summaries, but human ratings | Weights | — | — [details prior knowledge, not re-fetched] |
| Shen et al. (pragmatic) | arXiv 1904.01301v2; NAACL 2019 (verified) | RSA speaker: reconstructor-based or distractor-based; distractor = previous extracted sentence of same doc | Yes (base model supervised) | Decoding only | — | Distractor-based variant best on CNN/DM ROUGE |
| GLIMPSE (Darrin et al.) | arXiv 2406.07359v1; ACL 2024 (verified) | RSA informativeness/uniqueness: summarization as a "reference game" among reviews of the same paper | No | Sentence selection / reranking | — | — |
| Ghalandari et al. (SCRL) | arXiv 2205.08221v1; ACL 2022 (verified) | Avg of fluency (MLM logits), bi-encoder similarity to source, length or compression reward | No | Weights (token-labeling policy, RL) | Gaussian reward N(μ, (0.4μ)²) on word count or compression ratio | Small k sampling → collapse to "first-L tokens" |
| MSRP (Hyun et al.) | arXiv 2212.10843v1; Findings EMNLP 2022 (author-stated) | Content similarity + perplexity fluency + length reward | No | Weights | Length prompt "8:" + R_L = exp(−‖y|−l‖/σ_L) | — |
| Referee (Sclar et al.) | arXiv 2210.13800v1; EMNLP 2022 (verified) | Iterative symbolic distillation with NLI-entailment filter + compression-ratio filter (+ NSP filter) | No | Student weights | Filter on compression ratio buckets; control codes | Iterations amplify "entailment or shorter length" |
| Stiennon et al. | arXiv 2009.01325v3; NeurIPS 2020 (author-stated) | Reward model from human comparisons | Human prefs | Weights (PPO + KL) | 24–48 token window; length-controlled analysis | Length explains ~1/3 of gap; RM over-optimization |
| RLAIF (Lee et al.) | arXiv 2309.00267v3; ICML 2024 (author-stated) | LLM preference labels → RM | No gold, but SFT on TL;DR | Weights | Post-hoc length control | RL policies longer (164/161 vs 132 chars) |
| Roit et al. (RLEF) | arXiv 2306.00186v1; ACL 2023 (verified) | NLI entailment (doc ⇒ summary) as reward + KL to anchor | SFT initial policy uses gold | Weights | KL only | T5-Base "hacking" NLI by halving length; less KL → shorter, fewer details |
| InfoSumm (Jung et al.) | arXiv 2403.13780v2; COLM 2024 (author-stated, PDF header) | Saliency = MLM reconstruction of masked doc given summary (normalized, threshold scaled by compression ratio); faithfulness = reverse; brevity = compression ratio threshold; PMI-max decoding; expert iteration | No | Distilled student weights | Hard threshold τ_B on |y|/|x| | Best-of-10 on ChatGPT with the critics "undermines the fluency"; synthetic data covers broader styles than human datasets |
| RLPF (Wu et al.) | arXiv 2409.04421v2; AAAI 2025 (author-stated) | Frozen LLM predicts user's next activity from summary; + length reward | No | Weights | r_len = min[C, β(L − l)], L = avg zero-shot summary length | — |
| FeedSum / SummLlama (Song et al.) | arXiv 2410.13116v2; NAACL 2025 (author-stated) | LLM feedback on faithfulness / completeness (LLM-extracted key-facts) / conciseness | No | Weights (DPO / SFT) | Conciseness dimension | Single-dimension DPO wins its own dimension, trades off others; KTO sacrifices faithfulness for conciseness |
| Topic-guided RL (Li et al.) | arXiv 2509.09852v1; Findings EMNLP 2025 (verified) | Topic-F1 between summary and source topics (+ optional ROUGE) in GRPO | No for topic reward | Weights | R_len = exp(−|L_exp − L_sum| / L_exp), L_exp from a small validation set | Without token-level control outputs reached up to 5× target length |
| Applied Compute "Neural Cheat Sheets" | blog, 2026-06-26 (not peer reviewed) | (a) MCQ accuracy with gold answers; (b) unsupervised: reduction in log-loss of reconstructing the document | (b) No | Weights (Qwen-3 4B, RL) | "up to 20x shorter", length/truncation penalty | Copy hack (first 256 tokens); MCQ confidence-inflation hack; outputs not like ordinary summaries |
| Captioning: Luo et al. | arXiv 1803.04376v2; CVPR 2018 (author-stated) | Retrieval (contrastive, in-batch hard negative) loss as reward + CIDEr or log-lik | Yes (combined with gold-based term) | Weights | — | Larger λ → longer, more diverse captions; λ too large "abruptly" less fluent |
| Captioning: Dessì et al. (DiscriTune) | arXiv 2304.01662v1; CVPR 2023 (author-stated) | Frozen CLIP must retrieve target image among 99 in-batch distractors | Pretrained captioner used gold; finetuning signal is label-free | Weights | Max 40 tokens | Moves *away* from training-set caption style toward "plainly descriptive" language; small in-domain drop vs gold |

### C details (facts first, then interpretation)

**Summary Loop** (arXiv 2105.05361v1; ACL 2020, verified; checked 2026-12-11)
- Coverage: tf-idf top-k words masked everywhere in the document; BERT fills blanks given the summary. Normalization: "we modify the raw coverage score by computing how much information the model can guess without the summary present, using an empty string summary". Coverage model trained without gold: "we use the first 50 words of the unmasked" document as the summary.
- Score: "SummaryScore(D, S) = α · NormCov(D, S) + β · Fluency(S)", "We set α = 5, β = 1".
- Length: summarizer halts at the length constraint or END; constraints "10, 24, and 46 words, matching the distributions of the Headline, Newsroom" and CNN/DM datasets. Coverage rises with length: "the correlation between summary length and raw coverage score is 0.56".
- Hacks and guard rails: "During training, the Summarizer model learns pathological summarization strategies." Penalty δ = 2 when detected. Frame filling: "the model learns to produce summaries solely of the form: “X talks with Y about the Z”"; detector: "If any word appears more than 50% of the time at a specific word position". Residual rates "2% for no-repetition, 5% for finish-your-sentence, and 2.5% for no-frame-filling".
- Copying: "Summary Loop summaries copy shorter spans than prior automatic systems, but do not reach abstraction levels of human-written summaries."
- Interpretation: length did *not* emerge; it was set from dataset averages (a dataset statistic, a mild form of supervision). The "X talks with Y about the Z" frame is directly relevant to dialogue summaries: a generic frame earns "a small but positive" reward under a coverage signal.

**Schumann et al. 2020** (ACL 2020, verified): objective f = fluency × similarity^γ × hard length indicator; "We treat the summary length as a hard" constraint; they "show that ROUGE F1 is sensitive to summary length". Interpretation: supports reporting ROUGE only at matched length.

**SEQ3** (NAACL 2019, verified): four losses incl. "Length Penalty" that trains EOS at target length M; limitations: "The model tends to copy the first words of the input sentence"; one sample "progressively becomes ungrammatical though interestingly retaining some content words". SEQ3 says Wang & Lee's adversarial variant "is actually weakly supervised, since its discriminator was exposed to the summaries of the same sources".

**Answers Unite!** (EMNLP 2019, verified): questions moved to the source: "questions and answers are generated from the source article text rather than from the reference summary, dispensing of the need for human-generated reference summaries". RL uses a mixed loss "Lml+rl = γLrl + (1 − γ)Lml" whose ML part is supervised. Interpretation: closest older precedent for our QA-coverage reward, but not fully label-free in training.

**Shen et al. 2019** (NAACL 2019, verified): distractor-based pragmatics produces "outputs that distinguish the input i from an alternate distractor input"; for summarization "we use the previous extracted sentence i(p−1) from the same document as the distractor input". Inference-time only, base model supervised. Interpretation: closest precedent for a distractor-discrimination objective in text summarization, but distractors are within-document, not nearest-neighbour documents, and no optimization of prompts or weights.

**Ghalandari et al. 2022** (ACL 2022, verified): length reward "Rlen = N(µL, (s × µL)²)" with "s which we set to 0.4"; "We set the distribution means of both rewards as the desired values for word count and compression ratio" (desired values are set per evaluation dataset). Collapse: "a higher tendency of models to converge on simple behaviors with low reward improvements, such as only extracting the first-L tokens of a sentence".

**MSRP** (Findings EMNLP 2022, author-stated): "RL (|y|, l) = exp(−||y| − l|/σL)"; length prompt like "8:".

**Roit et al. 2023** (ACL 2023, verified): entailment-only reward "raises the risk of degenerate solutions, leading to either highly extractive ... or less informative summaries"; "the summaries get shorter with less regularization, as the policy learns to mention fewer details"; "the Base model completely degenerates, “hacking” the NLI reward by generating summaries that are half as short as the reference." Interpretation: an NLI gate alone pushes toward short, vague summaries; it must be balanced by a coverage term, and the gate threshold matters.

**InfoSumm** (COLM 2024, author-stated): saliency critic normalizes by reconstruction without the summary (same idea as Summary Loop); "The compression ratio |y|/|x| in the threshold reflects the trade-off between summary length and saliency"; faithfulness critic deliberately has no length term. Reranking: "best-of-10 on ChatGPT slightly improves its faithfulness and saliency, but undermines the fluency of the generated summaries". Style: "in XSUM, more than 70% of the reference summaries fall into short, less extractive and less specific group. Our dataset, on the other hand, covers significantly broader region of summary styles". Also notes WikiTransfer "leverages the stylistic bias of each benchmark (hence not considered to be strictly zero-shot)".
- Interpretation: label-free information objectives did not converge on a benchmark's style; dataset style was treated as something a zero-shot method should not exploit.

**RLPF** (AAAI 2025, author-stated): "rlen (si ) = min[C, β ∗ (L − li )]"; "We set the target length to the average length of Zero Shot summaries". Interpretation: a gold-free way to pick the length target (from the untuned model's own outputs).

**Topic-guided RL** (Findings EMNLP 2025, verified): "Rlen = exp(−|Lexp − Lsum| / Lexp)"; "We compute Lexp on a small validation set"; without token-level control summaries became "excessively long (up to five times the target length observed in initial trials)". Whether L_exp comes from reference summaries was not checked.

**FeedSum** (NAACL 2025, author-stated): single-dimension DPO models "achieve the best scores in their target dimensions"; KTO "tends to compromise faithfulness significantly to achieve a substantial improvement in conciseness", attributed to absolute criteria focusing "on the most vulnerable evaluation dimension".

**Stiennon et al. / RLAIF**: Stiennon restricted to 24–48 tokens "to minimize the potential effect of summary length on quality" and "length differences explain about a third of the gap". RLAIF: policies averaged "164, 161, and 132" characters (RLAIF, RLHF, SFT).

**Applied Compute blog** (2026-06-26; raw HTML checked): unsupervised reward on log p(d | w); "The cheapest way to raise log p(d∣w) is to copy some amount of the source verbatim"; "one checkpoint consistently outputted the first 256 tokens of the full document"; fix = per-token clipped tanh shaping; "Since we train with a length/truncation penalty, this means the model no longer copies portions of the text outright." MCQ reward hack: "confidence (logprobs on the right answer) climbs, accuracy does not" and it learned "to include vivid and unnecessary detail". Outputs: "very different artifacts from ordinary summaries: shorter, denser, and often creative".

**Captioning analogues** (closest to our discrimination reward):
- Luo et al. (CVPR 2018, author-stated): "R(c, I) = RLL (c, I) − λLCON"; "For small λ, the solutions seemed stuck in a local minimum; but increasing λ would abruptly make output less fluent." Pure discriminability "does not yield human-friendly captions". Higher λ → more distinct captions (4471 vs 2640) and slightly longer (9.84 vs 9.20 words).
- Dessì et al. (CVPR 2023, author-stated): hard distractors in one analysis = "nearest visual neighbours of the target" with "a threshold of maximum cosine similarity to the nearest neighbour of 0.8"; finetuning "undoes the more abstract language that the underlying system had learned from the ground-truth captions, leading to a more plainly descriptive style"; "discriminative finetuning leads to some decrease in caption faithfulness, when testing on the dataset used for supervised pre-training"; "discriminative finetuning leads to captions that drift apart somewhat from the human descriptions".
- Interpretation: in the domain where discrimination rewards are best studied, they pulled outputs *away* from dataset conventions, not toward them.

---

## Topic D. APO with contrastive information or reference-free rewards

### D-table

| Method | Version / venue | What is contrasted / reward | Gold needed? | Optimized | Summarization? | Notes |
|---|---|---|---|---|---|---|
| ProTeGi | arXiv 2305.03495v2; EMNLP 2023 (verified) | Errors on a minibatch → textual gradient | Yes (labels) | Prompt | No | Error-only feedback |
| TextGrad | arXiv 2406.07496v1; arXiv comment has no venue (unverified here) | Prompt opt.: "Evaluator(Answer, Ground Truth)"; instance opt. can be self-supervised | Yes for prompt optimization | Prompt / instance | No | — |
| CriSPO | arXiv 2410.02748v3; AAAI 2025 (author-stated) | Critic compares generated vs *reference* text on multiple aspects | Yes | Prompt | Yes (SAMSum etc.) | Found prompts match reference length/style |
| PACE | arXiv 2308.10088v2; ACL (author-stated) | Critic sees "Input, Prediction, and Ground Truth" | Yes | Prompt | — | — |
| PromptWizard | arXiv 2405.18369v2; venue unverified | Positive vs negative training examples | Yes ("ground truth"; scorer may be LLM) | Prompt + examples | No | — |
| StraGo | arXiv 2410.08601v1; venue unverified | Successful and failed cases analyzed together to avoid drift | Yes | Prompt | — | — |
| LCP | arXiv 2409.15199v1; venue unverified | Good vs bad *prompts* | Yes (training set) | Prompt | — | — |
| CRPO | arXiv 2509.02093v2; preprint | Retrieved high/medium/low exemplars from HelpSteer2 (human-annotated) | Yes (annotations) | Prompt | No | — |
| ContraPrompt | arXiv 2604.17937v1; PDF header "LLM Reasoning Workshop ICLR 2026" (author-stated) | Failed vs successful retry *traces on the same input* | Yes ("evaluates answer a against ground truth y") | Prompt rules | No | — |
| Contrastive Reflection | arXiv 2606.30840v1; Agent4IR @ KDD 2026 (author-stated) | Error-heavy slice + "nearby successes" from the same slice; validation-gated | Yes (EM / grading labels) | Prompt | No | Closest to "near-miss pairs as critic input" |
| Feedback Descent | arXiv 2511.07919v2; venue unverified | Pairwise comparisons with textual feedback | Prompt-opt. experiments follow GEPA tasks/metrics | Prompts, SVG, molecules | No | — |
| SPO | arXiv 2502.06855v3; Findings EMNLP 2025 (verified) | Pairwise LLM judgment of two prompts' outputs | No | Prompt | No (closed tasks + MT-Bench-style open-ended) | — |
| PDO | arXiv 2510.13907v3; Findings ACL 2026 (author-stated) | Dueling bandit over pairwise judge votes | No (labels only for final selection) | Prompt | No (BBH, MS MARCO) | Notes position/verbosity bias |
| USP | arXiv 2305.14926v2; EMNLP 2023 main (author-stated) | Pseudo-demo selection by self-consistency; for long-form, avg pairwise ROUGE among m samples | No | Demos (not instruction) | Yes (XSum etc.) | Degenerate outputs get abnormally high consistency |
| GLaPE | arXiv 2402.02408v2; EMNLP 2024 (author-stated) | Self-consistency + mutual consistency across prompts | No | Prompt evaluation | No | — |
| PMPO | arXiv 2505.16307v2; venue unverified | Token-level cross-entropy on labels or preference pairs | Yes | Prompt | Preference-style tasks | — |
| ProRefine | arXiv 2506.05305v3; NeurIPS 2025 workshop (author-stated) | LLM textual feedback on reasoning steps at inference | No | Per-instance prompt | No | — |
| GEPA | arXiv 2507.19457v2; ICLR 2026 Oral (author-stated) | Reflective feedback function μ_f (may include "gold answers, evaluation rubrics") | Usually yes | Prompts | No main summarization task | — |

### D details

- **CriSPO** (checked): critic "compares generated and reference texts"; aspects include "number of words, style"; on SAMSum "prompts found by CriSPO better capture the style of the reference summaries in terms of length, what to focus on and what to skip". Interpretation: this is the gold-*with* baseline for the emergence question. With references, SAMSum length/focus conventions are recovered through critique; our question is whether label-free signals recover the same.
- **SPO** (checked): "selects superior prompts through pairwise output comparisons evaluated by an LLM evaluator"; limitation: "its effectiveness remains contingent on the evaluation model’s ability to accurately assess output quality". No summarization benchmark.
- **USP** (checked): for long-form generation "we compute the average pairwise ROUGE score between all pairs of the m responses"; hazard: "LLMs sometimes generate extremely confident text completions instead of actually completing the instructed tasks (e.g., summarization) ... these outputs often feature an abnormally high FLFG score". Interpretation: a label-free agreement signal rewarded off-task outputs; they needed an outlier filter.
- **Contrastive Reflection** (checked): "identify a coherent slice containing errors and nearby successes"; edits are accepted "only if it improves validation performance". **ContraPrompt** (checked): contrast is "a trace pair from the same input" (failure vs success after retry), scored against ground truth. **StraGo**: "leveraging insights from both successful and failed" cases. **CRPO**: tiers from human-annotated HelpSteer2. **LCP**: contrasts good and bad prompts.
- Interpretation: every contrastive APO method found contrasts *outcomes* (success vs failure, good vs bad prompt, two traces), all defined by a labeled metric or human annotation. None found contrasts *inputs that the output fails to tell apart* (confusable source dialogues) as RCA material, and none uses discrimination among nearest-neighbour inputs as the prompt-level reward.
- Related reconstruction-style label-free prompt signals already in `spo_followups_label_free.md`: KRPO (round-trip consistency for extraction), PCS (metamorphic invariance), Sorensen et al. MI. Not re-checked here.

---

## Closest prior work to our design

1. **Summary Loop** (arXiv 2105.05361; ACL 2020): label-free coverage (masked-keyword recovery from the summary, null-summary normalized) + fluency + length budget, with documented hacks and rule guard rails. Weights, not prompts; news, not dialogue; length fixed from dataset averages.
2. **InfoSumm** (arXiv 2403.13780; COLM 2024): reconstruction saliency + reverse faithfulness + compression threshold, gold-free, with style-distribution analysis against human datasets.
3. **Answers Unite!** (arXiv 1909.01610; EMNLP 2019): QA from the source, not references, as RL reward (mixed with supervised ML).
4. **Shen et al.** (arXiv 1904.01301; NAACL 2019) and **GLIMPSE** (arXiv 2406.07359; ACL 2024): distractor/reference-game pragmatics for summarization (decoding/selection only).
5. **DiscriTune** (arXiv 2304.01662; CVPR 2023) and **Luo et al.** (arXiv 1803.04376; CVPR 2018): retrieval-among-distractors as reward, incl. nearest-neighbour hard distractors; report style drift away from gold and the fluency cliff with λ.
6. **Roit et al.** (arXiv 2306.00186; ACL 2023): NLI-reward hacking by shortening; directly relevant to the MiniCheck gate.
7. **SPO** (arXiv 2502.06855) / **PDO** (arXiv 2510.13907): label-free prompt optimization (pairwise judge), the APO-side baseline.
8. **CriSPO** (arXiv 2410.02748): same loop shape (critic → suggestions → prompt) on SAMSum *with* references; the with-gold reference point for emergence.
9. **Contrastive Reflection** (arXiv 2606.30840) / **ContraPrompt** (arXiv 2604.17937): near-miss contrast as critic material, but label-defined.
10. **Applied Compute blog** (2026): reconstruction reward + length penalty, copy hack, outputs unlike ordinary summaries.

## Already done vs open (as far as these searches show)

Done:
- Label-free summarization training with reconstruction/coverage + fluency + length (Summary Loop, SEQ3, InfoSumm, SCRL, MSRP, blog).
- QA-from-source reward (Answers Unite!), NLI reward (Roit), prediction-feedback reward (RLPF), LLM multi-dimensional feedback (FeedSum).
- Discrimination-among-distractors reward for captions (Luo, DiscriTune) and distractor pragmatics for summarization decoding (Shen, GLIMPSE).
- Label-free prompt optimization with pairwise judges (SPO, PDO) and consistency (USP, GLaPE).
- Contrastive critic material in APO, label-defined (StraGo, Contrastive Reflection, ContraPrompt, CRPO, LCP, PromptWizard).
- With-gold critique recovering SAMSum length/style (CriSPO).

Open (not found):
- Discrimination among embedding-nearest source dialogues as a *prompt-optimization* reward, and for dialogue summarization at all.
- Showing confused source pairs and unanswered dialogue-derived questions to an RCA critic as failure evidence.
- A test of whether dataset conventions *emerge* under label-free prompt optimization, measured against gold-trained / gold-critiqued prompts. Only indirect evidence exists: DiscriTune (drift away from gold style), InfoSumm (broader than benchmark style), Summary Loop (length imposed, not emergent), CriSPO (conventions recovered *with* gold).

## Design recommendations (interpretation, not findings)

**Length penalty form**
- Coverage-type rewards grow with length (Summary Loop correlation 0.56; Luo: higher discrimination weight → longer captions). With a linear λ·words penalty, the final length is mostly set by λ. If λ is tuned until outputs are about 20 words, "~20 words emerged" is circular. Fix λ (or a target) *before* seeing gold statistics and report it.
- Gold-free target options seen in the literature: RLPF's target = mean length of the untuned model's zero-shot outputs; InfoSumm/Referee compression-ratio threshold on |y|/|x|. A ratio to dialogue length is more natural for SAMSum than a fixed word count, since dialogues vary in length.
- Smooth target-shaped forms (Gaussian with σ = 0.4μ in SCRL; exp(−|L−L*|/σ) in MSRP / Topic-guided) avoid the all-or-nothing behaviour of a linear penalty. Consider also a marginal form: penalize only words that do not raise discrimination/QA (information per word), which keeps length as an output rather than an input.
- Report a λ sweep (length and test ROUGE-1 vs λ) instead of a single λ. Compare ROUGE only at matched length (Schumann; Stiennon's length control).

**Measuring emergence**
- Pre-register gold-free convention measures and compare three arms: initial prompt, label-free optimized, gold-critiqued (CriSPO-style), plus SAMSum references.
  - Length: distribution distance (e.g. KS) to reference word counts, and ratio to dialogue length.
  - Copying: novel n-gram rate and mean copied-span length (Summary Loop Fig. 4 style), extractive coverage/density (Roit report these).
  - Outcome/decision focus: share of summaries stating a decision/plan/outcome, judged by a fixed rubric classifier blind to arm.
  - Speaker naming: third-person with names vs "Person A".
- Prediction from the literature, to be tested: discrimination pressure favours *distinguishing details* (names, numbers, rare entities). That may diverge from SAMSum's outcome focus (DiscriTune drift) rather than converge on it.

**Hack guards**
- Null baselines: score discrimination and QA also with an empty or generic summary and subtract (Summary Loop, InfoSumm normalization). This removes questions answerable from world knowledge and distractor sets solvable by surface cues.
- Name / rare-token shortcut: SAMSum dialogues carry speaker names, so a summary that just lists names can identify its dialogue. Consider a name-masked discrimination check, or distractors that share speaker names. This is an inference; not tested in the literature.
- Distractor difficulty: nearest-neighbour distractors can be near-duplicates. Cap the maximum similarity (DiscriTune used cosine ≤ 0.8) and log per-item difficulty.
- Frame filling / template prompts: Summary Loop's position-word-frequency detector (>50% at one position over the last 100 outputs) transfers to prompt-level checks of generic frames ("A and B talk about ...").
- Repetition (3-gram repeat) and unfinished-sentence checks; fluency or grammar score to catch keyword lists (Luo: fluency drops "abruptly" as λ rises).
- Copy guard: cap copied-span length or extractive density (blog copy hack; SEQ3 copies the start of the input).
- NLI gate: entailment alone rewards shorter, vaguer summaries (Roit). Use MiniCheck as a gate with a fixed threshold, not as an additive reward, and check that pass rates do not rise only through shortening.
- Consistency or agreement signals can reward off-task output (USP). Keep a task-format check.
- QA reward: model may add "vivid and unnecessary detail" that raises confidence without accuracy (blog). Score answer correctness, not judge confidence.
- Keep test ROUGE out of the loop; use it only for the final comparison (consistent with project practice).

## Could not verify

- TED (unsupervised summarization with theme modeling and denoising): not opened.
- "SEAL" as a label-free summarization reward paper: not identified.
- Böhm et al. details beyond title/venue: [prior knowledge, not re-fetched].
- WikiTransfer (Fabbri et al. 2021) behaviour: known here only via InfoSumm's description.
- Liu et al. 2018 self-retrieval captioning: header only.
- TextGrad, PromptWizard, LCP, StraGo, PMPO, Feedback Descent venues: unverified.
- SEQ3 ablation numbers could not be reliably mapped from the extracted table text and are not cited.
- Whether Topic-guided RL's L_exp comes from reference summaries: not checked.
