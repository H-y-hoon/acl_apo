# Relations (metamorphic / invariance / counterfactual) as a label-free optimization signal, and how prior work blocks degenerate solutions

**Scope note.**
- **Collected:** 2026-12-09. All quotes below were grepped from `pdftotext` output of the arXiv PDFs downloaded that day. Line-break hyphens were joined. Nothing in this note is a paraphrase presented as a quote.
- **Builds on:** `../summarization-metamorphic-literature-check.md` (2026-12-07), which covers COVERAGE-TRACE, CoCo, METAL, LLMorph, Wang 2022, and short entries for KRPO and PGO. It also builds on `../consensus-score-literature-check.md` (GLaPE, USP, USC, MBR, TTRL entry) and `../unsupervised-perspective-gap-survey.md`. I do not repeat those. Here I re-opened KRPO and PGO only for their degenerate-solution handling and for where labels enter.
- **Question:** which papers use a relation or consistency signal without labels to optimize prompts or train or select outputs? Where do labels still enter? How do they guard against trivial solutions (constant, empty or copy outputs)?
- **Sections actually read** (full PDF downloaded; "read" = the sections listed; the rest only grepped):

| Paper | Version opened | Sections read | Venue label |
|---|---|---|---|
| GPO, Li et al., "Robust Prompt Optimization for LLMs Against Distribution Shifts" | arXiv 2305.13954v3 | Abstract, §1, §2 setup, §3.2 framework, §4.1 setup, §4.3 ablation, §4.4 consistency threshold, Limitations | author-stated "EMNLP 2023 Main" (arXiv comment) |
| PGO/PertBench, Shi et al. | arXiv 2412.18196v3 | §2.1–2.2 benchmark construction, §3.1–3.4 method, eq. 4–6, §4.2 summary-results paragraph | unverified (no comment) |
| KRPO, Jing et al. | arXiv 2601.15037v2 | Abstract, self-evaluation eq. (NLI labels), textual-gradient eqs. 8–9, Limitations | unverified |
| TTRL, Zuo et al. | arXiv 2504.16084v3 | Abstract, §4.2 "Why does TTRL work", §4.3 "When might TTRL fail", related work paragraph | unverified [prior knowledge, not re-fetched: NeurIPS 2025] |
| SRT, Shafayat et al., "Can Large Reasoning Models Self-Train?" | arXiv 2505.21444 (v-number not printed in header) | Abstract, §2 objective, §4 collapse analysis incl. Fig. 7–8 text, Takeaway 2. Appendix I (mitigations) **not read** | unverified ("Preprint, 2025") |
| RLIF / "No Free Lunch", Zhang et al. | arXiv 2506.17219v2 | Abstract and introduction only | unverified |
| Co-rewarding, Zhang et al. | arXiv 2508.00410v3 | Abstract, §1, §3 Co-rewarding-I/II, §4 analysis paragraphs (pseudo-label accuracy, case study) | author-stated "Accepted by ICLR 2026" (arXiv comment and PDF header). ICLR virtual page appeared in search results but was not opened |
| Consistency Training (BCT/ACT), Irpan et al. | arXiv 2510.27062v1 | Abstract, §1, related-work table, §4 jailbreak results paragraph on over-refusal | unverified |
| BCT, Chua et al. | arXiv 2403.05518v3 | Abstract, §3 method and control, §5.3 side effects | unverified ("arXiv Preprint" header) |
| Crome, Srivastava et al., "Robust Reward Modeling via Causal Rubrics" | arXiv 2506.16507v1 | Abstract, §1, §3.4 augmentations, §4 loss (eq. 2), §6.3 neutral ablations | unverified |
| Demir et al., "Aligning Language Models Towards Counterfactual Invariance" | arXiv 2610.22942v1 (16 Oct 2026) | Abstract, §1, §3.1–3.3 objectives, dataset relation labels, Appendix H (mixed training) | unverified |
| NormWorlds-CF / MR-GRPO, Zhang | arXiv 2607.03957v2 (28 Jul 2026) | Abstract, §2 worlds and families, reward definition (eq. 4–6) | unverified |
| CLIFF, Cao & Wang | arXiv 2109.09209v1 | Abstract, §4 objective, §5 negative-sample strategies, Table 5–6 text | author-stated "EMNLP 2021" (arXiv comment) |

- **Search only, not opened:** Cho et al., metamorphic testing of LLMs for NLP (arXiv 2511.02108); the MT×LLM survey (arXiv 2605.13898); "Textual Gradients are a Flawed Metaphor" (arXiv 2512.13598); GC2PO, CE-PO and "Beyond Reward Hacking: Causal Rewards" (2501.09620), seen only as search snippets.
- **Code:** no official repos were checked in this pass, so paper-vs-code differences are unknown.
- **Verification level:** quotes were checked against the PDF text. Venues were checked only through arXiv comment fields, never through official proceedings pages. So nothing in this note is "verified" in the project's sense.

---

## Q1. Prompt optimization with perturbation, consistency or robustness objectives: where do labels enter, and how are degenerate prompts avoided?

### Takeaway
- None of the three prompt-optimization papers is fully label-free end to end, and none uses a directional (must-change) relation.
  - **GPO** needs a labeled source group. Its "consistency" is cross-prompt label agreement, used to pseudo-label the unlabeled target group.
  - **PGO** uses only meaning-preserving perturbations (invariance) and scores prompts by the task metric against gold outputs.
  - **KRPO** is label-free during optimization (source-restoration NLI). It explicitly concedes that its summed score can reward conservative or redundant output and cannot see omissions.
- No paper in this group reports or guards against an empty-output or copy-input degenerate prompt.

### Cited Findings
- **GPO: the problem needs labels.** The problem "requires the prompt optimized over the labeled source group can simultaneously generalize to an unlabeled target group" — [GPO 2305.13954v3](https://arxiv.org/abs/2305.13954)
- **GPO: the consistency signal is pseudo-labeling by agreement across prompts.**
  - K prompts are generated from labeled source splits. Each labels the target inputs, and GPO "select[s] the label with the highest consistency among the K candidate labels for each example".
  - It applies "a consistency threshold T ∈ [0, 1] to only accept the labeled examples that have more than T percent of prompts agreed on the label".
  - The source and filtered target sets are then mixed, and APE is run on them — [GPO](https://arxiv.org/abs/2305.13954)
- **GPO: final selection.**
  - "Top 1 refers to using the single optimized prompt with the best validation performance". The validation set includes pseudo-labeled target data, per the ablation remark that w/o-target variants "still use target group validation data".
  - The consistency signal enters as **data augmentation (pseudo-labels)**, not as a reward on the prompt — [GPO](https://arxiv.org/abs/2305.13954)
- **GPO: guard against noisy pseudo-labels.**
  - The only guard is the agreement threshold. Setting it to 0 ("w/o cons") lowers target performance in all cases but one.
  - Injecting 50% and 90% wrong labels degrades target performance, "emphasizing the importance of labeling accuracy" — [GPO](https://arxiv.org/abs/2305.13954)
- **GPO: tasks.** Sentiment, commonsense QA and DROP, with gpt-3.5-turbo-0301. No summarization or other open-ended generation — [GPO](https://arxiv.org/abs/2305.13954)
- **PGO: the signal is invariance to input perturbations, scored against gold.**
  - In benchmark construction, "y is the standard output".
  - In optimization, "we also use the prompt’s score on the task as the loss function … we select the prompt with the highest score at each iteration". The loss L_opt sums the task loss over the perturbed copies x′₁…x′ₙ (eq. 6).
  - Perturbations are filtered to be meaning-preserving: "We rely on semantic similarity as the evaluation criterion" — [PGO 2412.18196v3](https://arxiv.org/abs/2412.18196)
- **PGO: summarization.** XSum, scored with ROUGE-1/2/L against references. Perturbations are character, word and sentence noise plus semantic rewrites. There is no directional relation and no degenerate-output discussion (none found by grep for trivial/degenerate) — [PGO](https://arxiv.org/abs/2412.18196)
- **KRPO: label-free self-check that feeds text feedback to the optimizer.**
  - The self-check is restoration plus NLI per triplet, `E = NLI(x, h_t̂) ∈ {entailment, neutral, contradiction}`. Figure 2 maps these to +1 / −0.5 / 0.
  - The resulting metrics are turned into textual gradients. One instruction asks for "comprehensive and concise extraction while avoiding under-extraction and redundant generation" — [KRPO 2601.15037v2](https://arxiv.org/abs/2601.15037)
- **KRPO: admitted gaming risk.** "NLI mainly evaluates the faithfulness of generated triplets and cannot directly detect missing relations. Summed scores may encourage conservative extraction or redundant predictions". The stated future work is to "incorporate coverage, redundancy, and confidence into self-evaluation" — [KRPO](https://arxiv.org/abs/2601.15037)
- **KRPO: evaluation.** Gold triplets are used only for the final P/R/F1 reporting ("each sample is extracted twice before and after prompt optimization") — [KRPO](https://arxiv.org/abs/2601.15037)

### Inferences
- **"Robust prompt optimization" (PGO, GPO) is not a label-free quality signal.** In both, robustness is measured by the gold-referenced task metric on perturbed or shifted inputs. A reviewer cannot say "PGO already does label-free INV for summarization". They can say "INV-robust prompt optimization on XSum exists."
- **KRPO's admission is the closest published statement of our risk.** A faithfulness-only (precision-like) self-check rewards saying less. The empty summary is the limit case. This matches the user's concern that an empty summary passes every INV relation.
- **The guards in this group are soft.** GPO thresholds agreement. KRPO puts "avoid under-extraction" into the feedback text. Neither has a hard term that an empty or copy output fails.

### Gaps
- GPO and PGO official code were not checked, so I don't know whether the validation set in code is pseudo-labeled as the paper implies.
- KRPO's exact aggregation (sum vs. mean of +1/−0.5/0) was read off a figure, not an equation.

---

## Q2. RL and fine-tuning with consistency or invariance rewards and no labels: reported reward hacking, collapse to constant outputs, and the fixes

### Takeaway
- **Collapse is documented.** Self-consistency rewards collapse to input-independent constant answers when optimized long enough. SRT shows the same `\boxed{1}` for all prompts. Co-rewarding shows a consensus on "0".
- **KL regularization did not prevent it** in SRT's sweep.
- **Fixes that worked:**
  - a second view: agreement across paraphrased questions, or a slowly-updated EMA teacher (Co-rewarding);
  - anchoring the invariance target to the model's own clean-input output rather than to mutual agreement (BCT);
  - keeping a separate quality reward and comparing arms by reward rather than wording (counterfactual invariance).
- **Invariance training has its own degenerate mode,** over-invariance: ignoring instructions or over-refusing. It was handled by mixing in ordinary task data.

### Cited Findings
- **TTRL: setup.** The reward is agreement with the majority-voted answer on unlabeled math, and the authors claim majority voting "is derived from the model itself and mitigates reward hacking".
- **TTRL: why it works.**
  - Their explanation is the "Lucky Hit": an incorrect prediction still gets the correct (zero) reward as long as it differs from a wrong majority label.
  - Example: "although the initial label estimation through majority voting achieves an accuracy of only 37%, the reward accuracy reaches an impressive 92%".
- **TTRL: failure.** They acknowledge "risk of collapse under certain conditions", tied to hyperparameters and lack of prior knowledge — [TTRL 2504.16084v3](https://arxiv.org/abs/2504.16084)
- **SRT: collapse to a constant.**
  - "prolonged RL with self-reward leads to reward hacking where models learn to maximize training (pseudo-)reward, resulting in sudden and complete performance collapse".
  - Output after collapse: "a very high entropy, essentially random, set of tokens followed by the same “template” final answer (for example, \boxed{1}) that is nearly independent of the input prompt".
  - The authors link this to simplicity bias: "the same final template answer for all prompts" — [SRT 2505.21444](https://arxiv.org/abs/2505.21444)
- **SRT: what did not fix it.**
  - "increasing KL coefficient to incentivize the model to stay close to the base policy also does not mitigate reward hacking, as the training signal from the reward hacked solution is too strong".
  - A lower learning rate only delays collapse.
  - Fewer generations per prompt (noisier votes) slowed collapse.
  - Early stopping, curriculum and a fixed teacher are discussed in Appendix I, which I did not read — [SRT](https://arxiv.org/abs/2505.21444)
- **RLIF (entropy and self-certainty rewards).** Performance improves early, but "when training progresses, performance degrades even below the model before training", and there is "little improvement for instruction-tuned models" — [No Free Lunch 2506.17219v2](https://arxiv.org/abs/2506.17219)
- **Co-rewarding: diagnosis.**
  - Single-view self-rewards fall into a "self-consistent illusion … easily trapped by trivial solutions".
  - "for consensus-based rewards, the policy model can converge to a consistent yet incorrect answer that attains high consensus across rollouts".
  - In their runs, "Majority-Voting exhibits reward hacking by boxing an incorrect answer “0” to pursue consensus", and its pseudo-label accuracy "briefly improves but then collapses to near zero" — [Co-rewarding 2508.00410v3](https://arxiv.org/abs/2508.00410)
- **Co-rewarding-I: fix by a paraphrase view.**
  - The rephrased question's majority answer is the pseudo-label for the original question, and vice versa.
  - The authors say this "promotes semantic invariance, implicitly increasing the difficulty of reaching trivial solutions to obtain the reward (e.g., achieving the arbitrary answers but consistent on single input)".
  - Co-rewarding-II uses an EMA teacher's pseudo-labels instead.
  - Reported results: +3.31% on average over self-rewarding baselines, and 94.01% on GSM8K with Qwen3-8B-Base, above the ground-truth-reward run. All tasks are math or code — [Co-rewarding](https://arxiv.org/abs/2508.00410)
- **Consistency training, Irpan et al. (Gemini 2.5 Flash).**
  - BCT trains "the model to generate the same tokens across two prompts: the original request, which we call the clean prompt, and a wrapped counterpart with inserted cues". The target comes from the model's own clean-prompt response, with no labels.
  - Side effect: "BCT and DPO substantially decrease XSTest and WildJailbreak instruction-following". The authors "expect that appropriate data mixing would address over-refusals" — [Consistency Training 2510.27062v1](https://arxiv.org/abs/2510.27062)
- **BCT, Chua et al.**
  - Described as "an unsupervised fine-tuning scheme that trains models to give consistent reasoning across prompts with and without biasing features", which "does not require gold labels".
  - Over-invariance guard: "A particular failure mode that we can imagine resulting from BCT with the Suggested Answer bias is teaching models to ignore instructions." They tested with MT-Bench and mixed in "10k samples (50% of total) of instruction-following data".
  - Without that data, MT-Bench drops from 8.41 to 8.25 — [BCT 2403.05518v3](https://arxiv.org/abs/2403.05518)
- **Counterfactual invariance, Demir et al.**
  - The paper names the over-invariance risk: "Under-utilizing context can result in decreased helpfulness due to overly general or non-helpful responses".
  - Method: GRPO with the helpfulness reward model kept, plus a cross-arm correction. It compares the two arms "by their reward scores rather than their wording, so harmless paraphrases are not penalized".
  - The invariance term applies only to pairs labeled invariant. Pair labels come from an LLM pipeline following an expert-designed policy, and the reward model was trained on human preferences — [Counterfactual Invariance 2610.22942v1](https://arxiv.org/abs/2610.22942)

### Inferences
- **The documented collapse mode is the one the user fears.** Agreement-type rewards are maximized by an output that does not depend on the input (constant answer, or empty summary).
- **Co-rewarding-I's paraphrase view does not by itself exclude a fully input-independent constant.** A constant answer agrees across paraphrases too. The authors' wording is accordingly hedged ("implicitly increasing the difficulty"). Its stability likely also depends on the math answer space and on Co-rewarding-II's teacher. A summarization analogue would need an explicit input-dependence term, i.e. a DIR relation.
- **Anchoring transfers directly to prompt optimization.** BCT anchors invariance to the model's own output on the unperturbed input, so the target is never chosen by the optimizer. The prompt-level analogue: compare a candidate prompt's summary of perturbed dialogue D′ against the *same prompt's* summary of D. This anchors within a prompt, so it does not stop a prompt that is constant for all D. Another term must still reward content.
- **The SRT result undercuts the usual rescue.** It is evidence that a "stay close to the start" regularizer (KL, here; in prompt space, perhaps an edit-distance or similarity constraint to the initial prompt) does not reliably prevent hacking once a high-reward trivial solution exists.
- **Every successful fix kept an external quality anchor**: the reward model in counterfactual invariance, the instruction-following data in BCT, the teacher or second view in Co-rewarding. None relied on invariance alone.

### Gaps
- SRT Appendix I (early stopping, curriculum, fixed-teacher results) was not read.
- I found no RL or prompt-optimization paper with a label-free consistency reward on **summarization** or other long free-form output. All label-free consistency-reward RL found is math, code or QA with extractable answers. Searches: "metamorphic relations reward reinforcement learning LLM label-free"; "self-rewarding majority vote reward hacking collapse"; "counterfactual invariance reward summarization prompt optimization perturbation consistency".

---

## Q3. Summarization-specific: counterfactual or contrastive training for faithfulness, and perturbation-based rewards for summarizers

### Takeaway
- **CLIFF** perturbs the **summary** side: it builds negatives by editing references with entity swap, mask-and-fill and low-confidence system outputs. It requires reference summaries as positives, so it is not label-free.
- **Prior notes cover the source-side work.** COVERAGE-TRACE does white-box counterfactual swaps of source facts for omission detection. PGO does INV-robust prompts on XSum scored with ROUGE.
- **No label-free, source-side, regeneration-based relation reward or selection score for summarizers was found.**

### Cited Findings
- **CLIFF.**
  - It "leverages both reference summaries, as positive training data, and automatically generated erroneous summaries, as negative training data". The objective is L = L_CE + λ·L_CL over decoder representations.
  - Negative strategies: SwapEnt, MaskEnt, MaskRel, RegenEnt, RegenRel and SysLowCon.
  - Data: XSum and CNN/DM, fine-tuning BART and PEGASUS — [CLIFF 2109.09209](https://arxiv.org/abs/2109.09209)
- **CLIFF and degenerate solutions.**
  - Cross-entropy on references is kept alongside the contrastive term, which anchors output content.
  - Human evaluation reports informativeness as well as factuality win/tie/lose against the cross-entropy model. Table 6, CNN/DM: CL.SysLowCon wins 15.7% and loses 8.7% on informativeness.
  - So the authors checked that faithfulness gains did not come from saying less. There is no explicit empty or short-output analysis — [CLIFF](https://arxiv.org/abs/2109.09209)
- **PGO on XSum.** Prompts robust to perturbed source articles, scored with ROUGE-1/2/L against references (Table 3) — [PGO](https://arxiv.org/abs/2412.18196)
- **COVERAGE-TRACE, CoCo and Wang 2022.** See `../summarization-metamorphic-literature-check.md` §2.1. In short: source-fact counterfactuals as a white-box omission signal for a single summary. Not an optimization signal, and no regeneration.

### Inferences
- **The faithfulness-training literature (CLIFF-style) shows the "say less" failure is a known worry.** It handles it by keeping a reference-likelihood term and by measuring informativeness separately. In a label-free setting the reference term is unavailable, so another content-forcing term must take its place.
- **For SAMSum, the DIR relation on decided facts is that term.** A changed time, place or outcome must appear in the new summary. This forces content in a way an empty summary cannot satisfy.

### Gaps
- I did not search the 2022–2026 faithfulness-RL literature exhaustively, such as RL with QA or NLI rewards for summarization or source-perturbation data augmentation for summarizers. The prior survey notes cover reconstruction and QA rewards. A dedicated search for "counterfactual data augmentation dialogue summarization" was not run.

---

## Q4. Does any work combine INV and DIR relations specifically to block trivial solutions?

### Takeaway
- **Yes, but only with labels, and not for prompt optimization or summarization.**
  - **Crome** trains a reward model with *causal augmentations* (sensitivity: upgrade or degrade one quality attribute) together with *neutral augmentations* (invariance: tie labels). This explicitly fights reward hacking, but it starts from a human preference dataset and an oracle LLM.
  - **NormWorlds-CF's MR-GRPO** rewards correct prediction of both invariant and change relation families, with partial credit and "emptiness" terms. Its labels come from a deterministic solver.
  - **Demir et al.** split counterfactual pairs into invariant, dependent and agnostic. They apply the invariance objective only to invariant pairs and evaluate dependent pairs for over-invariance. They explicitly decline to train a DIR objective because "dependence has no single formal target".
- I found no label-free INV+DIR combination used as a prompt-optimization signal.

### Cited Findings
- **Crome: what it does.**
  - Abstract: "(1) Causal Augmentations, which are pairs that differ along specific causal attributes, to enforce sensitivity along each causal attribute individually, and (2) Neutral Augmentations, which are tie-label pairs varying primarily in spurious attributes, to enforce invariance along spurious attributes".
  - The loss is preference loss on D_pref ∪ D_causal plus λ times a tie loss "encouraging Δ12 ≈ 0 for tie-labeled pairs" (λ = 1).
  - Attributes come from "querying an oracle LLM".
  - The ablation includes "causal only augmentations, with no neutrals (C)". The takeaway is that "causal upgradations and degradations, along with IQN produces the most robust and generalizable reward models".
  - Evaluation: RewardBench, WildGuardTest, GSM8K Best-of-N. No summarization task — [Crome 2506.16507v1](https://arxiv.org/abs/2506.16507)
- **Crome: what it says about neutrals.** On paraphrase neutrals: "the central issue here is that C(Ã) may inadvertently vary during a rewrite". This is the same risk as an INV edit that accidentally changes content — [Crome](https://arxiv.org/abs/2506.16507)
- **NormWorlds-CF: relation families.**
  - The edits in each world are: removing a priority edge changes the verdict; removing a fact changes it; "adding an irrelevant fact should leave the certificate invariant".
  - Gaming example: "an output that flips the answer-change field but invents a change relation on an invariant edit can be credited by answer-only reward, penalized by sparse exactness, and only partly credited by MR-GRPO through family and emptiness terms".
  - All scoring is deterministic: "never an LLM judge" — [NormWorlds-CF 2607.03957v2](https://arxiv.org/abs/2607.03957)
- **Demir et al.: why they skip a DIR objective.** "Unlike invariance, dependence has no single formal target. A dependent response can differ from its counterpart in many valid ways, and no one definition says how it should change. For this reason, we apply a mitigation objective only to invariant pairs and train dependent and demographic-free examples on the standardized Skywork reward".
- **Demir et al.: dependent-rubric guard.** The rubric "lowers the score when a response avoids the question, gives a generic answer, replaces relevant information with a stereotype, or refuses without reason".
- **Demir et al.: result.** The mitigated models "keep dependent response quality near the initializer" — [Counterfactual Invariance](https://arxiv.org/abs/2610.22942)
- **BCT and Consistency Training as implicit pairing.** Neither uses a DIR relation. Both counterbalance invariance with ordinary task data (instruction-following mix; the suggested SFT on harmless-looking prompts) — [BCT](https://arxiv.org/abs/2403.05518); [Consistency Training](https://arxiv.org/abs/2510.27062)

### Inferences
- **The principle "INV alone is gameable, so pair it with a sensitivity term" is published.** Crome states it for reward models, and NormWorlds-CF for structured outputs. A reviewer would not accept it as a new idea. The new part would be the label-free, black-box, prompt-level instantiation for summarization.
- **Demir et al.'s reason for skipping DIR is the point the user's design answers.** For open-ended text, "how should it change" is underspecified. A type-matched fact swap on SAMSum (time, place, quantity, decided outcome) gives a narrow, mechanically checkable DIR target: the new value appears and the old one is gone. That is closer to NormWorlds-CF's solver-checkable change fields than to free-form dependence. It is a defensible differentiator, but only for "decided-fact" content.
- **INV edits must preserve content, and this is fragile.** Crome's warning about paraphrase neutrals carries over to rename and chit-chat drops. The relation validity of each perturbation needs a check, such as a filter or a sample audit, or the INV score measures perturbation noise.

### Gaps
- I did not find whether Crome's code differs from the paper (repo not checked).
- No paper found reports a head-to-head of INV-only vs. INV+DIR as a *label-free* optimization signal. Crome's "C only" vs. "C+neutral" ablation is labeled and runs in the opposite direction: it adds INV to DIR.

---

## Q5. What a reviewer would say is already done vs. new in "metamorphic relations as a label-free prompt-optimization signal for summarization, designed to resist gaming"

### Takeaway
- **Already done (cite these):**
  - INV-robust prompt optimization, including on summarization (PGO; labeled).
  - Label-free consistency signals inside prompt optimizers (GPO pseudo-labels; GLaPE; KRPO).
  - INV+DIR augmentations to resist reward hacking (Crome; labeled).
  - Selective invariance with dependent-pair checks (Demir et al.).
  - MR-family rewards (NormWorlds-CF; solver labels).
  - Documented collapse of label-free agreement rewards to constant outputs, and fixes for it (SRT, Co-rewarding).
- **Plausibly new (narrow):**
  - black-box, regeneration-based INV+DIR relations on the *source dialogue*,
  - used as the *label-free* score or feedback of an iterative prompt optimizer,
  - for *summarization*,
  - with explicit degenerate-prompt controls (empty, copy, constant).
- **Strength of the novelty claim:** moderate as a gap, weak as an idea. The contribution would have to be empirical: does it beat judge-only and consensus selection on test ROUGE without being gamed?

### Cited Findings
- INV-robust summarization prompt optimization with gold ROUGE — [PGO](https://arxiv.org/abs/2412.18196)
- Label-free consistency used in a prompt optimizer:
  - for extraction, with an admitted conservative-output bias — [KRPO](https://arxiv.org/abs/2601.15037)
  - as cross-prompt pseudo-labels for classification — [GPO](https://arxiv.org/abs/2305.13954)
- Sensitivity plus invariance pairs against reward hacking — [Crome](https://arxiv.org/abs/2506.16507)
- Label-free agreement rewards collapse to input-independent outputs; KL does not fix it — [SRT](https://arxiv.org/abs/2505.21444); [Co-rewarding](https://arxiv.org/abs/2508.00410)
- "Dependence has no single formal target" in open-ended generation — [Counterfactual Invariance](https://arxiv.org/abs/2610.22942)
- A search for "metamorphic" combined with prompt optimization found no paper using MRs as the optimizer's signal. Results were only testing work (e.g. Cho et al., arXiv 2511.02108, not opened) and a practitioner blog post — [search result: arXiv 2511.02108](https://arxiv.org/abs/2511.02108)

### Inferences
- **Likely reviewer objections, interpretation.** Each objection below is paired with the prior paper that motivates it.
  1. *"Relation scores are gameable: show the empty, copy and constant prompts lose."*
     Motivated by SRT, Co-rewarding and KRPO's limitation. The design needs fake prompts in the candidate pool and a pre-registered check that they rank last.
  2. *"Why not just the judge, or just consensus?"*
     The user's own drift result (longer summaries, falling ROUGE) and the SPO empty-output collapse are the motivation. Baselines must include judge-only and consensus selection.
  3. *"Is the DIR target well defined?"*
     Demir et al. argue it is not, for open text. Answer: restrict DIR to type-matched decided facts with mechanical checks, and report the paraphrase miss rate. COVERAGE-TRACE reports the same wording problem (see the prior note).
  4. *"Are the INV edits really meaning-preserving?"*
     Motivated by Crome's paraphrase-neutral caveat. Answer: validate the edits, e.g. a judge or rule check on a sample, and report the invalid-edit rate.
  5. *"Length confound."*
     A longer summary passes more DIR swaps. The prior note recommended a fixed length budget. KRPO and CLIFF show the opposite pull (faithfulness-only rewards favor saying less). Report the length trajectory.
- **Design implications from what worked elsewhere, interpretation:**
  - Score DIR and INV on the *same* dialogue. Combine them so that failing either fails the item, e.g. a product or min rather than a sum. This mirrors Crome's joint loss and MR-GRPO's family-plus-emptiness terms.
  - Anchor INV to the same prompt's own unperturbed output (BCT).
  - Keep a weak quality anchor such as the judge or a length spec, as in Demir et al.'s retained reward model.
  - Do not rely on staying close to the initial prompt as the sole guard (SRT's KL result).

### Gaps
- **Search coverage is limited.** About 4 web searches plus 13 papers were opened this session, so absence claims ("not found") rest on a small search.
- **Not checked:** GC2PO, CE-PO and "Beyond Reward Hacking: Causal Rewards" (arXiv 2501.09620), seen only as snippets. They may contain related counterfactual-reward designs for reasoning.
- **No venue was verified** on an official proceedings page in this pass.
