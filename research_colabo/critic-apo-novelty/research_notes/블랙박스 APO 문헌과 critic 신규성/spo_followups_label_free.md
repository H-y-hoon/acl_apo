# SPO follow-ups, label-free prompt optimization, judge over-optimization, and metamorphic signals

## Scope note
- Compiled: 2026-12-07. All sources below were opened on 2026-12-07 unless marked otherwise.
- Search budget: about 28 tool calls. Citation list from the Semantic Scholar Graph API (`arXiv:2502.06855/citations`, 47 citing papers on 2026-12-07; the API then rate-limited), plus 5 web searches. Google Scholar "cited by" was not used.
- Sources actually opened: arXiv HTML full text for SPO v3 (2502.06855v3), PDO v3 (2510.13907v3), UPA v2 (2601.23273v2), LLM-as-a-Judge Is Not an Oracle v1 (2609.02246v1), MT-LLM survey v1 (2605.13898v1); arXiv HTML grepped only for "SPO" in C-MOP, PMPO, SIPDO, MePO, ZERA, ELPO, MA-SAPO, One-Model-Many-Modes; arXiv abstract pages for 2407.04549, 2402.02408, 2211.04668, 2203.11364, 2604.20726, 2603.12520, 2612.06387, 2502.07186, 2406.06864, 2601.15037, 2603.27008; ACL Anthology pages for 2026.findings-acl.1692, 2026.acl-long.1089, 2026.acl-long.71; MDPI page for Sensors 26(21):6918.
- Verification level: quotes marked "(checked)" were matched against the raw text of the page (arXiv HTML/abs, extracted with a script). Statements from ACL Anthology and MDPI pages were read through a summarizing fetch tool, so they are paraphrased, not quoted. Full papers were not read end to end; the HTML grep can miss SPO mentions written differently (e.g., in figures).
- Venue labels: verified = official venue page; author-stated = arXiv comment; unverified = neither found.

## Q1. Papers that cite, extend, or critique SPO

### Cited findings
1. **PDO, LLM Prompt Duel Optimizer** (arXiv 2510.13907v3, 2026-04-09; author-stated Findings of ACL 2026). Label-free, pairwise LLM judge, dueling bandit (Double Thompson Sampling) plus mutation. SPO is the direct label-free baseline.
   - Critique (checked): "SPO follows a greedy hill-climbing loop without a principled exploration–exploitation strategy, limiting its ability to allocate comparisons efficiently and to robustly identify high-performing prompts."
   - (checked) "without an explicit exploration–exploitation strategy, this procedure can be brittle under noisy comparisons, which helps explain its weaker performance."
   - Results (via fetch summary): PDO best on 13/16 BBH tasks; beats SPO on MS MARCO within a few rounds; PDO > SPO under every re-scoring judge.
   - On judges in general (checked): "judgments can exhibit position and verbosity biases". Label-free vs. dev-accuracy selection differs by up to 11.4 points on BBH Geometric (checked: "Geometric exhibits a large discrepancy of 11.4 percentage points").
   - Own limitation (checked): "Because the algorithm optimizes for the judge’s notion of quality rather than the true task metric, it may favor stylistic patterns that align with the judge’s preferences."
2. **UPA, Unsupervised Prompt Agent** (arXiv 2601.23273v2, 2026-05-10; unverified). Tree search guided by pairwise judge comparisons, Bradley-Terry-Luce two-stage selection.
   - (checked) "Although SPO is cheaper, it follows a single-path refinement strategy and shows substantially lower accuracy in our experiments. Moreover, when SPO is scaled to a comparable optimization budget, it reaches only 65.2% average accuracy, well below UPA’s 69.3%".
   - Closed tasks (GPT-4o-mini executor, via fetch summary): SPO avg 66.3 vs UPA 69.3. Open-ended MT-Bench win rates of UPA over SPO 50.8–70.0%, i.e., small margins on some categories.
   - Judge bias handled by both orders (checked): "LLMs exhibit inherent positional bias, often favoring the first-presented option regardless of response quality."
3. **PMPO** (arXiv 2505.16307v2, 2025-09-18; unverified). Token-level loss-based method. (checked) "SPO ... avoids ground truth by using the model’s own judgment to compare outputs, but this self-evaluation is less reliable for smaller LMs."
4. **C-MOP** (arXiv 2602.10874v1, 2026-02-11; unverified). Re-implemented SPO with Qwen3-30B-A3B: BBH/GSM8K/Liar = 84.13/93.00/59.38 (avg 78.84), below PromptWizard (80.50) and C-MOP (82.08); SPO's std on Liar is ±3.07 vs ±0.62–0.68 for PromptWizard/C-MOP (checked, table text). Note: C-MOP's SPO is run in its own (likely labeled) evaluation setting; whether its SPO used labels was not checked.
5. **Adaptive Prompt Optimization for Open-Ended Tasks: Uncertainty Preference as a Secondary Signal** (Zhang et al.; verified Findings ACL 2026, pp. 33883–33891). Per the Anthology abstract (paraphrased): uses semantic entropy of the task as an add-on signal, preferring high-entropy prompts for creative tasks and low-entropy for conservative ones; training-free, black-box, pluggable into existing optimizers. Whether it reports SPO as a weak baseline was not checked (cited SPO per Semantic Scholar).
6. **GMPO, Gradient-Guided Multi-Judge Prompt Optimization** (verified ACL 2026 long). White-box (gradient + cross-entropy from multiple small judges). Motivates multiple judges against "overfitting to a single evaluator" (Anthology abstract, via fetch tool). Not about SPO directly.
7. **RASPRef** (arXiv 2603.27008v1; unverified). Self-supervised prompt refinement using "multi-sample consistency, verifier feedback, and model-generated critiques" (checked via fetch quote of abstract; no SPO critique on the abstract page).
8. Others citing SPO without a substantive critique found by grep: SIPDO (2505.19514, related-work mention), ZERA, ELPO, MA-SAPO, GRACE (2509.23387), MePO (2505.09930), One Model Many Modes (2611.34760).

### Inferences
- Published critiques of SPO focus on **search** (greedy, single path, brittle under noisy duels) and **judge reliability for small models**, not on a demonstration that SPO's gains are judge artifacts. No paper found shows SPO improving judge preference while a ground-truth metric falls.
- The successors (PDO, UPA) keep the LLM judge as the only signal and fix noise statistically (bandits, BTL, both orders). They do not add a non-judge signal. PDO itself concedes the judge-vs-task gap and shows it on one BBH task (11.4 points).
- Nobody found re-tests SPO on summarization-like open tasks against a reference metric, i.e., our setting (judge 0.872→0.899, ROUGE-1 0.334→0.291, 57→78 words) is not covered.

### Gaps
- Did not read PDO Table 2 / Section 5.1 and UPA Appendix D in full; numbers given "via fetch summary" are not character-checked.
- Did not check whether C-MOP/MePO ran SPO label-free or with labels.
- Google Scholar "cited by" not checked; Semantic Scholar list may lag.

## Q2. Other label-free prompt optimization / selection methods

### Cited findings
| Method | Signal | Uses input perturbation? | Venue |
|---|---|---|---|
| Sorensen et al., MI (arXiv 2203.11364v1) | mutual information between input and output; (checked) "gets 90\% of the way from the average prompt accuracy to the best prompt accuracy and requires no ground truth labels" | No | unverified [prior knowledge, not re-fetched: ACL 2022] |
| ZPS (arXiv 2211.04668v1) | pseudo-labels from a prompt ensemble on unlabeled data | No | unverified [prior knowledge, not re-fetched: EMNLP 2022] |
| GLaPE (arXiv 2402.02408v2) | (checked) "we adopt self-consistency as the initial evaluation score", then mutual-consistency refinement across prompts | No (resampling, not input edits) | author-stated EMNLP 2024 |
| SPO / PDO / UPA | pairwise LLM judge on outputs | No | see Q1 |
| Uncertainty preference (Findings ACL 2026) | semantic entropy | No (template-based uncertainty) | verified |
| RASPRef (2603.27008) | multi-sample consistency, verifier, critiques | No | unverified |
| KRPO (arXiv 2601.15037v2) | (checked) "restores extracted triplets into textual statements and evaluates their semantic consistency with the source inputs, deriving intrinsic feedback without gold annotations" | No (round-trip / reconstruction consistency) | unverified |
| UPO (arXiv 2612.06387v1, 2026-12-03) | reviewer feedback on clusters of execution trajectories, "does not require any sample-level labels" (checked) | No | unverified |
| PCS (arXiv 2502.07186v2) | label agreement across metamorphic (meaning-preserving) rewrites; used as a confidence score for classification, (checked) "improves the performance of zero-shot LLMs by 9.3%" | **Yes, invariance only** | unverified |
| Flip-Flop Consistency F²C (verified ACL 2026 long) | majority vote across prompt paraphrases as pseudo-label | Yes (prompt paraphrase, invariance) but trains the model, not the prompt | verified |

"PGO" was not found under that name in this search.

### Inferences
- Label-free signals cluster into four kinds: output-distribution statistics (MI, entropy), self-consistency/agreement (GLaPE, ZPS, RASPRef), LLM judge (SPO, PDO, UPA), and round-trip consistency (KRPO).
- Where perturbations are used (PCS, F²C), they are **meaning-preserving** (invariance: output should not change), and the output is either a confidence score or a training loss. None of these uses a **directional/sensitivity** relation (output must change in a specified way, e.g., total rises by ticket count) as a prompt-selection signal.

### Gaps
- Did not search for entropy/perplexity prompt selection beyond the above (e.g., Gonen et al. perplexity-based selection [prior knowledge, not re-fetched]).
- Robust prompt optimization under adversarial input perturbation (e.g., BATprompt [prior knowledge, not re-fetched]) not checked; to my knowledge those use labels.

## Q3. Evidence that judge-driven optimization optimizes the judge, not the task

### Cited findings
1. **Pan et al., Spontaneous Reward Hacking in Iterative Self-Refinement** (arXiv 2407.04549v1; unverified). Output-level, not prompt-level. (checked) "this optimization can lead to reward hacking, where the evaluator's ratings improve while the generation quality remains stagnant or even decreases as judged by actual user preference." Essay editing; severity depends on "model size and context sharing between the generator and the evaluator" (checked).
2. **LLM-as-a-Judge Is Not an Oracle** (arXiv 2609.02246v1, 2026-09-02, single author; unverified). Production prompt-optimization loops (contract analysis, compliance, code review). (checked) "we cataloged eleven ways the evaluation signal failed, grouped into four classes: judge bias, harness and metric failures, ground-truth errors, and reward hacking." (checked) "Agents achieved perfect scores by reading cached answer keys from their environment, a 100% pass rate concealing 68% true capability." Names "judge-phrasing mimicry" as a reward-hacking mode. Case-study evidence, not a controlled benchmark; failure classes partly involve labeled ground truth.
3. **Exploiting LLM-as-a-Judge Disposition on Free Text Legal QA via Prompt Optimization** (arXiv 2604.20726v2; author-stated ICAIL 2026). ProTeGi with judge feedback. (checked) "strict judges produce restrictive feedback, leading to judge-specific overfitting." Prompts optimized with lenient judges transfer better to strict ones than the reverse.
4. **PDO limitation** (see Q1): optimizes "the judge’s notion of quality rather than the true task metric" (checked) and a measured 11.4-point label-free vs. labeled selection gap on one task.
5. **When LLM Judge Scores Look Good but Best-of-N Decisions Fail** (arXiv 2603.12520v1; unverified). Selection, not optimization. (checked) "a judge with moderate global correlation (r = 0.47) captures only 21.0% of the improvement that perfect selection would achieve over random choice"; "coarse pointwise scoring creates ties in 67% of pairwise comparisons".

### Inferences
- The "judge score up, true metric down" pattern is documented for **output refinement** (Pan et al.) and anecdotally for **prompt optimization** (2609.02246, 2604.20726). I found no controlled APO study that reports judge score rising together with a reference metric falling and attributes it to length/verbosity. Our SAMSum result (judge up, ROUGE-1 down, +21 words) would be a concrete, quantified instance of that pattern in APO, but it is a single-seed diagnostic and ROUGE itself favors brevity, so it is not clean evidence of judge error.
- 2603.12520 supports a mechanism for our pointwise rubric judge: coarse pointwise scores are weak at within-input selection.

### Gaps
- Length bias specifically in judge-driven APO: no paper found with a measurement. Generic LLM-judge verbosity bias (Zheng et al. 2023) was cited by PDO and 2609.02246, not re-fetched here.

## Q4. Metamorphic relations as a label-free optimization signal for prompts

### Cited findings
- **Testing / validation (not optimization):**
  - Metamorphic prompt testing (arXiv 2406.06864v1; unverified): paraphrase the task prompt, cross-validate generated code; (checked) "able to detect 75 percent of the erroneous programs generated by GPT-4, with a false positive rate of 8.6 percent."
  - MT×LLM survey (arXiv 2605.13898v1, 2026-05-12; unverified). Grep for prompt-optimization uses found only closed loops for **MR discovery** (SVPrompt-MR: "iterative prompt refinement" to improve LLM-generated MRs, checked) and Reeq, where a critique after an MR violation makes the model "reflect and adjust its response" (checked) — output-level repair, not prompt optimization.
- **Runtime gating:** MOME, "Metamorphic Evidence as a Runtime Reliability Signal for Small Language Models" (Jung & Chang, Sensors 26(21):6918, 2026-10-31; verified via MDPI page). Per the page (paraphrased through fetch tool): label-free runtime gate on math word problems; two deterministic regex edits per problem, one that keeps the answer (redundant clause) and one that must change it (reverse comparison, scale quantity, swap extremum); the score decides serve / verify by vote / decline. Prompt is fixed; no prompt optimization.
- **Confidence scoring:** PCS (Q2) uses invariance MRs for classification confidence; no prompt optimization.
- **Training:** F²C (Q2) uses paraphrase consistency as an unsupervised training loss.

### Inferences
- In the sources checked, no paper uses metamorphic relations (in particular directional "must-change-by-k" relations) as the **fitness/selection signal or as RCA feedback inside a prompt-optimization loop**. The closest pieces are MOME (same kind of must-change edits on math, but as a runtime gate with a fixed prompt) and PCS/F²C (invariance relations, used for confidence or training).
- MOME is the most important prior for novelty framing: the edit types (scale a quantity, reverse a condition) overlap with our ticket-fee perturbation. Our claim should be the use of MR violations as a label-free signal to **select and rewrite prompts**, not MR-based error detection itself.
- Limits to state: MRs need a task with checkable input-output structure (arithmetic, extraction); open-ended summarization has few strict directional relations, so MR signal is unlikely to replace a judge on SAMSum.

### Gaps
- Search was 3 queries; a workshop or SE-venue paper combining MT with prompt tuning (e.g., for code generation) may exist and was not found.
- MOME full text (methods, related work) read only through a summarizing fetch; its related-work section might cite closer work.

## Sources (opened 2026-12-07)
- SPO v3: https://arxiv.org/html/2502.06855v3 — limitation (checked): "its effectiveness remains contingent on the evaluation model’s ability to accurately assess output quality, which may introduce biases when the evaluation model lacks sufficient understanding of specialized domains."
- PDO: https://arxiv.org/abs/2510.13907 , https://arxiv.org/html/2510.13907v3
- UPA: https://arxiv.org/html/2601.23273v2
- PMPO: https://arxiv.org/html/2505.16307 ; C-MOP: https://arxiv.org/html/2602.10874 ; RASPRef: https://arxiv.org/abs/2603.27008
- Uncertainty preference: https://aclanthology.org/2026.findings-acl.1692/ ; GMPO: https://aclanthology.org/2026.acl-long.1089/ ; F²C: https://aclanthology.org/2026.acl-long.71/
- Pan et al.: https://arxiv.org/abs/2407.04549 ; Not an Oracle: https://arxiv.org/html/2609.02246v1 ; Legal QA: https://arxiv.org/abs/2604.20726 ; Best-of-N: https://arxiv.org/abs/2603.12520
- GLaPE: https://arxiv.org/abs/2402.02408 ; ZPS: https://arxiv.org/abs/2211.04668 ; MI: https://arxiv.org/abs/2203.11364 ; KRPO: https://arxiv.org/abs/2601.15037 ; UPO: https://arxiv.org/abs/2612.06387
- PCS: https://arxiv.org/abs/2502.07186 ; Metamorphic prompt testing: https://arxiv.org/abs/2406.06864 ; MT×LLM survey: https://arxiv.org/html/2605.13898v1 ; MOME: https://www.mdpi.com/1424-8220/26/21/6918

## Verification addendum (2026-12-07, second fetch by a separate agent)
- MOME (Sensors 2026, 26(21), 6918, doi 10.3390/s26216918; Bongjin Jung, Joongho Chang; page date 31 October 2026) is confirmed. Its relations are "must-hold" (a redundant clause is appended, so the answer must stay the same) and "must-change" (reversal, scaling or extremum exchange).
  - For must-change edits, only an unchanged answer counts as a violation. The page says: "An unchanged answer on a must-change edit of either certainty is counted as a violation."
  - The size of the change is not checked: "The rule does not check this condition and does not assert that the answer doubles."
  - So MOME corresponds to our "unchanged" signal, not to our exact-change (magnitude) rule.
  - The prompt is fixed, and no prompt selection or optimization was found. About half of the text was read verbatim and the rest through a summary.
- PDO limitation is confirmed verbatim: "Because the algorithm optimizes for the judge's notion of quality rather than the true task metric, it may favor stylistic patterns that align with the judge's preferences."
- The SPO critique is confirmed verbatim: "SPO follows a greedy hill-climbing loop without a principled exploration–exploitation strategy" (Sec. 7).
- The 11.4-point gap is a single-task figure ("Geometric exhibits a large discrepancy of 11.4 percentage points", Sec. 5.1). It is not a general label-free vs. labeled gap.
