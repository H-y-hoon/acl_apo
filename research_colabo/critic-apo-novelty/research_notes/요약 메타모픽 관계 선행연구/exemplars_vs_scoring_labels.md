# Labels as exemplars vs labels as scoring signal in black-box APO (SAMSum / Llama-3.1-8B context)

## Scope note

- Collected: 2026-12-10. All quotes below were checked verbatim against pdftotext output of the PDFs saved in
  `<session scratchpad, not kept>/`
  (2026-12-10 원문 확인). For each quote: file + a grep-able string (`grep -a -F "<string>" <file>`).
- Sources actually opened (full PDF text):
  | Paper | arXiv id / version read | Venue | Venue status |
  |---|---|---|---|
  | Wan, Sun, Nakhost, Arık, "Teach Better or Show Smarter? On Instructions and Exemplars in APO" | 2406.15708v2 (6 Nov 2024; "Expanded version of the NeurIPS 2024 paper") | NeurIPS 2024 | **verified** (neurips.cc/virtual/2024/poster/95758 opened) |
  | Opsahl-Ong et al., "Optimizing Instructions and Demonstrations for Multi-Stage LM Programs" (MIPRO) | 2406.11695v2 | EMNLP 2024 | author-stated (arXiv comment) |
  | Wu, Lin et al., "Prompt Optimization with EASE?" | 2405.16122v2 | NeurIPS 2024 | author-stated (PDF footer; arXiv comment does not state venue) |
  | Agarwal et al., "Many-Shot In-Context Learning" | 2404.11018v3 | NeurIPS 2024 (Spotlight) | author-stated |
  | Min et al., "Rethinking the Role of Demonstrations" | 2202.12837v2 | EMNLP 2022 | **verified** (aclanthology.org/2022.emnlp-main.759 opened) |
  | Long et al., "Does In-Context Learning Really Learn? Rethinking How LLMs Respond and Solve Tasks via ICL" | 2404.07546v2 | COLM 2024 | author-stated (PDF header) |
  | Tang, Puduppully, Liu, Chen, "In-context Learning of LLMs for Controlled Dialogue Summarization" | ACL Anthology 2023.newsum-1.6 (pp. 56–67) | NewSum Workshop 2023 | **verified** (official Anthology PDF) |
  | Yang et al., "Large Language Models as Optimizers" (OPRO) | 2309.03409v3 | ICLR 2024 | author-stated |
  | Agrawal et al., "GEPA: Reflective Prompt Evolution Can Outperform RL" | 2507.19457v2 | ICLR 2026 (Oral) | author-stated |
  | Cui et al., "SEE: Strategic Exploration and Exploitation for Cohesive In-Context Prompt Optimization" (formerly PhaseEvo) | 2402.11347v2 | ACL 2025 | author-stated |
  | Wang et al., "One Prompt is not Enough: Mixture-of-Expert Prompts" (MoP) | 2407.00256v1 | ICML 2024 | author-stated (only grepped, not read in depth) |
- Verification level: targeted reading (abstract, results/discussion sections relevant to the questions, grep for
  summarization / validation size / overfitting). Not every table read. MoP and SEE only skimmed.
- Our own numbers (Llama-3.1-8B, SAMSum, one seed, test ROUGE-1) are taken from the task brief, not re-checked here.

---

## Q1. Instruction optimization (IO) vs exemplar optimization (EO) and their combination

**Takeaway.** The two direct comparisons (Wan et al. 2024; MIPRO 2024) both find exemplars/demos give larger and
better-generalizing gains than instruction optimization, and the combination is best. Neither includes
summarization or any free-form generation task with a reference-overlap metric; GEPA (2025/26) reports the reverse
trend with stronger models and reflective feedback, again without summarization.

**Cited findings.**
- Wan et al. (2406.15708v2). Setting: PaLM 2 / Gemini 1.0 Pro / Gemini 1.5 Flash target models, BBH tasks (20% val /
  80% test) plus MMLU; exemplars are *model-generated* correct input–output pairs from the validation set (not gold
  references). Figure 1 average over >20 tasks (PaLM 2): seed instr. no exemplars 60.3 → optimized instr. no
  exemplars 68.1 → initial instr. + optimized exemplars 72.9 → optimized both 76.1.
  - "EO strategies as simple as random search outperforming state-of-the-art IO methods" — `2406.15708.txt`, grep `EO strategies as simple as random search`.
  - Best EO alone >11% vs best IO alone ~8% over seed (Table 2, paraphrased from text near grep `increases the average performance by >11%`).
  - "exemplars generalize better than optimized instructions under all model-task combinations considered" — grep `exemplars generalize better than optimized instructions under all`.
  - High-performing IO prompts often contain copied examples ("quasi-exemplars") that "often contribute more to the performance than the actual instructions" — grep `often contribute more to the performance than the actual instructions`.
- MIPRO (2406.11695v2). Setting: Llama-3-8B task model, GPT-3.5 proposer, 7 tasks (HotPotQA, HoVer, ScoNe, Iris,
  Heart Disease…), 500 train / 500 dev typical. Lesson 1: bootstrapped demos alone significantly beat instruction-only
  (e.g., HotPotQA test 36.1 seed → best 0-shot ~39 vs Bootstrap RS 45.8; Iris test 34.7/56.8 vs 94.1). Lesson 3:
  "Instruction optimization is most important for tasks with conditional rules" (grep `Lesson 3: Instruction optimization is most`). They also write that "strong bootstrapped examples provide information" about reasoning "more than just, say, teaching task format" (grep `strong bootstrapped examples provide information`) — i.e., the authors interpret demos as carrying more than format, on reasoning tasks.
- EASE (2405.16122v2). Exemplar *selection/ordering* via NeuralUCB; joint instruction+exemplar optimization
  improves most tasks; key insight: "exemplar selection in in-context learning is more crucial for downstream tasks that the LLM" has limited knowledge about (grep `exemplar selection in in-context learning is more crucial`). Tasks: Instruction Induction + synthetic rule-based/"out-of-distribution" tasks; no summarization found by grep.
- SEE / PhaseEvo (2402.11347v2): randomly adding two few-shot examples to OPRO/EvoPrompt instructions helped only 1/4 and 2/4 BBH tasks (Table 4; paraphrased) — argues demos and instructions must be optimized jointly. BBH/detection/instruction-induction only.
- GEPA (2507.19457v2): with Qwen3-8B and GPT-4.1-mini, instruction-only GEPA beats MIPROv2 (joint instr.+demos); "Reflective prompt evolution enables instruction-optimization alone" to outperform joint optimization (grep `Reflective prompt evolution enables instruction-optimization alone`). Tasks: HotpotQA, IFBench, HoVer, PUPA, AIME, LiveBench-Math; GEPA uses textual feedback functions, not only scalar scores.

**Inferences (labeled).**
- [Inference] Our pattern (+0.082 ROUGE-1 from 5 gold exemplars vs +0.031 from IO scored on 100 labels) points the same
  way as Wan et al. and MIPRO Lesson 1, but in a new setting (reference-based summarization, gold exemplars, 8B model).
- [Inference] GEPA's reversal relies on rich textual feedback and strong models; our IO signal is scalar ROUGE, closer
  to the OPRO/ProTeGi regime where Wan et al. found EO dominates.

**Gaps.** No IO-vs-EO head-to-head found on summarization (SAMSum/XSum/CNN-DM). MoP not read in depth (its task pool
could include generation tasks — 확인 필요).

---

## Q2. Label budget / sample efficiency of the scoring set; demos vs eval set

**Takeaway.** Only one direct validation-size sweep found (Wan et al. App. B.5): IO (ProTeGi) collapses to seed-level
with ~5–10 validation samples while EO is robust. OPRO documents 5–20% train–test gaps and says it needs "tens of
samples". No paper found that explicitly compares "spend N labels as demos vs as eval set". Many-shot ICL on XSum
shows demo-count gains for summarization saturate/peak (~50 shots) for Gemini 1.5 Pro.

**Cited findings.**
- Wan et al. App. B.5: validation split varied {2,4,10,20}% of BBH data; EO is "remarkably robust", the smallest
  splits "correspond to 5 or 10 validation samples" (grep `correspond to 5 or 10 validation samples`), and "ProTeGi dropped to a performance no better" than the seed instruction (grep `ProTeGi dropped to a performance no better`). On MMLU (small val splits) IO raised validation accuracy but did not transfer to test (Sec. 4, Fig. 4).
- OPRO (2309.03409v3), App. on overfitting: "our training accuracies are often 5%-20% higher than our test accuracies" (grep `our training accuracies are often 5%-20% higher than our test accuracies`); limitation: the training set should contain "tens of samples" (grep `training set at least contains tens of samples`).
- GEPA: claims high sample efficiency in *rollouts* (up to 35x fewer than GRPO), not in labeled examples per se.
- Many-shot ICL (2404.11018v3), Gemini 1.5 Pro, XSum (GEM) 150 test articles, ROUGE-L: "XSum performance declines with more than" 50 in-context examples (grep `XSum performance declines with more than`), with fabricated dates appearing at high shot counts; XLSum (transfer) improves monotonically.

**Inferences (labeled).**
- [Inference] Our 10/30/100-label curve (0.455/0.461/0.480) with train 0.39→0.50 overfit at 10 labels matches the
  Wan B.5 / OPRO picture qualitatively; it adds a generation-task, ROUGE-scored data point.
- [Inference] Our 0→5-shot curve (0.367→0.410→0.435→0.449) is in the low-shot regime, well before the ~50-shot peak
  reported for XSum with a much larger model; not directly comparable (different model, dataset, metric).

**Gaps.** No label-budget sweep (10/30/100) for OPRO/APE/ProTeGi/MIPRO/GEPA on summarization found. No explicit
"labels as demos vs labels as scoring set" allocation study found (two searches). Search was limited (~6 queries).

---

## Q3. Do exemplars mainly transfer style/length (format) rather than content?

**Takeaway.** For classification, Min et al. (2022) showed format/label space/input distribution matter more than
correct labels. For generation, Long et al. (COLM 2024) — which includes SAMSum — show outputs copy demonstration
style and ROUGE falls when demo summaries are restyled; their SAMSum case study describes the model adopting the
"{Person Name} {actions}" short-sentence style. A SAMSum length-control study found telling the model the gold length
has only a minor ROUGE effect. Together these are consistent with "exemplars transfer style beyond length".

**Cited findings.**
- Min et al. (2202.12837v2): random labels "barely hurts performance in a range of classification and multi-choice tasks" (`2202.12837.raw.txt`, grep `barely hurts performance in a range of classification`); they state experiments are "limited to classification and multi-choice tasks" and leave generation to future work (grep `limited to classification and multi-choice tasks`).
- Long et al. (2404.07546v2): "ICL functions similarly to detailed instruction" for label space/format (grep `ICL functions similarly to detailed instruction`); in generation "the LLM responses also mimic the text style of demonstrations" (grep `mimic the text style of demonstrations`). SAMSum, 5 random demos, ROUGE-L (Table 1, `2404.07546.layout.txt`): ChatGPT 0-shot 25.50 → ICL 28.81 → formal-restyled demos 26.74; GPT-3 26.40 → 32.29 → 27.57; Mistral 22.68 → 30.12 → 27.53; Llama2 24.97 → 28.89 → 27.97. Case study: "ICL prompts the model to adopt a writing style characterized" by short "{Person Name} {actions}" sentences (grep `ICL prompts the model to adopt a writing style characterized`).
- Tang et al. (NewSum 2023, SAMSum, ≤3 random demos, prompt states the gold summary's word count): "Length control has a minor impact on ROUGE scores" (`newsum2023-1.6.txt`, grep `Length control has a minor impact on ROUGE scores`); "The impact of length signals is relatively minor" vs keyword signals, though length distribution aligns better (grep `impact of length signals is relatively minor`).
- Many-shot ICL App. A.8 (XSum): the 1-shot output is a multi-sentence paraphrase, while 5-shot output is a one-sentence XSum-style summary close to the reference (illustration in the paper, `2404.11018.txt`, grep `Many-Shot ICL: Hallucinations on Summarization`).
- Counterpoint: MIPRO authors infer demos carry reasoning information "more than just, say, teaching task format" (reasoning tasks, not summarization).

**Inferences (labeled).**
- [Inference] Our "about 20 words" instruction (+0.016) vs 5 exemplars (+0.082) parallels Tang et al.: length alone
  explains little; the exemplar gain is more plausibly style (SAMSum third-person "Name does X" phrasing, vocabulary),
  which ROUGE-1 rewards — consistent with Long et al.'s SAMSum case study. Whether the transferred part is
  content or style is not isolated in our runs (확인 필요: e.g., restyled or content-shuffled exemplars).

**Gaps.** No summarization study found that ablates exemplar *content* (wrong-dialogue summaries) vs *style*
directly with an 8B model; Long et al. ablate style only, with 2023-era models.

---

## Is our finding new, and how to position it  [Inference — not a cited claim]

- The qualitative direction ("exemplars beat instruction optimization; IO overfits small scoring sets") is **not
  new**: Wan et al. (NeurIPS 2024) and MIPRO (EMNLP 2024) report it on BBH/MMLU/multi-hop QA, and Wan et al. App. B.5
  shows IO failing at 5–10 validation labels.
- What appears **not covered** in the sources opened: (1) a reference-based summarization setting (SAMSum, ROUGE)
  where labels are gold human summaries rather than model-bootstrapped outputs; (2) a framing in terms of a fixed
  *label budget* — the same N gold labels spent as exemplars vs as the scoring set — with explicit per-label
  efficiency (≈ +0.016/label for the first 5 as exemplars vs ≈ +0.0003/label for 100 as scorer, our one-seed numbers);
  (3) the link to style transfer: a length-only instruction recovers little, suggesting exemplars carry stylistic
  information that a scalar-ROUGE-driven instruction optimizer fails to articulate.
- Suggested positioning: "replication + extension of Wan et al./MIPRO to reference-based dialogue summarization,
  with a label-allocation view", not a novel discovery. Cite Long et al. (COLM 2024) and Tang et al. (NewSum 2023)
  for the style/length mechanism. Caveats to state: single seed, single task model, ROUGE-1 only; GEPA indicates the
  ranking may flip with feedback-rich reflective IO and stronger models.
- Cheap checks that would strengthen it (suggestions): exemplars with restyled summaries (Long et al. protocol);
  instruction optimizer allowed to see the 5 gold exemplars (does it write the style into the instruction, as the
  "quasi-exemplar" finding predicts?); 5 labels as scorer vs 5 as exemplars at equal budget.
