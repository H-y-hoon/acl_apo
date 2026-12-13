# ZERA: principle-based critique (gap check against the Jiyul PoC)

**Scope note**
- Collected 2026-10-31. Triggered by the user asking about a "ZEPA" paper that proposes critique rules. No paper named ZEPA was found; ZERA matches the description.
- Sources actually opened (2026-10-31):
  - arXiv 2509.18158 abstract page and HTML full text (v1, 2025-09-17; the only version). Read through a fetch-and-summarize tool; the quotes below are the short spans that tool returned verbatim, not a full read of the PDF.
  - ACL Anthology page 2025.emnlp-main.1190.
  - Official code: github.com/younatics/zera-agent, latest commit 40267c46 (2026-04-28), MIT license. The six prompt templates in `agent/prompts/` were downloaded and read in full.
- Not checked: the PDF appendix tables (A.1, A.2), how `agent/core/` aggregates scores and selects the reported prompt.
- Venue: EMNLP 2025 Main. **Verified** (ACL Anthology, pp. 23323–23337, DOI 10.18653/v1/2025.emnlp-main.1190). "Oral" is **author-stated** (arXiv comment).
- Authors: Seungyoun Yi, Minsoo Khang, Sungrae Park (Upstage AI Research).

## What the paper says (source)

- Loop: the task LLM answers sampled inputs with the current prompt; Principle-based Critique Generation (PCG) evaluates the outputs; Meta-cognitive Prompt Refinement (MPR) writes a new prompt and task description (Sec. 3.2–3.5).
- Eight principles (Table 1): Meaning Accuracy, Completeness, Expression Style, Faithfulness, Conciseness, Correctness, Structural Alignment, Reasoning Quality.
- PCG gives "a score [1-10] per principle" and "a real-valued weight in the range [0-1]" (Sec. 3.4). It produces "four key outputs", the last being "targeted suggestions for improvement aligned with each principle".
- PCG inputs: task description, inputs, outputs and reference outputs. "Note that the task prompt, ptask, is not directly utilized in this stage" (Sec. 3.4).
- MPR inputs: "(1) recent prompts and their evaluation results", "(2) the best-performing prompt to date and its scores", and "the three with the highest scores and two with the lowest" samples (Sec. 3.5).
- It jointly optimizes the system prompt, the user prompt and the task description, starting from a generic system prompt and a minimal user prompt (Sec. 3.6).
- Data: "a small number (5-20) of representative samples"; "Each iteration samples 5 task examples" (Fig. 3); trajectories "up to 20 iterations" (Sec. 4.3.1). No stopping rule or final-prompt selection rule was found in the fetched text.
- Baselines include OPRO and CriSPO, and the benchmarks include SAMSum (Sec. 4.1–4.2).

## Code vs paper

- `evaluation_system_prompt.txt` scores each criterion on **0.0–1.0**, not 1–10 as in Sec. 3.4. Weights are 0.0–1.0 in both.
- For each criterion, the critic outputs `current_state` ("specific analysis with examples"), `improvement_action` ("concrete, actionable suggestion"), `score` and `weight`.
- The user template gives the critic `Question`, `Actual Output` and `Expected Output`, and fixes the weighting priorities by task type. For example: "Summarization: prioritize Faithfulness, Conciseness".
- The meta template receives `random_cases`, `Recent Prompt History`, `Best Performing Prompt`, and the current system and user prompts. It outputs TASK_TYPE, TASK_DESCRIPTION, SYSTEM_PROMPT, USER_PROMPT and TASK_HINTS. It asks to "Keep prompts under 5 lines unless multi-stage reasoning or examples are necessary".

## Relation to the Jiyul PoC (interpretation)

Close to the PoC:
- A fixed, predefined rubric scores each output. The PoC's two confirmed criteria (clarity, conciseness) and two of our assumed ones (faithfulness, coverage≈completeness) are in or near ZERA's eight.
- Per criterion, a diagnosis and an action are given. `current_state` + `improvement_action` cover what the PoC splits into rubric comments and RCA (root cause + action policy).
- System and user prompts are optimized together (PoC: {System} + {User}).
- It is compared with OPRO and CriSPO on SAMSum, the same setting as our reproduction.

Different from the PoC (per figure; items marked A are our assumptions):
- ZERA's critic uses the reference output. The PoC judge is reference-free under assumption A3.
- ZERA has no separate aggregation step: the per-output critiques go directly to the refiner. The PoC has a separate RCA between per-output evaluation and generation.
- ZERA's refiner sees history (recent prompts, best prompt) and top-3/bottom-2 samples with outputs. The PoC's Solution Generation sees only the current prompt, the eval results and the RCA.
- ZERA weights its criteria per task through the LLM. The PoC's weighting is unknown.
- ZERA makes one candidate per iteration; the PoC makes K. ZERA has no guardrail section and no score-threshold stop.

Consequence: "rubric-based, per-criterion critique with actions" is published prior art (EMNLP 2025). It is closer to the PoC than CriSPO is on the evaluation side. What remains PoC-specific is the reference-free judge (if A3 holds), the separate RCA aggregation step, the memoryless generator, the guardrail and the threshold stop.
