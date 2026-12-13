# What each APO method passes from past iterations to the prompt-writing LLM

Scope note: collected 2026-11-03 to place the PoC "trajectory" experiment (spec 10.24) among prior methods. Question: when an LLM writes the next prompt, does it see a trajectory of earlier prompts and scores, or only the current prompt plus feedback? Sources actually opened this session: arXiv abstract pages and arXiv HTML full text of EvoPrompt (2309.08532), Promptbreeder (2309.16797) and GEPA (2507.19457v2), and the TextGrad official code (`textgrad/optimizer/optimizer.py`, main branch). OPRO and CriSPO come from the CriSPO official code in this workspace (`crispo/trainer/trainer.py`, `experiments/summarization/meta_prompt.py`) and from the OPRO note in `search_evolution_lineage.md`. ProTeGi and TextGrad method summaries come from abstracts checked on 2026-11-03 earlier in the same session. Verification level: the HTML pages were read through a fetch tool that summarizes; English quotes below are only the fragments the tool returned verbatim. EvoPrompt and Promptbreeder HTML were read for the first ~100k characters only (method sections included, later appendices not). Venue labels: "verified" (official page checked), "arXiv comment" (author statement), "not verified".

## Takeaway
Feeding a sorted trajectory of past prompts and scores into the meta-prompt is the defining move of the OPRO line (OPRO, CriSPO). It is not the default across APO. Feedback-style methods (ProTeGi, TextGrad by default, GEPA) show the current prompt plus feedback only. Evolutionary methods (EvoPrompt, most Promptbreeder operators) show a few parent prompts from a population. GEPA keeps its history outside the LLM, as a Pareto candidate pool. Promptbreeder's Lineage Based Mutation is the one evolutionary operator that passes a trajectory (the chronological list of a lineage's elites).

## Per method

| Method | Venue | What the prompt-writing LLM sees | Trajectory in the LLM input |
|---|---|---|---|
| OPRO (2309.03409) | ICLR 2024 (arXiv comment) | Top 20 past instructions with scores, ascending; exemplars (paper default 3; the CriSPO-code runs in this workspace use 2) | Yes |
| CriSPO | see `search_evolution_lineage.md` | Same sorted top-20 list (paper Appendix D says 10; code and our runs use 20), each entry with its reference-aware critique, plus 2 exemplars | Yes, with critiques |
| ProTeGi | EMNLP 2023 (verified, ACL Anthology) | Current prompt and natural-language error feedback; candidates are kept in a beam | No (abstract level) |
| TextGrad (2406.07496) | not verified | `TextualGradientDescent`: current value plus gradients. `TextualGradientDescentwithMomentum` adds past values | Optional; `momentum_window` defaults to 0 |
| EvoPrompt (2309.08532) | ICLR 2024 (arXiv page, as returned by the fetch tool) | GA: two parents picked by roulette wheel. DE: basic prompt, two random donors, current best | No; scores are used to pick parents, not shown to the LLM |
| Promptbreeder (2309.16797) | not verified (no arXiv comment) | Most operators: one or a few prompts from the population. EDA Mutation: a filtered list of the current population, no fitness values. Lineage Based Mutation: the lineage's best individuals in chronological order | Lineage operator only |
| GEPA (2507.19457v2) | ICLR 2026 Oral (arXiv comment) | Current instruction plus minibatch inputs, outputs and feedback (Appendix C meta-prompt) | No; history is the Pareto candidate pool, outside the LLM |

## Evidence

- CriSPO trainer, `crispo/trainer/trainer.py:374`: `list(reversed(prompt_score_pairs.items()))[-num_task_prompts_in_meta_prompt:]` after sorting best to worst, so the meta-prompt lists the top N from worst to best. `num_task_prompts_in_meta_prompt=20` at line 54.
- OPRO meta-prompt in the CriSPO code (`experiments/summarization/meta_prompt.py`, `SummarizationOproMetaPrompt`): "Below are some previous instructions with their scores. The score ranges from 0 to 100." and "Generate an instruction that is different from all the instructions <instruction> above, and has a higher score than all the instructions <instruction> above."
- TextGrad code: `momentum_window: int = 0`; the history entry is `{"value": variable.value, "gradients": get_gradient_and_context_text(variable)}`, but the prompt only adds `past_values += f"\n{variable.get_role_description()} at Step {i + 1}: {step_info['value']}.\n"`. Past gradients are stored and not shown.
- EvoPrompt §3.2 (GA selection): "we employ the roulette wheel selection to choose two parent prompts from the current population." §3.3 (DE): "we consider mutating only the different parts of two randomly selected prompts in the current population."
- Promptbreeder §3.2.2, Lineage Based Mutation: "For each unit of evolution, we store a history of the individuals in its lineage that were the best in the population". EDA Mutation: "we provide a filtered and numbered list of the current population of task-prompts to the LLM". Per the fetch tool's summary (not verbatim), the EDA list omits fitness values and the lineage list is given in ascending order of quality.
- GEPA Appendix C meta-prompt opens with "I provided an assistant with the following instructions to perform a task for me:" and has only two placeholders: `<current instruction>` and `<Inputs, Outputs and Feedback for minibatch of examples>`. §3 states the pool starts as "a candidate pool 𝒫 containing only the base system", and §3.1 that "For each training instance, GEPA records the highest score across all candidates, forming a Pareto frontier."

## Interpretation (for the PoC)
- The PoC belongs with the feedback-style methods. Its RCA analysis plays the critique role, and Solution Generation sees only the current prompt. GEPA is its closest neighbour: reflection on current-prompt outputs plus feedback, with no trajectory in the prompt.
- Adding a score-only trajectory (spec 10.24, experiment ①) therefore mixes two lineages: feedback-style updates plus OPRO-style history. It is a design choice under test, not a missing default.
- Other ways to carry history, not tested yet: a candidate pool kept outside the LLM (GEPA), or an elite-only lineage (Promptbreeder).

## Not checked
- EvoPrompt and Promptbreeder appendices beyond the first ~100k characters of the HTML.
- Promptbreeder and TextGrad venues.
- PE2, PromptAgent, MIPROv2 and other methods are not covered here.
