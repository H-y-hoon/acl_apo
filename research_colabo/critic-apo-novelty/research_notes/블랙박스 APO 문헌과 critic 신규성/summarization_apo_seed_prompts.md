# Seed prompts in APO papers with summarization experiments

## Scope note

- Collected: 2026-12-11.
- Question: in APO papers that report summarization results, does the initial/seed prompt given to the optimizer carry dataset-specific characteristics (annotation guideline, target length, style conventions, other reference-derived hints)? What do the manual baseline prompts in the same papers contain?
- Out of scope (already known, not re-checked): CriSPO (arXiv 2410.02748), SPO (2502.06855).
- Sources actually opened on 2026-12-11 (full text, appendix included, arXiv HTML):
  - EvoPrompt arXiv 2309.08532v3; repo `beeevita/EvoPrompt` main @ 94caff3 (`data/sum/sam/prompts.txt`, `data/sum/sam/prompts_auto.txt`, `evoluter.py`, `args.py`, `scripts/sum/run_de_gpt.sh`, `scripts/sum/run_ga_alpaca.sh`).
  - adv-ICL arXiv 2312.02614v3; repo `zhaoyiran924/Adv-In-Context-Learning` main @ 9aa2270 (`tasks/task1290_xsum_summarization.json`, `tasks/task1553_cnn_dailymail_summarization.json`, `eval/adversarial/gan_chat.py`).
  - PRL arXiv 2505.14412v2; repo `Batorskq/PRL-Prompts-from-Reinforcement-Learning` main @ f9797cb (`datasets/original/sum_train.jsonl`, `scripts/sum/sum_qwen_qwen.sh`).
  - ZERA arXiv 2509.18158v1; ACL Anthology page 2025.emnlp-main.1190 (title only).
  - "Evaluating the Effectiveness of Black-Box Prompt Optimization as the Scale of LLMs Continues to Grow", arXiv 2505.08303v1.
  - SAPO ("From Monolithic to Modular: Segment-level APO"), arXiv 2608.11219v1, including the XSum prompt-pair figure images (Figs. 5 and 10).
  - GRACE ("No Loss, No Gain"), arXiv 2509.23387v1; NeurIPS 2025 proceedings page (title seen); repo `Eric8932/GRACE` @ 9b102a4 (file tree only).
  - Screened and excluded (full text grepped, no summarization evaluation): PE2 2311.05661v3, PromptWizard 2405.18369v2, AMPO 2410.08696, SPRIG 2410.14826, MAPO 2407.04118 (see end).
- Not checked: GPS, StraGo, PromptAgent (no summarization known; not opened).
- Verification level: every quoted prompt below was read in the paper text or the repo file named. Venue labels: "verified" = official proceedings page seen; "author-stated" = arXiv comment; "unverified" = neither.

## Summary table

| Paper | Version / venue | Summ. datasets | APO seed prompt (verbatim) | Dataset characteristics in seed? | Manual baseline contents | Source location |
|---|---|---|---|---|---|---|
| EvoPrompt (Guo et al.) | arXiv v3; ICLR 2024 (author-stated) | SAMSum | Population of 10. Repo `prompts.txt` e.g. "Please summarize the main context." / "How would you rephrase that in a few words?" / "Summarize the given context." (+7 step-style lines) and APE-induced `prompts_auto.txt` (e.g. "discuss a dream or a goal."). Task template `<PROMPT> <INPUT> TL;DR: <COMPLETE>` | none (generic; "in a few words" vague brevity; one line mentions "dialogue") | MI = "How would you rephrase that in a few words?" (from Sanh et al. 2021 / P3) | Paper §4.1, App. B (Table 9), App. B.3 "Text Generation", Table 15; repo `data/sum/sam/*.txt` |
| adv-ICL | arXiv v3; ACL 2024 (author-stated) | XSum, CNN/DM | Super-NI expert prompt = Definition + gold demos. XSum: "In this task, you are given an article. Your task is to summarize the article in a sentence." CNN/DM: "In this task, you are given news articles and you need to generate a highlight, i.e., a short summary, with a maximum length of 10 lines." + 3 (XSum) / 2 (CNN) gold demonstrations | length/format (one sentence; "highlight", ≤10 lines) + gold reference examples | Same prompt used as the few-shot baseline | Paper §4 "Baselines", App. A.3, Table 4; repo `tasks/task1290_*.json`, `tasks/task1553_*.json` |
| PRL | arXiv v2; venue unverified | SAMSum | Base prompt (code): "How would you rephrase that in a few words?" Paper does not print the SAMSum base prompt | none | MI = "How would you rephrase that in a few words?" (Fig. 6) | Paper §4, App. B, D (Fig. 6), F; repo `datasets/original/sum_train.jsonl` |
| ZERA (Yi et al.) | arXiv v1; EMNLP 2025 main (verified) | CNN/DM, SAMSum | System "You are a helpful assistant" + user "Hello! I'm here to help you" | none (but optimizer sees 5–20 gold samples) | Minimal baseline: "Summarize the passage below in 3–5 sentences. Be concise." (both datasets) | Paper §3.6, §4.2, App. A.5 Table 14, A.6 Table 16 |
| Black-box PO at scale (2505.08303) | arXiv v1; venue unverified | SAMSum | "Please summarize the main context." | none | none separate (initial prompt is the reference point) | Paper Tables 2–3 |
| SAPO | arXiv v1; IJCAI-ECAI 2026 workshop RobustifAI (author-stated) | XSum | "summarize the sentence\n\nInput:\n{input}" | none | Zero-shot = the same initial prompt | Paper §4 setup, App. Figs. 5, 10 (images) |
| GRACE (Shi et al.) | arXiv v1; NeurIPS 2025 (verified) | Reddit TIFU, Amazon Fine Food | "Task (ZS)" from Super-NaturalInstructions — text not found in paper or repo | unknown (not found) | Task (ZS), Task (FS) | Paper App. B.3, Table 8; App. "Prompt Initialization" |

## Per-paper details

### EvoPrompt (arXiv 2309.08532v3, ICLR 2024 author-stated)
- Paper (App. B.3, Text Generation): "For the initial population, we collect instructions for summarization and simplification from Li et al. (2023); Sanh et al. (2021); Zhang et al. (2023c) and augment them to the expected size (10 in our setting), either written manually or generated by GPT-3.5."
- Template (Table 9): `<PROMPT>` / `<INPUT>` / `TL;DR: <COMPLETE>`; zero-shot example uses "How would you rephrase that in a few words?".
- MI baseline (Table 15): "How would you rephrase that in a few words?" (ROUGE-1/2/L 35.92/11.16/31.67 Alpaca-7b; 43.95/17.11/39.09 GPT-3.5, reported numbers).
- Code: `evoluter.py::init_pop` reads both `data/sum/sam/prompts.txt` (10 "manual") and `prompts_auto.txt` (10 "ape"), scores all on dev, and with `--initial all --initial_mode para_topk` (used in `scripts/sum/run_*.sh`) keeps top-k and paraphrases. So the code's candidate pool is 20 prompts before selection; the paper states 10. The `prompts.txt` lines 4–10 are step-style ("Read the text or listen to the dialogue carefully...", "Use concise language to summarize the main points, avoiding any unnecessary details or repetition.", etc.). `prompts_auto.txt` lines are APE-style inductions from input/output pairs (e.g., "create an input-output pair based on a dialogue between two people.").
- Interpretation: no SAMSum guideline, no word range, no third-person/name rule. APE lines were induced from data examples but contain no reference-style information.

### adv-ICL (arXiv 2312.02614v3, ACL 2024 author-stated)
- Paper: "For the remaining benchmarks, we utilize prompts from Super-NaturalInstructions (Wang et al., 2022), in which instructions and demonstrations are chosen by domain experts. All the initial prompts are also used for our baseline few-shot experiments." Shots (Table 4): XSum 3, CNN 2. The instruction text itself is not printed in the paper.
- Repo task files (Super-NI format), `Definition`:
  - XSum: "In this task, you are given an article. Your task is to summarize the article in a sentence."
  - CNN/DM: "In this task, you are given news articles and you need to generate a highlight, i.e., a short summary, with a maximum length of 10 lines."
- `gan_chat.py::generator_prompt` uses `definition[0]` as task instruction plus positive examples; the optimizer rewrites both instruction and demonstrations.
- Interpretation: the seed encodes each dataset's output convention (XSum's single sentence; CNN/DM's highlight format and a length cap) and includes gold reference summaries as demos (e.g., 12–26-word one-sentence XSum outputs in the file). This is the clearest case of dataset-specific seeds in this set; baseline and seed are identical.

### PRL (arXiv 2505.14412v2, venue unverified)
- Paper: base prompt is a manual instruction (§ ablation: "instead of a manual instruction"); App. B shows the refine template for sentiment only. Fig. 6: MI = "How would you rephrase that in a few words?".
- Code (`sum_train.jsonl`): user turn "Your task is to refine a base prompt for another model that performs a summarization task. Improve the instructions to enhance the model's performance. The base prompt: How would you rephrase that in a few words?" (paper states the manual instruction; code confirms this exact text).
- Baselines EvoPrompt/APE reproduced "Following (Guo et al., 2023)" (App. G).

### ZERA (arXiv 2509.18158v1, EMNLP 2025 main, verified)
- §3.6: "ZERA is initialized with a deliberately underspecified prompt configuration, using a generic system prompt ("You are a helpful assistant") and a minimal user prompt ("Hello! I'm here to help you")." Also: experiments use no "pre-defined task descriptions ... beyond a few example (5-20) instances drawn from the training data."
- Baseline (Table 14): "Summarize the passage below in 3–5 sentences. Be concise." for CNN/DailyMail / SAMSum — a generic length instruction, not matched to SAMSum.
- OPRO/CriSPO compared via CriSPO's official code (§4.2.1), so those runs inherit CriSPO's seeds.
- Interpretation: seed is empty of dataset info, but the optimizer reads gold targets; the optimized SAMSum prompt (Table 12) contains reference-derived conventions ("single concise sentence", who/what/where/when, 3 gold-looking few-shot answers).

### Black-box PO at scale (arXiv 2505.08303v1, venue unverified)
- Tables 2–3: SAMSum "Initial: Please summarize the main context." Methods: EvoPrompt, ProTeGi, BPO.
- Interpretation: this string is line 1 of EvoPrompt's `prompts.txt`; the paper does not state its origin.

### SAPO (arXiv 2608.11219v1, workshop author-stated)
- Setup: "We compare against Zero-shot prompting (as a baseline and as an initial prompt for optimization)". XSum figures (GPT-4o-mini and GPT-3.5-Turbo): initial prompt "summarize the sentence" / "Input:" / "{input}". Metric for XSum is BERTScore F1.

### GRACE (arXiv 2509.23387v1, NeurIPS 2025 verified)
- App. B.3: Reddit TIFU and Amazon Fine Food; "Task instructions come from Super-NaturalInstructions"; "Task (ZS) is the initial prompt for prompt optimization methods." Text for these two tasks is not given in the paper (Tables 12–16 list other tasks) and no summarization files are in the repo tree. Not found.

### Screened, no summarization evaluation
- PE2 (2311.05661v3), PromptWizard (2405.18369v2; "summarization" appears only as a BBII category description, Table 9 lists no summarization task), AMPO (2410.08696), SPRIG (2410.14826).
- MAPO (2407.04118): SAMSum appears only as a P3 warm-up dataset (`samsum_Sum_up_the_following_dialogue`); evaluation is classification/QA-style. Excluded.

## Conclusion
- Fact: in 6 of 7 papers the summarization seed is generic ("summarize the sentence", "Please summarize the main context.", "How would you rephrase that in a few words?", or an empty assistant prompt); none puts an annotation guideline or a dataset word range in the seed. GRACE's seed text was not found.
- Fact: adv-ICL is the exception: its seed (= its few-shot baseline) is the Super-NI instruction with dataset output conventions (XSum "in a sentence"; CNN/DM "highlight ... maximum length of 10 lines") plus gold demonstrations.
- Fact: manual baselines are mostly the same generic prompts; ZERA's adds a fixed "3–5 sentences" length. None matches CriSPO's guideline + "20 to 50 words" manual baseline.
- Interpretation: CriSPO-style guideline-rich manual prompts are unusual as baselines; dataset conventions usually reach the optimizer through gold examples/metric feedback rather than the seed (ZERA's optimized prompt shows this).
