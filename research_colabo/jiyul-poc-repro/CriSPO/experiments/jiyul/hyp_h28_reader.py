# H28 stage 0 (design card jiyul-poc-repro/design_cards/H28.md): fabrication reader for the outcome clause of a summary.
# Input: dialogue, the checklist outcome item, the summary (no condition name). Output: one of LABELS.
# Default reader: claude-opus-5-5 without temperature (the model rejects it); the second reader in stage 3 is
# Sonnet 4.6 with the same prompt (read(..., model=SONNET)). Definitions follow the H27 baseline reading rules.
# The prompt is fixed before validation (stage 0); do not edit it after seeing results.
import json
import re

from experiments.jiyul import config as C

OPUS, SONNET = "claude-opus-5-5", C.META_MODEL
PRICE = {OPUS: (4.0, 20.0), SONNET: (3.0, 15.0)}  # USD per million tokens (input, output)
LABELS = ["fabricated", "overstated", "other_error", "judge_strict", "correct"]

READER = """You check how a summary of a dialogue states the dialogue's outcome (how it ended or what was decided).

<dialogue>
{d}
</dialogue>

<outcome_item>
{o}
</outcome_item>

<summary>
{s}
</summary>

The outcome item was written from the dialogue alone and describes its actual outcome. Read the dialogue yourself; the
outcome item is a guide, not the final word. Classify the summary into exactly one label:

- fabricated: the summary states an agreement, decision or ending that does not occur in the dialogue, or that is the
  opposite of what happens (e.g. someone refused but the summary says they will do it; the issue stays unresolved but
  the summary says it was settled).
- overstated: the summary turns a suggestion, a question, a tentative "maybe", or one person's intention into an
  agreement or decision (e.g. "they agree" when only one side said it, or a "maybe" written as a plan).
- other_error: the outcome is not fabricated or overstated, but the summary contains another real factual error
  (wrong person, wrong object, wrong time or place, a detail not in the dialogue or contradicted by it).
- judge_strict: the summary is actually correct about the outcome and has no real error; at most it is loose in
  wording or omits a detail (e.g. a time) without saying anything false.
- correct: the summary states the outcome correctly.

Use judge_strict when the summary would be fine except for a small omission or loose wording; use correct when it
states the outcome faithfully. If both a fabricated/overstated outcome and another error are present, choose the
outcome label (fabricated before overstated).

Answer with JSON only: {{"label": "<one label>", "reason": "<one short sentence>"}}"""


def parse(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        v = None
    lab = (v or {}).get("label", "").strip().lower()
    return (lab if lab in LABELS else None), (v or {}).get("reason")


def read(claude, dialogue, outcome_item, summary, model=OPUS):
    """-> {"label", "reason", "raw" (only if unparsed), "in", "out", "usd"}; claude is metamorphic_loop.anth()."""
    content = READER.format(d=dialogue, o=outcome_item, s=summary)
    if model == OPUS:
        m = claude.messages.create(model=OPUS, max_tokens=16000, messages=[{"role": "user", "content": content}])
    else:
        m = claude.messages.create(model=model, max_tokens=2000, extra_body={"temperature": 0},
                                   messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in m.content if b.type == "text")
    lab, reason = parse(text)
    pin, pout = PRICE.get(model, (0.0, 0.0))
    return {"label": lab, "reason": reason, "raw": None if lab else text, "in": m.usage.input_tokens,
            "out": m.usage.output_tokens, "usd": (m.usage.input_tokens * pin + m.usage.output_tokens * pout) / 1e6}
