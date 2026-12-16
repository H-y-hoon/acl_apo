"""Regenerate and score the SAMSum fixed-three stage 1 diagnostic."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/stage1_fixed3"
ARCHIVE = ROOT.parents[1] / "experiment_data.tar.zst"
# The host keeps the workspace, model cache, and Conda installation together.
HOST_ROOT = ROOT.parents[4]
ZSTD = HOST_ROOT / "miniconda3/bin/zstd"
HF_CACHE = HOST_ROOT / ".cache/huggingface/hub"
SAMSUM = HF_CACHE / "datasets--knkarthick--samsum/snapshots/6b929ff10edec703164e3ddb2e94aae058c9ab5f"
BERT = HF_CACHE / "models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "CriSPO"))
from experiments.jiyul import config
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

GUIDELINES = dict(zip((f"E{i}" for i in range(8)), ("", "L", "S", "C", "LS", "LC", "SC", "LSC")))
CONDITIONS = (*GUIDELINES, "E8", "E9", "E10")
SEED = 35
MAX_EX_WORDS = 120  # fewshot_baseline.MAX_EX_WORDS
LLAMA_URL = "http://localhost:8002/v1"
LLAMA_SETTINGS = {"model": config.TASK_MODEL, "temperature": 0, "max_tokens": 1024, "seed": SEED}
SONNET_SETTINGS = {
    "model": "claude-sonnet-4-6", "temperature": 1.0,
    "thinking": {"type": "disabled"}, "max_tokens": 512,
}
SONNET_INPUT_PRICE, SONNET_OUTPUT_PRICE = 3, 15  # USD per million, hyp_common.PRICE
ARCHIVE_PREFIX = "APO/research_colabo/jiyul-poc-repro/CriSPO/data/experiments/jiyul/hyp/"
ARCHIVE_MEMBERS = ("H35_fixed3/examples.json", "H30_stage0b/ids.json", "H26_checklist_loop/ids.json")
SUMMARY_TAG = re.compile(r"<summary>(.*?)</summary>", re.DOTALL)

EXTRACTION_PROMPTS = {
    "S": (
        "Study these three dialogue/reference-summary pairs. Infer only general ways of writing "
        "and phrasing a summary that you observe in the reference summaries. Address expression, "
        "such as narrative perspective, phrasing, tense or sentence construction, only as supported "
        "by the examples. Do not advise on length, brevity, concision, amount of detail, which "
        "information to include, or which information to omit. Do not identify specific answers, "
        "repeat phrases from the examples, or use their names or facts. Output only a short plain-text "
        "instruction in English, addressed directly to a dialogue summarizer."
    ),
    "C": (
        "Study these three dialogue/reference-summary pairs. Compare each dialogue with what its "
        "reference summary actually includes and omits. From those comparisons, infer only general "
        "principles for choosing information to include and omit in a summary. Do not advise on length, "
        "brevity, concision, narrative perspective, wording, tense, or sentence construction. Do not "
        "identify specific answers, repeat phrases from the examples, or use their names or facts. "
        "Output only a short plain-text instruction in English, addressed directly to a dialogue summarizer."
    ),
}


class StageError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise StageError(message)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_bytes(name, data, keep_existing=False):
    path = OUT / name
    if keep_existing and path.exists():
        require(path.read_bytes() == data, f"Existing {name} differs from the current run.")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def save_json(name, value, keep_existing=False):
    save_bytes(name, (json_text(value) + "\n").encode(), keep_existing)


def load_source_artifacts():
    # Stream the bundle and extract only the three approved members to stdout.
    with subprocess.Popen([ZSTD, "-dc", ARCHIVE], stdout=subprocess.PIPE) as source:
        import tarfile

        wanted = {ARCHIVE_PREFIX + name: name for name in ARCHIVE_MEMBERS}
        result = {}
        with tarfile.open(fileobj=source.stdout, mode="r|") as bundle:
            for entry in bundle:
                if entry.name in wanted:
                    require(entry.isfile(), "An approved archive entry is not a regular file.")
                    result[wanted[entry.name]] = json.load(bundle.extractfile(entry))
        source.stdout.read()
        require(source.wait() == 0 and set(result) == set(ARCHIVE_MEMBERS), "Archive read failed.")
    return (result[name] for name in ARCHIVE_MEMBERS)


def samsum_rows(filename, columns):
    import pandas as pd

    require(filename in {"train.csv", "validation.csv"}, "Unexpected SAMSum source.")
    return pd.read_csv(SAMSUM / filename, usecols=columns, dtype=str, keep_default_na=False).to_dict("records")


def normalize_whitespace(text):
    return " ".join(text.split())


def load_inputs():
    fixed, val_ids, exclusion = load_source_artifacts()
    require(len(val_ids) == len(set(val_ids)) == 300, "Expected 300 ordered evaluation IDs.")
    require(len(exclusion["train200_ids"]) == 200 and len(exclusion["dev300_ids"]) == 300,
            "H26 exclusion counts differ.")
    exclude = set(exclusion["train200_ids"]) | set(exclusion["dev300_ids"]) | set(val_ids)
    require(len(exclude) == 800, "H26 and evaluation ID exclusions overlap.")
    train = samsum_rows("train.csv", ["id", "dialogue", "summary"])
    validation = {row["id"]: row["dialogue"] for row in samsum_rows("validation.csv", ["id", "dialogue"])}
    require(len(train) == len({row["id"] for row in train}) == 14731 and len(validation) == 818,
            "SAMSum split counts or ID uniqueness differ.")
    require(set(exclusion["train200_ids"]).issubset(row["id"] for row in train), "H26 train IDs differ.")
    require(set(exclusion["dev300_ids"]).union(val_ids).issubset(validation), "Validation IDs differ.")
    require(not set(validation).intersection(row["id"] for row in train), "Train and validation IDs overlap.")
    dialogues = {val_id: validation[val_id] for val_id in val_ids}
    require(all(text.strip() for text in dialogues.values()), "Missing evaluation dialogue.")
    pool = [{"id": row["id"], "x": row["dialogue"], "y": row["summary"]} for row in train
            if row["id"] not in exclude and row["dialogue"] and len(row["dialogue"].split()) <= MAX_EX_WORDS]
    require(len(pool) == fixed["pool_size"] == 10545, "The H35 pool size differs.")
    require(fixed["seed"] == SEED and fixed["examples"] == random.Random(SEED).sample(pool, 3),
            "The H35 fixed three differ from the archived examples.")
    return fixed["examples"], dialogues, pool


def length_guideline(fixed):
    words = round(sum(len(example["y"].split()) for example in fixed) / len(fixed))
    require(words == 20, "The H35 word target differs.")
    return f"Aim for a summary of approximately {words} words."


def example_block(examples):
    # fewshot_baseline.with_examples and hyp_h35_stage0.attach.
    shots = "\n\n".join(f'<example>\n{e["x"]}\n<summary>{e["y"]}</summary>\n</example>' for e in examples)
    return f"Examples of dialogues and their summaries:\n\n{shots}\n\nNow summarize this dialogue:"


def task_message(condition, dialogue, guidelines, examples):
    prompt = config.INITIAL_PROMPT
    if condition in GUIDELINES:
        for component in GUIDELINES[condition]:
            prompt += "\n\n" + guidelines[component]
    else:
        prompt = prompt.replace(ARTICLE_PLACEHOLDER, f"{example_block(examples)}\n\n{ARTICLE_PLACEHOLDER}")
    # hyp_h30.message, with the single placeholder in config.INITIAL_PROMPT.
    return prompt.replace(ARTICLE_PLACEHOLDER, dialogue)


def embed(texts, tokenizer, model):
    # hyp_h35_stage0.embed: masked last-layer mean, normalization, CPU cosine ranking.
    import torch

    batches = []
    with torch.no_grad():
        for start in range(0, len(texts), 128):
            tokens = tokenizer(texts[start:start + 128], padding=True, truncation=True,
                               max_length=512, return_tensors="pt").to("cuda")
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            mean = (hidden * mask).sum(1) / mask.sum(1)
            batches.append(torch.nn.functional.normalize(mean, dim=-1).cpu())
    return torch.cat(batches)


def bert_top_three(pool, dialogues):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT, local_files_only=True)
    model = AutoModel.from_pretrained(BERT, local_files_only=True).cuda().eval()
    pool_embeddings = embed([example["x"] for example in pool], tokenizer, model)
    val_embeddings = embed(list(dialogues.values()), tokenizer, model)
    top = (val_embeddings @ pool_embeddings.T).topk(3, dim=1).indices.tolist()
    return {val_id: [pool[j]["id"] for j in indices] for val_id, indices in zip(dialogues, top)}


def validate_mapping(mapping, dialogues, by_id):
    require(list(mapping) == list(dialogues), "Retrieved examples differ from the ordered evaluation IDs.")
    require(all(len(values) == len(set(values)) == 3 and set(values).issubset(by_id)
                for values in mapping.values()), "Retrieved examples are outside the verified H35 pool.")


def prepare(fixed, dialogues, pool, retrieve):
    length_guideline(fixed)
    save_json("validation_ids.json", list(dialogues), keep_existing=True)
    raw_dialogues = {example["x"] for example in pool}
    normalized = {normalize_whitespace(text) for text in raw_dialogues}
    overlap = [val_id for val_id, text in dialogues.items() if text in raw_dialogues]
    require(len(overlap) == 9, "The reported exact train/evaluation overlap count differs.")
    save_json("overlap_ids.json", overlap, keep_existing=True)
    rng = random.Random(SEED)
    random_mapping = {val_id: [example["id"] for example in rng.sample(pool, 3)] for val_id in dialogues}
    fixed_ids = [example["id"] for example in fixed]
    require(next(iter(random_mapping.values())) == fixed_ids, "The first E9 draw differs from E8.")
    save_json("random_example_ids.json", random_mapping, keep_existing=True)
    raw_count = len(overlap)
    whitespace_count = sum(normalize_whitespace(text) in normalized for text in dialogues.values())
    print(f"H35 pool 10545, evaluation 300, fixed three verified, exact overlap {raw_count}, "
          f"whitespace-normalized overlap {whitespace_count}.", flush=True)
    if not retrieve:
        return
    similar = read_json("bert_example_ids.json") if (OUT / "bert_example_ids.json").exists() else bert_top_three(pool, dialogues)
    by_id = {example["id"]: example for example in pool}
    validate_mapping(similar, dialogues, by_id)
    save_json("bert_example_ids.json", similar, keep_existing=True)
    retrieval = {}
    for condition, mapping in (("E8", dict.fromkeys(dialogues, fixed_ids)), ("E9", random_mapping), ("E10", similar)):
        hits = [sum(by_id[example_id]["x"] == dialogues[val_id] for example_id in example_ids)
                for val_id, example_ids in mapping.items()]
        retrieval[condition] = {
            "exact_dialogue_matches": sum(hits),
            "evaluations_with_exact_dialogue_match": sum(hits_i > 0 for hits_i in hits),
            "unique_examples": len({example_id for ids in mapping.values() for example_id in ids}),
        }
    save_json("retrieval_summary.json", retrieval, keep_existing=True)
    print("Retrieved-example counts", json_text(retrieval), flush=True)


def extract_guidelines(fixed):
    from anthropic import Anthropic

    require(bool(os.environ.get("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY is missing from the process environment.")
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    headers = {"anthropic-workspace-id": workspace} if workspace else None
    client = Anthropic(max_retries=0, timeout=180, default_headers=headers)
    guidelines = {"L": length_guideline(fixed)}
    for component, instruction in EXTRACTION_PROMPTS.items():
        filename = f"sonnet_{component}.json"
        attempt_file = f"sonnet_{component}_attempt.json"
        prompt = f"{instruction}\n\n{example_block(fixed).removesuffix('Now summarize this dialogue:').rstrip()}"
        request = {**SONNET_SETTINGS, "messages": [{"role": "user", "content": prompt}]}
        if (OUT / filename).exists():
            record = read_json(filename)
            require(record["request"] == request, f"Existing Sonnet {component} request differs.")
        else:
            require(not (OUT / attempt_file).exists(),
                    f"Sonnet {component} has a prior attempt without a recorded response. Check its outcome before retrying.")
            save_json(attempt_file, {"request": request})
            sdk_request = {key: value for key, value in request.items() if key != "temperature"}
            try:
                response = client.messages.create(**sdk_request, extra_body={"temperature": request["temperature"]})
            except Exception as error:
                message = str(error).lower()
                save_json(f"sonnet_{component}_error.json",
                          {"error_type": type(error).__name__, "status_code": getattr(error, "status_code", None),
                           "mentioned_settings": [key for key in ("workspace", "temperature", "thinking", "model")
                                                  if key in message]})
                raise StageError(f"Sonnet {component} request failed. Attempt status is recorded in the log directory.") from None
            usage = response.usage
            record = {
                "request": request,
                "response": response.model_dump(mode="json"),
                "usage": usage.model_dump(mode="json"),
                "usd": (SONNET_INPUT_PRICE * usage.input_tokens + SONNET_OUTPUT_PRICE * usage.output_tokens) / 1e6,
            }
            save_json(filename, record)
        response = record["response"]
        require(response["model"] == SONNET_SETTINGS["model"] and response["stop_reason"] == "end_turn",
                f"Sonnet {component} returned an unexpected model or stop reason.")
        require(not any(record["usage"].get(key) for key in ("cache_creation_input_tokens", "cache_read_input_tokens")),
                f"Sonnet {component} reported caching.")
        blocks = response["content"]
        require(len(blocks) == 1 and blocks[0]["type"] == "text" and blocks[0]["text"].strip(),
                f"Sonnet {component} did not return one nonempty text block.")
        guidelines[component] = blocks[0]["text"]
        print(f"Sonnet {component} response and usage recorded.", flush=True)
    save_json("guidelines.json", guidelines, keep_existing=True)


def extract_summary(text):
    match = SUMMARY_TAG.search(text)
    return (match.group(1) if match else text).strip()


def generation_record(client, condition, val_id, prompt, prompt_digest):
    result = client.chat.completions.create(
        **LLAMA_SETTINGS, messages=[{"role": "user", "content": prompt}],
    )
    require(result.model == LLAMA_SETTINGS["model"] and len(result.choices) == 1,
            "Llama returned an unexpected model or number of choices.")
    choice = result.choices[0]
    text = choice.message.content
    require(text is None or isinstance(text, str), "Llama content is not text.")
    require(result.usage is not None, "Llama returned no usage.")
    record = {
        "condition": condition, "id": val_id, "prompt_sha256": prompt_digest,
        "raw_output": text, "summary": extract_summary(text or ""),
        "input_tokens": result.usage.prompt_tokens, "output_tokens": result.usage.completion_tokens,
        "finish_reason": choice.finish_reason, "response_id": result.id,
    }
    validate_generation(record, prompt_digest)
    return record


def validate_generation(record, prompt_digest):
    require(record["prompt_sha256"] == prompt_digest, "A cached generation has a different request hash.")
    raw = record["raw_output"]
    require((raw is None or isinstance(raw, str)) and record["summary"] == extract_summary(raw or ""),
            "A generation has inconsistent raw and extracted text.")
    require(type(record["input_tokens"]) is int and record["input_tokens"] > 0 and
            type(record["output_tokens"]) is int and 0 <= record["output_tokens"] <= LLAMA_SETTINGS["max_tokens"],
            "A generation has invalid token counts.")
    require(record["finish_reason"] in {"stop", "length"}, "Llama returned an unexpected finish reason.")


def save_jsonl(name, rows, keep_existing=False):
    data = "".join(json_text(row) + "\n" for row in rows).encode()
    save_bytes(name, data, keep_existing)
    return data


def build_prompts(fixed, dialogues, pool, guidelines):
    by_id = {example["id"]: example for example in pool}
    random_ids = read_json("random_example_ids.json")
    bert_ids = read_json("bert_example_ids.json")
    validate_mapping(random_ids, dialogues, by_id)
    validate_mapping(bert_ids, dialogues, by_id)
    require(list(guidelines) == ["L", "S", "C"] and guidelines["L"] == length_guideline(fixed) and
            all(isinstance(text, str) and text.strip() and ARTICLE_PLACEHOLDER not in text for text in guidelines.values()),
            "Guidelines differ from the extraction or include the input placeholder.")
    for component in ("S", "C"):
        content = read_json(f"sonnet_{component}.json")["response"]["content"]
        require(content[0]["text"] == guidelines[component], "The saved guideline has been modified.")
    prompts = {}
    for condition in CONDITIONS:
        for val_id, dialogue in dialogues.items():
            examples = fixed
            if condition == "E9":
                examples = [by_id[i] for i in random_ids[val_id]]
            if condition == "E10":
                examples = [by_id[i] for i in bert_ids[val_id]]
            prompt = task_message(condition, dialogue, guidelines, examples)
            digest = sha256(json_text([LLAMA_URL, LLAMA_SETTINGS, prompt]).encode())
            prompts[condition, val_id] = (prompt, digest)
    return prompts


def generate(fixed, dialogues, pool):
    from openai import OpenAI

    require(read_json("validation_ids.json") == list(dialogues), "The saved evaluation order differs.")
    prompts = build_prompts(fixed, dialogues, pool, read_json("guidelines.json"))
    require(len(prompts) == 3300, "The generation job count differs.")
    save_json("llama_settings.json", {"url": LLAMA_URL, **LLAMA_SETTINGS, "conditions": list(CONDITIONS)},
              keep_existing=True)
    client = OpenAI(base_url=LLAMA_URL, api_key="EMPTY", max_retries=0, timeout=600)
    with sqlite3.connect(OUT / "generations.sqlite3") as database:
        database.execute("CREATE TABLE IF NOT EXISTS generations (condition TEXT, id TEXT, payload TEXT, "
                         "PRIMARY KEY (condition, id))")
        completed = {}
        for condition, val_id, payload in database.execute("SELECT condition, id, payload FROM generations"):
            key = (condition, val_id)
            require(key in prompts, "The generation cache contains an unexpected job.")
            record = json.loads(payload)
            require((record["condition"], record["id"]) == key, "A cached job has mismatched keys.")
            validate_generation(record, prompts[key][1])
            completed[key] = record
        pending = [key for key in prompts if key not in completed]
        print(f"Llama generation has {len(completed)} saved results and {len(pending)} pending jobs.", flush=True)
        with ThreadPoolExecutor(max_workers=32) as executor:
            for start in range(0, len(pending), 32):
                futures = {executor.submit(generation_record, client, *key, *prompts[key]): key
                           for key in pending[start:start + 32]}
                errors = []
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        record = future.result()
                    except Exception as error:
                        errors.append({"condition": key[0], "id": key[1], "error_type": type(error).__name__,
                                       "status_code": getattr(error, "status_code", None),
                                       "detail": str(error) if isinstance(error, StageError) else None})
                        continue
                    database.execute("INSERT INTO generations VALUES (?, ?, ?)", (*key, json_text(record)))
                    database.commit()
                    completed[key] = record
                if errors:
                    with (OUT / "generation_errors.jsonl").open("a", encoding="utf-8") as file:
                        for error in errors:
                            file.write(json_text(error) + "\n")
                    raise StageError(f"Llama failed on {len(errors)} jobs. Completed jobs are saved and can be resumed.")
                if start // 32 % 9 == 8 or len(completed) == len(prompts):
                    print(f"Llama generation saved {len(completed)}/{len(prompts)} results.", flush=True)
    records = [completed[key] for key in prompts]
    data = save_jsonl("generations.jsonl", records, keep_existing=True)
    status = {}
    for condition in CONDITIONS:
        rows = [row for row in records if row["condition"] == condition]
        status[condition] = {
            "n": len(rows), "empty_output": sum(not row["summary"] for row in rows),
            "missing_summary_tag": sum(SUMMARY_TAG.search(row["raw_output"] or "") is None for row in rows),
            "max_tokens_finish": sum(row["finish_reason"] == "length" for row in rows),
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
        }
    save_json("generation_validity.json", status, keep_existing=True)
    save_json("generation_frozen.json", {"n": len(records), "sha256": sha256(data)}, keep_existing=True)
    print("All 3300 Llama responses validated and frozen.", flush=True)


def trigrams(text):
    tokens = re.findall(r"\w+", text.lower())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def copy_rate(dialogue, summary):
    # hyp_h30.copy_rate uses the unique output trigrams as its denominator.
    summary_grams = trigrams(summary)
    return len(summary_grams & trigrams(dialogue)) / len(summary_grams) if summary_grams else None


def metric_row(scorer, record, dialogue, reference):
    summary = record["summary"]
    rouge = scorer.score(reference, summary)
    return {
        "condition": record["condition"], "id": record["id"],
        "rouge1_f1": rouge["rouge1"].fmeasure,
        "rouge1_precision": rouge["rouge1"].precision,
        "rouge1_recall": rouge["rouge1"].recall,
        "rouge2_f1": rouge["rouge2"].fmeasure, "rougeL_f1": rouge["rougeL"].fmeasure,
        "words": len(summary.split()), "copy_rate": copy_rate(dialogue, summary),
        "exact_copy": normalize_whitespace(summary) == normalize_whitespace(dialogue),
        "empty_output": not summary,
        "input_tokens": record["input_tokens"], "output_tokens": record["output_tokens"],
    }


def score():
    from rouge_score.rouge_scorer import RougeScorer

    frozen = read_json("generation_frozen.json")
    data = (OUT / "generations.jsonl").read_bytes()
    require(frozen == {"n": 3300, "sha256": sha256(data)}, "The frozen generation snapshot has changed.")
    records = [json.loads(line) for line in data.splitlines()]
    val_ids = read_json("validation_ids.json")
    require(len(val_ids) == len(set(val_ids)) == 300, "The saved evaluation order is invalid.")
    expected = [(condition, val_id) for condition in CONDITIONS for val_id in val_ids]
    require([(row["condition"], row["id"]) for row in records] == expected, "The frozen job keys differ.")
    wanted = set(val_ids)
    cases = {row["id"]: (row["dialogue"], row["summary"])
             for row in samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if row["id"] in wanted}
    require(set(cases) == wanted and all(x.strip() and y.strip() for x, y in cases.values()),
            "An evaluation dialogue or reference is missing.")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    save_jsonl("scores.jsonl", (metric_row(scorer, row, *cases[row["id"]]) for row in records), keep_existing=True)
    print("Scored 3300 frozen summaries against the validation references.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "prepare", "extract", "generate", "score"))
    args = parser.parse_args()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "score":
            score()
        elif args.phase == "extract":
            fixed, _, _ = load_inputs()
            extract_guidelines(fixed)
        else:
            fixed, dialogues, pool = load_inputs()
            if args.phase == "generate":
                generate(fixed, dialogues, pool)
            else:
                prepare(fixed, dialogues, pool, retrieve=args.phase == "prepare")


if __name__ == "__main__":
    try:
        main()
    except StageError as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(f"Stage 1 failed with {type(error).__name__}.")
