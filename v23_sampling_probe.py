import argparse
import hashlib
import json
import random
from pathlib import Path

import arithmetic_v9 as v9
from v16_product_gap import PRODUCT_SUB
from v20_predict import DEFAULT_ADAPTER, EXPECTED_SHA256
from v20_product_curriculum import first_product_ok
from v22_product_reward import training_rows

SEED, N_QUESTIONS, GROUP_SIZE = 203, 48, 8


def generate(model, tok, rows, samples, temperature=None):
    import torch

    batch_size = 4 if samples == 1 else 2
    sampling = {} if temperature is None else dict(temperature=temperature, top_p=1.0, top_k=0)
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            prompts = [v9.render_prompt(tok, row["expression"]) for row in batch]
            encoded = tok(prompts, padding=True, add_special_tokens=False,
                          return_tensors="pt").to(model.device)
            result = model.generate(
                **encoded, do_sample=temperature is not None, num_return_sequences=samples,
                max_new_tokens=128, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                repetition_penalty=1.0, use_cache=True, **sampling,
            )
            tokens = result[:, encoded["input_ids"].shape[1]:].tolist()
            texts = tok.batch_decode(tokens, skip_special_tokens=True)
            pairs = [(text, tok.eos_token_id in ids) for text, ids in zip(texts, tokens)]
            for i, row in enumerate(batch):
                yield row, pairs[i * samples:(i + 1) * samples]


def group_counts(row, outputs):
    counts = dict(good=0, wrong_product=0, invalid=0, truncated=0)
    gold = int(row["answer"])
    for text, ended in outputs:
        if not ended:
            counts["truncated"] += 1
            continue
        answer = v9.parse_answer(text)
        if answer == v9.INVALID:
            counts["invalid"] += 1
            continue
        first = first_product_ok(text, row)
        counts["good"] += first is True and answer == gold
        counts["wrong_product"] += first is False and answer != gold
    return counts


def summarize(groups):
    return dict(groups_with_correct=sum(g["good"] > 0 for g in groups.values()),
                groups_with_both=sum(g["good"] > 0 and g["wrong_product"] > 0 for g in groups.values()),
                correct_samples=sum(g["good"] for g in groups.values()),
                invalid=sum(g["invalid"] for g in groups.values()),
                truncated=sum(g["truncated"] for g in groups.values()),
                groups=groups)


def main():
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=Path("results/v23_sampling_probe"))
    args = parser.parse_args()
    weights = args.init / "adapter_model.safetensors"
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED_SHA256:
        parser.error("--init must point to the verified V20 checkpoint-20.")
    args.output.mkdir(parents=True, exist_ok=False)
    used = {r["id"] for r in training_rows()}
    pool = [r for r in v9.train_rows() if r["id"] not in used and PRODUCT_SUB.fullmatch(r["expression"])]
    rows = random.Random(SEED).sample(pool, N_QUESTIONS)

    torch.set_float32_matmul_precision("high")
    model, tok, _ = v9.load_base()
    model = PeftModel.from_pretrained(model, str(args.init)).eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    targets = [row for row, out in generate(model, tok, rows, 1)
               if group_counts(row, out)["wrong_product"]]
    report = dict(probe_ids=[r["id"] for r in rows],
                  greedy_wrong_product_ids=[r["id"] for r in targets], samples_per_question=GROUP_SIZE)
    print(f"Greedy wrong-product groups: {len(targets)} / {len(rows)}", flush=True)
    for temperature in (0.8, 1.0):
        torch.manual_seed(SEED)
        groups = {r["id"]: group_counts(r, out)
                  for r, out in generate(model, tok, targets, GROUP_SIZE, temperature)}
        name = f"temperature_{temperature:.1f}"
        report[name] = summarize(groups)
        print(name, {k: v for k, v in report[name].items() if k != "groups"}, flush=True)
    v9.write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
