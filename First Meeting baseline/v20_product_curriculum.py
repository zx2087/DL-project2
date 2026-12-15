"""Probe official training questions and compare V20 product-focused curriculum arms from the V15 adapter."""

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import arithmetic_v9 as v9
from v16_product_gap import PRODUCT_SUB, evaluate, product_reward

SEED, STEPS, EVERY, GROUP = 42, 40, 20, 8
PROBE_QUESTIONS, PROBE_SAMPLES = 64, 4
FIRST_PRODUCT = re.compile(
    r"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?"
    r"(\d+)\s*[*×]\s*(\d+)\s*=\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))"
)


def first_product_ok(text, row):
    a, b, sub = map(int, PRODUCT_SUB.fullmatch(row["expression"]).groups())
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    match = FIRST_PRODUCT.fullmatch(line)
    if match is None or sorted(map(int, match.groups()[:2])) != sorted((a, b)):
        return None
    return int(match[3].replace(",", "")) == int(row["answer"]) + sub


def probe(init, questions):
    import torch
    from peft import PeftModel

    model, tok, _ = v9.load_base()
    model = PeftModel.from_pretrained(model, str(init)).eval()
    torch.manual_seed(SEED + 1)
    evidence = {}
    with torch.inference_mode():
        for offset in range(0, len(questions), 4):
            batch = questions[offset:offset + 4]
            prompts = [v9.render_prompt(tok, row["expression"]) for row in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False,
                         return_tensors="pt").to(model.device)
            output = model.generate(
                **inputs, do_sample=True, temperature=0.8, top_p=1.0, top_k=0,
                num_return_sequences=PROBE_SAMPLES, max_new_tokens=128,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                repetition_penalty=1.0, use_cache=True,
            )
            tokens = output[:, inputs["input_ids"].shape[1]:].tolist()
            texts = tok.batch_decode(tokens, skip_special_tokens=True)
            for j, row in enumerate(batch):
                group = slice(j * PROBE_SAMPLES, (j + 1) * PROBE_SAMPLES)
                counts = dict(good=0, wrong_product=0, invalid=0, truncated=0)
                for ids, text in zip(tokens[group], texts[group]):
                    if tok.eos_token_id not in ids:
                        counts["truncated"] += 1
                        continue
                    answer = v9.parse_answer(text)
                    if answer == v9.INVALID:
                        counts["invalid"] += 1
                        continue
                    product_ok = first_product_ok(text, row)
                    exact = answer == int(row["answer"])
                    counts["good"] += product_ok is True and exact
                    counts["wrong_product"] += product_ok is False and not exact
                evidence[row["id"]] = counts
    return evidence


def plans(rows, sampled, mixed, rng):
    by_id = {row["id"]: row for row in rows}
    priority = mixed[:24]
    rest = [row for row in rows if row["id"] not in sampled]
    other_products = [row for row in rest if PRODUCT_SUB.fullmatch(row["expression"])]
    chosen = rng.sample(other_products, 40)
    shared = chosen[len(priority):]
    for level, count in (("easy", 12), ("medium", 16), ("hard", 12)):
        pool = [row for row in rest if row["difficulty"] == level
                and not PRODUCT_SUB.fullmatch(row["expression"])]
        shared.extend(rng.sample(pool, count))
    return {"random": chosen[:len(priority)] + shared,
            "screened": [by_id[i] for i in priority] + shared}


def train(init, folder, rows, arm):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    args = argparse.Namespace(init=str(init), seed=SEED, prompt="scratch", layout="mixed")
    model, tok, bf16, count = v9.setup(args)
    records = [{"prompt": v9.render_prompt(tok, r["expression"]), "answer": int(r["answer"]),
                "expression": r["expression"]} for r in rows]
    meta = dict(prompt_version=v9.PROMPT_VERSION, official_only=True, prompt="scratch",
                max_new_tokens=128, mode="grpo", init=str(init), layout=args.layout,
                reward="product_reward", curriculum=f"v20_{arm}", seed=SEED,
                trainable_parameters=count)

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            v9.write_json(folder / f"checkpoint-{state.global_step}" / "v2_config.json",
                          dict(meta, step=state.global_step))

    config = GRPOConfig(
        output_dir=str(folder), max_steps=STEPS, per_device_train_batch_size=2,
        gradient_accumulation_steps=GROUP, num_generations=GROUP, max_prompt_length=256,
        max_completion_length=128, learning_rate=5e-6, temperature=0.8, top_p=1.0,
        top_k=None, beta=0.0, loss_type="bnpo", scale_rewards=False,
        reward_weights=[1.0, 0.0], mask_truncated_completions=True,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="steps", save_steps=EVERY, save_total_limit=2,
        report_to="none", remove_unused_columns=False, seed=SEED,
    )
    trainer = GRPOTrainer(model=model, args=config, processing_class=tok,
                          reward_funcs=[product_reward, v9.exact_reward],
                          train_dataset=Dataset.from_list(records), callbacks=[SaveMetadata()])
    start = time.monotonic()
    trainer.train()
    v9.write_json(folder / "history.json", trainer.state.log_history)
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    v9.write_json(folder / "stats.json", dict(meta, gpu=gpu, seconds=time.monotonic() - start,
                                            steps=trainer.state.global_step, lr=5e-6, group=GROUP))


def measure(adapter, destination, labels, arm, step):
    metrics = evaluate(adapter, destination)
    hits, first_hits = set(), set()
    for line in destination.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rid, text = record["id"], record["completion"]
        row = labels[rid]
        if v9.parse_answer(text) == int(row["answer"]):
            hits.add(rid)
        if PRODUCT_SUB.fullmatch(row["expression"]) and first_product_ok(text, row) is True:
            first_hits.add(rid)
    return dict(arm=arm, step=step, adapter=str(adapter), **metrics,
                correct=len(hits), mul_sub_first_correct=len(first_hits)), hits, first_hits


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("results/v15_mixed120/adapter"))
    parser.add_argument("--output", type=Path, default=Path("results/v20_product_curriculum40"))
    a = parser.parse_args()
    meta = json.loads((a.init / "v2_config.json").read_text(encoding="utf-8"))
    if (meta.get("prompt_version") != v9.PROMPT_VERSION or meta.get("prompt") != "scratch"
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("reward") != "product_reward" or meta.get("curriculum") != "mixed_exact"):
        parser.error("--init must point to the original V15 GRPO adapter.")

    rows = v9.train_rows()
    rng = random.Random(SEED)
    questions = rng.sample([r for r in rows if PRODUCT_SUB.fullmatch(r["expression"])], PROBE_QUESTIONS)
    a.output.mkdir(parents=True, exist_ok=False)
    print(f"Probing {len(questions)} official training questions with the original prompt.", flush=True)
    evidence = probe(a.init, questions)
    mixed = [i for i, counts in evidence.items() if counts["good"] and counts["wrong_product"]]
    v9.write_json(a.output / "probe.json", dict(adapter=str(a.init), seed=SEED + 1,
                  samples_per_question=PROBE_SAMPLES, groups=evidence, mixed_ids=mixed))
    print(f"Mixed product groups: {len(mixed)} / {len(questions)}", flush=True)
    if not mixed:
        print("No qualified groups. Saved probe.json; no training comparison was run.", flush=True)
        return
    arms = plans(rows, evidence.keys(), mixed, rng)
    v9.write_json(a.output / "train_plan.json", {
        arm: [row["id"] for row in batch] for arm, batch in arms.items()
    })
    gc.collect()
    torch.cuda.empty_cache()

    labels = {row["id"]: row for row in v9.rows(v9.ROOT / "validation.csv")}
    baseline, base_hits, base_first = measure(a.init, a.output / "v15_validation.csv", labels, "v15", 0)
    best, runs = baseline, [baseline]
    summary_path = a.output / "comparison.json"
    v9.write_json(summary_path, dict(best=best, runs=runs))
    for arm, batch in arms.items():
        folder = a.output / arm
        train(a.init, folder, batch, arm)
        gc.collect()
        torch.cuda.empty_cache()
        for step in range(EVERY, STEPS + 1, EVERY):
            adapter = folder / f"checkpoint-{step}"
            run, hits, first = measure(adapter, adapter / "validation.csv", labels, arm, step)
            run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                       first_gained=len(first - base_first), first_lost=len(base_first - first))
            runs.append(run)
            if run["correct"] > max(best["correct"], 280):
                best = run
            v9.write_json(summary_path, dict(best=best, runs=runs))
    print(json.dumps(dict(best=best, runs=runs), indent=2), flush=True)


if __name__ == "__main__":
    main()
