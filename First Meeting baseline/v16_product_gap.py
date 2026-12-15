"""V16 product-gap reward and mixed-outcome replay using the V9 prompt and parser."""

import argparse
import gc
import json
import re
import time
from pathlib import Path

import arithmetic_v9 as v9

TARGET = re.compile(r"(\d+)\s*\+\s*(\d+)\s*\*\s*(\d+)")
PRODUCT_SUB = re.compile(r"(\d+)\s*\*\s*(\d+)\s*-\s*(\d+)")
EQUATION = re.compile(
    r"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?"
    r"([+-]?\d+)\s*([*×+])\s*([+-]?\d+)\s*=\s*([+-]?\d+)"
)


def ordered_reward(completions, answer, expression, **kwargs):
    scores = v9.format_reward(completions, answer)
    for i, (text, gold, expr) in enumerate(zip(completions, answer, expression)):
        target = TARGET.fullmatch(expr)
        if target is None or scores[i] == 0:
            continue

        a, b, c = map(int, target.groups())
        products = set()
        linked = False
        for line in text.splitlines():
            match = EQUATION.fullmatch(line.strip())
            if match is None:
                continue
            left, op, right, result = match.groups()
            left, right, result = int(left), int(right), int(result)
            if op in ("*", "×") and (left, right) in ((b, c), (c, b)):
                products.add(result)
            elif op == "+" and result == int(gold):
                linked |= (left == a and right in products) or (right == a and left in products)

        if linked:
            scores[i] += 0.20 if scores[i] >= 1 else 0.10
        elif products and scores[i] >= 1:
            scores[i] += 0.10
    return scores



def strict_finish_reward(completions, answer, expression, **kwargs):
    scores = ordered_reward(completions, answer, expression, **kwargs)
    for i, (text, gold) in enumerate(zip(completions, answer)):
        prediction = v9.parse_answer(text)
        if prediction == v9.INVALID:
            scores[i] = 0.0
        elif prediction != int(gold):
            scores[i] = 0.05
    return scores


def find_start_adapter():
    import hashlib

    verified = "beb4566ec675957973ba679ac40ac42e1812c1c6a409ff099fc0f306be9a6fa8"
    for log in sorted(Path("results").rglob("validation.jsonl")):
        folder = log.parent
        meta_path = folder / "v2_config.json"
        if not (folder / "adapter_model.safetensors").is_file() or not meta_path.is_file():
            continue
        contents = log.read_bytes().replace(b"\r\n", b"\n").strip()
        if hashlib.sha256(contents).hexdigest() != verified:
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("reward") == "product_reward" and meta.get("official_only") is True:
            return folder
    raise SystemExit(
        "Could not locate the verified 93.33% V15 adapter. "
        "Run again with --init pointing to its checkpoint or adapter directory."
    )



def product_reward(completions, answer, expression, **kwargs):
    scores = strict_finish_reward(completions, answer, expression, **kwargs)
    for i, (text, gold, expr) in enumerate(zip(completions, answer, expression)):
        match = PRODUCT_SUB.fullmatch(expr)
        pred = v9.parse_answer(text)
        if match is None or pred == v9.INVALID:
            continue
        a, b, sub = map(int, match.groups())
        gold = int(gold)
        products = {}
        for line in text.splitlines():
            eq = EQUATION.fullmatch(line.strip())
            if eq and eq[2] in ("*", "×"):
                x, y, z = int(eq[1]), int(eq[3]), int(eq[4])
                products.setdefault(tuple(sorted((x, y))), set()).add(z)

        direct = any(p - sub == gold for p in products.get(tuple(sorted((a, b))), ()))
        partial = 0
        for whole, factor in ((a, b), (b, a)):
            tens, ones = divmod(factor, 10)
            if not tens or not ones:
                continue
            hits = 0
            for part in (tens * 10, ones):
                candidates = products.get(tuple(sorted((whole, part))), ())
                hits += any(p * factor == (gold + sub) * part for p in candidates)
            partial = max(partial, hits)

        if pred == gold and partial == 2:
            scores[i] += 0.15
        elif pred != gold:
            if direct or partial == 2:
                scores[i] = max(scores[i], 0.25)
            elif partial == 1:
                scores[i] = max(scores[i], 0.12)
    return scores



def probe_mixed(model, tok, questions, seed):
    import torch

    mixed = []
    counts = {"mixed": 0, "all_wrong": 0, "all_correct": 0}
    device = next(model.parameters()).device
    cuda_devices = [device.index] if device.type == "cuda" else []
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
            torch.manual_seed(seed + 1)
            for offset in range(0, len(questions), 4):
                batch = questions[offset:offset + 4]
                prompts = [v9.render_prompt(tok, row["expression"]) for row in batch]
                inputs = tok(prompts, padding=True, add_special_tokens=False,
                             return_tensors="pt").to(device)
                generated = model.generate(
                    **inputs, do_sample=True, temperature=0.8, top_p=1.0, top_k=0,
                    repetition_penalty=1.0, max_new_tokens=128, num_return_sequences=4,
                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                )
                tokens = generated[:, inputs["input_ids"].shape[1]:].tolist()
                texts = tok.batch_decode(tokens, skip_special_tokens=True)
                for j, row in enumerate(batch):
                    group = slice(j * 4, (j + 1) * 4)
                    hits = sum(
                        tok.eos_token_id in ids and v9.parse_answer(text) == int(row["answer"])
                        for ids, text in zip(tokens[group], texts[group])
                    )
                    if 0 < hits < 4:
                        mixed.append(row)
                        counts["mixed"] += 1
                    else:
                        counts["all_correct" if hits == 4 else "all_wrong"] += 1
    finally:
        model.train(was_training)
    return mixed, counts


def choose_replay(model, tok, hard, seed, output):
    import random

    rng = random.Random(seed)
    probe = rng.sample(hard, min(96, len(hard)))
    mixed, counts = probe_mixed(model, tok, probe, seed)
    mixed = mixed[:len(hard) // 3]
    chosen = {r["id"] for r in mixed}
    filler = [r for r in hard if r["id"] not in chosen]
    replay = mixed * 3 + rng.sample(filler, len(hard) - 3 * len(mixed))
    v9.write_json(output / "probe.json", {
        **counts, "questions": len(probe), "replay_rows": len(replay),
        "priority_ids": [r["id"] for r in mixed],
    })
    print(f"Training-only probe: {counts}; replay rows: {len(replay)}", flush=True)
    return replay



SUBTRACTION_STEP = re.compile(
    r"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?"
    r"([+-]?\d+)\s*[-−]\s*([+-]?\d+)\s*=\s*([+-]?\d+)"
)


def product_gap_reward(completions, answer, expression, **kwargs):
    scores = product_reward(completions, answer, expression, **kwargs)
    for i, (text, label, expr) in enumerate(zip(completions, answer, expression)):
        problem = PRODUCT_SUB.fullmatch(expr)
        gold = int(label)
        pred = v9.parse_answer(text)
        if problem is None or pred in (v9.INVALID, gold):
            continue

        a, b, sub = map(int, problem.groups())
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        first = EQUATION.fullmatch(lines[0])
        if first is None or first[2] not in ("*", "×"):
            continue
        if sorted((int(first[1]), int(first[3]))) != sorted((a, b)):
            continue

        product = int(first[4])
        if product - sub != pred:
            continue
        target_step = (product, sub, pred)
        linked = any(
            tuple(map(int, match.groups())) == target_step
            for line in lines[1:] if (match := SUBTRACTION_STEP.fullmatch(line))
        )
        if linked:
            gap = abs(pred - gold)
            scores[i] = max(scores[i], 0.05 + 0.10 * 50 / (50 + gap))
    return scores


def train(a, output):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    original = v9.train_rows()
    focus = [row for row in original if TARGET.fullmatch(row["expression"])]
    hard_focus = [r for r in original if PRODUCT_SUB.fullmatch(r["expression"])]
    a.prompt = "scratch"
    a.layout = "mixed"
    a.init = str(a.init)
    model, tok, bf16, count = v9.setup(a)
    replay = choose_replay(model, tok, hard_focus, a.seed, output)
    data = original + focus + hard_focus + replay
    ds = Dataset.from_list([
        {"prompt": v9.render_prompt(tok, r["expression"]),
         "answer": int(r["answer"]), "expression": r["expression"]}
        for r in data
    ])
    meta = {
        "prompt_version": v9.PROMPT_VERSION, "official_only": True, "prompt": a.prompt,
        "max_new_tokens": 128, "mode": "grpo", "init": a.init, "layout": a.layout,
        "reward": "product_gap_reward", "curriculum": "mixed_exact", "seed": a.seed, "trainable_parameters": count,
    }

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = output / f"checkpoint-{state.global_step}" / "v2_config.json"
            v9.write_json(path, {**meta, "step": state.global_step})

    config = GRPOConfig(
        output_dir=str(output), max_steps=a.steps, per_device_train_batch_size=2,
        gradient_accumulation_steps=a.group, num_generations=a.group, max_prompt_length=256,
        max_completion_length=128, learning_rate=a.lr, temperature=.8, top_p=1., top_k=None,
        beta=0., loss_type="bnpo", scale_rewards=False, reward_weights=[1., 0.],
        mask_truncated_completions=True, fp16=not bf16, bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=10, save_strategy="steps", save_steps=a.every,
        save_total_limit=3, report_to="none", remove_unused_columns=False, seed=a.seed,
    )
    trainer = GRPOTrainer(
        model=model, args=config, processing_class=tok,
        reward_funcs=[product_gap_reward, v9.exact_reward], train_dataset=ds,
        callbacks=[SaveMetadata()],
    )
    start = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - start
    adapter = output / "adapter"
    trainer.save_model(str(adapter))
    tok.save_pretrained(str(adapter))
    v9.write_json(adapter / "v2_config.json", {**meta, "step": trainer.state.global_step})
    v9.write_json(output / "stats.json", {**meta, "steps": trainer.state.global_step,
        "lr": a.lr, "group": a.group, "mean_focus_repeats": {"add_mul": 2, "mul_sub": 3}, "seconds": elapsed,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"})
    v9.write_json(output / "history.json", trainer.state.log_history)


def grade(path):
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    saved = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    predictions = {r["id"]: r["completion"] for r in saved}
    if len(saved) != len(labels) or predictions.keys() != labels.keys():
        raise ValueError(f"Prediction IDs do not match the complete validation set: {path}")
    groups = {k: [] for k in ("all", "easy", "medium", "hard", "add_mul", "mul_sub")}
    invalid = 0
    for key, row in labels.items():
        answer = v9.parse_answer(predictions[key])
        correct = answer == int(row["answer"])
        invalid += answer == v9.INVALID
        groups["all"].append(correct)
        groups[row["difficulty"]].append(correct)
        if TARGET.fullmatch(row["expression"]):
            groups["add_mul"].append(correct)
        if PRODUCT_SUB.fullmatch(row["expression"]):
            groups["mul_sub"].append(correct)
    return {**{k: sum(v) / len(v) for k, v in groups.items()}, "invalid": invalid}


def evaluate(adapter, destination):
    v9.predict(argparse.Namespace(adapter=str(adapter), prompt="scratch", data="validation.csv",
                                  output=str(destination), batch=4, limit_per_level=0))
    return grade(destination.with_suffix(".jsonl"))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/v16_product_gap60"))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--group", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.init is None:
        args.init = find_start_adapter()
    print(f"Starting adapter: {args.init}", flush=True)
    meta = json.loads((args.init / "v2_config.json").read_text())
    if meta.get("prompt_version") != v9.PROMPT_VERSION or meta.get("mode") != "grpo":
        parser.error("Select a trained V9 GRPO adapter as --init.")
    if args.steps < 1 or args.every < 1:
        parser.error("--steps and --every must be positive.")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    train(args, output)
    gc.collect()
    torch.cuda.empty_cache()

    checkpoints = sorted(output.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    candidates = [p for p in checkpoints if int(p.name.split("-")[-1]) < args.steps]
    candidates.append(output / "adapter")
    initial = Path(args.init)
    start = evaluate(initial, output / "start_validation.csv")
    results = [dict(adapter=str(initial), **start)]
    for adapter in candidates:
        result = evaluate(adapter, adapter / "validation.csv")
        results.append(dict(adapter=str(adapter), **result))

    best = max(results, key=lambda row: row["all"])
    v9.write_json(output / "comparison.json", {"best": best, "runs": results})
    print(json.dumps({"best": best, "runs": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
