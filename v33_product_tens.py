import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

import arithmetic_v9 as v9
import v22_product_reward as recipe
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_product_curriculum import FIRST_PRODUCT, measure
from v32_first_step_grpo import AUX_WEIGHT, INIT, FirstStepTrainer, normalize_first_rewards


def tens_signal(text, row):
    problem = PRODUCT_SUB.fullmatch(row["expression"])
    if problem is None or v9.parse_answer(text) == v9.INVALID:
        return None
    left, right, sub = map(int, problem.groups())
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            break
        offset += len(line)
    else:
        return None
    product = FIRST_PRODUCT.fullmatch(line.strip())
    if product is None or sorted(map(int, product.groups()[:2])) != sorted((left, right)):
        return None
    number = product[3]
    digits = [i for i, char in enumerate(number) if char.isdecimal()]
    if number.startswith("-") or len(digits) < 2:
        return None
    tens = digits[-2]
    position = offset + len(line) - len(line.lstrip()) + product.start(3) + tens
    expected = (int(row["answer"]) + sub) // 10 % 10
    return position, int(number[tens]) == expected


def aligned_digit(tok, ids, text, position):
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    for i in range(len(ids)):
        prefix = tok.decode(ids[:i + 1], **options)
        if len(prefix) <= position:
            continue
        if (prefix == text[:position + 1]
                and tok.decode(ids[i:i + 1], **options) == text[position]):
            return i
        return None
    return None


class TensTrainer(FirstStepTrainer):
    def _generate_and_score_completions(self, inputs):
        if self.accelerator.num_processes != 1:
            raise ValueError("Run this experiment using one training process.")
        # Use TRL's rollouts and main reward before adding the digit-level targets.
        batch = GRPOTrainer._generate_and_score_completions(self, inputs)
        ids = batch["completion_ids"].tolist()
        lengths = batch["completion_mask"].sum(dim=1).tolist()
        group = self.num_generations
        if len(ids) != len(inputs) or len(inputs) % group:
            raise RuntimeError("Expected a complete batch of rollout groups.")
        tok = self.processing_class
        scores = [0.0] * len(ids)
        eligible = [False] * len(ids)
        masks = [[False] * len(seq) for seq in ids]
        for i, (row, seq, length) in enumerate(zip(inputs, ids, lengths)):
            if not length or PRODUCT_SUB.fullmatch(row["expression"]) is None:
                continue
            seq = seq[:length]
            text = tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            signal = tens_signal(text, row)
            if signal is None:
                continue
            position, correct = signal
            j = aligned_digit(tok, seq, text, position)
            if j is not None:
                eligible[i], scores[i], masks[i][j] = True, float(correct), True

        device = batch["completion_ids"].device
        aux, mixed = normalize_first_rewards(
            torch.tensor(scores, device=device), torch.tensor(eligible, device=device), group,
        )
        batch["first_advantage"] = aux
        batch["first_mask"] = torch.tensor(masks, device=device) & aux.ne(0).unsqueeze(1)
        mode = "train" if self.model.training else "eval"
        target = sum(PRODUCT_SUB.fullmatch(row["expression"]) is not None for row in inputs[::group])
        self._metrics[mode]["tens_mixed_groups"].append(mixed)
        self._metrics[mode]["tens_target_groups"].append(target)
        self._metrics[mode]["tens_eligible_rollouts"].append(sum(eligible))
        return batch


def train(init, folder, rows):
    args = argparse.Namespace(init=str(init), seed=recipe.SEED, prompt="scratch", layout="mixed")
    model, tok, bf16, count = v9.setup(args)
    data = Dataset.from_list([
        dict(prompt=v9.render_prompt(tok, r["expression"]), answer=int(r["answer"]),
             expression=r["expression"]) for r in rows
    ])
    meta = dict(
        prompt_version=v9.PROMPT_VERSION, official_only=True, prompt="scratch",
        mode="grpo", init=str(init), layout=args.layout, max_new_tokens=128,
        curriculum="v33_product_tens", reward="product_reward", seed=recipe.SEED,
        trainable_parameters=count, first_step_weight=AUX_WEIGHT,
    )

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = folder / f"checkpoint-{state.global_step}" / "v2_config.json"
            v9.write_json(path, dict(meta, step=state.global_step))

    config = GRPOConfig(
        output_dir=str(folder), max_steps=recipe.STEPS, per_device_train_batch_size=2,
        gradient_accumulation_steps=recipe.GROUP, num_generations=recipe.GROUP,
        max_prompt_length=256, max_completion_length=128, learning_rate=recipe.LR,
        temperature=0.8, top_p=1.0, top_k=None, beta=0.0, loss_type="bnpo",
        scale_rewards=True, reward_weights=[1.0, 0.0], mask_truncated_completions=True,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="steps", save_steps=recipe.SAVE_EVERY,
        save_total_limit=3, report_to="none", remove_unused_columns=False, seed=recipe.SEED,
    )
    trainer = TensTrainer(
        model=model, args=config, processing_class=tok, train_dataset=data,
        reward_funcs=[product_reward, v9.exact_reward], callbacks=[SaveMetadata()],
    )
    trainer.train()
    v9.write_json(folder / "history.json", trainer.state.log_history)


def score(adapter, csv, labels, arm, step):
    run, hits, first = measure(adapter, csv, labels, arm, step)
    tens_correct = 0
    for line in csv.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        result = tens_signal(item["completion"], labels[item["id"]])
        tens_correct += result is not None and result[1]
    run["mul_sub_tens_correct"] = tens_correct
    return run, hits, first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--output", type=Path, default=Path("results/v33_product_tens60"))
    args = parser.parse_args()
    meta = json.loads((args.init / "v2_config.json").read_text(encoding="utf-8"))
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("--init must point to V25 coverage/checkpoint-200.")

    rows = recipe.training_rows()
    weights = args.init / "adapter_model.safetensors"
    plan = dict(
        train_ids=[r["id"] for r in rows], init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        steps=recipe.STEPS, group=recipe.GROUP, lr=recipe.LR, seed=recipe.SEED,
        scale_rewards=True, first_step_weight=AUX_WEIGHT,
    )
    previous = Path("results/v32_first_step60")
    controls = []
    if (previous / "train_plan.json").is_file() and (previous / "comparison.json").is_file():
        old = json.loads((previous / "train_plan.json").read_text(encoding="utf-8"))
        if all(old.get(key) == value for key, value in plan.items()):
            comparison = json.loads((previous / "comparison.json").read_text(encoding="utf-8"))
            controls = [r for r in comparison["runs"] if r["arm"] == "first_step"]
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(plan, auxiliary_target="product_tens"))

    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = score(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    best, runs = base, [base]
    report = args.output / "comparison.json"
    v9.write_json(report, dict(best=best, v32_control=controls, runs=runs))

    folder = args.output / "tens"
    train(args.init, folder, rows)
    gc.collect()
    torch.cuda.empty_cache()
    for step in range(recipe.SAVE_EVERY, recipe.STEPS + 1, recipe.SAVE_EVERY):
        adapter = folder / f"checkpoint-{step}"
        run, hits, first = score(adapter, adapter / "validation.csv", labels, "tens", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(281, best["correct"]):
            best = run
        v9.write_json(report, dict(best=best, v32_control=controls, runs=runs))
    print(report, flush=True)


if __name__ == "__main__":
    main()
