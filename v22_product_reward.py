import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import arithmetic_v9 as v9
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_predict import DEFAULT_ADAPTER, EXPECTED_SHA256
from v20_product_curriculum import first_product_ok, measure

STEPS, SAVE_EVERY, GROUP, SEED = 60, 20, 8, 42
LR = 3e-6
BONUS = 0.35


def first_line_reward(completions, answer, expression, **kwargs):
    scores = product_reward(completions, answer, expression, **kwargs)
    for i, (text, gold, expr) in enumerate(zip(completions, answer, expression)):
        if (PRODUCT_SUB.fullmatch(expr) and v9.parse_answer(text) != v9.INVALID
                and first_product_ok(text, {"expression": expr, "answer": gold}) is True):
            scores[i] += BONUS
    return scores


def training_rows():
    pools = {k: [] for k in ("mul_sub", "hard", "medium", "easy")}
    for row in v9.train_rows():
        key = "mul_sub" if PRODUCT_SUB.fullmatch(row["expression"]) else row["difficulty"]
        pools[key].append(row)
    rng = random.Random(SEED)
    data = []
    for key, count in (("mul_sub", 60), ("hard", 20), ("medium", 20), ("easy", 20)):
        data.extend(rng.sample(pools[key], count))
    return data


def train(init, folder, rows, reward):
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    args = argparse.Namespace(init=str(init), seed=SEED, prompt="scratch", layout="mixed")
    model, tok, bf16, count = v9.setup(args)
    data = Dataset.from_list([
        {"prompt": v9.render_prompt(tok, row["expression"]), "answer": int(row["answer"]),
         "expression": row["expression"]} for row in rows
    ])
    meta = dict(prompt_version=v9.PROMPT_VERSION, official_only=True, prompt="scratch",
                mode="grpo", init=str(init), layout=args.layout, max_new_tokens=128,
                reward=reward.__name__, curriculum="v22_fixed_rows", seed=SEED,
                trainable_parameters=count)

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = folder / f"checkpoint-{state.global_step}" / "v2_config.json"
            v9.write_json(path, dict(meta, step=state.global_step))

    config = GRPOConfig(
        output_dir=str(folder), max_steps=STEPS, per_device_train_batch_size=2,
        gradient_accumulation_steps=GROUP, num_generations=GROUP, max_prompt_length=256,
        max_completion_length=128, learning_rate=LR, temperature=0.8, top_p=1.0,
        top_k=None, beta=0.0, loss_type="bnpo", scale_rewards=False,
        reward_weights=[1.0, 0.0], mask_truncated_completions=True,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="steps", save_steps=SAVE_EVERY, save_total_limit=3,
        report_to="none", remove_unused_columns=False, seed=SEED,
    )
    trainer = GRPOTrainer(model=model, args=config, processing_class=tok,
                          reward_funcs=[reward, v9.exact_reward], train_dataset=data,
                          callbacks=[SaveMetadata()])
    trainer.train()
    v9.write_json(folder / "history.json", trainer.state.log_history)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=Path("results/v22_product_reward60"))
    a = parser.parse_args()
    weights = a.init / "adapter_model.safetensors"
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED_SHA256:
        parser.error("--init must contain the verified V20 checkpoint-20 adapter weights.")
    rows = training_rows()
    a.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(a.output / "train_plan.json", {
        "train_ids": [r["id"] for r in rows], "lr": LR, "group": GROUP,
        "steps": STEPS, "checkpoint_interval": SAVE_EVERY, "first_line_bonus": BONUS,
    })

    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(a.init, a.output / "v20_validation.csv", labels, "v20", 0)
    runs, best = [base], base
    report = a.output / "comparison.json"
    v9.write_json(report, dict(best=best, runs=runs))
    for arm, reward in (("control", product_reward), ("first_line", first_line_reward)):
        folder = a.output / arm
        train(a.init, folder, rows, reward)
        gc.collect()
        torch.cuda.empty_cache()
        for step in range(SAVE_EVERY, STEPS + 1, SAVE_EVERY):
            checkpoint = folder / f"checkpoint-{step}"
            run, hits, first = measure(checkpoint, checkpoint / "validation.csv", labels, arm, step)
            run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                       first_gained=len(first - base_first), first_lost=len(base_first - first))
            runs.append(run)
            if run["correct"] > max(best["correct"], 281):
                best = run
            v9.write_json(report, dict(best=best, runs=runs))
    print(json.dumps(dict(best=best, runs=runs), indent=2), flush=True)


if __name__ == "__main__":
    main()
