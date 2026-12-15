"""Single-GPU GRPO with training-only probing and paired curriculum/reward ablations."""

import argparse
import os
import shutil
from pathlib import Path

from v20_reward import product_reward
from v21_core import (LIMIT, MODEL, PROMPT_VERSION, TRAIN_SHA, V20_SHA, load_model,
                      read_rows, release, render_prompt, verify_adapter, write_json)
from v21_curriculum import candidate_pools, plans, probe
from v21_predict import predict, rank
from v21_reward import chain_reward, exact_reward


def train(args, initial, folder, rows, strategy, reward_name, steps, lr):
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    layout = "mixed"
    if initial:
        source, digest = verify_adapter(initial)
        layout = source["layout"]
    else:
        digest = None
    model, tok, bf16, count = load_model(initial, args.seed, trainable=True)
    dataset = Dataset.from_list([
        dict(prompt=render_prompt(tok, row["expression"]), answer=int(row["answer"]),
             expression=row["expression"]) for row in rows
    ])
    reward = {"v20": product_reward, "chain": chain_reward}[reward_name]
    meta = dict(prompt_version=PROMPT_VERSION, official_only=True, prompt="scratch",
                max_new_tokens=LIMIT, mode="grpo", layout=layout, model=MODEL,
                init=initial, init_sha256=digest, train_sha256=TRAIN_SHA,
                reward=reward.__name__, curriculum="v21_" + strategy, seed=args.seed,
                trainable_parameters=count, learning_rate=lr, group=args.group,
                training_rows=len(rows))

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                path = folder / f"checkpoint-{state.global_step}" / "v2_config.json"
                write_json(path, dict(meta, step=state.global_step))

    # Keep the V20 generation budget: two distinct prompts per optimizer update.
    # The zero-weight exact reward is logged independently of the training signal.
    config = GRPOConfig(
        output_dir=str(folder), max_steps=steps, per_device_train_batch_size=2,
        gradient_accumulation_steps=args.group, num_generations=args.group,
        max_prompt_length=256, max_completion_length=LIMIT,
        learning_rate=lr, temperature=0.8, top_p=1.0, top_k=None,
        beta=0.0, loss_type="bnpo", scale_rewards=False, reward_weights=[1.0, 0.0],
        mask_truncated_completions=True, max_grad_norm=1.0,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=min(10, steps), report_to="none", remove_unused_columns=False,
        save_strategy="no" if strategy == "bootstrap" else "steps",
        save_steps=args.every, save_only_model=True, save_safetensors=True,
        seed=args.seed, data_seed=args.seed,
    )
    trainer = GRPOTrainer(model=model, args=config, processing_class=tok,
                          reward_funcs=[reward, exact_reward], train_dataset=dataset,
                          callbacks=[SaveMetadata()])
    trainer.train()
    final = folder / "adapter"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    write_json(final / "v2_config.json", dict(meta, step=trainer.state.global_step))
    write_json(folder / "history.json", trainer.state.log_history)
    return final


def evaluate(args, adapter, name, step, validation, reference=None):
    _, digest = verify_adapter(adapter)
    output = args.output / "validation" / f"{name}_{step}.csv"
    scores, hits = predict(adapter, validation, output, args.batch, args.seed, validation=True)
    release()
    if reference is None:
        reference = hits
    result = dict(arm=name, step=step, adapter=str(adapter.resolve()), sha256=digest,
                  gained=len(hits - reference), lost=len(reference - hits), **scores)
    print(f"{name} @ {step}: {result['correct']}/{result['total']} "
          f"(+{result['gained']}, -{result['lost']})", flush=True)
    return result, hits


def export_best(folder, runs):
    best = max(runs, key=rank)
    source = Path(best["adapter"])
    destination = folder / "best"
    destination.mkdir()
    for filename in ("adapter_model.safetensors", "adapter_config.json", "v2_config.json"):
        shutil.copy2(source / filename, destination / filename)
    verify_adapter(destination, best["sha256"])
    write_json(folder / "comparison.json", dict(best=best, runs=runs))
    write_summary(folder, runs, best)
    print(f"Selected {best['arm']} at step {best['step']}. Saved to {destination}")


def write_summary(folder, runs, best):
    """Write a meeting-ready table using only measured validation results."""
    lines = [
        "# V21 validation results", "",
        f"Selected **{best['arm']}**, step {best['step']} "
        f"({best['correct']}/{best['total']} correct).", "",
        "Gains and losses use the same initial adapter for every run. "
        "Missing groups are shown as a dash.", "",
        "| Arm | Step | All | Easy | Medium | Hard | Mul-sub | Add-mul | Gained | Lost | Invalid | Truncated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        values = [run["arm"], str(run["step"])]
        for key in ("all", "easy", "medium", "hard", "mul_sub", "add_mul"):
            values.append("-" if run[key] is None else f"{run[key]:.2%}")
        values.extend(str(run[k]) for k in ("gained", "lost", "invalid", "truncated"))
        lines.append("| " + " | ".join(values) + " |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--init", type=Path, help="V9-format GRPO adapter, e.g. V15 or V20.")
    start.add_argument("--bootstrap", action="store_true", help="Train a fresh mixed LoRA first.")
    parser.add_argument("--bootstrap-steps", type=int, default=450)
    parser.add_argument("--verify-v20", action="store_true", help="Require the original V20 hash.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/v21"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--group", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--ablation", action="store_true", help="Run all four paired arms.")
    args = parser.parse_args()
    if min(args.batch, args.every, args.steps, args.bootstrap_steps) <= 0 or args.samples < 2:
        parser.error("Positive sizes and at least two probe samples are required.")
    if not 0 < args.lr < 1 or not 0 <= args.seed < 2**32 - 2:
        parser.error("Invalid learning rate or seed.")
    if args.verify_v20 and not args.init:
        parser.error("--verify-v20 requires --init.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use one process and one GPU to preserve the prompt budget.")
    return args


def main():
    args = arguments()
    rows = read_rows(args.data_dir, "train")
    validation = read_rows(args.data_dir, "validation")
    if {r["id"] for r in rows} & {r["id"] for r in validation}:
        raise ValueError("Training and validation IDs overlap.")
    pools, quotas, questions = candidate_pools(rows, 2 * args.steps, args.seed)
    initial = args.init
    if initial:
        verify_adapter(initial, V20_SHA if args.verify_v20 else None)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "arguments.json", vars(args))
    if args.bootstrap:
        initial = train(args, None, args.output / "bootstrap", rows, "bootstrap",
                        "chain", args.bootstrap_steps, 2e-5)
        release()
    evidence = probe(initial, questions, args.seed, args.batch, args.samples) if questions else {}
    release()
    batches = plans(pools, quotas, evidence, args.seed)
    write_json(args.output / "probe.json", evidence)
    write_json(args.output / "train_plan.json", dict(
        quotas=quotas, identical=batches["random"] == batches["adaptive"],
        ids={k: [r["id"] for r in batch] for k, batch in batches.items()},
    ))

    baseline, hits = evaluate(args, initial, "initial", 0, validation)
    runs = [baseline]
    arms = [("adaptive", "chain")]
    if args.ablation:
        arms = [("random", "v20"), ("adaptive", "v20"), ("random", "chain")] + arms

    cached = {}
    for strategy, reward in arms:
        name = f"{strategy}_{reward}"
        batch = batches[strategy]
        signature = (reward, tuple(r["id"] for r in batch))
        if signature in cached:
            print(f"{name} duplicates {cached[signature]}. Skipping identical training.")
            continue
        cached[signature] = name
        folder = args.output / name
        final = train(args, initial, folder, batch, strategy, reward, args.steps, args.lr)
        release()
        # Evaluate the final adapter even if the save interval does not divide max_steps.
        candidates = [(step, folder / f"checkpoint-{step}")
                      for step in range(args.every, args.steps, args.every)]
        for step, path in candidates + [(args.steps, final)]:
            result, _ = evaluate(args, path, name, step, validation, hits)
            runs.append(result)
            write_json(args.output / "runs.json", runs)
    export_best(args.output, runs)


if __name__ == "__main__":
    main()
