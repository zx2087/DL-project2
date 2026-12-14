"""Extend the V78 recipe while evaluating each milestone with the original V9 prompt."""

import argparse
import hashlib
import json
from copy import copy
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig

import arithmetic_v9 as v9
from v16_product_gap import grade
from v23_sampling_probe import generate
from v78_uncertain_prefix import UncertainPrefixTrainer


MILESTONES = (40, 80, 160, 320, 640, 960, 1280)
NAME = "v79_long_grpo"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def accuracy(model, tok, labels, destination):
    was_training = model.training
    original = model.generation_config
    model.generation_config = copy(original)
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()
    try:
        records = [dict(id=row["id"], completion=outputs[0][0])
                   for row, outputs in generate(model, tok, list(labels.values()), 1)]
    finally:
        model.generation_config = original
        model.train(was_training)

    destination.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    metrics = grade(destination)
    hits = {row["id"] for row in records
            if v9.parse_answer(row["completion"]) == int(labels[row["id"]]["answer"])}
    return metrics, hits


def train(args, prior, weights_sha, rows, source):
    output = args.output
    milestones = sorted({step for step in (*MILESTONES, args.steps) if step <= args.steps})
    plan = dict(prior, init_sha256=weights_sha, optimizer_steps=args.steps, rollout_batches=args.steps,
                lr_scheduler_type="constant", checkpoints=milestones, curriculum=NAME)
    plan_path = output / "train_plan.json"
    report_path = output / "comparison.json"
    config = GRPOConfig(
        output_dir=str(output), max_steps=args.steps, per_device_train_batch_size=2,
        gradient_accumulation_steps=prior["group"], num_generations=prior["group"],
        max_prompt_length=256, max_completion_length=128, num_iterations=1,
        learning_rate=prior["lr"], lr_scheduler_type="constant", temperature=0.8,
        top_p=1.0, top_k=None, beta=0.0, loss_type="bnpo", scale_rewards=False,
        reward_weights=[1.0, 0.0], mask_truncated_completions=True,
        use_cpu=not torch.cuda.is_available(),
        fp16=torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8,
        bf16=torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=10, save_strategy="steps", save_steps=args.steps,
        report_to="none", remove_unused_columns=False, seed=prior["training_seed"],
    )
    if args.resume:
        if read(plan_path) != plan:
            raise ValueError("Resume with the same adapter, V78 plan and total step limit.")
        report = read(report_path)
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(plan_path, plan)
        report = {"runs": [], "best": None, "complete": False}
        write(report_path, report)

    latest = next((run["step"] for run in reversed(report["runs"]) if run["step"]), 0)
    resume = output / f"checkpoint-{latest}" if latest else None
    if latest >= args.steps:
        report["complete"] = True
        write(report_path, report)
        print(f"Training already complete. Best adapter: {report['best']['adapter']}", flush=True)
        return

    setup = argparse.Namespace(init=str(args.init), seed=prior["training_seed"],
                               prompt="scratch", layout=source["layout"])
    model, tok, _, count = v9.setup(setup)
    if count != 964_608:
        raise ValueError(f"Expected the V37 LoRA layout with 964,608 trainable parameters, got {count:,}.")
    data = Dataset.from_list([
        dict(prompt=v9.render_prompt(tok, row["expression"]), expression=row["expression"],
             answer=int(row["answer"])) for row in rows
    ])
    labels = {row["id"]: row for row in v9.rows(v9.ROOT / "validation.csv")}
    baseline_log = output / "source_validation.jsonl"

    if report["runs"]:
        records = map(json.loads, baseline_log.read_text(encoding="utf-8").splitlines())
        baseline_hits = {record["id"] for record in records
                         if v9.parse_answer(record["completion"]) == int(labels[record["id"]]["answer"])}
    else:
        metrics, baseline_hits = accuracy(model, tok, labels, baseline_log)
        base = dict(adapter=str(args.init), step=0, correct=len(baseline_hits), **metrics)
        report.update(runs=[base], best=base)
        write(report_path, report)
        print(f"Start: {base['correct']}/{len(labels)}, hard {base['hard']:.2%}, "
              f"mul_sub {base['mul_sub']:.2%}", flush=True)

    audit = dict(anchor_rollouts=0, target_rollouts=0, sampled_groups=0)
    if resume:
        audit.update(read(resume / "v2_config.json")["rollout_audit"])

    class Milestones(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in milestones:
                control.should_save = True

        def on_save(self, args, state, control, **kwargs):
            step = state.global_step
            path = output / f"checkpoint-{step}"
            write(path / "v2_config.json", dict(
                source, step=step, init=str(setup.init), curriculum=NAME,
                reward=prior["reward"], trainable_parameters=count, rollout_audit=audit,
                num_iterations=1, lr_scheduler_type="constant",
            ))
            write(output / "history.json", state.log_history)
            collect(step, path, kwargs["model"])

    def collect(step, path, checkpoint_model):
        metrics, hits = accuracy(checkpoint_model, tok, labels, path / "validation.jsonl")
        run = dict(adapter=str(path), step=step, correct=len(hits), **metrics,
                   gained=len(hits - baseline_hits), lost=len(baseline_hits - hits))
        report["runs"].append(run)
        report["best"] = max(report["runs"], key=lambda run: run["correct"])
        report["audit"] = audit
        write(report_path, report)
        print(f"Step {step}: {run['correct']}/{len(labels)}, hard {run['hard']:.2%}, "
              f"mul_sub {run['mul_sub']:.2%}, gained {run['gained']}, lost {run['lost']}", flush=True)

    def reward(completions, answer, **kwargs):
        audit["sampled_groups"] += len(completions) // prior["group"]
        return v9.exact_reward(completions, answer)

    trainer = UncertainPrefixTrainer(
        model=model, args=config, processing_class=tok,
        reward_funcs=[reward, v9.exact_reward], train_dataset=data, callbacks=[Milestones()],
    )
    trainer.audit = audit
    if resume:
        trainer.training_prefixes = read(output / "prefix_probe.json")["prefixes"]
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    write(output / "history.json", trainer.state.log_history)
    report.update(complete=trainer.state.global_step == args.steps, audit=audit)
    write(report_path, report)
    print(f"Best adapter: {report['best']['adapter']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("results/v37_rollout_reuse120/reuse/checkpoint-80"))
    parser.add_argument("--plan", type=Path, default=Path("results/v78_uncertain_prefix/train_plan.json"))
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    parser.add_argument("--steps", type=int, default=1280)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive.")
    if not (args.init / "adapter_model.safetensors").is_file():
        parser.error(f"The V37 adapter weights are missing at {args.init}.")
    if not args.plan.is_file():
        parser.error(f"The V78 training plan is missing at {args.plan}.")
    source = read(args.init / "v2_config.json")
    if (source.get("official_only") is not True or source.get("mode") != "grpo"
            or source.get("prompt") != "scratch" or source.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Use the official V9-prompt GRPO adapter from the start of V78.")

    plan = read(args.plan)
    weights_sha = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    expected = dict(init_sha256=weights_sha, num_iterations=1, kl_beta=0.20, kl_scope="non_mul_sub",
                    anchor_kl_normalization="all_completion_tokens", rank_filter="none",
                    credit_span="full_sampled_completion", reward="official_exact_final_answer",
                    training_prefix="uncertain_product_digit_prefix_from_original_model")
    if any(plan.get(key) != value for key, value in expected.items()):
        parser.error("The V78 plan does not match the starting weights and recipe.")
    official = {row["id"]: row for row in v9.train_rows()}
    ids = plan["train_ids"]
    if not ids or len(ids) != len(set(ids)) or len(ids) % 2 or not set(ids) <= official.keys():
        parser.error("The plan must contain an even number of unique official training IDs.")
    train(args, plan, weights_sha, [official[rid] for rid in ids], source)


if __name__ == "__main__":
    main()
