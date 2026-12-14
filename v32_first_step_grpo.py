import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from trl import GRPOConfig, GRPOTrainer

import arithmetic_v9 as v9
import v22_product_reward as v22
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_product_curriculum import first_product_ok, measure
from v28_place_value import INIT

AUX_WEIGHT = 0.20


def line_mask(tok, ids, text):
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            end = offset + len(line.rstrip("\r\n"))
            break
        offset += len(line)
    else:
        return []
    positions = []
    before = 0
    for i in range(len(ids)):
        after = len(tok.decode(ids[:i + 1], skip_special_tokens=True,
                               clean_up_tokenization_spaces=False))
        if after > end:
            break
        if before >= offset and after > before:
            positions.append(i)
        before = after
    return positions


def normalize_first_rewards(scores, eligible, group):
    y = scores.view(-1, group)
    active = eligible.view(-1, group)
    count = active.sum(dim=1, keepdim=True)
    mean = (y * active).sum(dim=1, keepdim=True) / count.clamp_min(1)
    centered = (y - mean) * active
    std = (centered.square().sum(dim=1, keepdim=True) / (count - 1).clamp_min(1)).sqrt()
    return (centered / (std + 1e-4)).flatten(), std.gt(0).sum().item()


class FirstStepTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        if self.accelerator.num_processes != 1:
            raise ValueError("Run this experiment using one training process.")
        batch = super()._generate_and_score_completions(inputs)
        ids = batch["completion_ids"].tolist()
        lengths = batch["completion_mask"].sum(dim=1).tolist()
        groups = self.num_generations
        if len(ids) != len(inputs) or len(inputs) % groups:
            raise RuntimeError("Expected a complete batch of rollout groups.")
        tok = self.processing_class
        scores = [0.0] * len(inputs)
        eligible = [False] * len(inputs)
        masks = [[False] * len(seq) for seq in ids]
        for i, (row, seq, length) in enumerate(zip(inputs, ids, lengths)):
            if not length or PRODUCT_SUB.fullmatch(row["expression"]) is None:
                continue
            seq = seq[:length]
            text = tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            first = first_product_ok(text, row)
            if first is None or v9.parse_answer(text) == v9.INVALID:
                continue
            positions = line_mask(tok, seq, text)
            if positions:
                eligible[i] = True
                scores[i] = float(first)
                for j in positions:
                    masks[i][j] = True
        device = batch["completion_ids"].device
        aux, mixed = normalize_first_rewards(
            torch.tensor(scores, device=device), torch.tensor(eligible, device=device),
            groups,
        )
        batch["first_advantage"] = aux
        batch["first_mask"] = torch.tensor(masks, device=device) & aux.ne(0).unsqueeze(1)
        mode = "train" if self.model.training else "eval"
        target = sum(PRODUCT_SUB.fullmatch(r["expression"]) is not None for r in inputs[::groups])
        self._metrics[mode]["first_step_mixed_groups"].append(mixed)
        self._metrics[mode]["first_step_target_groups"].append(target)
        return batch

    def _compute_loss(self, model, inputs):
        mask = inputs["completion_mask"]
        ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
        attention = torch.cat((inputs["prompt_mask"], mask), dim=1)
        logps = self._get_per_token_logps(model, ids, attention, mask.shape[1])
        old = inputs["old_per_token_logps"]
        ratio = (logps - (logps.detach() if old is None else old)).exp()
        clipped = ratio.clamp(1 - self.epsilon_low, 1 + self.epsilon_high)

        advantage = inputs["advantages"].unsqueeze(1)
        ordinary = -torch.minimum(ratio * advantage, clipped * advantage)
        main_loss = (ordinary * mask).sum() / mask.sum().clamp_min(1)

        first = inputs["first_advantage"].unsqueeze(1)
        first_mask = inputs["first_mask"] & mask.bool()
        process = -torch.minimum(ratio * first, clipped * first)
        process_loss = (process * first_mask).sum() / first_mask.sum().clamp_min(1)
        return main_loss + AUX_WEIGHT * process_loss


def train(init, folder, rows):
    from datasets import Dataset
    from transformers import TrainerCallback

    args = argparse.Namespace(init=str(init), seed=v22.SEED, prompt="scratch", layout="mixed")
    model, tok, bf16, count = v9.setup(args)
    data = Dataset.from_list([
        {"prompt": v9.render_prompt(tok, r["expression"]), "answer": int(r["answer"]),
         "expression": r["expression"]} for r in rows
    ])
    meta = dict(prompt_version=v9.PROMPT_VERSION, official_only=True, prompt="scratch",
                mode="grpo", init=str(init), layout=args.layout, max_new_tokens=128,
                curriculum="v32_first_step_aux", reward="product_reward", seed=v22.SEED,
                trainable_parameters=count, first_step_weight=AUX_WEIGHT)

    class SaveMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = folder / f"checkpoint-{state.global_step}" / "v2_config.json"
            v9.write_json(path, dict(meta, step=state.global_step))

    config = GRPOConfig(
        output_dir=str(folder), max_steps=v22.STEPS, per_device_train_batch_size=2,
        gradient_accumulation_steps=v22.GROUP, num_generations=v22.GROUP,
        max_prompt_length=256, max_completion_length=128, learning_rate=v22.LR,
        temperature=0.8, top_p=1.0, top_k=None, beta=0.0, loss_type="bnpo",
        scale_rewards=True, reward_weights=[1.0, 0.0], mask_truncated_completions=True,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="steps", save_steps=v22.SAVE_EVERY,
        save_total_limit=3, report_to="none", remove_unused_columns=False, seed=v22.SEED,
    )
    trainer = FirstStepTrainer(model=model, args=config, processing_class=tok,
                               reward_funcs=[product_reward, v9.exact_reward], train_dataset=data,
                               callbacks=[SaveMetadata()])
    trainer.train()
    v9.write_json(folder / "history.json", trainer.state.log_history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--output", type=Path, default=Path("results/v32_first_step60"))
    args = parser.parse_args()
    meta = json.loads((args.init / "v2_config.json").read_text(encoding="utf-8"))
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("--init must point to V25 coverage/checkpoint-200.")
    rows = v22.training_rows()
    weights = args.init / "adapter_model.safetensors"
    common = dict(train_ids=[r["id"] for r in rows], init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  steps=v22.STEPS, group=v22.GROUP, lr=v22.LR, seed=v22.SEED, scale_rewards=True)
    previous = Path("results/v31_scale_rewards60")
    controls = []
    if (previous / "train_plan.json").is_file() and (previous / "comparison.json").is_file():
        plan = json.loads((previous / "train_plan.json").read_text(encoding="utf-8"))
        if all(plan.get(k) == val for k, val in common.items()):
            comparison = json.loads((previous / "comparison.json").read_text(encoding="utf-8"))
            controls = [r for r in comparison["runs"] if r["arm"] == "scaled"]
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(common, first_step_weight=AUX_WEIGHT))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    best, runs = base, [base]
    report = args.output / "comparison.json"
    v9.write_json(report, dict(best=best, v31_control=controls, runs=runs))

    folder = args.output / "first_step"
    train(args.init, folder, rows)
    gc.collect()
    torch.cuda.empty_cache()
    for step in range(v22.SAVE_EVERY, v22.STEPS + 1, v22.SAVE_EVERY):
        adapter = folder / f"checkpoint-{step}"
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "first_step", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(best["correct"], 281):
            best = run
        v9.write_json(report, dict(best=best, v31_control=controls, runs=runs))
    print(report, flush=True)


if __name__ == "__main__":
    main()
