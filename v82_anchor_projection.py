"""Continue hard-question GRPO while protecting the easy/medium answer likelihood."""

import argparse
import hashlib
import random
import re
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import TrainerCallback
from trl import GRPOTrainer

import arithmetic_v9 as v9
import v79_long_grpo as v79
from v16_product_gap import PRODUCT_SUB, TARGET
from v23_sampling_probe import generate
from v40_precision_check import SOURCE


NAME = "v82_anchor_projection"
SEED, LR = 8201, 2e-6
FINAL_INTEGER = re.compile(r"(?im)^\s*FINAL:\s*([+-]?[0-9]+)\s*\Z")


def select_rows(official):
    rng = random.Random(SEED)
    groups = {name: [] for name in ("easy_add", "easy_sub", "medium_mul", "medium_add_mul", "hard")}
    for row in official:
        expression = row["expression"]
        if row["difficulty"] == "easy":
            groups["easy_add" if "+" in expression else "easy_sub"].append(row)
        elif row["difficulty"] == "medium":
            groups["medium_add_mul" if TARGET.fullmatch(expression) else "medium_mul"].append(row)
        elif PRODUCT_SUB.fullmatch(expression):
            groups["hard"].append(row)
    hard = rng.sample(groups.pop("hard"), 120)
    anchors = {name: rng.sample(rows, 8) for name, rows in groups.items()}
    return hard, anchors


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def answer_gradient(model, tok, parameters, row, completion):
    match = FINAL_INTEGER.search(completion)
    if match is None or v9.parse_answer(completion) != int(row["answer"]):
        return None
    prompt = v9.render_prompt(tok, row["expression"])
    encoded = tok(prompt + completion, add_special_tokens=False, return_offsets_mapping=True,
                  return_tensors="pt")
    first, last = (len(prompt) + offset for offset in match.span(1))
    positions = [i for i, (left, right) in enumerate(encoded["offset_mapping"][0].tolist())
                 if left < last and right > first and right > left]
    if not positions or positions[0] == 0:
        raise ValueError("Could not align the official final-answer tokens.")
    ids = encoded["input_ids"].to(model.device)
    positions = torch.tensor(positions, device=model.device)
    with torch.enable_grad():
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions - 1).logits[0].float()
        loss = F.cross_entropy(logits, ids[0, positions])
        gradients = torch.autograd.grad(loss, parameters)
    return flat(gradients).detach()


class ProtectAnchors(TrainerCallback):
    def __init__(self, trainer, anchors):
        self.trainer = trainer
        self.anchors = anchors

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.trainer.accelerator.num_processes != 1:
            raise ValueError("Anchor projection requires one training process.")
        model = self.trainer.accelerator.unwrap_model(model)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        was_training = model.training
        model.eval()
        directions, accepted = [], {}
        try:
            for group, rows in self.anchors.items():
                samples = list(generate(model, self.trainer.processing_class, rows, 1))
                total, count = None, 0
                for row, outputs in samples:
                    gradient = answer_gradient(model, self.trainer.processing_class, self.parameters,
                                               row, outputs[0][0])
                    if gradient is not None:
                        total = gradient if total is None else total.add_(gradient)
                        count += 1
                accepted[group] = count
                if total is None:
                    continue
                for previous in directions:
                    total.sub_(previous * torch.dot(previous, total))
                norm = total.norm()
                if torch.isfinite(norm) and norm > 1e-8:
                    directions.append(total / norm)
        finally:
            model.train(was_training)
        if not directions:
            raise ValueError("The V37 anchor probe produced no usable directions on official training rows.")
        self.basis = torch.stack(directions)
        self.trainer.audit.update(anchor_correct=accepted, protected_directions=len(directions),
                                  projection_steps=0, removed_update_fraction_sum=0.0)
        print(f"Protecting {len(directions)} answer-gradient directions from official training rows: {accepted}",
              flush=True)

    @torch.no_grad()
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.before = flat(self.parameters)

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, **kwargs):
        delta = flat(self.parameters) - self.before
        removed = self.basis.T.mv(self.basis.mv(delta))
        offset = 0
        for param in self.parameters:
            end = offset + param.numel()
            param.sub_(removed[offset:end].view_as(param))
            offset = end
        ratio = removed.norm() / delta.norm().clamp_min(1e-12)
        self.trainer.audit["projection_steps"] += 1
        self.trainer.audit["removed_update_fraction_sum"] += float(ratio)


def run(args, source, sha, hard, anchors, group=8):
    class ProjectedTrainer(GRPOTrainer):
        def __init__(self, *values, **options):
            super().__init__(*values, **options)
            if not args.control:
                self.add_callback(ProtectAnchors(self, anchors))

    name = f"{NAME}_control" if args.control else NAME
    prior = dict(train_ids=[row["id"] for row in hard],
                 anchors={name: [row["id"] for row in rows] for name, rows in anchors.items()},
                 projection_enabled=not args.control, data_seed=SEED,
                 training_seed=42, group=group, lr=LR, reward="official_exact_final_answer")
    args.resume = False
    with patch.multiple(v79, NAME=name, MILESTONES=(20, 40, 60), UncertainPrefixTrainer=ProjectedTrainer):
        v79.train(args, prior, sha, hard, dict(source, projection_enabled=not args.control))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--control", action="store_true", help="Run the same recipe without projection.")
    args = parser.parse_args()
    args.output = args.output or Path("results") / (f"{NAME}_control" if args.control else NAME)
    if args.steps < 1:
        parser.error("--steps must be positive.")
    weights, config = (args.init / name for name in ("adapter_model.safetensors", "v2_config.json"))
    if not weights.is_file() or not config.is_file():
        parser.error(f"Missing V37 adapter weights or metadata in {args.init}.")
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}. Choose a new --output.")
    source = v79.read(config)
    if (source.get("curriculum") != "v37_rollout_reuse" or source.get("step") != 80
            or source.get("official_only") is not True or source.get("mode") != "grpo"
            or source.get("prompt_version") != v9.PROMPT_VERSION or source.get("prompt") != "scratch"):
        parser.error("Use the original native V37 checkpoint-80.")
    hard, anchors = select_rows(v9.train_rows())
    run(args, source, hashlib.sha256(weights.read_bytes()).hexdigest(), hard, anchors)


if __name__ == "__main__":
    main()
