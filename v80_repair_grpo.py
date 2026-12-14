"""Recover easy/medium accuracy while preserving V79's hard-question gains."""

import argparse
import hashlib
import random
from pathlib import Path
from unittest.mock import patch

import torch

import v45_selective_kl as kl
import v79_long_grpo as v79
from v16_product_gap import PRODUCT_SUB


NAME = "v80_repair_grpo"
START = Path("results/v79_long_grpo/checkpoint-640")
V37 = Path("results/v37_rollout_reuse120/reuse/checkpoint-80")
SEED, LR, BETA = 8001, 1.5e-6, 0.50
HARD_REWARD_WEIGHT = 0.25
WEIGHTS = "adapter_model.safetensors"


def family(row):
    return "mul_sub" if PRODUCT_SUB.fullmatch(row["expression"]) else row["difficulty"]


def training_rows(official):
    rng = random.Random(SEED)
    return [row for name, size in (("easy", 40), ("medium", 56), ("mul_sub", 48), ("hard", 16))
            for row in rng.sample([r for r in official if family(r) == name], size)]


class RepairTrainer(kl.SelectiveTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        anchor = self.accelerator.unwrap_model(self.anchor_model)
        anchor.load_adapter(str(self.reference), adapter_name="v37_reference", is_trainable=False)
        anchor.requires_grad_(False).eval()

    def _generate_and_score_completions(self, inputs):
        batch = kl.GRPOTrainer._generate_and_score_completions(self, inputs)
        completions = batch["completion_ids"]
        hard = torch.tensor([row["expression"] in self.hard_expressions for row in inputs],
                            dtype=torch.bool, device=completions.device)
        model = self.accelerator.unwrap_model(self.anchor_model)
        reference = torch.zeros_like(completions, dtype=torch.float32)
        for selected, adapter in ((~hard, "v37_reference"), (hard, "default")):
            if not selected.any():
                continue
            model.set_adapter(adapter)
            # PEFT's set_adapter can make the selected adapter trainable.
            model.requires_grad_(False)
            ids = torch.cat((batch["prompt_ids"][selected], completions[selected]), dim=1)
            masks = torch.cat((batch["prompt_mask"][selected], batch["completion_mask"][selected]), dim=1)
            with torch.no_grad():
                reference[selected] = self._get_per_token_logps(
                    self.anchor_model, ids, masks, completions.shape[1],
                    self.args.per_device_train_batch_size,
                ).float()

        batch["advantages"] = torch.where(hard, batch["advantages"] * HARD_REWARD_WEIGHT, batch["advantages"])
        batch["anchor_rows"] = torch.ones_like(hard)
        batch["anchor_ref_logps"] = reference
        self.audit["easy_medium_rollouts"] = self.audit.get("easy_medium_rollouts", 0) + int((~hard).sum())
        self.audit["hard_rollouts"] = self.audit.get("hard_rollouts", 0) + int(hard.sum())
        self.audit["nonzero_easy_medium_advantages"] = self.audit.get("nonzero_easy_medium_advantages", 0) + int(
            ((~hard) & batch["advantages"].ne(0)).sum()
        )
        return batch


def run(args, source, reference_sha, starting_sha, rows, group=8):
    class ConfiguredTrainer(RepairTrainer):
        reference = args.reference
        hard_expressions = {row["expression"] for row in rows if row["difficulty"] == "hard"}

    prior = dict(
        train_ids=[row["id"] for row in rows], reference_sha256=reference_sha, data_seed=SEED,
        training_seed=42, group=group, lr=LR, reward="official_exact_final_answer",
        kl_beta=BETA, kl_reference="v37_on_easy_medium__v79_640_on_hard",
        hard_reward_weight=HARD_REWARD_WEIGHT,
    )
    args.resume = False
    checkpoint_source = dict(source, kl_beta=BETA, kl_reference=prior["kl_reference"],
                             hard_reward_weight=HARD_REWARD_WEIGHT)
    with (patch.multiple(v79, NAME=NAME, MILESTONES=(20, 40, 80),
                         UncertainPrefixTrainer=ConfiguredTrainer), patch.object(kl, "BETA", BETA)):
        v79.train(args, prior, starting_sha, rows, checkpoint_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=START)
    parser.add_argument("--reference", type=Path, default=V37)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    for checkpoint in (args.init, args.reference):
        if not all((checkpoint / name).is_file() for name in (WEIGHTS, "adapter_config.json", "v2_config.json")):
            parser.error(f"Missing adapter weights or configuration at {checkpoint}.")
    if not (args.init.parent / "train_plan.json").is_file():
        parser.error("Keep the V79 checkpoint in its run folder next to V79's train_plan.json.")
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}. Choose a new --output.")

    source, reference = [v79.read(path / "v2_config.json") for path in (args.init, args.reference)]
    plan = v79.read(args.init.parent / "train_plan.json")
    reference_sha = hashlib.sha256((args.reference / WEIGHTS).read_bytes()).hexdigest()
    if (source.get("curriculum") != v79.NAME or source.get("step") != 640
            or plan.get("curriculum") != v79.NAME or plan.get("init_sha256") != reference_sha
            or any(meta.get("official_only") is not True or meta.get("mode") != "grpo"
                   or meta.get("prompt_version") != v79.v9.PROMPT_VERSION or meta.get("prompt") != "scratch"
                   for meta in (source, reference))):
        parser.error("Use V79 checkpoint-640 and the matching V37 checkpoint from its training plan.")
    if not torch.cuda.is_available():
        parser.error("This entry point uses the project's CUDA loader. Start the arithmetic GPU environment.")
    starting_sha = hashlib.sha256((args.init / WEIGHTS).read_bytes()).hexdigest()
    run(args, source, reference_sha, starting_sha, training_rows(v79.v9.train_rows()))


if __name__ == "__main__":
    main()
