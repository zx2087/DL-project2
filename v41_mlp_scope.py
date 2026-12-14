import argparse
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

import arithmetic_v9 as v9
import v22_product_reward as recipe
import v37_rollout_reuse as replay
from v20_product_curriculum import measure
from v35_exact_only import read_json

SOURCE = Path("results/v37_rollout_reuse120/reuse/checkpoint-80")
PLAN = Path("results/v37_rollout_reuse120/train_plan.json")
BATCHES, EVERY, LR = 40, 20, 6e-6


def train_arm(init, folder, rows, arm):
    original_setup = v9.setup
    frozen = {}
    counts = {}

    def scoped_setup(args):
        model, tok, bf16, total = original_setup(args)
        if arm == "mlp":
            for name, param in model.named_parameters():
                if param.requires_grad and ".mlp." not in name:
                    param.requires_grad_(False)
            frozen.update({
                name: tensor.detach().cpu().clone()
                for name, tensor in get_peft_model_state_dict(model).items()
                if ".mlp." not in name
            })
        active = sum(param.numel() for param in model.parameters() if param.requires_grad)
        if not 0 < active <= total <= v9.CAP or (arm == "mlp" and not active < total):
            raise RuntimeError("Unexpected adapter trainable parameter count.")
        counts.update(trainable=active, total_adapter=total)
        print(f"{arm}: {active:,} trainable out of {total:,} LoRA parameters", flush=True)
        return model, tok, bf16, active

    audit = dict(sampled_groups=0)
    with patch.object(v9, "setup", scoped_setup), patch.multiple(
        recipe, STEPS=BATCHES, SAVE_EVERY=EVERY, LR=LR,
    ):
        replay.train(init, folder, rows, audit)
    audit.update(counts)
    return audit, frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=SOURCE)
    parser.add_argument("--train-plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=Path("results/v41_mlp_scope"))
    parser.add_argument("--arm", choices=("both", "mlp", "full"), default="both")
    args = parser.parse_args()

    meta = read_json(args.init / "v2_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Select an official V9-prompt GRPO adapter.")
    official = {r["id"]: r for r in v9.train_rows()}
    ids = read_json(args.train_plan)["train_ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= official.keys():
        parser.error("The plan must contain unique official train.csv IDs.")
    rows = [official[rid] for rid in ids]
    arms = ("mlp", "full") if args.arm == "both" else (args.arm,)
    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()

    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        init_sha256=digest, train_ids=ids, lr=LR, seed=recipe.SEED,
        group=recipe.GROUP, rollout_batches=BATCHES, num_iterations=replay.REPEATS, arms=arms,
    ))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(
        args.init, args.output / "source_validation.csv", labels, "v37", meta["step"],
    )
    report = dict(best=base, runs=[base], audit={})
    destination = args.output / "comparison.json"
    v9.write_json(destination, report)

    for arm in arms:
        folder = args.output / arm
        audit, frozen = train_arm(args.init, folder, rows, arm)
        report["audit"][arm] = audit
        gc.collect()
        torch.cuda.empty_cache()
        for batches in range(EVERY, BATCHES + 1, EVERY):
            step = batches * replay.REPEATS
            adapter = folder / f"checkpoint-{step}"
            if frozen:
                saved = load_file(adapter / "adapter_model.safetensors", device="cpu")
                if any(name not in saved or not torch.equal(saved[name], tensor)
                       for name, tensor in frozen.items()):
                    raise RuntimeError(f"Frozen LoRA tensors changed in {adapter}.")
            cfg = adapter / "v2_config.json"
            v9.write_json(cfg, dict(
                read_json(cfg), curriculum="v41_mlp_scope", trainable_scope=arm,
                reward="product_reward", num_iterations=replay.REPEATS,
                adapter_parameters=audit["total_adapter"],
            ))
            run, hits, first = measure(adapter, adapter / "validation.csv", labels, arm, step)
            run.update(rollout_batches=batches, gained=len(hits - base_hits), lost=len(base_hits - hits),
                       first_gained=len(first - base_first), first_lost=len(base_first - first))
            report["runs"].append(run)
            if run["correct"] > report["best"]["correct"]:
                report["best"] = run
            v9.write_json(destination, report)
            print(arm, step, run["correct"], flush=True)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
