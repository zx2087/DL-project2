import argparse
import gc
import hashlib
import random
from pathlib import Path
from unittest.mock import patch

import torch
import trl
from transformers import TrainerCallback

import arithmetic_v9 as v9
import v22_product_reward as recipe
import v37_rollout_reuse as replay
import v41_mlp_scope as scope
import v45_selective_kl as kl
from v16_product_gap import PRODUCT_SUB, TARGET
from v20_product_curriculum import measure
from v35_exact_only import read_json

SEED, LR = 4801, 3e-6


def training_rows(official):
    mul_sub = [r for r in official if PRODUCT_SUB.fullmatch(r["expression"])]
    easy = [r for r in official if r["difficulty"] == "easy"]
    medium = [r for r in official if r["difficulty"] == "medium"]
    add_mul = [r for r in medium if TARGET.fullmatch(r["expression"])]
    other_medium = [r for r in medium if not TARGET.fullmatch(r["expression"])]
    other_hard = [r for r in official if r["difficulty"] == "hard"
                  and not PRODUCT_SUB.fullmatch(r["expression"])]

    rng = random.Random(SEED)
    anchors = [r for pool in (easy, add_mul, other_medium, other_hard) for r in rng.sample(pool, 30)]
    return mul_sub + anchors, len(mul_sub)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=scope.SOURCE)
    parser.add_argument("--output", type=Path, default=Path("results/v48_full_product_coverage"))
    args = parser.parse_args()

    meta = read_json(args.init / "v2_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Select an official V9-prompt GRPO adapter.")
    rows, targets = training_rows(v9.train_rows())
    batches = len(rows) // 2
    if len(rows) != 2 * batches:
        raise RuntimeError("Expected an even number of training rows.")
    checkpoints = sorted({b * replay.REPEATS for b in (20, 70, batches) if b <= batches})
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Training rows must have unique official IDs.")

    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    v9.write_json(args.output / "train_plan.json", dict(
        init_sha256=digest, train_ids=ids, lr=LR, data_seed=SEED, training_seed=recipe.SEED,
        rollout_batches=batches, group=recipe.GROUP, num_iterations=replay.REPEATS,
        checkpoints=checkpoints,
        total_mul_sub=targets, total_anchors=len(rows) - targets,
        kl_beta=kl.BETA, kl_scope="non_mul_sub",
    ))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(
        args.init, args.output / "source_validation.csv", labels, "v37", meta["step"],
    )
    audit = dict(anchor_rollouts=0, target_rollouts=0)
    report = dict(best=base, runs=[base], audit=audit)
    path = args.output / "comparison.json"
    v9.write_json(path, report)

    class SaveMilestones(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in checkpoints:
                control.should_save = True

    class CoverageTrainer(kl.SelectiveTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(SaveMilestones())

    CoverageTrainer.audit = audit
    folder = args.output / "coverage"
    with patch.object(trl, "GRPOTrainer", CoverageTrainer), patch.multiple(
        scope, LR=LR, BATCHES=batches, EVERY=batches,
    ):
        stats, _ = scope.train_arm(args.init, folder, rows, "full")

    audit.update(stats)
    audit.update(expected_target_rollouts=targets * recipe.GROUP,
                 expected_anchor_rollouts=(len(rows) - targets) * recipe.GROUP)
    v9.write_json(path, report)
    gc.collect()
    torch.cuda.empty_cache()

    for step in checkpoints:
        adapter = folder / f"checkpoint-{step}"
        cfg = adapter / "v2_config.json"
        v9.write_json(cfg, dict(
            read_json(cfg), curriculum="v48_full_product_coverage", reward="product_reward",
            kl_beta=kl.BETA, kl_scope="non_mul_sub",
        ))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "coverage", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        report["runs"].append(run)
        if run["correct"] > report["best"]["correct"]:
            report["best"] = run
        v9.write_json(path, report)
        print(step, run["correct"], flush=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
