import argparse
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
import trl

import arithmetic_v9 as v9
import v22_product_reward as recipe
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_product_curriculum import measure
from v28_place_value import INIT
from v35_exact_only import read_json
from v36_screened_rows import make_rows

REPEATS = 2
DEFAULT_PROBE = Path("results/v36_screened_rows60/probe.json")


def train(init, folder, rows, audit):
    config_class = trl.GRPOConfig
    group = recipe.GROUP
    updates = recipe.STEPS * REPEATS
    interval = recipe.SAVE_EVERY * REPEATS

    def config_with_reuse(**kwargs):
        return config_class(**kwargs, num_iterations=REPEATS)

    def tracked_reward(completions, answer, expression, **kwargs):
        if len(completions) % group:
            raise RuntimeError("Expected complete, single-process GRPO groups.")
        audit["sampled_groups"] += len(completions) // group
        return product_reward(completions, answer, expression)

    with patch.object(trl, "GRPOConfig", config_with_reuse), patch.multiple(
        recipe, STEPS=updates, SAVE_EVERY=interval,
    ):
        recipe.train(init, folder, rows, tracked_reward)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--output", type=Path, default=Path("results/v37_rollout_reuse120"))
    args = parser.parse_args()

    meta = read_json(args.init / "v2_config.json")
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("--init must point to V25 coverage/checkpoint-200.")

    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    probe = read_json(args.probe)
    targets = [row for row in v9.train_rows() if PRODUCT_SUB.fullmatch(row["expression"])]
    target_ids = [row["id"] for row in targets]
    settings = probe["settings"]
    if (settings.get("init_sha256") != digest or settings.get("target_ids") != target_ids
            or settings.get("group") != recipe.GROUP):
        parser.error("The probe must use this V25 adapter, official training rows and group size.")
    rows = make_rows(recipe.training_rows(), targets, probe["evidence"]["priority_ids"])
    plan = dict(init_sha256=digest, train_ids=[row["id"] for row in rows],
                group=recipe.GROUP, lr=recipe.LR, steps=recipe.STEPS)
    previous = args.probe.parent
    plan_path, report_path = previous / "train_plan.json", previous / "comparison.json"
    control = []
    if plan_path.is_file() and report_path.is_file():
        old = read_json(plan_path)
        if all(old.get(key) == value for key, value in plan.items()):
            control = [r for r in read_json(report_path)["runs"] if r["arm"] == "screened"]

    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        plan, num_iterations=REPEATS, optimizer_steps=recipe.STEPS * REPEATS,
        reward="product_reward", seed=recipe.SEED,
    ))
    torch.set_float32_matmul_precision("high")
    labels = {row["id"]: row for row in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(
        args.init, args.output / "v25_validation.csv", labels, "v25", 0,
    )
    best, runs = base, [base]
    audit = dict(sampled_groups=0, expected_groups=2 * recipe.STEPS)
    report = args.output / "comparison.json"
    v9.write_json(report, dict(best=best, v36_control=control, runs=runs, rollout_audit=audit))

    folder = args.output / "reuse"
    train(args.init, folder, rows, audit)
    v9.write_json(report, dict(best=best, v36_control=control, runs=runs, rollout_audit=audit))
    gc.collect()
    torch.cuda.empty_cache()
    for batches in range(recipe.SAVE_EVERY, recipe.STEPS + 1, recipe.SAVE_EVERY):
        step = batches * REPEATS
        adapter = folder / f"checkpoint-{step}"
        path = adapter / "v2_config.json"
        v9.write_json(path, dict(read_json(path), curriculum="v37_rollout_reuse",
                                reward="product_reward", num_iterations=REPEATS))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "reuse", step)
        run.update(rollout_batches=batches, gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(best["correct"], 281):
            best = run
        v9.write_json(report, dict(best=best, v36_control=control, runs=runs, rollout_audit=audit))
    print(report, flush=True)


if __name__ == "__main__":
    main()
