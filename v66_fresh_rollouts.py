import argparse
import gc
import hashlib
import random
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import trl

import arithmetic_v9 as v9
import v48_full_product_coverage as v48
import v64_digit_only_grpo as v64
from v16_product_gap import PRODUCT_SUB, TARGET
from v20_product_curriculum import measure
from v35_exact_only import read_json
from v65_rank_filtered_digits import filter_digit_groups

NAME = "v66_fresh_rollouts"
CONTROL = Path("results/v65_rank_filtered_digits")
SEED = 6601


def family(row):
    if PRODUCT_SUB.fullmatch(row["expression"]):
        return "mul_sub"
    if TARGET.fullmatch(row["expression"]):
        return "add_mul"
    return row["difficulty"]


def expand_rows(original, official):
    rng = random.Random(SEED)
    used = {row["id"] for row in original}
    counts = Counter(map(family, original))
    added = [
        row for name, count in counts.items()
        for row in rng.sample(
            [r for r in official if r["id"] not in used and family(r) == name], count
        )
    ]
    return original + added


class FreshRolloutTrainer(v64.DigitOnlyTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        if batch["old_per_token_logps"] is None:
            completion = batch["completion_ids"]
            if batch["digit_mask"].any():
                ids = torch.cat((batch["prompt_ids"], completion), dim=1)
                mask = torch.cat((batch["prompt_mask"], batch["completion_mask"]), dim=1)
                with torch.no_grad():
                    batch["old_per_token_logps"] = self._get_per_token_logps(
                        self.model, ids, mask, completion.shape[1],
                        self.args.per_device_train_batch_size,
                    )
            else:
                batch["old_per_token_logps"] = torch.zeros_like(completion, dtype=torch.float32)
        return filter_digit_groups(batch, self.num_generations, self.audit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=v48.scope.SOURCE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    args = parser.parse_args()

    meta = read_json(args.init / "v2_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Use the official V9-prompt GRPO adapter.")
    plan = read_json(args.control / "train_plan.json")
    control = read_json(args.control / "comparison.json")
    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    expected = dict(init_sha256=digest, group=v48.recipe.GROUP,
                    training_seed=v48.recipe.SEED, lr=v48.LR,
                    num_iterations=2, kl_beta=v48.kl.BETA, kl_scope="non_mul_sub",
                    anchor_kl_normalization="anchor_tokens",
                    rank_filter="sampled_wrong_logp_at_least_correct_logp")
    if any(plan.get(key) != value for key, value in expected.items()):
        parser.error("Use the completed V65 plan and the same V37 starting adapter.")

    official = {row["id"]: row for row in v9.train_rows()}
    ids = plan["train_ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= official.keys():
        parser.error("V65 must contain unique official training IDs.")
    original = [official[rid] for rid in ids]
    rows = expand_rows(original, list(official.values()))
    updates = plan["rollout_batches"] * plan["num_iterations"]
    steps = {run["step"]: run for run in control["runs"][1:]}
    every = min(plan["checkpoints"])
    if len(rows) != 2 * updates or sorted(steps) != list(range(every, updates + 1, every)):
        parser.error("The V65 plan must match the update and checkpoint schedule.")

    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        init_sha256=digest, train_ids=[row["id"] for row in rows],
        added_ids=[row["id"] for row in rows[len(original):]],
        family_counts=dict(Counter(map(family, rows))),
        data_seed=SEED, group=v48.recipe.GROUP, training_seed=v48.recipe.SEED,
        lr=plan["lr"], num_iterations=1, rollout_batches=updates,
        optimizer_steps=updates, checkpoints=sorted(steps),
        kl_beta=plan["kl_beta"], kl_scope=plan["kl_scope"],
        anchor_kl_normalization=plan["anchor_kl_normalization"], rank_filter=plan["rank_filter"],
    ))

    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(
        args.init, args.output / "source_validation.csv", labels, "v37", meta["step"],
    )
    audit = dict(anchor_rollouts=0, target_rollouts=0)
    report = dict(runs=[base], best=base, audit=audit, v65_control=control["runs"])
    report["control_baseline_matches"] = all(
        base[key] == control["runs"][0][key]
        for key in ("correct", "medium", "mul_sub", "mul_sub_first_correct", "invalid")
    )
    path = args.output / "comparison.json"
    v9.write_json(path, report)

    class AuditedTrainer(FreshRolloutTrainer):
        pass

    AuditedTrainer.audit = audit
    folder = args.output / "coverage"
    with (
        patch.object(trl, "GRPOTrainer", AuditedTrainer),
        patch.multiple(v48.replay, REPEATS=1, product_reward=v64.exact_reward),
        patch.multiple(v48.scope, BATCHES=updates, EVERY=every, LR=plan["lr"]),
    ):
        stats, _ = v48.scope.train_arm(args.init, folder, rows, "full")
    audit.update(stats, expected_groups=len(rows))
    v9.write_json(path, report)
    gc.collect()
    torch.cuda.empty_cache()

    for step in sorted(steps):
        adapter = folder / f"checkpoint-{step}"
        cfg = adapter / "v2_config.json"
        v9.write_json(cfg, dict(read_json(cfg), curriculum=NAME,
                               reward="v65_rank_filtered_digits", num_iterations=1))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "fresh_rollouts", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first),
                   delta_vs_v65=run["correct"] - steps[step]["correct"])
        report["runs"].append(run)
        report["best"] = max(report["runs"], key=lambda entry: entry["correct"])
        v9.write_json(path, report)


if __name__ == "__main__":
    main()
