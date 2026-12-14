import argparse
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

import arithmetic_v9 as v9
import v22_product_reward as recipe
from v16_product_gap import product_reward
from v20_product_curriculum import measure
from v28_place_value import INIT


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record_groups(audit, exact, shaped, expressions, group):
    if len(exact) != len(shaped) or len(exact) != len(expressions) or len(exact) % group:
        raise RuntimeError("Expected complete GRPO groups in one training process.")
    for start in range(0, len(exact), group):
        end = start + group
        if len(set(expressions[start:end])) != 1:
            raise RuntimeError("Expected one expression per GRPO group.")
        hits = sum(exact[start:end])
        old = shaped[start:end]
        partial_mixed = min(old) < max(old)
        audit["groups"] += 1
        audit["exact_mixed_groups"] += 0 < hits < group
        audit["old_reward_mixed_groups"] += partial_mixed
        audit["all_wrong_old_reward_mixed"] += partial_mixed and hits == 0
        audit["all_correct_old_reward_mixed"] += partial_mixed and hits == group


def find_control(common):
    previous = Path("results/v28_place_value60")
    plan_path, report_path = previous / "train_plan.json", previous / "comparison.json"
    if plan_path.is_file() and report_path.is_file():
        plan = read_json(plan_path)
        if all(plan.get(key) == value for key, value in common.items()):
            return [r for r in read_json(report_path)["runs"] if r["arm"] == "control"]
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--output", type=Path, default=Path("results/v35_exact_only60"))
    args = parser.parse_args()
    meta = read_json(args.init / "v2_config.json")
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("--init must point to V25 coverage/checkpoint-200.")

    rows = recipe.training_rows()
    weights = args.init / "adapter_model.safetensors"
    common = dict(
        train_ids=[r["id"] for r in rows], init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        steps=recipe.STEPS, group=recipe.GROUP, lr=recipe.LR,
    )
    control = find_control(common)
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        common, reward="final_exact_reward", seed=recipe.SEED, scale_rewards=False,
    ))

    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    best, runs = base, [base]
    report = args.output / "comparison.json"
    audit = Counter(dict(groups=0, exact_mixed_groups=0, old_reward_mixed_groups=0,
                         all_wrong_old_reward_mixed=0, all_correct_old_reward_mixed=0))
    v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))

    def final_exact_reward(completions, answer, expression, **kwargs):
        exact = v9.exact_reward(completions, answer)
        old = product_reward(completions, answer, expression)
        record_groups(audit, exact, old, expression, recipe.GROUP)
        return exact

    folder = args.output / "exact"
    recipe.train(args.init, folder, rows, final_exact_reward)
    v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))
    gc.collect()
    torch.cuda.empty_cache()

    for step in range(recipe.SAVE_EVERY, recipe.STEPS + 1, recipe.SAVE_EVERY):
        adapter = folder / f"checkpoint-{step}"
        meta_path = adapter / "v2_config.json"
        v9.write_json(meta_path, dict(read_json(meta_path), curriculum="v35_exact_only"))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "exact", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(281, best["correct"]):
            best = run
        v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))
    print(report, flush=True)


if __name__ == "__main__":
    main()
