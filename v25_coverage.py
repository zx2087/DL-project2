import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import arithmetic_v9 as v9
import v22_product_reward as v22
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_predict import DEFAULT_ADAPTER, EXPECTED_SHA256
from v20_product_curriculum import measure

STEPS, EVERY = 300, 100


def official_rows():
    pools = {k: [] for k in ("mul_sub", "hard", "medium", "easy")}
    for row in v9.train_rows():
        category = "mul_sub" if PRODUCT_SUB.fullmatch(row["expression"]) else row["difficulty"]
        pools[category].append(row)

    rng = random.Random(v22.SEED)
    rows = list(pools["mul_sub"])
    for category in ("hard", "medium", "easy"):
        rows.extend(rng.sample(pools[category], 100))
    return rows


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=Path("results/v25_coverage300"))
    args = parser.parse_args()
    weights = args.init / "adapter_model.safetensors"
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED_SHA256:
        parser.error("--init must contain the verified V20 checkpoint-20 adapter.")

    rows = official_rows()
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", {
        "train_ids": [r["id"] for r in rows], "group": v22.GROUP,
        "lr": v22.LR, "steps": STEPS, "checkpoint_interval": EVERY,
    })
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(
        args.init, args.output / "v20_validation.csv", labels, "v20", 0
    )
    best, runs = base, [base]
    summary = args.output / "comparison.json"
    v9.write_json(summary, dict(best=best, runs=runs))

    folder = args.output / "coverage"
    original_schedule = v22.STEPS, v22.SAVE_EVERY
    try:
        v22.STEPS, v22.SAVE_EVERY = STEPS, EVERY
        v22.train(args.init, folder, rows, product_reward)
    finally:
        v22.STEPS, v22.SAVE_EVERY = original_schedule
    gc.collect()
    torch.cuda.empty_cache()

    for step in range(EVERY, STEPS + 1, EVERY):
        adapter = folder / f"checkpoint-{step}"
        meta = adapter / "v2_config.json"
        config = json.loads(meta.read_text(encoding="utf-8"))
        v9.write_json(meta, dict(config, curriculum="v25_full_mul_sub"))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "coverage", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(best["correct"], 281):
            best = run
        v9.write_json(summary, dict(best=best, runs=runs))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
