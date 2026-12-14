import argparse
import gc
import hashlib
import json
from pathlib import Path

import arithmetic_v9 as v9
import v22_product_reward as v22
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_product_curriculum import FIRST_PRODUCT, measure

INIT = Path("results/v25_coverage300/coverage/checkpoint-200")
BONUS = 0.20


def place_value_reward(completions, answer, expression, **kwargs):
    scores = product_reward(completions, answer, expression, **kwargs)
    for i, (text, label, expr) in enumerate(zip(completions, answer, expression)):
        problem = PRODUCT_SUB.fullmatch(expr)
        final = v9.parse_answer(text)
        if problem is None or final == v9.INVALID:
            continue
        a, b, sub = map(int, problem.groups())
        line = next((part.strip() for part in text.splitlines() if part.strip()), "")
        match = FIRST_PRODUCT.fullmatch(line)
        if match is None or sorted(map(int, match.groups()[:2])) != sorted((a, b)):
            continue

        predicted = int(match[3].replace(",", ""))
        expected = int(label) + sub
        same_ending = predicted % 100 == expected % 100
        same_length = len(str(predicted)) == len(str(expected))
        if predicted > 0 and same_length and same_ending and predicted - sub == final:
            scores[i] += BONUS
    return scores


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--output", type=Path, default=Path("results/v28_place_value60"))
    args = parser.parse_args()
    meta = json.loads((args.init / "v2_config.json").read_text(encoding="utf-8"))
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("prompt_version") != v9.PROMPT_VERSION or meta.get("prompt") != "scratch"
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True):
        parser.error("--init must point to V25 coverage/checkpoint-200.")
    weights = args.init / "adapter_model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()

    rows = v22.training_rows()
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        train_ids=[r["id"] for r in rows], init_sha256=digest, steps=v22.STEPS,
        group=v22.GROUP, lr=v22.LR, place_value_bonus=BONUS,
    ))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    best, runs = base, [base]
    report = args.output / "comparison.json"
    v9.write_json(report, dict(best=best, runs=runs))

    for arm, reward in (("control", product_reward), ("place_value", place_value_reward)):
        folder = args.output / arm
        v22.train(args.init, folder, rows, reward)
        gc.collect()
        torch.cuda.empty_cache()
        for step in range(v22.SAVE_EVERY, v22.STEPS + 1, v22.SAVE_EVERY):
            adapter = folder / f"checkpoint-{step}"
            run, hits, first = measure(adapter, adapter / "validation.csv", labels, arm, step)
            run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                       first_gained=len(first - base_first), first_lost=len(base_first - first))
            runs.append(run)
            if run["correct"] > max(best["correct"], 281):
                best = run
            v9.write_json(report, dict(best=best, runs=runs))
    print(report, flush=True)


if __name__ == "__main__":
    main()
