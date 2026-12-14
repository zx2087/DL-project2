import argparse
import gc
import hashlib
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel

import arithmetic_v9 as v9
import v22_product_reward as recipe
from v16_product_gap import PRODUCT_SUB, product_reward
from v20_product_curriculum import first_product_ok, measure
from v23_sampling_probe import generate
from v28_place_value import INIT
from v35_exact_only import find_control, read_json

PILOT_SEED = 3601
PRIORITY_LIMIT = 30
TEMPERATURE = 0.8


def counts(row, outputs):
    stats = dict(correct=0, correct_product_and_final=0, wrong_product_and_final=0,
                 invalid=0, truncated=0)
    for text, ended in outputs:
        if not ended:
            stats["truncated"] += 1
            continue
        answer = v9.parse_answer(text)
        if answer == v9.INVALID:
            stats["invalid"] += 1
            continue
        correct = answer == int(row["answer"])
        first = first_product_ok(text, row)
        stats["correct"] += correct
        stats["correct_product_and_final"] += correct and first is True
        stats["wrong_product_and_final"] += not correct and first is False
    return stats


def contrast(stats):
    return min(stats["correct_product_and_final"], stats["wrong_product_and_final"])


def screen(init, targets):
    model, tok, _ = v9.load_base()
    model = PeftModel.from_pretrained(model, str(init)).eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    misses = [row for row, out in generate(model, tok, targets, 1)
              if counts(row, out)["wrong_product_and_final"]]
    print(f"Greedy product-and-final misses: {len(misses)}/{len(targets)}", flush=True)

    torch.manual_seed(PILOT_SEED)
    pilot = {row["id"]: counts(row, out) for row, out in
             generate(model, tok, misses, recipe.GROUP, temperature=TEMPERATURE)}
    candidates = [row for row in misses if contrast(pilot[row["id"]])]

    torch.manual_seed(PILOT_SEED + 1)
    confirm = {row["id"]: counts(row, out) for row, out in
               generate(model, tok, candidates, recipe.GROUP, temperature=TEMPERATURE)}
    ids = sorted(confirm, key=lambda rid: (
        not bool(contrast(confirm[rid])),
        -min(contrast(pilot[rid]), contrast(confirm[rid])),
        -contrast(pilot[rid]), rid,
    ))
    return dict(examined=len(targets), greedy_miss_ids=[r["id"] for r in misses],
                pilot=pilot, confirmation=confirm, replicated=sum(bool(contrast(x)) for x in confirm.values()),
                priority_ids=ids[:PRIORITY_LIMIT])


def make_rows(original, targets, priority_ids):
    target_by_id = {row["id"]: row for row in targets}
    if len(priority_ids) != len(set(priority_ids)) or not set(priority_ids) <= target_by_id.keys():
        raise ValueError("Priority IDs must be unique official multiplication-subtraction rows.")
    target_quota = sum(row["id"] in target_by_id for row in original)
    priority = [target_by_id[rid] for rid in priority_ids]
    filler = [row for row in original if row["id"] in target_by_id and row["id"] not in priority_ids]
    others = [row for row in original if row["id"] not in target_by_id]
    return (priority + filler)[:target_quota] + others


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=INIT)
    parser.add_argument("--output", type=Path, default=Path("results/v36_screened_rows60"))
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    meta = read_json(args.init / "v2_config.json")
    if (meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or meta.get("mode") != "grpo" or meta.get("official_only") is not True
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("--init must point to V25 coverage/checkpoint-200.")

    original = recipe.training_rows()
    targets = [row for row in v9.train_rows() if PRODUCT_SUB.fullmatch(row["expression"])]
    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    probe_key = dict(init_sha256=digest, seed=PILOT_SEED, temperature=TEMPERATURE, group=recipe.GROUP,
                     priority_limit=PRIORITY_LIMIT, target_ids=[r["id"] for r in targets])
    args.output.mkdir(parents=True, exist_ok=True)
    folder = args.output / "screened"
    if folder.exists() and not args.probe_only:
        parser.error("The training folder already exists. Use a new --output for another run.")

    torch.set_float32_matmul_precision("high")
    probe = args.output / "probe.json"
    if probe.is_file():
        saved = read_json(probe)
        if saved["settings"] != probe_key:
            parser.error("Existing probe settings differ. Use a new --output.")
        evidence = saved["evidence"]
    else:
        evidence = screen(args.init, targets)
        v9.write_json(probe, dict(settings=probe_key, evidence=evidence))
        gc.collect()
        torch.cuda.empty_cache()

    rows = make_rows(original, targets, evidence["priority_ids"])
    original_ids = {r["id"] for r in original}
    added = sorted({r["id"] for r in rows} - original_ids)
    print(f"Mixed: {len(evidence['confirmation'])}, replicated: {evidence['replicated']}, "
          f"new training rows: {len(added)}", flush=True)
    if args.probe_only or not added:
        print(probe, flush=True)
        return

    common = dict(init_sha256=digest, steps=recipe.STEPS, group=recipe.GROUP, lr=recipe.LR)
    control = find_control(dict(common, train_ids=[r["id"] for r in original]))
    v9.write_json(args.output / "train_plan.json", dict(common, train_ids=[r["id"] for r in rows],
                  priority_ids=evidence["priority_ids"], added_ids=added, reward="product_reward"))
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    best, runs = base, [base]
    audit = {"mul_sub": Counter(groups=0, exact_mixed=0), "other": Counter(groups=0, exact_mixed=0)}
    report = args.output / "comparison.json"
    v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))

    def tracked_product_reward(completions, answer, expression, **kwargs):
        exact = v9.exact_reward(completions, answer)
        group = recipe.GROUP
        if len(exact) % group:
            raise RuntimeError("Expected full groups in one training process.")
        for start in range(0, len(exact), group):
            end = start + group
            if len(set(expression[start:end])) != 1:
                raise RuntimeError("Expected one expression per group.")
            family = "mul_sub" if PRODUCT_SUB.fullmatch(expression[start]) else "other"
            audit[family]["groups"] += 1
            audit[family]["exact_mixed"] += 0 < sum(exact[start:end]) < group
        return product_reward(completions, answer, expression)

    recipe.train(args.init, folder, rows, tracked_product_reward)
    v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))
    gc.collect()
    torch.cuda.empty_cache()
    for step in range(recipe.SAVE_EVERY, recipe.STEPS + 1, recipe.SAVE_EVERY):
        adapter = folder / f"checkpoint-{step}"
        path = adapter / "v2_config.json"
        v9.write_json(path, dict(read_json(path), curriculum="v36_screened_rows", reward="product_reward"))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "screened", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > max(281, best["correct"]):
            best = run
        v9.write_json(report, dict(best=best, v28_control=control, runs=runs, reward_audit=audit))
    print(report, flush=True)


if __name__ == "__main__":
    main()
