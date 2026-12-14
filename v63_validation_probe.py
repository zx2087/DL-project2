import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel

import arithmetic_v9 as v9
from v16_product_gap import PRODUCT_SUB
from v20_product_curriculum import first_product_ok
from v23_sampling_probe import generate
from v35_exact_only import read_json
from v40_precision_check import SOURCE, precision_mode

BASE = Path("results/v62_exact_final_grpo")
SEED, TEMPERATURE = 6301, 0.8


def completion_counts(row, outputs):
    gold = int(row["answer"])
    counts = dict(first_correct=0, final_correct=0, both_correct=0, truncated=0)
    for text, ended in outputs:
        if not ended:
            counts["truncated"] += 1
            continue
        first = first_product_ok(text, row) is True
        final = v9.parse_answer(text) == gold
        counts["first_correct"] += first
        counts["final_correct"] += final
        counts["both_correct"] += first and final
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=SOURCE)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/v63_validation_probe.json"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Use a positive sample count.")

    weights = args.adapter / "adapter_model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if read_json(args.baseline / "train_plan.json")["init_sha256"] != digest:
        parser.error("Use the adapter which produced source_validation.jsonl.")

    rows = v9.rows(v9.ROOT / "validation.csv")
    path = args.baseline / "source_validation.jsonl"
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    texts = {item["id"]: item["completion"] for item in entries}
    if len(entries) != len(rows) or texts.keys() != {row["id"] for row in rows}:
        parser.error("The baseline log must cover the complete validation set once.")

    targets = [row for row in rows if PRODUCT_SUB.fullmatch(row["expression"])]
    misses = [row for row in targets if v9.parse_answer(texts[row["id"]]) != int(row["answer"])]
    cases = []
    if misses:
        with precision_mode("native"):
            model, tok, _ = v9.load_base()
            model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
            torch.manual_seed(SEED)
            for row, outputs in generate(model, tok, misses, args.samples, TEMPERATURE):
                counts = completion_counts(row, outputs)
                cases.append(dict(id=row["id"], expression=row["expression"], **counts))

    report = dict(
        adapter_sha256=digest, seed=SEED, temperature=TEMPERATURE,
        samples_per_miss=args.samples, target_count=len(targets),
        greedy_correct=len(targets) - len(misses), greedy_misses=len(misses),
        misses_with_any_correct_final=sum(case["final_correct"] > 0 for case in cases),
        misses_with_both_steps_correct=sum(case["both_correct"] > 0 for case in cases),
        misses_with_first_but_no_correct_final=sum(
            case["first_correct"] > 0 and case["final_correct"] == 0 for case in cases
        ),
        misses_without_correct_first=sum(case["first_correct"] == 0 for case in cases),
        cases=cases,
    )
    v9.write_json(args.output, report)
    print(args.output, flush=True)
    print("Greedy correct:", report["greedy_correct"], "/", len(targets), flush=True)
    print("Misses with a correct sampled solution:", report["misses_with_both_steps_correct"],
          "/", len(misses), flush=True)


if __name__ == "__main__":
    main()
