import argparse
import gc
import random
from pathlib import Path
from unittest.mock import patch

import torch
from peft import PeftModel

import v68_rank_first as v68
import v69_window_norm as v69
from v23_sampling_probe import generate


NAME = "v70_train_error_focus"
SEED, SAMPLES, TEMPERATURE = 7001, 4, 0.8
run = v68.run
expand = run.expand_rows


def probe(adapter, official):
    targets = [row for row in official if run.family(row) == "mul_sub"]
    torch.set_float32_matmul_precision("high")
    model, tok, _ = run.v9.load_base()
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    misses = []
    for row, outputs in generate(model, tok, targets, 1):
        answer = run.v9.parse_answer(outputs[0][0])
        if answer != run.v9.INVALID and answer != int(row["answer"]):
            misses.append(row)

    print(f"Wrong numeric greedy answers on official product rows: {len(misses)}/{len(targets)}", flush=True)
    torch.manual_seed(SEED)
    hits = {
        row["id"]: sum(ended and run.v9.parse_answer(text) == int(row["answer"])
                       for text, ended in outputs)
        for row, outputs in generate(model, tok, misses, SAMPLES, TEMPERATURE)
    }
    return hits, len(targets)


def prioritize(baseline, official, hits):
    def priority(row):
        rid = row["id"]
        return 2 if hits.get(rid, 0) else int(rid in hits)

    used = {row["id"] for row in baseline}
    candidates = [row for row in official if run.family(row) == "mul_sub"
                  and row["id"] in hits and row["id"] not in used]
    random.Random(SEED).shuffle(candidates)
    candidates.sort(key=priority, reverse=True)
    slots = [i for i, row in enumerate(baseline) if run.family(row) == "mul_sub"]
    slots.sort(key=lambda i: priority(baseline[i]))
    rows = list(baseline)
    for i, row in zip(slots, candidates):
        if priority(row) <= priority(rows[i]):
            break
        rows[i] = row
    return rows


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--init", type=Path, default=run.v48.scope.SOURCE)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    options, _ = parser.parse_known_args()
    screening = {}

    def focused_rows(original, official):
        if options.output.exists():
            parser.error("Choose a new output directory.")
        baseline = expand(original, official)
        hits, pool = probe(options.init, official)
        gc.collect()
        torch.cuda.empty_cache()
        rows = prioritize(baseline, official, hits)
        old, new = ({row["id"] for row in data} for data in (baseline, rows))
        screening.update(
            seed=SEED, samples=SAMPLES, temperature=TEMPERATURE, official_pool=pool,
            sampled_exact_hits=hits, replaced_ids=sorted(old - new), inserted_ids=sorted(new - old),
            baseline_recoverable=sum(hits.get(rid, 0) > 0 for rid in old),
            focused_recoverable=sum(hits.get(rid, 0) > 0 for rid in new),
        )
        print(f"Recoverable wrong training questions: {screening['baseline_recoverable']} -> "
              f"{screening['focused_recoverable']}; replaced {len(old - new)} rows", flush=True)
        return rows

    def tracked_json(path, obj):
        path = Path(path)
        if path.name == "train_plan.json" and "added_ids" in obj:
            obj = dict(obj, screening=screening)
        if path.name == "comparison.json" and "v65_control" in obj:
            obj = dict(obj, screening={key: value for key, value in screening.items()
                                       if key != "sampled_exact_hits"})
        return v69.tracked_json(path, obj)

    # Use the V69 trainer directly so this also works with its inline script.
    with (
        patch.object(run, "expand_rows", focused_rows),
        patch.object(v69, "NAME", NAME),
        patch.object(v68, "NAME", NAME),
        patch.object(v68, "RankFirstTrainer", v69.WindowNormalizedTrainer),
        patch.object(v68, "tracked_json", tracked_json),
    ):
        v68.main()


if __name__ == "__main__":
    main()
