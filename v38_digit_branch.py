import argparse
import gc
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
import trl
from trl import GRPOTrainer

import arithmetic_v9 as v9
import v22_product_reward as recipe
import v37_rollout_reuse as previous
from v16_product_gap import PRODUCT_SUB
from v20_product_curriculum import FIRST_PRODUCT, measure
from v32_first_step_grpo import AUX_WEIGHT, FirstStepTrainer, normalize_first_rewards
from v33_product_tens import aligned_digit
from v35_exact_only import read_json
from v36_screened_rows import make_rows


def product_digits(text, a, b):
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            match = FIRST_PRODUCT.fullmatch(line.strip())
            if match and sorted(map(int, match.groups()[:2])) == sorted((a, b)):
                number = match[3]
                start = offset + len(line) - len(line.lstrip()) + match.start(3)
                if not number.startswith("-"):
                    positions = [j for j, char in enumerate(number) if char.isdecimal()]
                    return "".join(number[j] for j in positions), [start + j for j in positions]
            return None
        offset += len(line)
    return None


def find_branch(tok, sequences, row):
    a, b, sub = map(int, PRODUCT_SUB.fullmatch(row["expression"]).groups())
    gold = int(row["answer"])
    result = str(gold + sub)
    positives = {}
    branches = defaultdict(list)
    for i, ids in enumerate(sequences):
        if not ids:
            continue
        text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        final = v9.parse_answer(text)
        parsed = product_digits(text, a, b)
        if final == v9.INVALID or parsed is None:
            continue
        digits, offsets = parsed
        if digits == result and final == gold:
            positives[i] = ids
        elif final != gold and len(digits) == len(result) and digits != result:
            j = next(k for k, pair in enumerate(zip(digits, result)) if pair[0] != pair[1])
            token = aligned_digit(tok, ids, text, offsets[j])
            if token is not None:
                branches[(tuple(ids[:token]), result[j])].append(i)

    best, strength = None, (0, 0)
    for (prefix, digit), misses in branches.items():
        token = len(prefix)
        hits = [i for i, ids in positives.items() if len(ids) > token
                and tuple(ids[:token]) == prefix
                and tok.decode(ids[token:token + 1], clean_up_tokenization_spaces=False) == digit]
        score = (min(len(hits), len(misses)), len(hits) + len(misses))
        if hits and score > strength:
            best, strength = (token, hits, misses), score
    return best, bool(positives and branches)


class ForkTrainer(FirstStepTrainer):
    def _generate_and_score_completions(self, inputs):
        if self.accelerator.num_processes != 1:
            raise ValueError("Run with one training process.")
        batch = GRPOTrainer._generate_and_score_completions(self, inputs)
        ids = batch["completion_ids"].tolist()
        lengths = batch["completion_mask"].sum(1).tolist()
        group = self.num_generations
        if len(ids) != len(inputs) or len(inputs) % group:
            raise RuntimeError("Expected complete rollout groups.")
        scores, eligible = [0.0] * len(ids), [False] * len(ids)
        masks = [[False] * len(seq) for seq in ids]
        for start in range(0, len(ids), group):
            row = inputs[start]
            if not PRODUCT_SUB.fullmatch(row["expression"]):
                continue
            stop = start + group
            if any(item["expression"] != row["expression"] for item in inputs[start:stop]):
                raise RuntimeError("Expected one expression per rollout group.")
            self.branch_audit["mul_sub_groups"] += 1
            sequences = [ids[i][:lengths[i]] for i in range(start, stop)]
            branch, mixed = find_branch(self.processing_class, sequences, row)
            self.branch_audit["groups_with_good_and_bad"] += mixed
            if branch is None:
                continue
            self.branch_audit["groups_with_shared_prefix"] += 1
            token, hits, misses = branch
            for i in hits + misses:
                scores[start + i] = float(i in hits)
                eligible[start + i] = masks[start + i][token] = True

        device = batch["completion_ids"].device
        adv, _ = normalize_first_rewards(
            torch.tensor(scores, device=device), torch.tensor(eligible, device=device), group,
        )
        batch["first_advantage"] = adv
        batch["first_mask"] = torch.tensor(masks, device=device)
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=previous.INIT)
    parser.add_argument("--probe", type=Path, default=previous.DEFAULT_PROBE)
    parser.add_argument("--output", type=Path, default=Path("results/v38_digit_branch120"))
    args = parser.parse_args()
    meta = read_json(args.init / "v2_config.json")
    probe = read_json(args.probe)
    settings = probe["settings"]
    digest = hashlib.sha256((args.init / "adapter_model.safetensors").read_bytes()).hexdigest()
    targets = [r for r in v9.train_rows() if PRODUCT_SUB.fullmatch(r["expression"])]
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION
            or meta.get("curriculum") != "v25_full_mul_sub" or meta.get("step") != 200
            or settings.get("init_sha256") != digest or settings.get("group") != recipe.GROUP
            or settings.get("target_ids") != [r["id"] for r in targets]):
        parser.error("Use V25 checkpoint-200 and the matching V36 training probe.")

    rows = make_rows(recipe.training_rows(), targets, probe["evidence"]["priority_ids"])
    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(
        init_sha256=digest, train_ids=[r["id"] for r in rows], lr=recipe.LR,
        group=recipe.GROUP, steps=recipe.STEPS, num_iterations=previous.REPEATS,
        seed=recipe.SEED, branch_weight=AUX_WEIGHT,
    ))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "v25_validation.csv", labels, "v25", 0)
    audit = Counter(sampled_groups=0, mul_sub_groups=0, groups_with_good_and_bad=0,
                    groups_with_shared_prefix=0)
    report = args.output / "comparison.json"
    runs, best = [base], base
    v9.write_json(report, dict(best=best, runs=runs, audit=audit))

    class AuditedFork(ForkTrainer):
        branch_audit = audit

    folder = args.output / "branch"
    with patch.object(trl, "GRPOTrainer", AuditedFork):
        previous.train(args.init, folder, rows, audit)
    v9.write_json(report, dict(best=best, runs=runs, audit=audit))
    gc.collect()
    torch.cuda.empty_cache()

    for batches in range(recipe.SAVE_EVERY, recipe.STEPS + 1, recipe.SAVE_EVERY):
        step = batches * previous.REPEATS
        adapter = folder / f"checkpoint-{step}"
        path = adapter / "v2_config.json"
        v9.write_json(path, dict(read_json(path), curriculum="v38_digit_branch",
                                reward="product_reward", num_iterations=previous.REPEATS))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "branch", step)
        run.update(rollout_batches=batches, gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        runs.append(run)
        if run["correct"] > best["correct"]:
            best = run
        v9.write_json(report, dict(best=best, runs=runs, audit=audit))
    print(report, flush=True)


if __name__ == "__main__":
    main()
