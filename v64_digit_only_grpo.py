import argparse
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import arithmetic_v9 as v9
import v48_full_product_coverage as v48
from v16_product_gap import PRODUCT_SUB
from v35_exact_only import read_json
from v38_digit_branch import find_branch

NAME = "v64_digit_only_grpo"
CONTROL = Path("results/v62_exact_final_grpo")


def exact_reward(completions, answer, expression):
    return v9.exact_reward(completions, answer)


class DigitOnlyTrainer(v48.kl.SelectiveTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        ids = batch["completion_ids"].tolist()
        lengths = batch["completion_mask"].sum(dim=1).tolist()
        group = self.num_generations
        if len(ids) != len(inputs) or len(inputs) % group:
            raise RuntimeError("Expected complete single-process GRPO groups.")

        advantages = [0.0] * len(inputs)
        mask = [[False] * len(seq) for seq in ids]
        for start in range(0, len(inputs), group):
            row = inputs[start]
            if not PRODUCT_SUB.fullmatch(row["expression"]):
                continue
            stop = start + group
            if any(r["expression"] != row["expression"] for r in inputs[start:stop]):
                raise RuntimeError("Expected one question per sampling group.")
            sequences = [ids[i][:lengths[i]] for i in range(start, stop)]
            branch, mixed = find_branch(self.processing_class, sequences, row)
            self.audit["product_groups"] = self.audit.get("product_groups", 0) + 1
            self.audit["contrast_groups"] = self.audit.get("contrast_groups", 0) + int(mixed)
            self.audit.setdefault("shared_prefix_groups", 0)
            self.audit.setdefault("digit_rollouts", 0)
            if branch is None:
                continue

            token, hits, misses = branch
            self.audit["shared_prefix_groups"] += 1
            self.audit["digit_rollouts"] += len(hits) + len(misses)
            mean = len(hits) / (len(hits) + len(misses))
            for i in hits + misses:
                advantages[start + i] = float(i in hits) - mean
                mask[start + i][token] = True

        device = batch["completion_ids"].device
        batch["digit_advantage"] = torch.tensor(advantages, device=device)
        batch["digit_mask"] = torch.tensor(mask, dtype=torch.bool, device=device)
        return batch

    def _compute_loss(self, model, inputs):
        completion = inputs["completion_mask"]
        ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
        attention = torch.cat((inputs["prompt_mask"], completion), dim=1)
        logps = self._get_per_token_logps(model, ids, attention, completion.shape[1])
        old = inputs["old_per_token_logps"]
        digits = inputs["digit_mask"] & completion.bool()
        log_ratio = torch.where(digits, logps - (logps.detach() if old is None else old), 0.0)
        ratio = log_ratio.exp()
        clipped = ratio.clamp(1 - self.epsilon_low, 1 + self.epsilon_high)
        if self.args.delta is not None:
            ratio = ratio.clamp(max=self.args.delta)
        advantage = inputs["digit_advantage"].unsqueeze(1)
        policy = -torch.minimum(ratio * advantage, clipped * advantage)
        digit_loss = (policy * digits).sum() / digits.sum().clamp_min(1)

        anchors = inputs["anchor_rows"].unsqueeze(1) & completion.bool()
        diff = torch.where(anchors, inputs["anchor_ref_logps"] - logps.float(), 0.0)
        anchor_kl = (torch.expm1(diff) - diff).sum() / anchors.sum().clamp_min(1)
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["selective_kl"].append(anchor_kl.detach().item())
        return digit_loss + v48.kl.BETA * anchor_kl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=v48.scope.SOURCE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    args = parser.parse_args()

    plan = read_json(args.control / "train_plan.json")
    control = read_json(args.control / "comparison.json")
    weights = args.init / "adapter_model.safetensors"
    expected = dict(init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                    group=v48.recipe.GROUP, training_seed=v48.recipe.SEED,
                    lr=v48.LR, num_iterations=v48.replay.REPEATS,
                    kl_beta=v48.kl.BETA, kl_scope="non_mul_sub")
    if any(plan.get(key) != value for key, value in expected.items()):
        parser.error("Use the V62 plan and matching V37 starting checkpoint.")
    official = {r["id"]: r for r in v9.train_rows()}
    ids = plan["train_ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= official.keys():
        parser.error("Expected unique IDs from official train.csv.")
    rows = [official[rid] for rid in ids]
    targets = sum(bool(PRODUCT_SUB.fullmatch(row["expression"])) for row in rows)
    steps = {run["step"]: run for run in control["runs"][1:]}
    if set(steps) != set(plan["checkpoints"]):
        parser.error("Use the completed V62 comparison report.")

    argv = [sys.argv[0], "--init", str(args.init), "--output", str(args.output)]
    with (
        patch.object(sys, "argv", argv),
        patch.multiple(v48, SEED=plan["data_seed"], training_rows=lambda _: (rows, targets)),
        patch.object(v48.kl, "SelectiveTrainer", DigitOnlyTrainer),
        patch.object(v48.replay, "product_reward", exact_reward),
    ):
        v48.main()

    path = args.output / "comparison.json"
    report = read_json(path)
    report["v62_control"] = control["runs"]
    report["control_baseline_matches"] = all(
        report["runs"][0][key] == control["runs"][0][key]
        for key in ("correct", "medium", "mul_sub", "invalid", "mul_sub_first_correct")
    )
    for run in report["runs"][1:]:
        run["arm"] = "digit_only"
        run["delta_vs_v62"] = run["correct"] - steps[run["step"]]["correct"]
        cfg = Path(run["adapter"]) / "v2_config.json"
        v9.write_json(cfg, dict(read_json(cfg), curriculum=NAME, reward=NAME))
    report["best"] = max(report["runs"], key=lambda run: run["correct"])
    v9.write_json(path, report)
    new_plan = args.output / "train_plan.json"
    v9.write_json(new_plan, dict(read_json(new_plan), reward=NAME,
                                policy_loss_scope="first_differing_digit",
                                anchor_kl_normalization="anchor_tokens"))


if __name__ == "__main__":
    main()
