import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import arithmetic_v9 as v9
import v64_digit_only_grpo as v64
from v35_exact_only import read_json

NAME = "v65_rank_filtered_digits"
REFERENCE = Path("results/v64_digit_only_grpo")


def filter_digit_groups(batch, group, audit):
    old = batch["old_per_token_logps"]
    if old is None:
        raise RuntimeError("The rank filter needs rollout log-probabilities from GRPO replay.")

    digits = batch["digit_mask"]
    advantages = batch["digit_advantage"]
    scores = torch.where(digits, old.float(), 0.0).sum(dim=1)
    active = digits.any(dim=1)
    right = scores.masked_fill(~(active & (advantages > 0)), -torch.inf)
    wrong = scores.masked_fill(~(active & (advantages < 0)), -torch.inf)
    right = right.reshape(-1, group).amax(dim=1)
    wrong = wrong.reshape(-1, group).amax(dim=1)
    paired = right.isfinite() & wrong.isfinite()
    lower_rank = paired & (wrong > right)
    tied = paired & (wrong == right)
    keep = lower_rank | tied
    selected = digits & keep.repeat_interleave(group).unsqueeze(1)

    counts = dict(
        rank_checked_groups=int(paired.sum()),
        wrong_higher_groups=int(lower_rank.sum()),
        tied_digit_groups=int(tied.sum()),
        rank_filtered_rollouts=int(selected.sum()),
    )
    for name, count in counts.items():
        audit[name] = audit.get(name, 0) + count
    batch["digit_mask"] = selected
    return batch


class RankFilteredTrainer(v64.DigitOnlyTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        return filter_digit_groups(batch, self.num_generations, self.audit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=v64.v48.scope.SOURCE)
    parser.add_argument("--control", type=Path, default=v64.CONTROL)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    args = parser.parse_args()

    argv = [sys.argv[0], "--init", str(args.init), "--control", str(args.control),
            "--output", str(args.output)]
    with patch.object(sys, "argv", argv), patch.object(v64, "DigitOnlyTrainer", RankFilteredTrainer):
        v64.main()

    plan = args.output / "train_plan.json"
    settings = read_json(plan)
    v9.write_json(plan, dict(settings, reward=NAME,
                             rank_filter="sampled_wrong_logp_at_least_correct_logp"))
    path = args.output / "comparison.json"
    report = read_json(path)
    reference = args.reference / "comparison.json"
    reference_plan = args.reference / "train_plan.json"
    if reference.is_file() and reference_plan.is_file():
        previous = read_json(reference_plan)
        keys = ("init_sha256", "train_ids", "lr", "group", "training_seed",
                "num_iterations", "checkpoints", "kl_beta", "anchor_kl_normalization")
        matched = all(settings.get(key) == previous.get(key) for key in keys)
        report["v64_reference_matches"] = matched
        if matched:
            report["v64_reference"] = read_json(reference)["runs"]
    for run in report["runs"][1:]:
        run["arm"] = "rank_filtered_digits"
        cfg = Path(run["adapter"]) / "v2_config.json"
        v9.write_json(cfg, dict(read_json(cfg), curriculum=NAME, reward=NAME))
    report["best"] = max(report["runs"], key=lambda run: run["correct"])
    v9.write_json(path, report)


if __name__ == "__main__":
    main()
