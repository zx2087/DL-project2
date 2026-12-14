import argparse
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import v70_train_error_focus as v70


NAME = "v71_suffix_credit"
run, v69 = v70.run, v70.v69
prioritize, write = v70.prioritize, v69.tracked_json
MATCH_KEYS = (
    "init_sha256", "train_ids", "data_seed", "training_seed", "group", "lr",
    "num_iterations", "optimizer_steps", "checkpoints", "kl_beta", "kl_scope",
    "anchor_kl_normalization", "rank_filter",
)


class SuffixCreditTrainer(v69.WindowNormalizedTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        valid = batch["completion_mask"].bool()
        fork = batch["digit_mask"] & valid
        suffix = fork.cumsum(dim=1).gt(0) & valid
        lengths = suffix.sum(dim=1).clamp_min(1)
        batch["digit_mask"] = suffix
        batch["digit_advantage"] = batch["digit_advantage"] / lengths
        # Keep the V69 denominator: one selected fork per rollout.
        self.audit["credited_suffix_tokens"] = (
            self.audit.get("credited_suffix_tokens", 0) + int(suffix.sum())
        )
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=run.v48.scope.SOURCE)
    parser.add_argument("--control", type=Path, default=run.CONTROL)
    parser.add_argument("--v70", type=Path, default=Path("results/v70_train_error_focus"))
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    args = parser.parse_args()

    plan = run.read_json(args.v70 / "train_plan.json")
    reference = run.read_json(args.v70 / "comparison.json")
    by_step = {row["step"]: row for row in reference["runs"][1:]}
    weights = args.init / "adapter_model.safetensors"
    if (plan["init_sha256"] != hashlib.sha256(weights.read_bytes()).hexdigest()
            or sorted(by_step) != plan["checkpoints"]):
        parser.error("Use the completed V70 run and its original V37 starting checkpoint.")

    def cached_probe(adapter, official):
        screen = plan["screening"]
        targets = {row["id"] for row in official if run.family(row) == "mul_sub"}
        hits = screen["sampled_exact_hits"]
        if (len(targets) != screen["official_pool"] or not hits.keys() <= targets
                or any(type(value) is not int or not 0 <= value <= v70.SAMPLES for value in hits.values())):
            raise ValueError("The V70 screening must use official product training rows.")
        return hits, len(targets)

    def matched_rows(baseline, official, hits):
        rows = prioritize(baseline, official, hits)
        if [row["id"] for row in rows] != plan["train_ids"]:
            raise ValueError("The ordered training IDs must match V70.")
        return rows

    def tracked_json(path, obj):
        path = Path(path)
        if path.name == "train_plan.json" and "screening" in obj:
            if any(obj.get(key) != plan.get(key) for key in MATCH_KEYS):
                raise ValueError("The V71 training settings must match V70.")
            obj = dict(obj, credit_span="from_selected_fork_to_completion_end",
                       credit_normalization="mean_per_rollout")
        if path.name == "v2_config.json" and obj.get("curriculum") == NAME:
            obj = dict(obj, credit_span="from_selected_fork_to_completion_end",
                       credit_normalization="mean_per_rollout")
        if path.name == "comparison.json" and "v65_control" in obj:
            for row in obj["runs"][1:]:
                row["delta_vs_v70"] = row["correct"] - by_step[row["step"]]["correct"]
        return write(path, obj)

    argv = [sys.argv[0], "--init", str(args.init), "--control", str(args.control),
            "--output", str(args.output)]
    with (
        patch.object(sys, "argv", argv),
        patch.object(v70, "NAME", NAME),
        patch.object(v70, "probe", cached_probe),
        patch.object(v70, "prioritize", matched_rows),
        patch.object(v69, "WindowNormalizedTrainer", SuffixCreditTrainer),
        patch.object(v69, "tracked_json", tracked_json),
    ):
        v70.main()


if __name__ == "__main__":
    main()
