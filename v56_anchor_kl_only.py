import argparse
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import arithmetic_v9 as v9
import v48_full_product_coverage as v48
from v35_exact_only import read_json

CONTROL = Path("results/v48_full_product_coverage")
CURRICULUM = "v56_anchor_kl_only"


class AnchorKLOnlyTrainer(v48.kl.SelectiveTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        anchors = batch["anchor_rows"]
        advantage = batch["advantages"]
        removed = (anchors & advantage.ne(0)).sum().item()
        self.audit["nonzero_anchor_advantages_removed"] = (
            self.audit.get("nonzero_anchor_advantages_removed", 0) + removed
        )
        batch["advantages"] = advantage.masked_fill(anchors, 0)
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=v48.scope.SOURCE)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--output", type=Path, default=Path("results") / CURRICULUM)
    args = parser.parse_args()

    plan = read_json(args.control / "train_plan.json")
    control = read_json(args.control / "comparison.json")
    weights = args.init / "adapter_model.safetensors"
    rows, _ = v48.training_rows(v9.train_rows())
    expected = dict(
        init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        train_ids=[row["id"] for row in rows],
        lr=v48.LR, data_seed=v48.SEED, training_seed=v48.recipe.SEED,
        group=v48.recipe.GROUP, num_iterations=v48.replay.REPEATS,
        kl_beta=v48.kl.BETA, kl_scope="non_mul_sub",
    )
    if any(plan.get(key) != value for key, value in expected.items()):
        parser.error("The V48 control must match the starting weights and training plan.")
    control_steps = {run["step"]: run for run in control["runs"][1:]}
    if set(control_steps) != set(plan["checkpoints"]):
        parser.error("Use the completed V48 comparison report.")

    argv = [sys.argv[0], "--init", str(args.init), "--output", str(args.output)]
    with (
        patch.object(sys, "argv", argv),
        patch.object(v48.kl, "SelectiveTrainer", AnchorKLOnlyTrainer),
    ):
        v48.main()

    path = args.output / "comparison.json"
    report = read_json(path)
    report["v48_control"] = list(control_steps.values())
    source, old_source = report["runs"][0], control["runs"][0]
    report["control_baseline_matches"] = all(
        source[key] == old_source[key]
        for key in ("correct", "easy", "medium", "hard", "invalid", "mul_sub_first_correct")
    )
    for run in report["runs"][1:]:
        run["arm"] = "anchor_kl_only"
        run["delta_vs_v48"] = run["correct"] - control_steps[run["step"]]["correct"]
        cfg = Path(run["adapter"]) / "v2_config.json"
        v9.write_json(cfg, dict(read_json(cfg), curriculum=CURRICULUM,
                               policy_reward_scope="mul_sub"))
    report["best"] = max(report["runs"], key=lambda run: run["correct"])
    v9.write_json(path, report)

    new_plan = args.output / "train_plan.json"
    v9.write_json(new_plan, dict(read_json(new_plan), policy_reward_scope="mul_sub",
                                control_dir=str(args.control)))


if __name__ == "__main__":
    main()
