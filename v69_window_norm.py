from pathlib import Path
from unittest.mock import patch

import v68_rank_first as v68


NAME = "v69_window_norm"
v68_write = v68.tracked_json


class WindowNormalizedTrainer(v68.RankFirstTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        digits = batch["digit_mask"] & batch["completion_mask"].bool()
        if self.model.training:
            steps = self.args.steps_per_generation
            if (steps != self.args.gradient_accumulation_steps
                    or len(inputs) != steps * self.args.per_device_train_batch_size):
                raise RuntimeError("Expected one complete generation batch per optimizer update.")
        batch["window_digit_count"] = digits.sum().expand(len(inputs))
        return batch

    def _compute_loss(self, model, inputs):
        if not self.model.training:
            return super()._compute_loss(model, inputs)
        digits = inputs["digit_mask"] & inputs["completion_mask"].bool()
        local_count = digits.sum()
        window_count = inputs["window_digit_count"][0].clamp_min(1)
        # The parent averages over local digits. TRL accumulates across equal slices.
        scale = local_count * self.args.steps_per_generation / window_count
        weighted = inputs["digit_advantage"] * scale
        return super()._compute_loss(model, dict(inputs, digit_advantage=weighted))


def tracked_json(path, obj):
    path = Path(path)
    if ((path.name == "train_plan.json" and "added_ids" in obj)
            or (path.name == "v2_config.json" and obj.get("curriculum") == NAME)):
        obj = dict(obj, digit_loss_normalization="active_tokens_per_optimizer_update")
    return v68_write(path, obj)


def main():
    with (
        patch.object(v68, "NAME", NAME),
        patch.object(v68, "RankFirstTrainer", WindowNormalizedTrainer),
        patch.object(v68, "tracked_json", tracked_json),
    ):
        v68.main()


if __name__ == "__main__":
    main()
