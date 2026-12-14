import argparse
import gc
import hashlib
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import trl
from trl import GRPOTrainer

import arithmetic_v9 as v9
import v22_product_reward as recipe
import v37_rollout_reuse as replay
import v41_mlp_scope as scope
from v16_product_gap import PRODUCT_SUB
from v20_product_curriculum import measure
from v35_exact_only import read_json

BETA = 0.20


class SelectiveTrainer(GRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1 or self.beta != 0 or self.loss_type != "bnpo":
            raise ValueError("This experiment uses one process and the original BNPO configuration.")
        reference = deepcopy(self.accelerator.unwrap_model(self.model)).requires_grad_(False).eval()
        self.anchor_model = self.accelerator.prepare_model(reference, evaluation_mode=True)

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        completion = batch["completion_ids"]
        mask = batch["completion_mask"]
        if len(inputs) != completion.shape[0]:
            raise RuntimeError("Expected one input per generated completion.")
        keep = torch.tensor(
            [PRODUCT_SUB.fullmatch(row["expression"]) is None for row in inputs],
            dtype=torch.bool, device=completion.device,
        )
        anchor_count = int(keep.sum())
        reference = torch.zeros_like(completion, dtype=torch.float32)
        if anchor_count:
            ids = torch.cat((batch["prompt_ids"][keep], completion[keep]), dim=1)
            attention = torch.cat((batch["prompt_mask"][keep], mask[keep]), dim=1)
            with torch.no_grad():
                reference[keep] = self._get_per_token_logps(
                    self.anchor_model, ids, attention, completion.shape[1],
                    self.args.per_device_train_batch_size,
                ).float()
        batch["anchor_rows"] = keep
        batch["anchor_ref_logps"] = reference
        self.audit["anchor_rollouts"] += anchor_count
        self.audit["target_rollouts"] += len(inputs) - anchor_count
        return batch

    def _compute_loss(self, model, inputs):
        mask = inputs["completion_mask"]
        ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
        attention = torch.cat((inputs["prompt_mask"], mask), dim=1)
        logps = self._get_per_token_logps(model, ids, attention, mask.shape[1])
        old = inputs["old_per_token_logps"]
        ratio = (logps - (logps.detach() if old is None else old)).exp()
        clipped = ratio.clamp(1 - self.epsilon_low, 1 + self.epsilon_high)
        if self.args.delta is not None:
            ratio = ratio.clamp(max=self.args.delta)
        advantage = inputs["advantages"].unsqueeze(1)
        policy = -torch.minimum(ratio * advantage, clipped * advantage)

        active = inputs["anchor_rows"].unsqueeze(1) & mask.bool()
        diff = torch.where(active, inputs["anchor_ref_logps"] - logps.float(), 0.0)
        kl = torch.expm1(diff) - diff
        mode = "train" if self.model.training else "eval"
        mean = kl.detach().sum() / active.sum().clamp_min(1)
        self._metrics[mode]["selective_kl"].append(mean.item())
        return ((policy * mask).sum() + BETA * kl.sum()) / mask.sum().clamp_min(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, default=scope.SOURCE)
    parser.add_argument("--train-plan", type=Path, default=scope.PLAN)
    parser.add_argument("--control-dir", type=Path, default=Path("results/v41_mlp_scope_retry"))
    parser.add_argument("--output", type=Path, default=Path("results/v45_selective_kl"))
    args = parser.parse_args()

    meta = read_json(args.init / "v2_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Select an official V9-prompt GRPO adapter.")
    official = {r["id"]: r for r in v9.train_rows()}
    ids = read_json(args.train_plan)["train_ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= official.keys():
        parser.error("The plan must contain unique official train.csv IDs.")

    rows = [official[rid] for rid in ids]
    weights = args.init / "adapter_model.safetensors"
    common = dict(
        init_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), train_ids=ids,
        lr=scope.LR, seed=recipe.SEED, group=recipe.GROUP,
        rollout_batches=scope.BATCHES, num_iterations=replay.REPEATS,
    )
    control_plan = args.control_dir / "train_plan.json"
    control_report = args.control_dir / "comparison.json"
    control = []
    if control_plan.is_file() and control_report.is_file():
        old = read_json(control_plan)
        if all(old.get(key) == value for key, value in common.items()):
            control = [r for r in read_json(control_report)["runs"] if r["arm"] == "full"]

    args.output.mkdir(parents=True, exist_ok=False)
    v9.write_json(args.output / "train_plan.json", dict(common, kl_beta=BETA, kl_scope="non_mul_sub"))
    torch.set_float32_matmul_precision("high")
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base, base_hits, base_first = measure(args.init, args.output / "source_validation.csv", labels, "source", meta["step"])
    audit = dict(anchor_rollouts=0, target_rollouts=0)
    report = dict(best=base, runs=[base], v41_full_control=control, audit=audit)
    path = args.output / "comparison.json"
    v9.write_json(path, report)

    class AuditedTrainer(SelectiveTrainer):
        pass

    AuditedTrainer.audit = audit

    folder = args.output / "selective"
    with patch.object(trl, "GRPOTrainer", AuditedTrainer):
        train_audit, _ = scope.train_arm(args.init, folder, rows, "full")
    audit.update(train_audit)
    v9.write_json(path, report)
    gc.collect()
    torch.cuda.empty_cache()

    for batches in range(scope.EVERY, scope.BATCHES + 1, scope.EVERY):
        step = batches * replay.REPEATS
        adapter = folder / f"checkpoint-{step}"
        cfg = adapter / "v2_config.json"
        v9.write_json(cfg, dict(read_json(cfg), curriculum="v45_selective_kl", reward="product_reward",
                                kl_beta=BETA, kl_scope="non_mul_sub"))
        run, hits, first = measure(adapter, adapter / "validation.csv", labels, "selective", step)
        run.update(gained=len(hits - base_hits), lost=len(base_hits - hits),
                   first_gained=len(first - base_first), first_lost=len(base_first - first))
        report["runs"].append(run)
        if run["correct"] > report["best"]["correct"]:
            report["best"] = run
        v9.write_json(path, report)
        print(step, run["correct"], flush=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
