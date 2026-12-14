"""Train on groups that can correct a real greedy failure, using the V82 anchors."""

import argparse
import hashlib
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from trl import GRPOTrainer

import arithmetic_v9 as v9
import v79_long_grpo as v79
import v82_anchor_projection as v82
from v40_precision_check import SOURCE


NAME = "v83_greedy_failure_grpo"


def insert_greedy(sampled, greedy, replace, slots, group, pad_token_id):
    if not replace.any():
        return sampled
    selected = replace.nonzero(as_tuple=True)[0]
    greedy = greedy[selected]
    width = max(sampled.shape[1], greedy.shape[1])
    combined = F.pad(sampled, (0, width - sampled.shape[1]), value=pad_token_id)
    combined[selected * group + slots[selected]] = F.pad(greedy, (0, width - greedy.shape[1]), value=pad_token_id)
    return combined


class GreedyFailureTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        group = self.num_generations
        questions = inputs[::group]
        if len(inputs) % group or any(row["expression"] != questions[i // group]["expression"]
                                     for i, row in enumerate(inputs)):
            raise RuntimeError("Expected complete GRPO groups of one question each.")

        model = self.accelerator.unwrap_model(self.model_wrapped)
        original_generate = model.generate
        replaced = None
        tok = self.processing_class

        def generate_with_failure(prompt_ids, *, attention_mask, generation_config):
            nonlocal replaced
            sampled = original_generate(prompt_ids, attention_mask=attention_mask, generation_config=generation_config)
            config = copy(generation_config)
            config.do_sample = False
            config.temperature = config.top_p = config.top_k = None
            model.eval()
            try:
                greedy = original_generate(prompt_ids[::group], attention_mask=attention_mask[::group],
                                           generation_config=config)
            finally:
                model.train()
            suffix = greedy[:, prompt_ids.shape[1]:]
            finished = suffix.eq(tok.eos_token_id).any(dim=1)
            answers = [v9.parse_answer(text) for text in tok.batch_decode(suffix, skip_special_tokens=True)]
            wrong = [answer != v9.INVALID and answer != int(row["answer"])
                     for answer, row in zip(answers, questions, strict=True)]
            replaced = finished & torch.tensor(wrong, device=sampled.device)
            if not replaced.any():
                return sampled

            suffix = sampled[:, prompt_ids.shape[1]:]
            finished = suffix.eq(tok.eos_token_id).any(dim=1)
            answers = [v9.parse_answer(text) for text in tok.batch_decode(suffix, skip_special_tokens=True)]
            correct = finished & torch.tensor([answer == int(row["answer"])
                                               for answer, row in zip(answers, inputs, strict=True)],
                                              device=sampled.device)
            # Keep sampled successes whenever a wrong or truncated sample can be replaced.
            slots = (~correct.view(-1, group)).int().argmax(dim=1)
            return insert_greedy(sampled, greedy, replaced, slots, group, tok.pad_token_id)

        with patch.object(model, "generate", generate_with_failure):
            batch = super()._generate_and_score_completions(inputs)
        if replaced is None:
            raise RuntimeError("The experiment requires TRL native single-process generation.")

        positive = batch["advantages"].gt(0) & batch["completion_mask"].any(dim=1)
        contrasting = replaced & positive.view(-1, group).any(dim=1)
        batch["advantages"] = batch["advantages"].masked_fill(~contrasting.repeat_interleave(group), 0)
        self.audit["greedy_probes"] = self.audit.get("greedy_probes", 0) + len(questions)
        self.audit["greedy_wrong_groups"] = self.audit.get("greedy_wrong_groups", 0) + int(replaced.sum())
        self.audit["greedy_failures_with_correct_sample"] = (
            self.audit.get("greedy_failures_with_correct_sample", 0) + int(contrasting.sum())
        )
        return batch


def run(args, source, sha, hard, anchors, group=8):
    class ProtectedTrainer(GreedyFailureTrainer):
        def __init__(self, *values, **options):
            super().__init__(*values, **options)
            self.add_callback(v82.ProtectAnchors(self, anchors))

    prior = dict(train_ids=[row["id"] for row in hard],
                 anchors={name: [row["id"] for row in rows] for name, rows in anchors.items()},
                 projection_enabled=True, data_seed=v82.SEED, lr=v82.LR, training_seed=42, group=group,
                 reward="official_exact_final_answer", training_rollouts="sample_plus_current_greedy_failure")
    args.resume = False
    with patch.multiple(v79, NAME=NAME, MILESTONES=(20, 40, 60), UncertainPrefixTrainer=ProtectedTrainer):
        v79.train(args, prior, sha, hard, dict(source, projection_enabled=True,
                                            training_rollouts=prior["training_rollouts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("results") / NAME)
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    weights, config = (args.init / name for name in ("adapter_model.safetensors", "v2_config.json"))
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if not weights.is_file() or not config.is_file():
        parser.error(f"Missing V37 adapter weights or metadata in {args.init}.")
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}. Choose a new --output.")
    source = v79.read(config)
    if (source.get("curriculum") != "v37_rollout_reuse" or source.get("step") != 80
            or source.get("official_only") is not True or source.get("mode") != "grpo"
            or source.get("prompt_version") != v9.PROMPT_VERSION or source.get("prompt") != "scratch"):
        parser.error("Use the original native V37 checkpoint-80.")
    hard, anchors = v82.select_rows(v9.train_rows())
    run(args, source, hashlib.sha256(weights.read_bytes()).hexdigest(), hard, anchors)


if __name__ == "__main__":
    main()
