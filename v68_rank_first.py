import math
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

from v67_answer_branch import RHS, aligned_digit, run, write_json

NAME = "v68_rank_first"


def candidates(tok, sequences, gold):
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    parsed = []
    for i, ids in enumerate(sequences):
        if ids:
            text = tok.decode(ids, **options)
            answer = run.v9.parse_answer(text)
            if answer != run.v9.INVALID:
                parsed.append((i, ids, text, answer == gold))
    if len({item[3] for item in parsed}) < 2:
        return [], False

    prefixes = defaultdict(lambda: defaultdict(lambda: [[], []]))
    for i, ids, text, right in parsed:
        for match in RHS.finditer(text):
            for offset, digit in enumerate(match[1]):
                if digit != ",":
                    j = aligned_digit(tok, ids, text, match.start(1) + offset)
                    if j is not None:
                        prefixes[tuple(ids[:j])][ids[j]][right].append(i)
    branches = []
    for prefix, outcomes in prefixes.items():
        hits = [i for wrong, right in outcomes.values() if not wrong for i in right]
        misses = [i for wrong, right in outcomes.values() if not right for i in wrong]
        if hits and misses:
            branches.append((len(prefix), hits, misses))
    return branches, True


def strength(branch):
    j, hits, misses = branch
    return min(len(hits), len(misses)), -j, len(hits) + len(misses)


def rank_first(branches, logps):
    def keep(branch):
        j, hits, misses = branch
        right = max(logps[i][j] for i in hits)
        wrong = max(logps[i][j] for i in misses)
        return math.isfinite(right) and math.isfinite(wrong) and wrong >= right

    original = max(branches, key=strength)
    if keep(original):
        return original, False
    selected = max((branch for branch in branches if keep(branch)), key=strength, default=None)
    return selected, selected is not None


class RankFirstTrainer(run.v64.DigitOnlyTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = run.v48.kl.SelectiveTrainer._generate_and_score_completions(self, inputs)
        completion = batch["completion_ids"]
        sequences = completion.tolist()
        lengths = batch["completion_mask"].sum(dim=1).tolist()
        group = self.num_generations
        if len(sequences) != len(inputs) or len(inputs) % group:
            raise RuntimeError("Expected complete single-process GRPO groups.")

        groups, audit = {}, Counter(product_groups=0, contrast_groups=0, shared_prefix_groups=0,
                                   selected_groups=0, rescued_groups=0, rank_filtered_rollouts=0)
        for start in range(0, len(inputs), group):
            row = inputs[start]
            if not run.PRODUCT_SUB.fullmatch(row["expression"]):
                continue
            group_rows = inputs[start:start + group]
            if any(item["expression"] != row["expression"] for item in group_rows):
                raise RuntimeError("Expected one question per sampling group.")
            branches, mixed = candidates(self.processing_class, [
                sequences[i][:lengths[i]] for i in range(start, start + group)
            ], int(row["answer"]))
            audit["product_groups"] += 1
            audit["contrast_groups"] += mixed
            if branches:
                groups[start] = branches
        audit["shared_prefix_groups"] = len(groups)

        mask = torch.zeros_like(completion, dtype=torch.bool)
        advantage = torch.zeros(len(inputs), device=completion.device)
        if groups:
            if batch["old_per_token_logps"] is None:
                ids = torch.cat((batch["prompt_ids"], completion), dim=1)
                attention = torch.cat((batch["prompt_mask"], batch["completion_mask"]), dim=1)
                with torch.no_grad():
                    batch["old_per_token_logps"] = self._get_per_token_logps(
                        self.model, ids, attention, completion.shape[1], self.args.per_device_train_batch_size,
                    )
            logps = batch["old_per_token_logps"].tolist()
            for start, branches in groups.items():
                selected, rescued = rank_first(branches, logps[start:start + group])
                if selected is None:
                    continue
                j, hits, misses = selected
                audit["selected_groups"] += 1
                audit["rescued_groups"] += rescued
                audit["rank_filtered_rollouts"] += len(hits) + len(misses)
                mean = len(hits) / (len(hits) + len(misses))
                for i in hits + misses:
                    advantage[start + i] = float(i in hits) - mean
                    mask[start + i, j] = True
        for key, count in audit.items():
            self.audit[key] = self.audit.get(key, 0) + count
        batch.update(digit_mask=mask, digit_advantage=advantage)
        return batch


def tracked_json(path, obj):
    path = Path(path)
    if path.name == "train_plan.json" and "added_ids" in obj:
        obj = dict(obj, branch_selection="rank_all_candidates_then_choose")
    if path.name == "v2_config.json" and obj.get("curriculum") == NAME:
        obj = dict(obj, reward=NAME, digit_credit="official_final_answer")
    return write_json(path, obj)


def main():
    with (
        patch.object(run, "NAME", NAME),
        patch.object(run, "FreshRolloutTrainer", RankFirstTrainer),
        patch.object(run.v9, "write_json", tracked_json),
    ):
        run.main()


if __name__ == "__main__":
    main()
