"""Increase credit at aligned multiplication-digit forks in V83 GRPO groups."""

from unittest.mock import patch

import torch

import v83_greedy_failure_grpo as v83
from v16_product_gap import PRODUCT_SUB
from v38_digit_branch import aligned_digit, product_digits


NAME = "v84_product_fork_credit"
FORK_WEIGHT = 5.0


def product_fork(tok, sequences, row, greedy_index, positives):
    match = PRODUCT_SUB.fullmatch(row["expression"])
    if match is None:
        return None
    a, b, sub = map(int, match.groups())
    gold = int(row["answer"])
    expected = str(gold + sub)
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    greedy_ids = sequences[greedy_index]
    greedy_text = tok.decode(greedy_ids, **options)
    parsed = product_digits(greedy_text, a, b)
    if parsed is None or len(parsed[0]) != len(expected) or parsed[0] == expected:
        return None
    wrong, offsets = parsed
    index = next(i for i, (left, right) in enumerate(zip(wrong, expected)) if left != right)
    token = aligned_digit(tok, greedy_ids, greedy_text, offsets[index])
    if token is None:
        return None

    hits = []
    for index_in_group in positives:
        ids = sequences[index_in_group]
        if len(ids) <= token or ids[:token] != greedy_ids[:token]:
            continue
        if tok.decode(ids[token:token + 1], **options) != expected[index]:
            continue
        text = tok.decode(ids, **options)
        product = product_digits(text, a, b)
        if product and product[0] == expected and v83.v9.parse_answer(text) == gold:
            hits.append(index_in_group)
    return (token, hits) if hits else None


class ForkCreditTrainer(v83.GreedyFailureTrainer):
    def _generate_and_score_completions(self, inputs):
        captured = []
        insert = v83.insert_greedy

        def track(sampled, greedy, replace, slots, group, pad_token_id):
            captured.extend(zip(replace.nonzero(as_tuple=True)[0].tolist(), slots[replace].tolist()))
            return insert(sampled, greedy, replace, slots, group, pad_token_id)

        with patch.object(v83, "insert_greedy", track):
            batch = super()._generate_and_score_completions(inputs)

        mask = torch.zeros_like(batch["completion_mask"], dtype=torch.bool)
        groups = tokens = 0
        if captured:
            ids = batch["completion_ids"].tolist()
            lengths = batch["completion_mask"].sum(dim=1).tolist()
            advantages = batch["advantages"].tolist()
            group = self.num_generations
            for group_index, greedy in captured:
                start = group_index * group
                positives = [i for i in range(group) if lengths[start + i] and advantages[start + i] > 0]
                if not positives:
                    continue
                sequences = [ids[i][:lengths[i]] for i in range(start, start + group)]
                fork = product_fork(self.processing_class, sequences, inputs[start], greedy, positives)
                if fork is None:
                    continue
                token, hits = fork
                mask[[start + i for i in (greedy, *hits)], token] = True
                groups += 1
                tokens += 1 + len(hits)

        self.audit["aligned_product_groups"] = self.audit.get("aligned_product_groups", 0) + groups
        self.audit["weighted_product_tokens"] = self.audit.get("weighted_product_tokens", 0) + tokens
        batch["first_product_fork"] = mask
        return batch

    def _compute_loss(self, model, inputs):
        fork = inputs["first_product_fork"]
        if not fork.any():
            return super()._compute_loss(model, inputs)

        mask = inputs["completion_mask"]
        ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
        attention = torch.cat((inputs["prompt_mask"], mask), dim=1)
        logps = self._get_per_token_logps(model, ids, attention, mask.shape[1])
        old = inputs["old_per_token_logps"]
        ratio = (logps - (logps.detach() if old is None else old)).exp()
        clipped = ratio.clamp(1 - self.epsilon_low, 1 + self.epsilon_high)
        advantage = inputs["advantages"].unsqueeze(1)
        loss = -torch.minimum(ratio * advantage, clipped * advantage)
        weights = mask * (1.0 + (FORK_WEIGHT - 1.0) * fork)
        return (loss * weights).sum() / mask.sum().clamp_min(1)


def main():
    original_train = v83.v79.train

    def train(args, prior, sha, rows, source):
        details = dict(product_fork_weight=FORK_WEIGHT, product_fork="first_aligned_product_digit")
        return original_train(args, dict(prior, **details), sha, rows, dict(source, **details))

    with (patch.multiple(v83, NAME=NAME, GreedyFailureTrainer=ForkCreditTrainer),
          patch.object(v83.v79, "train", train)):
        v83.main()


if __name__ == "__main__":
    main()
