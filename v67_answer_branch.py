import re
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import v66_fresh_rollouts as run
from v33_product_tens import aligned_digit


NAME = "v67_answer_branch"
RHS = re.compile(r"=[ \t]*[+-]?([0-9][0-9,]*)")


def answer_branch(tok, sequences, row):
    gold = int(row["answer"])
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    parsed = []
    for i, ids in enumerate(sequences):
        if ids:
            text = tok.decode(ids, **options)
            answer = run.v9.parse_answer(text)
            if answer != run.v9.INVALID:
                parsed.append((i, ids, text, answer == gold))
    if len({right for _, _, _, right in parsed}) < 2:
        return None, False

    prefixes = defaultdict(lambda: defaultdict(lambda: [[], []]))
    for i, ids, text, right in parsed:
        for match in RHS.finditer(text):
            for offset, digit in enumerate(match[1]):
                if digit == ",":
                    continue
                j = aligned_digit(tok, ids, text, match.start(1) + offset)
                if j is not None:
                    prefixes[tuple(ids[:j])][ids[j]][right].append(i)

    best, strength = None, (0, 0, 0)
    for prefix, outcomes in prefixes.items():
        hits = [i for wrong, right in outcomes.values() if not wrong for i in right]
        misses = [i for wrong, right in outcomes.values() if not right for i in wrong]
        j = len(prefix)
        score = (min(len(hits), len(misses)), -j, len(hits) + len(misses))
        if hits and misses and score > strength:
            best, strength = (j, hits, misses), score
    return best, True


def tracked_json(path, obj):
    path = Path(path)
    if path.name == "train_plan.json" and "added_ids" in obj:
        obj = dict(obj, digit_credit="official_final_answer_at_shared_result_prefix")
    if path.name == "v2_config.json" and obj.get("curriculum") == NAME:
        obj = dict(obj, reward=NAME, digit_credit="official_final_answer")
    return write_json(path, obj)


write_json = run.v9.write_json


def main():
    with (
        patch.object(run, "NAME", NAME),
        patch.object(run.v64, "find_branch", answer_branch),
        patch.object(run.v9, "write_json", tracked_json),
    ):
        run.main()


if __name__ == "__main__":
    main()
