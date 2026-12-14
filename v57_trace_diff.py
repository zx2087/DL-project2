import argparse
import json
import re
from collections import Counter
from pathlib import Path

import arithmetic_v9 as v9
from v16_product_gap import PRODUCT_SUB, TARGET
from v20_product_curriculum import first_product_ok

ROOT = Path("results/v56_anchor_kl_only")
NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))"
SUBTRACTION = re.compile(
    rf"(?:[A-Za-z][A-Za-z ]*:\s*|\d+[.)]\s*)?{NUMBER}\s*[-−]\s*{NUMBER}\s*=\s*{NUMBER}"
)


def predictions(path, labels):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    texts = {record["id"]: record["completion"] for record in records}
    if len(records) != len(labels) or texts.keys() != labels.keys():
        raise ValueError(f"Expected one completion per validation question: {path}")
    answers = {rid: v9.parse_answer(text) for rid, text in texts.items()}
    return texts, answers


def suffix_issue(text, row):
    _, _, sub = map(int, PRODUCT_SUB.fullmatch(row["expression"]).groups())
    gold = int(row["answer"])
    product = gold + sub
    shown = []
    for line in text.splitlines():
        match = SUBTRACTION.fullmatch(line.strip())
        if match:
            left, right, result = (int(part.replace(",", "")) for part in match.groups())
            if (left, right) == (product, sub):
                shown.append(result)
    if gold in shown:
        return "correct_subtraction_bad_final", shown
    if shown:
        return "wrong_subtraction", shown
    return "no_matching_subtraction", shown


def analyze(texts, answers, labels):
    hits = {rid for rid, row in labels.items() if answers[rid] == int(row["answer"])}
    count = Counter()
    suffix_errors = []
    for rid, row in labels.items():
        if not PRODUCT_SUB.fullmatch(row["expression"]):
            continue
        first = first_product_ok(texts[rid], row)
        count["first_product_correct"] += first is True
        count["final_correct"] += rid in hits
        if rid in hits:
            continue
        count["final_errors"] += 1
        if first is not True:
            key = "wrong_first_product" if first is False else "unreadable_first_product"
            count[key] += 1
            continue
        kind, shown = suffix_issue(texts[rid], row)
        count[kind] += 1
        suffix_errors.append(dict(
            id=rid, expression=row["expression"], expected=int(row["answer"]),
            final=answers[rid], invalid=answers[rid] == v9.INVALID,
            issue=kind, subtraction_results=shown, completion=texts[rid],
        ))
    return hits, dict(correct=len(hits), mul_sub=dict(count), suffix_errors=suffix_errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=ROOT / "source_validation.jsonl")
    parser.add_argument("--candidate", type=Path,
                        default=ROOT / "coverage/checkpoint-140/validation.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "trace_diff.json")
    args = parser.parse_args()

    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    base_text, base_answers = predictions(args.base, labels)
    trial_text, trial_answers = predictions(args.candidate, labels)
    base_hits, base = analyze(base_text, base_answers, labels)
    trial_hits, trial = analyze(trial_text, trial_answers, labels)

    def details(ids):
        return [
            dict(id=rid, **{key: row[key] for key in ("expression", "difficulty", "answer")},
                 add_mul=bool(TARGET.fullmatch(row["expression"])),
                 base_final=base_answers[rid], candidate_final=trial_answers[rid],
                 base_completion=base_text[rid], candidate_completion=trial_text[rid])
            for rid, row in labels.items() if rid in ids
        ]

    v9.write_json(args.output, dict(
        base=base, candidate=trial,
        gained=details(trial_hits - base_hits), lost=details(base_hits - trial_hits),
    ))
    print(f"{base['correct']} -> {trial['correct']} correct")
    print(args.output)


if __name__ == "__main__":
    main()
