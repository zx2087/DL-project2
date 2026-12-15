"""Deterministic V21 prediction. Decoding never solves expressions or reranks answers."""

import argparse
import csv
import json
from pathlib import Path

from reward import INVALID, parse_answer
from v21_core import (LEVELS, V20_SHA, generate, load_model, read_json, read_rows,
                      verify_adapter, write_json)
from v21_reward import assess, family, parse_line, paths


def metrics(rows, records):
    """Grade the complete validation set using the original final-answer contract."""
    by_id = {r["id"]: r for r in records}
    if len(rows) != len(records) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Validation IDs are missing, duplicated or unexpected.")
    hits = set()
    direct_hits = 0
    groups = {k: [] for k in ("all", *LEVELS, "mul_sub", "add_mul", "other")}
    invalid = truncated = linked = target_count = 0
    for row in rows:
        record = by_id[row["id"]]
        answer = parse_answer(record["completion"])
        correct = answer != INVALID and answer == int(row["answer"])
        invalid += answer == INVALID
        truncated += not record["ended"]
        if correct:
            hits.add(row["id"])
        kind = family(row["expression"])
        for group in ("all", row["difficulty"], kind):
            groups[group].append(correct)
        if kind != "other":
            target_count += 1
            linked += assess(record["completion"], row["expression"], row["answer"]).stage == "linked"
            if kind == "mul_sub":
                first = next((s for s in record["completion"].splitlines() if s.strip()), "")
                expected = paths(row["expression"], int(row["answer"]))[0][0][0]
                direct_hits += parse_line(first) == expected
    scores = {k: sum(v) / len(v) if v else None for k, v in groups.items()}
    return dict(**scores, correct=len(hits), total=len(rows), invalid=invalid,
                truncated=truncated, linked_correct=linked, targeted=target_count,
                mul_sub_first_correct=direct_hits,
                counts={k: len(v) for k, v in groups.items()}), hits


def predict(adapter, rows, destination, batch_size, seed, validation):
    if destination.suffix.lower() != ".csv":
        raise ValueError("Choose a .csv prediction file.")
    trace = destination.with_suffix(".jsonl")
    scores = destination.with_suffix(".metrics.json")
    for path in (destination, trace, scores):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    model, tok, _, _ = load_model(adapter, seed)
    records = []
    for row, group in generate(model, tok, rows, batch_size):
        text, ended = group[0]
        records.append(dict(id=row["id"], answer=parse_answer(text), completion=text, ended=ended))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("id", "answer"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with trace.open("x", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    if validation:
        result, hits = metrics(rows, records)
        write_json(scores, result)
        return result, hits
    return None, None


def rank(run):
    # Stable max retains the starting adapter if all three metrics tie.
    return run["correct"], -run["invalid"], -run["truncated"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Training directory containing best/.")
    source.add_argument("--adapter", type=Path, help="Explicit V9-compatible GRPO adapter.")
    parser.add_argument("--verify-v20", action="store_true", help="Require the original V20 hash.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--data", choices=("validation.csv", "test.csv"), default="validation.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive.")
    adapter = args.adapter
    expected = None
    if args.run:
        adapter = args.run / "best"
        expected = read_json(args.run / "comparison.json")["best"]["sha256"]
    meta, digest = verify_adapter(adapter, expected)
    if args.verify_v20 and digest != V20_SHA:
        parser.error("The adapter does not match the published V20 weight checksum.")
    split = Path(args.data).stem
    rows = read_rows(args.data_dir, split)
    result, _ = predict(adapter, rows, args.output, args.batch, meta.get("seed", 42),
                        validation=split == "validation")
    print(f"Saved {len(rows)} predictions to {args.output}")
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
