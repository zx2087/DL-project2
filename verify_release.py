"""Verify archived submission and the weights expected by the replay commands."""

import argparse
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SUBMISSION = ROOT / "submission_v37_native.csv"
SUBMISSION_SHA = "f5d2fab41877cf69bf5e2335a868dc0bc87675a05e6b80bad5d76605873a23b0"
CHECKPOINTS = {
    "v37": (
        "results/v37_rollout_reuse120/reuse/checkpoint-80",
        "2fcc089de5a001c26bd70885721714cf79b5960b6f99c4a9f9a814fa2bb2c3ad",
    ),
    "v25": (
        "results/v25_coverage300/coverage/checkpoint-200",
        "692ae2cd33219a654cdfecdae167570455e65c9072ca2fcd5f237088b6025f0b",
    ),
    "v20": (
        "results/v20_product_curriculum40/screened/checkpoint-20",
        "696ef26fdee3a837e5120599896ef38bc88e75ca3b9f8ccc6ee7671efc2c994c",
    ),
    "v15": (
        "results/v15_mixed120/adapter",
        "af911169e39963d5a80631ba26d7c21111e13c6f339d2c1cd24ff3e1b8831468",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_submission(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["id", "answer"]:
            raise ValueError(f"{path}: expected the columns id,answer")
        return [(row["id"], int(row["answer"])) for row in rows]


def checkpoint_errors(name):
    directory, expected = CHECKPOINTS[name]
    files = ("adapter_model.safetensors", "adapter_config.json", "v2_config.json")
    missing = [file for file in files if not (ROOT / directory / file).is_file()]
    if missing:
        return [f"{directory}: missing {', '.join(missing)}"]
    actual = sha256(ROOT / directory / files[0])
    if actual != expected:
        return [f"{directory}: adapter SHA-256 {actual} differs from {expected}"]
    print(f"{name.upper()} adapter matches the recorded SHA-256.")
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", choices=CHECKPOINTS, default=[])
    parser.add_argument("--replay", type=Path, help="Compare a regenerated CSV by row.")
    args = parser.parse_args()
    errors = []
    rows = read_submission(SUBMISSION)
    if sha256(SUBMISSION) != SUBMISSION_SHA:
        errors.append("The archived submission bytes differ from the preserved original.")
    if len(rows) != 600 or len({row[0] for row in rows}) != 600:
        errors.append("The archived submission should contain 600 unique question IDs.")
    test = ROOT / "test.csv"
    if test.exists():
        with test.open(encoding="utf-8-sig", newline="") as stream:
            official_ids = [row["id"] for row in csv.DictReader(stream)]
        if [row[0] for row in rows] != official_ids:
            errors.append("The submission IDs differ from the official test file order.")
    for checkpoint in args.checkpoint:
        errors.extend(checkpoint_errors(checkpoint))
    if args.replay:
        replay = read_submission(args.replay)
        if rows == replay:
            print("Replay matches the archived id,answer rows.")
        else:
            differences = sum(left != right for left, right in zip(rows, replay))
            differences += abs(len(rows) - len(replay))
            errors.append(f"Replay has {differences} differing or missing rows in file order.")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Archived CSV checks passed.")


if __name__ == "__main__":
    main()
