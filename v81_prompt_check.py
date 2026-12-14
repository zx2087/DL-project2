"""Compare two fixed multiplication prompts using one greedy completion per row."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

from peft import PeftModel

import arithmetic_v9 as v9
from v40_precision_check import SOURCE, precision_mode
from v79_long_grpo import accuracy, read, write


ORIGINAL_RENDER = v9.render_prompt
ORIGINAL_LINE = "For a two-digit product, split one factor into tens and ones and add the partial products."
INSTRUCTIONS = {
    "original": ORIGINAL_LINE,
    "column": (
        "For two two-digit factors, use long multiplication with carry. "
        "Write the row for the units digit, then the row for the tens digit shifted one place left. "
        "Add the two rows before continuing."
    ),
    "cross_products": (
        "For two two-digit factors, use the tens and ones digits of both factors. "
        "Compute hundreds from tens times tens, tens from the two cross products, and units from "
        "ones times ones. Combine the place values with carries before continuing."
    ),
}


def render_variant(variant):
    if variant == "original":
        return ORIGINAL_RENDER
    instruction = INSTRUCTIONS[variant]

    def render(tokenizer, expression):
        prompt = ORIGINAL_RENDER(tokenizer, expression)
        if prompt.count(ORIGINAL_LINE) != 1:
            raise ValueError("Use the V9 prompt version from the V37 submission.")
        return prompt.replace(ORIGINAL_LINE, instruction, 1)

    return render


def evaluate(adapter, output, digest):
    output.mkdir(parents=True, exist_ok=False)
    model, tok, _ = v9.load_base()
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    labels = {r["id"]: r for r in v9.rows(v9.ROOT / "validation.csv")}
    destination = output / "comparison.json"
    runs = []
    report = dict(adapter=str(adapter), adapter_sha256=digest, instructions=INSTRUCTIONS,
                  one_greedy_completion=True, max_new_tokens=128, runs=runs, complete=False)
    baseline = set()
    for variant in INSTRUCTIONS:
        with patch.object(v9, "render_prompt", render_variant(variant)):
            metrics, hits = accuracy(model, tok, labels, output / f"{variant}.jsonl")
        if variant == "original":
            baseline = hits
        gained, lost = hits - baseline, baseline - hits
        runs.append(dict(variant=variant, total=len(labels), correct=len(hits), **metrics,
                         gained=len(gained), lost=len(lost), gained_ids=sorted(gained), lost_ids=sorted(lost)))
        report["best"] = max(runs, key=lambda run: run["correct"])
        write(destination, report)
        print(f"{variant}: {len(hits)}/{len(labels)}, hard {metrics['hard']:.2%}, "
              f"mul_sub {metrics['mul_sub']:.2%}, gained {len(gained)}, lost {len(lost)}", flush=True)
    report["complete"] = True
    write(destination, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("results/v81_prompt_check"))
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--variant", choices=list(INSTRUCTIONS))
    args = parser.parse_args()
    if (args.submission is not None) != (args.variant is not None):
        parser.error("Choose a fixed --variant when generating a --submission.")
    weights = args.adapter / "adapter_model.safetensors"
    config = args.adapter / "v2_config.json"
    if not weights.is_file() or not config.is_file():
        parser.error(f"Missing adapter weights or metadata in {args.adapter}.")
    meta = read(config)
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Use an official V9-prompt GRPO checkpoint.")
    with precision_mode("native"):
        if args.submission is None:
            if args.output.exists():
                parser.error(f"Output already exists at {args.output}. Choose a new --output.")
            evaluate(args.adapter, args.output, hashlib.sha256(weights.read_bytes()).hexdigest())
            return
        if args.submission.exists():
            parser.error(f"Submission already exists at {args.submission}. Choose a new filename.")
        with patch.object(v9, "render_prompt", render_variant(args.variant)):
            v9.predict(argparse.Namespace(adapter=str(args.adapter), prompt="scratch", data="test.csv",
                                          output=str(args.submission), batch=4, limit_per_level=0))


if __name__ == "__main__":
    main()
