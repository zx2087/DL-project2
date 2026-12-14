import argparse
import gc
import hashlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import arithmetic_v9 as v9
from experiment import MODEL
from v20_product_curriculum import measure
from v35_exact_only import read_json

SOURCE = Path("results/v37_rollout_reuse120/reuse/checkpoint-80")
DEVICE = "cuda"


def load_dtype(dtype):
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, attn_implementation="sdpa",
    ).to(DEVICE)
    return model, tok, dtype == torch.bfloat16


@contextmanager
def precision_mode(name):
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest" if name == "fp32" else "high")
        if name == "native":
            yield
        else:
            dtype = {"fp32": torch.float32, "fp16": torch.float16}[name]
            with patch.object(v9, "load_base", lambda: load_dtype(dtype)):
                yield
    finally:
        torch.set_float32_matmul_precision(old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("results/v40_precision_check"))
    parser.add_argument("--precision", choices=("native", "fp32", "fp16"), default="native")
    parser.add_argument("--submission", type=Path)
    args = parser.parse_args()

    meta = read_json(args.adapter / "v2_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt") != "scratch" or meta.get("prompt_version") != v9.PROMPT_VERSION):
        parser.error("Select an official V9-prompt GRPO adapter.")

    if args.submission is not None:
        with precision_mode(args.precision):
            v9.predict(argparse.Namespace(
                adapter=str(args.adapter), prompt="scratch", data="test.csv",
                output=str(args.submission), batch=4, limit_per_level=0,
            ))
        return

    native_dtype = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    modes = ("native", "fp32", "fp16") if native_dtype == "bf16" else ("native", "fp32")
    digest = hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    labels = {row["id"]: row for row in v9.rows(v9.ROOT / "validation.csv")}
    report = dict(adapter_sha256=digest, native_dtype=native_dtype, runs=[])
    target = args.output / "comparison.json"
    baseline_hits, baseline_first = set(), set()
    for mode in modes:
        with precision_mode(mode):
            run, hits, first = measure(
                args.adapter, args.output / f"{mode}.csv", labels, mode, meta["step"],
            )
        if mode == "native":
            baseline_hits, baseline_first = hits, first
            report["baseline_matches_v37"] = (run["correct"], run["mul_sub"], run["invalid"]) == (282, .64, 1)
        run.update(base_dtype=native_dtype if mode == "native" else mode,
                   matmul_precision="highest" if mode == "fp32" else "high",
                   gained=len(hits - baseline_hits), lost=len(baseline_hits - hits),
                   first_gained=len(first - baseline_first), first_lost=len(baseline_first - first))
        report["runs"].append(run)
        report["best"] = max(report["runs"], key=lambda row: row["correct"])
        v9.write_json(target, report)
        print(mode, run, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print(target, flush=True)


if __name__ == "__main__":
    main()
