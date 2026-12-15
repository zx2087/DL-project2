"""Run deterministic V20 prediction after verifying the selected adapter weight checksum."""

import argparse
import hashlib
from pathlib import Path

import arithmetic_v9 as v9

DEFAULT_ADAPTER = Path("results/v20_product_curriculum40/screened/checkpoint-20")
EXPECTED_SHA256 = "696ef26fdee3a837e5120599896ef38bc88e75ca3b9f8ccc6ee7671efc2c994c"


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--data", choices=("validation.csv", "test.csv"), default="validation.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    weights = args.adapter / "adapter_model.safetensors"
    if not weights.is_file():
        parser.error(f"Adapter weights not found: {weights}")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        parser.error(f"Expected the verified V20 adapter. Found SHA-256: {digest}")

    torch.set_float32_matmul_precision("high")
    v9.predict(argparse.Namespace(
        adapter=str(args.adapter), prompt="scratch", data=args.data,
        output=str(args.output), batch=4, limit_per_level=0,
    ))


if __name__ == "__main__":
    main()
