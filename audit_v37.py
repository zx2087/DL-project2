"""Record a native-BF16 validation run and replay of the archived V37 submission."""

import argparse
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from verify_release import CHECKPOINTS, ROOT, read_submission, sha256


NATIVE_VALIDATION = """\
import sys
from argparse import Namespace
import arithmetic_v9 as v9
from v40_precision_check import precision_mode

with precision_mode("native"):
    v9.predict(Namespace(
        adapter=sys.argv[1], prompt="scratch", data="validation.csv",
        output=sys.argv[2], batch=4, limit_per_level=0,
    ))
"""


def environment():
    import torch

    packages = {}
    for name in ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "safetensors"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
        "torch_cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "compute_capability": torch.cuda.get_device_capability() if cuda else None,
        "native_bf16": cuda and torch.cuda.get_device_capability()[0] >= 8
        and torch.cuda.is_bf16_supported(),
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_logged(log, title, args):
    message = f"\n## {title}\n"
    print(message, end="", flush=True)
    log.write(message)
    with subprocess.Popen(
        [sys.executable, "-u", *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--output", type=Path, default=Path(f"results/v37_bf16_audit_{stamp}"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    adapter = ROOT / CHECKPOINTS["v37"][0]
    status = {"status": "started", "validation": None, "replay_matches": None}
    log_path = output / "run.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            env = environment()
            write_json(output / "environment.json", env)
            if not env["native_bf16"]:
                raise RuntimeError("Run this audit on the original or a compatible native-BF16 CUDA GPU.")

            status["official_input_sha256"] = {
                name: sha256(ROOT / name) for name in ("validation.csv", "test.csv")
            }
            if run_logged(log, "Check archived CSV and selected V37 adapter",
                          ["verify_release.py", "--checkpoint", "v37"]):
                raise RuntimeError("The archived CSV or checkpoint failed verification.")
            status["adapter_sha256"] = CHECKPOINTS["v37"][1]
            status["inference_script_sha256"] = sha256(ROOT / "v40_precision_check.py")

            from safetensors import safe_open

            with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
                count = sum(math.prod(tensors.get_slice(name).get_shape()) for name in tensors.keys())
            status["adapter_parameters"] = count
            if count != 964_608:
                raise ValueError(f"Expected 964,608 V37 adapter parameters, found {count:,}.")
            print(f"V37 adapter parameters: {count:,}", flush=True)
            log.write(f"V37 adapter parameters: {count:,}\n")

            validation = output / "validation.csv"
            if run_logged(log, "Run native-BF16 validation",
                          ["-c", NATIVE_VALIDATION, str(adapter), str(validation)]):
                raise RuntimeError("Validation did not finish. See run.log.")
            status["validation"] = json.loads(validation.with_suffix(".metrics.json").read_text())
            expected = {"all": 0.94, "easy": 1.0, "medium": 1.0, "hard": 0.82}
            status["validation_matches_archived_metrics"] = status["validation"] == expected

            replay = output / "replay_v37.csv"
            if run_logged(log, "Generate the test replay with the original entry point",
                          ["v40_precision_check.py", "--precision", "native", "--adapter", str(adapter),
                           "--submission", str(replay)]):
                raise RuntimeError("Test inference did not finish. See run.log.")
            status["replay_rows"] = len(read_submission(replay))
            result = run_logged(log, "Compare the replay with the archived submission",
                                ["verify_release.py", "--replay", str(replay)])
            status["replay_matches"] = result == 0
            status["status"] = (
                "passed" if status["replay_matches"] and status["validation_matches_archived_metrics"]
                else "difference"
            )
    except Exception as exc:
        status.update(status="failed", reason=str(exc))
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\nAudit stopped: {exc}\n")
        print(f"Audit stopped: {exc}", file=sys.stderr)
    finally:
        write_json(output / "audit.json", status)
        print(f"Audit evidence written to {output}")
    return 0 if status["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
