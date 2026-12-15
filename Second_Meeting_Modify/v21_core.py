"""Shared data, model and adapter contracts for the Second Meeting experiments."""

import csv
import hashlib
import json
from pathlib import Path

from reward import INVALID

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000
PROMPT_VERSION = "v9_scaled_scratch_1"
TRAIN_SHA = "80a6221d6aaf2a0bd342be18a59be27fa2eeb157b124aff22413c45286df10ee"
V20_SHA = "696ef26fdee3a837e5120599896ef38bc88e75ca3b9f8ccc6ee7671efc2c994c"
LEVELS = ("easy", "medium", "hard")
LIMIT = 128


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(root, split):
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    path = Path(root) / f"{split}.csv"
    if split == "train":
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != TRAIN_SHA:
            raise ValueError(f"{path} does not match the official training data.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty split or duplicate IDs in {path}")
    for row in rows:
        if not row["id"].strip() or not row["expression"].strip():
            raise ValueError(f"Missing ID or expression in {path}")
        if split == "test":
            # Never expose optional test labels to generation or scoring.
            row.pop("answer", None)
        elif row["difficulty"] not in LEVELS or int(row["answer"]) == INVALID:
            raise ValueError(f"Invalid difficulty or reserved answer in row {row['id']}")
    return rows


def render_prompt(tok, expression):
    user = (
        f"Calculate {expression}. Start with the first operation and write one short numeric equation per line. "
        "For a two-digit product, split one factor into tens and ones and add the partial products. "
        "Use parentheses first, then multiplication, then addition or subtraction. "
        "Use no prose or LaTeX. End with one separate line FINAL: followed by the integer."
    )
    messages = [{'role': 'user', 'content': user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "First equation: "


def verify_adapter(folder, expected=None):
    folder = Path(folder)
    meta = read_json(folder / "v2_config.json")
    cfg = read_json(folder / "adapter_config.json")
    if (meta.get("official_only") is not True or meta.get("mode") != "grpo"
            or meta.get("prompt_version") != PROMPT_VERSION or meta.get("prompt") != "scratch"
            or meta.get("max_new_tokens", LIMIT) != LIMIT or cfg.get("peft_type") != "LORA"
            or cfg.get("base_model_name_or_path") != MODEL):
        raise ValueError(f"Incompatible GRPO adapter or prompt in {folder}")
    digest = hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Adapter SHA-256 mismatch in {folder}")
    return meta, digest


def load_model(adapter, seed, trainable=False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU for model training and generation.")
    torch.set_float32_matmul_precision("high")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        attn_implementation="sdpa",
    ).to("cuda")
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    elif trainable:
        mlp = ["gate_proj", "up_proj", "down_proj"]
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=1, lora_alpha=2, bias="none", lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"] + mlp,
            rank_pattern={k: 2 for k in mlp}, alpha_pattern={k: 4 for k in mlp},
        ))
    count = 0
    if trainable:
        for name, param in model.named_parameters():
            if param.requires_grad:
                if "lora_" not in name:
                    raise ValueError(f"Unexpected trainable parameter: {name}")
                param.data = param.data.float()
                count += param.numel()
        if not 0 < count <= CAP:
            raise ValueError(f"LoRA parameter cap violated: {count}")
    else:
        model.eval()
    model.config.use_cache = True
    return model, tok, bf16, count


def generate(model, tok, rows, batch_size, samples=1):
    """Return one group per prompt. Only the training probe uses sampling."""
    import torch

    sample = samples > 1
    options = dict(do_sample=sample, num_return_sequences=samples, num_beams=1,
                   temperature=0.8 if sample else None, top_p=1.0 if sample else None,
                   top_k=0 if sample else None, repetition_penalty=1.0,
                   eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                   max_new_tokens=LIMIT, use_cache=True)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [render_prompt(tok, r["expression"]) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False,
                     return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, **options)
        tokens = ids[:, inputs["input_ids"].shape[1]:].tolist()
        texts = tok.batch_decode(tokens, skip_special_tokens=True)
        for j, row in enumerate(batch):
            indices = range(j * samples, (j + 1) * samples)
            yield row, [(texts[i], tok.eos_token_id in tokens[i]) for i in indices]


def release():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
