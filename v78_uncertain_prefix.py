import random
from pathlib import Path
from unittest.mock import patch

import torch

import v71_suffix_credit as v71
from v23_sampling_probe import generate
from v38_digit_branch import aligned_digit, product_digits
from v56_anchor_kl_only import AnchorKLOnlyTrainer


NAME = "v78_uncertain_prefix"
SEED, PROBE_ROWS, SAMPLES = 7801, 32, 4
run, original_write = v71.run, v71.write


def uncertain_prefix(tok, ids, scores, row):
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    text = tok.decode(ids, **options)
    gold = int(row["answer"])
    if run.v9.parse_answer(text) in (run.v9.INVALID, gold):
        return None
    a, b, _ = map(int, run.PRODUCT_SUB.fullmatch(row["expression"]).groups())
    product = product_digits(text, a, b)
    if product is None:
        return None
    positions = [aligned_digit(tok, ids, text, offset) for offset in product[1]]
    positions = [i for i in positions if i is not None and i < len(scores)]
    if not positions:
        return None
    index = min(positions, key=lambda i: scores[i].float().softmax(dim=-1)[ids[i]].item())
    return tok.decode(ids[:index], **options)


def screen(model, tok, rows):
    render = run.v9.render_prompt
    prefixes = {}
    with torch.inference_mode():
        for offset in range(0, len(rows), 2):
            batch = rows[offset:offset + 2]
            inputs = tok([render(tok, row["expression"]) for row in batch], padding=True,
                         add_special_tokens=False, return_tensors="pt").to(model.device)
            out = model.generate(**inputs, do_sample=False, num_return_sequences=1, max_new_tokens=128,
                                 temperature=None, top_p=None, top_k=None, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id, use_cache=True)
            for i, row in enumerate(batch):
                ids = out.sequences[i, inputs["input_ids"].shape[1]:].tolist()
                prefix = uncertain_prefix(tok, ids, [step[i] for step in out.scores], row)
                if prefix:
                    prefixes[row["expression"]] = prefix
            del out

    eligible = [row for row in rows if row["expression"] in prefixes]
    devices = [model.device.index] if model.device.type == "cuda" else []

    def count_hits(prefixes_to_use):
        def render_probe(tok, expression):
            return render(tok, expression) + prefixes_to_use.get(expression, "")

        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(SEED)
            with patch.object(run.v9, "render_prompt", render_probe):
                return {row["expression"]: sum(ended and run.v9.parse_answer(text) == int(row["answer"])
                                               for text, ended in outputs)
                        for row, outputs in generate(model, tok, eligible, SAMPLES, 0.8)}

    plain, assisted = count_hits({}), count_hits(prefixes)
    selected = {expr: prefixes[expr] for expr, correct in assisted.items()
                if plain[expr] == 0 and 0 < correct < SAMPLES}
    return selected, len(prefixes)


class UncertainPrefixTrainer(AnchorKLOnlyTrainer):
    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        if not hasattr(self, "training_prefixes"):
            pool = [row for row in self.train_dataset if run.PRODUCT_SUB.fullmatch(row["expression"])]
            rows = random.Random(SEED).sample(pool, min(PROBE_ROWS, len(pool)))
            self.training_prefixes, examined = screen(
                self.accelerator.unwrap_model(self.anchor_model), self.processing_class, rows,
            )
            self.audit.update(prefix_probe_rows=examined, prefix_probe_rescued=len(self.training_prefixes),
                              assisted_groups=0)
            run.v9.write_json(Path(self.args.output_dir) / "prefix_probe.json",
                              dict(checked=len(rows), eligible=examined, prefixes=self.training_prefixes))
            print(f"Training prefix probe rescued {len(self.training_prefixes)}/{examined} questions", flush=True)
        prefixes = self.training_prefixes
        self.audit["assisted_groups"] += sum(
            row["expression"] in prefixes for row in inputs[::self.num_generations]
        )
        inputs = [dict(row, prompt=row["prompt"] + prefixes[row["expression"]])
                  if row["expression"] in prefixes else row for row in inputs]
        return super()._generate_and_score_completions(inputs)


def tracked_json(path, obj):
    path = Path(path)
    if "credit_span" in obj:
        obj = dict(obj, credit_span="full_sampled_completion", credit_normalization="bnpo",
                   reward="official_exact_final_answer", rank_filter="none",
                   anchor_kl_normalization="all_completion_tokens",
                   training_prefix="uncertain_product_digit_prefix_from_original_model",
                   prefix_probe_seed=SEED, prefix_probe_rows=PROBE_ROWS, prefix_probe_samples=SAMPLES)
        return v71.v70.v68.write_json(path, obj)
    return original_write(path, obj)


def main():
    with patch.multiple(v71, NAME=NAME, SuffixCreditTrainer=UncertainPrefixTrainer, write=tracked_json):
        v71.main()


if __name__ == "__main__":
    main()
