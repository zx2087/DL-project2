# Reproduction guide

For the final V37 validation and submission replay, follow the
[README instructions](../README.md#reproduce-the-v37-submission). This guide
covers checkpoint verification and training.

## Checkpoint inventory

The V37, V25, and V20 digests are from the archived records or original integrity checks. The V15 digest was computed from the recovered adapter archive. Each adapter directory uses `adapter_model.safetensors`, `adapter_config.json`, and `v2_config.json`.

| Stage | Path relative to the repository | Expected weight SHA-256 |
|:---|:---|:---|
| Selected submission | `results/v37_rollout_reuse120/reuse/checkpoint-80/` | `2fcc089de5a001c26bd70885721714cf79b5960b6f99c4a9f9a814fa2bb2c3ad` |
| V37 initialization | `results/v25_coverage300/coverage/checkpoint-200/` | `692ae2cd33219a654cdfecdae167570455e65c9072ca2fcd5f237088b6025f0b` |
| V25 initialization | `results/v20_product_curriculum40/screened/checkpoint-20/` | `696ef26fdee3a837e5120599896ef38bc88e75ca3b9f8ccc6ee7671efc2c994c` |
| V20 initialization | `results/v15_mixed120/adapter/` | `af911169e39963d5a80631ba26d7c21111e13c6f339d2c1cd24ff3e1b8831468` |

Run `python verify_release.py --checkpoint v37 --checkpoint v25 --checkpoint v20 --checkpoint v15` to check the supplied files.

The V37 step-40 and step-120 adapters support checking the intermediate validation results. Their archived predictions were checked with the official validation labels. `results/v37_rollout_reuse120/archived_milestones.json` lists the observed weight digests and validation counts. Step 80 is the selected submission checkpoint.

## Continue from V25 step 200

The saved V36 probe and V37 plan specify the original initialization and the 120 training IDs. V37 used seed 42, eight completions per group, two optimizer updates per rollout batch, an initial learning rate of 3e-6, and 120 optimizer updates. The selected inference checkpoint was step 80. The V36 plan in this package is reconstructed from the archived V37 matched-run plan, the saved V36 probe, and the original training rows. The V36 comparison log is the original run record.

```bash
python verify_release.py --checkpoint v25
python v36_screened_rows.py --probe-only
python v37_rollout_reuse.py --output results/v37_replay
```

The original output folder is kept for archived artifacts. The replay writes a separate directory so the checkpoint and run logs can be compared against the archived record.

The comparable one-update branch is `v36_screened_rows.py`. To rerun it in a fresh output directory, copy `results/v36_screened_rows60/probe.json` into that directory and pass it via `--output`; the script reads `probe.json` from its output directory.

## Earlier stages

The supplied baseline uses `experiment.py` and the official reward. The archived baseline configuration is `results/baseline/stats.json`. Frozen-base and V7 SFT validation values are under `results/base/` and `results/v7_sft5/`.

The archived V7 command can be reconstructed from `results/v7_sft5/stats.json`.

```bash
python arithmetic_v7.py sft --output results/v7_sft5_replay --layout mixed --seed 42 --lr 0.0003 --epochs 5 --batch 8 --accum 2
```

The earlier training sequence used the V7 SFT warm start, V9 format GRPO, V10 focus, V11 finish, V12 multiplication/subtraction, V13 product reward, V15 mixed training, V20 screening, and V25 coverage. The checkout contains the source scripts and the saved V7, V15, V20, V25, and V37 adapters. The selected V9–V13 weights and their original launch records are still missing from this archive.

| Stage | Entry point | Input checkpoint expected by the code |
|:---|:---|:---|
| V9 | `arithmetic_v9.py grpo` | V7 SFT warm-start adapter |
| V10 | `v10_focus.py` | `results/v9_format100/adapter` |
| V11 | `v11_finish.py` | Selected V10 adapter |
| V12 | `v12_mul_sub.py` | Selected V11 adapter |
| V13 | `v13_product.py` | Selected V12 adapter |
| V15 | `v15_mixed.py` | `results/v13_product60/adapter` |
| V20 | `v20_product_curriculum.py` | `results/v15_mixed120/adapter` |

V11 through V15 accept an explicit `--init` path. Their fallback searches
require matching archived validation traces and metadata.

### V15 training settings

The recovered [V15 adapter metadata](../results/v15_mixed120/adapter/v2_config.json)
records the step-60 V13 adapter as initialization. The
[training statistics](../results/v15_mixed120/stats.json), saved trainer
arguments, [probe](../results/v15_mixed120/probe.json), and
[training history](../results/v15_mixed120/history.json) describe the run.
It used 120 optimizer steps, a checkpoint interval of 30, group size 8,
learning rate 5e-6, and seed 42. The archived V15 validation output scored
280/300 according to the official labels and the
[comparison log](../results/v15_mixed120/comparison.json).

Once the original V13 adapter is available, the recovered settings can
be run with the following command in a fresh output directory.

```bash
python v15_mixed.py --init results/v13_product60/adapter --output results/v15_replay --steps 120 --every 30 --group 8 --lr 5e-6 --seed 42
```

### Continue from V15 step 120

The included V15 adapter is at the initialization path recorded by V20.
With the official training and validation CSVs in the checkout root and a
compatible GPU, run:

```bash
python verify_release.py --checkpoint v15
python v20_product_curriculum.py --init results/v15_mixed120/adapter --output results/v20_replay
```

To continue directly from the **included V20 checkpoint**, use these commands.

```bash
python verify_release.py --checkpoint v20
python v25_coverage.py --output results/v25_replay
```

V25 uses the archived V20 step-20 adapter at its recorded default path. Later commands enforce the recorded checkpoint digest. Compare replay outputs against that digest before using them as drop-in initialization.

## Other reported experiments

The report's precision experiment uses `v40_precision_check.py`. Prompt alternatives use `v81_prompt_check.py`. The sampling diagnostic and paired trace comparison use `v63_validation_probe.py` and `v57_trace_diff.py`. Aggregate diagnostic counts are under `evidence/`.

The longer training run uses `v79_long_grpo.py` and the saved V78 training plan. The later comparison scripts are `v80_repair_grpo.py`, `v82_anchor_projection.py`, `v83_greedy_failure_grpo.py`, and `v84_product_fork_credit.py`. Their archived comparison logs are under `results/`. The report distinguishes these validation experiments from the V37 inference procedure used for the submitted CSV.
