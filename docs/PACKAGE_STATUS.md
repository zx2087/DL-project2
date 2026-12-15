# Package status

## Adapter files

The adapter weights at these checkpoints matched their recorded SHA-256 hashes.

- **V37 step 80** · `results/v37_rollout_reuse120/reuse/checkpoint-80/`
- **V25 step 200** · `results/v25_coverage300/coverage/checkpoint-200/`
- **V20 step 20** · `results/v20_product_curriculum40/screened/checkpoint-20/`
- **V15 step 120** · `results/v15_mixed120/adapter/`

The recovered V15 adapter contains 964,608 LoRA parameters and matches the
initialization path recorded by V20. Its tensor digest and archived validation
score of 280/300 were checked against the recovered files. The audit of the V37
submission is recorded below.

## V37 inference replay

The native-BF16 audit passed on December 14, 2026. The V37 step-80 LoRA
adapter contains 964,608 parameters, below the 1,000,000-parameter limit.

The replay reproduced the archived validation accuracy of **94.00%**
overall, with **100.00%** on easy, **100.00%** on medium, and **82.00%**
on hard questions.

All **600 test predictions** matched the [archived V37 submission](../submission_v37_native.csv)
row for row by `id` and `answer`. The replay reproduced the same single
invalid answer, recorded as `-999999`. The archived CSV also passed its
SHA-256 check and matched the official test file's ID order.

See the [audit results](../evidence/v37_bf16_replay/audit.json) and
[runtime environment](../evidence/v37_bf16_replay/environment.json).
A second [audit from a clean checkout](../evidence/v37_clean_checkout/audit.json)
reproduced the same validation metrics and all 600 test predictions. Its
inference-script SHA-256 matches the GitHub script converted to Windows CRLF
line endings. The repository now preserves LF for that script across
checkouts. The supplied copy of the selected Kaggle submission also matched
the archived CSV byte for byte.

To repeat the audit, follow the [README instructions](../README.md#reproduce-the-v37-submission).

## Reproduction files

Obtain the official CSV datasets using the course download instructions.
The [reproduction guide](REPRODUCE.md) records the available checkpoints
and the gaps in the early-stage training records. The original V78 plan is
included. The [project report](../report/Project_2_Report.pdf) contains the
public GitHub URL and the coding-tool disclosure.
