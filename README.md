# Deep Learning Project 2

Captain American · Yunfei Quan, Yulong Wang, and Ze Xu

We fine-tuned Qwen2.5-0.5B-Instruct on the official integer arithmetic training set. Our selected V37 checkpoint uses a mixed-rank LoRA adapter with 964,608 trainable parameters. It scored 282/300 (94.00%) on validation, with 100/100 easy, 100/100 medium, and 82/100 hard questions. The archived Kaggle file is [submission_v37_native.csv](submission_v37_native.csv), which scored 0.92777 on the public leaderboard.

The complete team project is maintained on `main`. This branch (`part-baseline`) contains the baseline training, reward design, arithmetic reasoning experiments, and product-focused curriculum learning scripts through V20. The training code uses LoRA adapters and explores supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO)

## Setup

Use a BF16-capable NVIDIA GPU with a CUDA-enabled PyTorch installation. The reported V37 run used an RTX 5070 Laptop GPU. Install the pinned Python dependencies after configuring PyTorch. The audit records the actual Python, PyTorch, CUDA build, and GPU used for each replay.

```bash
python -m pip install -r requirements.txt
```

Download the course starter data from Kaggle or Brightspace and copy the original `train.csv`, `validation.csv`, and `test.csv` to the checkout root. The training scripts check the official training file. Run commands from the checkout root.

## Reproduce the submission

Place the selected V37 step-80 adapter at `results/v37_rollout_reuse120/reuse/checkpoint-80/`. The folder needs `adapter_model.safetensors`, `adapter_config.json`, and `v2_config.json`.

```bash
python verify_release.py --checkpoint v37
python v40_precision_check.py --precision native --submission replay_v37.csv
python verify_release.py --replay replay_v37.csv
```

The inference entry point uses a fixed prompt, one greedy completion per row, a 128-token cap, and batches of four. The replay uses a separate output file. SHA-256 checks the adapter file against the recorded checkpoint. The final command compares the replay and archived predictions row by row.

## Record a native-BF16 audit

```bash
python audit_v37.py
```

This runs validation in native BF16, generates a fresh test CSV with the original inference entry point, and compares the 600 rows to the archive. Each run saves `environment.json`, `audit.json`, `validation.metrics.json` when validation completes, and `run.log` under a new `results/v37_bf16_audit_*` directory. A `passed` status requires both the archived validation metrics and test predictions to match. See [package status](docs/PACKAGE_STATUS.md) for the last verified state.

To check a copy of the selected Kaggle submission, save the file separately and run `python verify_release.py --replay kaggle_selected.csv`. This compares its `id,answer` rows with the archive.

## Training and evidence

- [Reproduction guide](docs/REPRODUCE.md) gives the V25-to-V37 continuation and the earlier training stages.
- [Archived-results notebook](notebooks/reproduce_results.ipynb) reads the saved run records and plots the training reward.
- [GPU audit notebook](notebooks/run_bf16_audit.ipynb) runs the live validation and inference audit on a BF16 GPU.
- [Project report](report/Project_2_Report.pdf) describes the adapter, reward, screening, comparisons, and remaining errors.

We used OpenAI ChatGPT for coding assistance, review of experiment logs, and editing the report. The course handout and technical references are cited in the report.
