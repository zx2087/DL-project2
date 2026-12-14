# Deep Learning Project 2

Captain American · Yunfei Quan, Yulong Wang, and Ze Xu

We fine-tuned Qwen2.5-0.5B-Instruct on the official integer arithmetic training set. Our selected V37 checkpoint uses a mixed-rank LoRA adapter with 964,608 trainable parameters. It scored 282/300 (94.00%) on validation, with 100/100 easy, 100/100 medium, and 82/100 hard questions. The archived Kaggle file is [submission_v37_native.csv](submission_v37_native.csv), which scored 0.92777 on the public leaderboard.

## Setup

Use a BF16-capable NVIDIA GPU with a CUDA-enabled PyTorch installation. The reported V37 run used an RTX 5070 Laptop GPU. Install the pinned Python dependencies after configuring PyTorch.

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

## Training and evidence

- [Reproduction guide](docs/REPRODUCE.md) gives the V25-to-V37 continuation and the earlier training stages.
- [Archived-results notebook](notebooks/reproduce_results.ipynb) reads the saved run records and plots the training reward. The GPU replay commands are separate.
- [Project report](report/Project_2_Report.pdf) describes the adapter, reward, screening, comparisons, and remaining errors.

We used OpenAI ChatGPT for coding assistance, review of experiment logs, and editing the report. The course handout and technical references are cited in the report.
