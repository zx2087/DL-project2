# Deep Learning Project 2

Captain American · Yunfei Quan, Yulong Wang, and Ze Xu

We fine-tuned Qwen2.5-0.5B-Instruct on the official integer arithmetic training set. Our selected V37 checkpoint uses a mixed-rank LoRA adapter with 964,608 trainable parameters. It scored 282/300 (94.00%) on validation, with 100/100 easy, 100/100 medium, and 82/100 hard questions. The archived Kaggle file is [submission_v37_native.csv](submission_v37_native.csv), which scored 0.92777 on the public leaderboard.

## Reproduce the V37 submission

Clone the repository. The selected V37 step-80 adapter and the archived
submission CSV are included.

```bash
git clone https://github.com/zx2087/DL-project2.git
cd DL-project2
```

Use Python 3.11 and an NVIDIA GPU with native BF16 support. The
[verified environment](evidence/v37_bf16_replay/environment.json) used
Python 3.11.18, PyTorch 2.7.1+cu128, and an RTX 5070 Laptop GPU. To install
the audited PyTorch build and Python dependencies on a compatible system:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt safetensors==0.8.0
```

Copy the original `validation.csv` and `test.csv` from the official course
starter data into the checkout root. The first model load downloads
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
from Hugging Face when it is absent from the local model cache.

From the checkout root, verify the checkpoint and run the audit:

```bash
python verify_release.py --checkpoint v37
python audit_v37.py
```

The audit reruns validation and generates a test CSV using the original
inference script. It saves `audit.json`, `environment.json`, `run.log`, and
the generated outputs under a timestamped `results/v37_bf16_audit_*` folder.
A successful run reports `"status": "passed"`, **94.00%** validation
accuracy, and a match for all **600** archived test predictions. See the
[clean-checkout audit](evidence/v37_clean_checkout/audit.json) and
[package status](docs/PACKAGE_STATUS.md).

For a test-only replay, run the original inference entry point and compare
its output with the archive:

```bash
python v40_precision_check.py --precision native --submission replay_v37.csv
python verify_release.py --replay replay_v37.csv
```

The original inference path uses a fixed prompt, one greedy completion per
question, a 128-token cap, and batches of four. To compare a local copy of
the selected Kaggle submission, run
`python verify_release.py --replay kaggle_selected.csv`.

## Training and evidence

Copy the official `train.csv` to the checkout root for training.

- [Reproduction guide](docs/REPRODUCE.md) gives the V25-to-V37 continuation and the earlier training stages.
- [Archived-results notebook](notebooks/reproduce_results.ipynb) reads the saved run records and plots the training reward.
- [GPU audit notebook](notebooks/run_bf16_audit.ipynb) runs the live validation and inference audit on a BF16 GPU.
- [Project report](report/Project_2_Report.pdf) describes the adapter, reward, screening, comparisons, and remaining errors.

We used OpenAI ChatGPT for coding assistance, review of experiment logs, and editing the report. The course handout and technical references are cited in the report.
