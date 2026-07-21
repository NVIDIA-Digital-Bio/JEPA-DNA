# JEPA-DNA

JEPA-DNA implements a genomic foundation model that combines generative pretraining with a joint-embedding predictive objective, so the model learns both local nucleotide patterns and broader functional structure from DNA sequences. Benchmarking uses the **GFMBench-API** evaluation library (install separately; see [GFMBench-API clone and PYTHONPATH](#gfmbench-api-clone-and-pythonpath) below).

To reproduce the paper results, download the released JEPA-DNA checkpoints from the Hugging Face [NVIDIA JEPA-DNA collection](https://huggingface.co/collections/nvidia/jepa-dna) into `paper_examples/paper_checkpoints/` (see [Download the checkpoints](#download-the-checkpoints)), then run the benchmark with `--checkpoint_path`. Model-specific paper reproduction parameter files for pretraining live under `paper_examples/reproduce_params_files`; see [Reproduce paper runs (model-specific `params.json`)](#reproduce-paper-runs-model-specific-paramsjson).

## Quick Start

### Installation

1. Create a virtual environment (choose one option):

   **Option A: Using pip (venv)**

   ```bash
   python -m venv jepa_dna_env
   source jepa_dna_env/bin/activate
   ```

   **Option B: Using conda**

   ```bash
   conda create -n jepa_dna_env python=3.10
   conda activate jepa_dna_env
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. (Optional, GPU users) Check CUDA availability:

   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

4. (Optional, for DNABERT-2 with flash attention):

   ```bash
   pip install flash-attn --no-build-isolation
   ```

   The default `requirements.txt` targets workflows that use DNABERT-2 and related stacks. Other encoders may need extra packages—install those separately.

5. (Optional) If you use Hugging Face caches heavily, set cache locations, for example:

   ```bash
   export HF_HOME=/path/to/hf_home
   export HF_DATASETS_CACHE=/path/to/hf_datasets_cache
   ```

### GFMBench-API clone and PYTHONPATH

Benchmarks import both this repository and a local **GFMBench-API** checkout. Clone the evaluation library (not installed as a pip package from this README):

```bash
git clone https://github.com/NVIDIA/GFMBench-api.git
```

Repository: [https://github.com/NVIDIA/GFMBench-api](https://github.com/NVIDIA/GFMBench-api)

From the JEPA-DNA repository root, point `PYTHONPATH` at both repo roots:

```bash
cd /path/to/JEPA-DNA
export PYTHONPATH=/path/to/JEPA-DNA:/path/to/GFMBench-api
```

Then verify imports:

```bash
python -c "import jepa_dna; import gfmbench_api"
```

### Download the checkpoints

The released JEPA-DNA checkpoints are hosted in the Hugging Face [NVIDIA JEPA-DNA collection](https://huggingface.co/collections/nvidia/jepa-dna). Download them into the (empty) `paper_examples/paper_checkpoints/` directory using the `hf` CLI, which is installed by `requirements.txt` (`huggingface_hub`). Do **not** run `pip install -U huggingface_hub` — upgrading past `1.0` breaks the pinned `transformers`; if needed, install the pinned CLI extra with `pip install "huggingface_hub[cli]==0.36.2"`.

From the repository root:

```bash
# DNABERT-2
hf download nvidia/NV-JEPA-DNA-DNABERT2 \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-DNABERT2

# NTv3
hf download nvidia/NV-JEPA-DNA-NTv3 \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-NTv3

# HyenaDNA
hf download nvidia/NV-JEPA-DNA-HyenaDNA \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-HyenaDNA
```

This yields the following checkpoint files (passed later via `--checkpoint_path`):

| Model | Checkpoint path |
|-------|-----------------|
| DNABERT-2 | `paper_examples/paper_checkpoints/NV-JEPA-DNA-DNABERT2/jepa_dna_dnabert2_target.pt` |
| NTv3 | `paper_examples/paper_checkpoints/NV-JEPA-DNA-NTv3/jepa_dna_ntv3_target.pt` |
| HyenaDNA | `paper_examples/paper_checkpoints/NV-JEPA-DNA-HyenaDNA/jepa_dna_hyenadna_target.pt` |

See [`paper_examples/paper_checkpoints/README.md`](paper_examples/paper_checkpoints/README.md) for the expected layout.

### GFMBench-API evaluation

Run GFMBench tasks through the JEPA-DNA benchmark driver ([`jepa_dna/run_benchmark.py`](jepa_dna/run_benchmark.py)). The `--root_data_dir` argument points at the directory containing the GFMBench benchmark datasets; benchmark tasks read datasets relative to this root.

**Baseline (default Hugging Face weights, no JEPA-DNA checkpoint).** Omit `--checkpoint_path` to evaluate the encoder's original pretrained weights:

```bash
python ./jepa_dna/run_benchmark.py \
  --root_data_dir /path/to/gfmbench_data \
  --csv_path ./logs/benchmark_dnabert2_baseline.csv \
  --report_algo_name dnabert2_baseline \
  --model DNABERT2 \
  --epochs 3 \
  --linear_prob \
  --seed 0
```

**With a JEPA-DNA checkpoint.** Pass the downloaded checkpoint via `--checkpoint_path` (relative paths are shown, run from the repository root).

DNABERT-2:

```bash
python ./jepa_dna/run_benchmark.py \
  --root_data_dir /path/to/gfmbench_data \
  --csv_path ./logs/benchmark_dnabert2_jepa.csv \
  --report_algo_name dnabert2_jepa \
  --model DNABERT2 \
  --checkpoint_path ./paper_examples/paper_checkpoints/NV-JEPA-DNA-DNABERT2/jepa_dna_dnabert2_target.pt \
  --epochs 3 \
  --linear_prob \
  --seed 0
```

NTv3:

```bash
python ./jepa_dna/run_benchmark.py \
  --root_data_dir /path/to/gfmbench_data \
  --csv_path ./logs/benchmark_ntv3_jepa.csv \
  --report_algo_name ntv3_jepa \
  --model NTv3_100M \
  --checkpoint_path ./paper_examples/paper_checkpoints/NV-JEPA-DNA-NTv3/jepa_dna_ntv3_target.pt \
  --epochs 3 \
  --linear_prob \
  --seed 0
```

HyenaDNA:

```bash
python ./jepa_dna/run_benchmark.py \
  --root_data_dir /path/to/gfmbench_data \
  --csv_path ./logs/benchmark_hyenadna_jepa.csv \
  --report_algo_name hyenadna_jepa \
  --model HyenaDNA \
  --checkpoint_path ./paper_examples/paper_checkpoints/NV-JEPA-DNA-HyenaDNA/jepa_dna_hyenadna_target.pt \
  --epochs 3 \
  --linear_prob \
  --seed 0
```

Flags (see `parse_args` in [`jepa_dna/run_benchmark.py`](jepa_dna/run_benchmark.py)):

| Flag | Role |
|------|------|
| `--root_data_dir` | Root directory containing the GFMBench benchmark datasets (required) |
| `--csv_path` | CSV path for the benchmark report; loads if present, saves here (required) |
| `--report_algo_name` | Label for this model in the report |
| `--model` | One of: `DNABERT2`, `DNABERT`, `NTv3_8M`, `NTv3_100M`, `Caduceus`, `HyenaDNA` |
| `--checkpoint_path` | Optional checkpoint; omit for default Hugging Face weights |
| `--epochs` | Fine-tuning epochs for supervised tasks |
| `--linear_prob` | Train only the head (linear probing) instead of full fine-tuning |
| `--seed` | Random seed for reproducibility |
| `--disable_safe_model_call` | Let model errors propagate (debugging) |

### Pretraining

The first positional argument is **`training_dir`**, a directory you choose for a given run. It plays three roles:

1. **Input:** Before starting, the directory must already contain **`params.json`** with the training configuration (use [`jepa_dna/example_params.json`](jepa_dna/example_params.json) as a template).
2. **Output — logs:** While training, the pretrainer writes a timestamped log file in this directory, e.g. `training_log_<timestamp>.txt`.
3. **Output — checkpoints:** Final (and periodic, per `params.json`) weights are saved here, including `context_encoder_final.pt`, `target_encoder_final.pt`, and `predictor_final.pt` (exact filenames depend on objectives). The script may also create auxiliary folders such as `git_reproduce/` for reproducibility metadata.

So `training_dir` is both the config location and the run’s log/checkpoint root; use a dedicated path per experiment so outputs do not overwrite each other.

Pass the dataset root via `--root_data_dir`. This root is used for the pretraining datasets (for example, `pretrain/` under that directory) and checkpoint-time evaluation tasks invoked during training.

```bash
python ./jepa_dna/run_jepa_pretrain.py /path/to/training_dir --root_data_dir /path/to/pretrain_data
```

To restrict GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./jepa_dna/run_jepa_pretrain.py /path/to/training_dir --root_data_dir /path/to/pretrain_data
```

### Reproduce paper runs (model-specific `params.json`)

Pre-configured parameter files for paper reproduction are provided in:

- `paper_examples/reproduce_params_files/params_dnabert2.json`
- `paper_examples/reproduce_params_files/params_ntv3.json`
- `paper_examples/reproduce_params_files/params_hyenadna.json`

For each run, create a fresh experiment directory, copy the relevant file, rename it to `params.json`, then launch pretraining.

Example (**DNABERT-2**):

```bash
EXP_DIR=/path/to/experiments/dnabert2_repro
mkdir -p "$EXP_DIR"
cp ./paper_examples/reproduce_params_files/params_dnabert2.json "$EXP_DIR/params.json"
python ./jepa_dna/run_jepa_pretrain.py "$EXP_DIR" --root_data_dir /path/to/pretrain_data
```

Example (**NTv3**):

```bash
EXP_DIR=/path/to/experiments/ntv3_repro
mkdir -p "$EXP_DIR"
cp ./paper_examples/reproduce_params_files/params_ntv3.json "$EXP_DIR/params.json"
python ./jepa_dna/run_jepa_pretrain.py "$EXP_DIR" --root_data_dir /path/to/pretrain_data
```

Example (**HyenaDNA**):

```bash
EXP_DIR=/path/to/experiments/hyenadna_repro
mkdir -p "$EXP_DIR"
cp ./paper_examples/reproduce_params_files/params_hyenadna.json "$EXP_DIR/params.json"
python ./jepa_dna/run_jepa_pretrain.py "$EXP_DIR" --root_data_dir /path/to/pretrain_data
```

Notes:

- Keep one `params.json` per experiment directory to avoid accidental overwrites.
- The run writes logs/checkpoints into the same `EXP_DIR`.
- If needed, set `CUDA_VISIBLE_DEVICES` as shown above before the `python` command.

## Repository layout

```
JEPA-DNA/
├── jepa_dna/
│   ├── run_jepa_pretrain.py    # JEPA pretraining entrypoint
│   ├── run_benchmark.py        # Benchmark driver (GFMBench + JEPA models)
│   ├── example_params.json     # Example training configuration
│   ├── train/                  # Pretraining and fine-tuning
│   ├── models/                 # Encoders and baselines
│   └── jepa_data/              # Data utilities
├── paper_examples/
│   ├── reproduce_params_files/ # Model-specific params files for paper reproduction
│   └── paper_checkpoints/      # Download HF checkpoints here (see its README)
├── requirements.txt
├── LICENSE
├── SECURITY.md
└── THIRD_PARTY_NOTICES.md
```

## NOTICE

This project will download and install additional third-party open source software projects, including datasets licensed with non-commercial terms. Review the license terms of these open source projects before use.

**Third-party components and attributions:** see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (Python dependencies, Hugging Face assets, reference genomes, and other data URLs). Example: LicenseRef-UCSC-Genome-Browser — https://genome.ucsc.edu/license/

## License

NVIDIA-authored code in this repository is licensed under the **Apache License, Version 2.0**. The full text is in [LICENSE](LICENSE).

Each contributed `.py` file includes NVIDIA `SPDX-FileCopyrightText`, `SPDX-License-Identifier: Apache-2.0`, and the **short Apache-2.0 notice** (through “limitations under the License”), then **third-party URL** notices scoped to that file (or the line stating that the module does not embed third-party data download URLs). Python package attributions remain in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The full Apache-2.0 text is in [LICENSE](LICENSE).

## Citation

```bibtex
@article{larey2026jepa,
  title={Jepa-dna: Grounding genomic foundation models through joint-embedding predictive architectures},
  author={Ariel Larey, Elay Dahan, Amit Bleiweiss, Raizy Kellerman, Guy Leib, Omri Nayshool, Dan Ofer, Tal Zinger, Dan Dominissini,  Gideon Rechavi,  Nicole Bussola,  Simon Lee,  Shane O’Connell,  Dung Hoang,  Marissa Wirth,  Alexander W. Charney,  Yoli Shavit,  Nati Daniel},
  journal={arXiv preprint arXiv:2602.17162},
  year={2026}
}
```

For an open PDF version of the work, see [https://arxiv.org/pdf/2602.17162](https://arxiv.org/pdf/2602.17162).

## Security

For reporting security vulnerabilities, see [SECURITY.md](SECURITY.md).
