# Paper checkpoints

This directory holds the pre-trained JEPA-DNA checkpoints used to reproduce the
paper results. **The checkpoints are not stored in this repository** — you must
download them from the Hugging Face [NVIDIA JEPA-DNA collection](https://huggingface.co/collections/nvidia/jepa-dna).

## Expected layout

After downloading, this directory should look like:

```
paper_checkpoints/
├── NV-JEPA-DNA-DNABERT2/
│   └── jepa_dna_dnabert2_target.pt
├── NV-JEPA-DNA-NTv3/
│   └── jepa_dna_ntv3_target.pt
└── NV-JEPA-DNA-HyenaDNA/
    └── jepa_dna_hyenadna_target.pt
```

## Download

Run these commands from the repository root. The `hf` CLI is provided by `huggingface_hub` (installed via `requirements.txt`). Do **not** upgrade `huggingface_hub` past `1.0` (it breaks the pinned `transformers`); if you need to (re)install the CLI, use the pinned version `pip install "huggingface_hub[cli]==0.36.2"`.

```bash
hf download nvidia/NV-JEPA-DNA-DNABERT2 \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-DNABERT2

hf download nvidia/NV-JEPA-DNA-NTv3 \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-NTv3

hf download nvidia/NV-JEPA-DNA-HyenaDNA \
  --local-dir paper_examples/paper_checkpoints/NV-JEPA-DNA-HyenaDNA
```

Pass the downloaded `.pt` file to `run_benchmark.py` via `--checkpoint_path`
(see the main [README](../../README.md)).
