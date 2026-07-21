# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This module does not embed third-party data download URLs.

"""
Script to pre-train genomic models using JEPA (Joint-Embedding Predictive Architecture).

JEPA Training Objectives:
    - tokens_jepa: Predict masked token representations from context
    - cls_jepa: Predict target CLS representation from context CLS
    - tokens_mlm: Token auxiliary loss — MLM for DNABERT-2/NTv3; causal NTP for HyenaDNA

Multiple objectives can be enabled simultaneously for joint training.

Usage:
    python run_jepa_pretrain.py /path/to/training_dir
    
    The training_dir must contain a params.json file with the configuration.
    
    # Use specific GPUs:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python run_jepa_pretrain.py /path/to/training_dir
    
    # For full reproducibility, set CUBLAS_WORKSPACE_CONFIG before running:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python run_jepa_pretrain.py /path/to/training_dir

Checkpoints are saved separately for:
    - context_encoder: The main encoder (gradients flow through this)
    - target_encoder: EMA-updated encoder (frozen during training)
    - token_predictor: MLP for token-level prediction (if tokens_jepa)
    - cls_predictor: MLP for CLS-level prediction (if cls_jepa)

To use trained encoder for downstream tasks, construct the same encoder type as in
params (see ``jepa_dna.models.jepa_encoder_factory.build_jepa_encoder``), then
``model.load_checkpoint('training_dir/context_encoder_final.pt')``.
"""

import argparse
import json
import os
import random
import subprocess
import sys
from datetime import datetime
import numpy as np

# Set CUBLAS_WORKSPACE_CONFIG for deterministic cuBLAS operations BEFORE importing torch
# This is critical for deterministic matrix multiplications in attention layers
if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import torch

from jepa_dna.jepa_data.jepa_dataset_factory import validate_dataset_name
from jepa_dna.models.jepa_encoder_factory import build_jepa_encoder, validate_encoder_model_type
from jepa_dna.train.pretrain import JEPAPretrainer


def save_reproducibility_info(output_dir: str, command_args: list):
    """Save git reproducibility information to enable exact code reproduction.
    
    Creates a git_reproduce directory with:
    - git_info.txt: Remote commit hash, branches, remote URL
    - git_diff.patch: Diff from remote commit to current local state
    - environment.txt: Python/PyTorch/CUDA versions, env vars
    - command.txt: Full command line arguments
    - timestamp.txt: ISO timestamp
    - reproduce.sh: Shell script with reproduction instructions
    
    Args:
        output_dir: Directory where git_reproduce/ will be created
        command_args: sys.argv list with full command line arguments
    """
    git_reproduce_dir = os.path.join(output_dir, "git_reproduce")
    os.makedirs(git_reproduce_dir, exist_ok=True)
    
    # Find git repository root (start from script location and go up)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    git_root = None
    current_dir = script_dir
    while current_dir != os.path.dirname(current_dir):  # Stop at filesystem root
        if os.path.exists(os.path.join(current_dir, ".git")):
            git_root = current_dir
            break
        current_dir = os.path.dirname(current_dir)
    
    if not git_root:
        with open(os.path.join(git_reproduce_dir, "git_info.txt"), "w") as f:
            f.write("NOT_A_GIT_REPO\n")
        return
    
    def run_git_command(cmd, fallback=None):
        """Run a git command and return output, or fallback if it fails."""
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                check=False,
                cwd=git_root
            )
            if result.returncode == 0:
                return result.stdout.strip()
            return fallback
        except Exception:
            return fallback
    
    # Get remote tracking branch
    remote_branch = run_git_command("git rev-parse --abbrev-ref --symbolic-full-name @{u}")
    
    # Get remote commit hash (base commit)
    remote_commit = run_git_command("git rev-parse @{u}")
    if not remote_commit:
        # Fallback to HEAD if no remote tracking branch
        remote_commit = run_git_command("git rev-parse HEAD", "UNKNOWN")
        remote_branch = "HEAD (no remote tracking branch)"
    
    # Get current branch name
    current_branch = run_git_command("git rev-parse --abbrev-ref HEAD", "UNKNOWN")
    
    # Get remote URL
    remote_url = run_git_command("git remote get-url origin", "UNKNOWN")
    
    # Get diff from remote commit to current state (includes uncommitted changes)
    git_diff = run_git_command("git diff @{u}")
    if not git_diff:
        # Fallback if no remote tracking branch
        git_diff = run_git_command("git diff HEAD", "")
    
    # Save git info
    with open(os.path.join(git_reproduce_dir, "git_info.txt"), "w") as f:
        f.write(f"Remote URL: {remote_url}\n")
        f.write(f"Remote Branch: {remote_branch}\n")
        f.write(f"Remote Commit: {remote_commit}\n")
        f.write(f"Current Branch: {current_branch}\n")
    
    # Save git diff
    with open(os.path.join(git_reproduce_dir, "git_diff.patch"), "w") as f:
        f.write(git_diff if git_diff else "# No diff (working directory matches remote commit)\n")
    
    # Get environment information
    python_version = sys.version
    pytorch_version = torch.__version__
    cuda_version = torch.version.cuda if torch.cuda.is_available() else "N/A"
    
    # Get relevant environment variables
    env_vars = {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG", "NOT_SET"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "NOT_SET"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "NOT_SET"),
    }
    
    # Save environment info
    with open(os.path.join(git_reproduce_dir, "environment.txt"), "w") as f:
        f.write(f"Python Version: {python_version}\n")
        f.write(f"PyTorch Version: {pytorch_version}\n")
        f.write(f"CUDA Version: {cuda_version}\n")
        f.write("\nEnvironment Variables:\n")
        for key, value in env_vars.items():
            f.write(f"  {key}={value}\n")
    
    # Save command line
    command_str = " ".join(command_args)
    with open(os.path.join(git_reproduce_dir, "command.txt"), "w") as f:
        f.write(f"{command_str}\n")
    
    # Save timestamp
    timestamp = datetime.now().isoformat()
    with open(os.path.join(git_reproduce_dir, "timestamp.txt"), "w") as f:
        f.write(f"{timestamp}\n")
    
    # Create reproduction script
    # Extract repo name from remote URL or use a default
    if remote_url != "UNKNOWN":
        repo_name = os.path.basename(remote_url).replace(".git", "")
    else:
        repo_name = "repository"
    
    # Get the absolute path to git_diff.patch for the script
    git_diff_path = os.path.join(git_reproduce_dir, "git_diff.patch")
    
    reproduce_script = f"""#!/bin/bash
# Reproduction script for exact code state
# Generated: {timestamp}
# 
# This script should be run from the directory containing this git_reproduce/ folder.
# It will clone the repository, checkout the exact commit, and apply the local diff.

set -e  # Exit on error

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${{BASH_SOURCE[0]}}" )" && pwd )"
GIT_DIFF_PATCH="$SCRIPT_DIR/git_diff.patch"

# Clone repository (in parent directory of git_reproduce)
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PARENT_DIR"

if [ -d "{repo_name}" ]; then
    echo "Warning: Directory {repo_name} already exists. Skipping clone."
    cd {repo_name}
else
    git clone {remote_url} {repo_name}
    cd {repo_name}
fi

# Checkout the exact remote commit
echo "Checking out commit: {remote_commit}"
git checkout {remote_commit}

# Apply the local diff (if there is one)
if [ -f "$GIT_DIFF_PATCH" ] && [ -s "$GIT_DIFF_PATCH" ]; then
    echo "Applying local diff..."
    git apply "$GIT_DIFF_PATCH" || echo "Warning: Failed to apply diff (may have conflicts)"
else
    echo "No diff to apply (working directory matches remote commit)"
fi

# Set environment variables
export CUBLAS_WORKSPACE_CONFIG={env_vars['CUBLAS_WORKSPACE_CONFIG']}
export CUDA_VISIBLE_DEVICES={env_vars['CUDA_VISIBLE_DEVICES']}
export PYTHONHASHSEED={env_vars['PYTHONHASHSEED']}

echo ""
echo "Repository is now at the exact code state used for training."
echo "To run the original command:"
echo "  {command_str}"
"""
    
    with open(os.path.join(git_reproduce_dir, "reproduce.sh"), "w") as f:
        f.write(reproduce_script)
    
    # Make reproduce.sh executable
    os.chmod(os.path.join(git_reproduce_dir, "reproduce.sh"), 0o755)
    
    print(f"\nReproducibility information saved to: {git_reproduce_dir}/")


def set_seed(seed: int):
    """Set random seed for reproducibility across all random number generators.
    
    This ensures reproducible:
    - Weight initialization
    - Data shuffling
    - Masking patterns
    - Dropout patterns
    - Any other stochastic operations
    
    Args:
        seed: Integer seed value for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # For fully deterministic behavior on CUDA (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Enable deterministic algorithms (PyTorch 1.8+)
    # This ensures deterministic behavior for operations like attention, reductions, etc.
    # Note: This may significantly slow down training but is necessary for exact reproducibility
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        print("  - Deterministic algorithms: Enabled (may reduce performance)")
    except AttributeError:
        # Fallback for older PyTorch versions
        try:
            torch.set_deterministic(True)
            print("  - Deterministic mode: Enabled (legacy API)")
        except AttributeError:
            print("  - Warning: Deterministic algorithms API not available in this PyTorch version")
    
    # Ensure CUBLAS_WORKSPACE_CONFIG is set (should be set before torch import, but check here too)
    if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Set environment variable for potential hash-based operations
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"Random seed set to: {seed}")
    print("  - Deterministic mode enabled for full reproducibility")
    print("  - cuDNN deterministic: True")
    print("  - cuDNN benchmark: False")
    print("  - Deterministic algorithms: Enabled")
    print("  - CUBLAS_WORKSPACE_CONFIG: Set")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-train genomic models using JEPA (Joint-Embedding Predictive Architecture)"
    )
    parser.add_argument(
        "training_dir_path",
        type=str,
        help="Path to training directory containing params.json. Checkpoints will also be saved here."
    )
    parser.add_argument(
        "--root_data_dir",
        type=str,
        required=True,
        help="Root directory containing pretraining genome data and checkpoint-time evaluation datasets"
    )
    
    return parser.parse_args()


def load_config(training_dir_path: str) -> dict:
    """Load configuration from params.json in the training directory.
    
    Supports JSONC (JSON with Comments) - strips // comments before parsing.
    """
    import re
    
    params_path = os.path.join(training_dir_path, "params.json")
    
    if not os.path.exists(params_path):
        raise FileNotFoundError(
            f"params.json not found at {params_path}. "
            f"Please create a params.json file in the training directory."
        )
    
    with open(params_path, 'r') as f:
        content = f.read()
    
    # Strip // comments (JSONC support)
    # Matches // followed by anything until end of line, but not inside strings
    content = re.sub(r'(?<!:)//.*$', '', content, flags=re.MULTILINE)
    
    config = json.loads(content)
    
    # Validate required config sections
    required_sections = ["jepa_config", "training_config", "data_config", "output_config"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    
    return config


def main():
    # Parse command line arguments
    args = parse_args()
    training_dir_path = args.training_dir_path
    
    # Ensure training directory exists
    os.makedirs(training_dir_path, exist_ok=True)
    
    # Load configuration from params.json
    config = load_config(training_dir_path)
    sanity_check = config.get("sanity_check", False)
    jepa_config = config["jepa_config"]
    training_config = config["training_config"]
    data_config = config["data_config"]
    output_config = config["output_config"]
    
    # Set random seed FIRST (before any random operations)
    # This must happen before model initialization, data loading, etc.
    seed = training_config.get("seed", None)
    if seed is not None:
        set_seed(seed)
    else:
        print("No seed specified - results will not be reproducible")
    
    # Apply sanity_check overrides
    if sanity_check:
        # Reduce steps for quick testing, but respect user's intent:
        # If user set to 0 (disabled), keep it disabled
        # If user set > 0, reduce to min(10, user_value) for quick testing
        orig_freeze = training_config.get("freeze_encoder_steps", 0)
        orig_warmup = training_config.get("warmup_steps", 0)
        
        if orig_freeze > 0:
            training_config["freeze_encoder_steps"] = min(10, orig_freeze)
        if orig_warmup > 0:
            training_config["warmup_steps"] = min(10, orig_warmup)
        
        data_config["test_mode"] = True
        print("*** SANITY CHECK MODE: Using minimal data and reduced training steps ***")
    
    # Output directory is the training directory
    output_dir = training_dir_path
    
    # Save reproducibility information (git commit, diff, environment, etc.)
    save_reproducibility_info(output_dir, sys.argv)
    
    # Validate: at least one training objective must be enabled (JEPA and/or MLM)
    if not (
        jepa_config.get("tokens_jepa")
        or jepa_config.get("cls_jepa")
        or jepa_config.get("tokens_mlm")
    ):
        raise ValueError(
            "At least one of tokens_jepa, cls_jepa, or tokens_mlm must be True in params.json"
        )
    
    # =========================================================================
    # Configuration
    # =========================================================================
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"Available GPUs: {torch.cuda.device_count()}")
    
    # Root data directory (for both pretraining genome data and evaluation tasks)
    root_data_dir = args.root_data_dir
    
    # =========================================================================
    # Load Model
    # =========================================================================
    
    encoder_model_type = jepa_config.get("encoder_model_type", "DNABERT-2")
    validate_encoder_model_type(encoder_model_type)

    print(f"\n{'='*60}")
    print(f"Loading {encoder_model_type} model...")
    print(f"{'='*60}")

    pretrained = jepa_config.get("pretrained", True)
    model, ntv3_model_name = build_jepa_encoder(
        encoder_model_type=encoder_model_type,
        device=device,
        max_length=training_config["max_length"],
        jepa_config=jepa_config,
    )
    
    
    tokenizer = model.get_tokenizer()
    
    print(f"Model loaded successfully!")
    print(f"  - Model type: {encoder_model_type}")
    if ntv3_model_name is not None:
        print(f"  - NTv3 variant: {ntv3_model_name}")
    elif encoder_model_type == "HyenaDNA":
        print(f"  - HyenaDNA HF id: {model.model_name}")
    print(f"  - Hidden dim: {model.get_hidden_dim()}")
    print(f"  - Vocab size: {tokenizer.vocab_size}")
    print(f"  - Pretrained: {pretrained}")
    
    # =========================================================================
    # Dataset Configuration
    # =========================================================================
    
    dataset_name = data_config.get("dataset_name", "multi-species")
    validate_dataset_name(dataset_name)

    print(f"\n{'='*60}")
    print("Dataset Configuration")
    print(f"{'='*60}")
    print(f"Dataset name: {dataset_name}")

    if dataset_name == "multi-species":
        print(f"Data directory: {root_data_dir}/pretrain/")
        print(f"Include human genome: {data_config.get('include_human', True)}")
        print(f"Include multi-species: {data_config.get('include_multispecies', True)}")
    elif dataset_name == "open-genome2":
        print(f"Data directory: {root_data_dir}/pretrain/open-genome2/")
    elif dataset_name == "reference_genome":
        print(f"Data directory: {root_data_dir}/pretrain/reference_genome/")
    
    print(f"Test mode: {data_config.get('test_mode', False)}")
    
    # =========================================================================
    # Initialize JEPA Pretrainer
    # =========================================================================
    
    print(f"\n{'='*60}")
    print("Initializing JEPA pretrainer...")
    print(f"{'='*60}")
    


    # Debug: Check what's actually being imported
    import inspect
    print("=" * 60)
    print("DEBUG: Checking JEPAPretrainer signature")
    print("=" * 60)
    print(f"JEPAPretrainer file: {inspect.getfile(JEPAPretrainer)}")
    print(f"JEPAPretrainer module: {JEPAPretrainer.__module__}")
    sig = inspect.signature(JEPAPretrainer.__init__)
    print(f"Parameters: {list(sig.parameters.keys())}")
    print(f"Has max_num_regions_start: {'max_num_regions_start' in sig.parameters}")
    print("=" * 60)

    # Resolve masking params: prefer 6 start/end keys; fallback to legacy 3 keys (constant schedule)
    if "max_num_regions_start" in jepa_config:
        max_num_regions_start = jepa_config["max_num_regions_start"]
        max_num_regions_end = jepa_config["max_num_regions_end"]
        min_mask_ratio_start = jepa_config["min_mask_ratio_start"]
        min_mask_ratio_end = jepa_config["min_mask_ratio_end"]
        max_mask_ratio_start = jepa_config["max_mask_ratio_start"]
        max_mask_ratio_end = jepa_config["max_mask_ratio_end"]
    else:
        max_num_regions_start = max_num_regions_end = jepa_config["max_num_regions"]
        min_mask_ratio_start = min_mask_ratio_end = jepa_config["min_mask_ratio"]
        max_mask_ratio_start = max_mask_ratio_end = jepa_config["max_mask_ratio"]

    pretrainer = JEPAPretrainer(
        model=model,
        tokenizer=tokenizer,
        # JEPA config
        tokens_jepa=jepa_config["tokens_jepa"],
        cls_jepa=jepa_config["cls_jepa"],
        tokens_mlm=jepa_config["tokens_mlm"],
        var_cov_loss=jepa_config["var_cov_loss"],
        observe_var_loss=jepa_config.get("observe_var_loss", False),
        max_num_regions_start=max_num_regions_start,
        max_num_regions_end=max_num_regions_end,
        min_mask_ratio_start=min_mask_ratio_start,
        min_mask_ratio_end=min_mask_ratio_end,
        max_mask_ratio_start=max_mask_ratio_start,
        max_mask_ratio_end=max_mask_ratio_end,
        ema_start=jepa_config["ema_start"],
        ema_end=jepa_config["ema_end"],
        ema_update_every=jepa_config["ema_update_every"],
        predictor_embed_dim=jepa_config["predictor_embed_dim"],
        predictor_depth=jepa_config["predictor_depth"],
        predictor_num_heads=jepa_config["predictor_num_heads"],
        # Diversity loss to prevent collapse
        diversity_loss_weight=jepa_config.get("diversity_loss_weight", 25.0),
        diversity_loss_type=jepa_config.get("diversity_loss_type", "hinge"),
        covariance_loss_weight=jepa_config["covariance_loss_weight"],
        # CLS predictor architecture
        cls_predictor_type=jepa_config.get("cls_predictor_type", "attention"),
        # JEPA loss type
        jepa_loss_type=jepa_config.get("jepa_loss_type", "smooth_l1"),
        # Training config
        start_weight_decay=training_config["start_weight_decay"],
        final_weight_decay=training_config.get("final_weight_decay", training_config["start_weight_decay"]),
        weight_decay_filter_layers_list=training_config.get("weight_decay_filter_layers_list", []),
        optimizer_name=training_config["optimizer"],
        adam_beta1=training_config.get("adam_beta1", 0.9),
        adam_beta2=training_config.get("adam_beta2", 0.999),
        sgd_momentum=training_config.get("sgd_momentum", 0.9),
        max_length=training_config["max_length"],
        batch_size=training_config["batch_size"],
        device=device,
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        # Phase 1: Freeze encoder
        freeze_encoder_steps=training_config["freeze_encoder_steps"],
        freeze_encoder_lr=training_config["freeze_encoder_lr"],
        # Phase 2: Warmup + cosine decay
        warmup_steps=training_config["warmup_steps"],
        warmup_start_lr=training_config["warmup_start_lr"],
        warmup_max_lr=training_config["warmup_max_lr"],
        final_lr=training_config["final_lr"],
        # Checkpoint evaluation (set to None to disable)
        eval_data_dir=root_data_dir,
        eval_max_num_samples=100 if sanity_check else None,
        # Token embedding freezing
        # Reproducibility
        seed=seed,
        # Data configuration
        chunk_size=data_config.get("chunk_size"),
        dataset_name=dataset_name,
        root_data_dir=root_data_dir,
        data_config=data_config,
    )
    
    # Resume from checkpoint if specified
    if output_config["resume_from_checkpoint"] and os.path.exists(output_config["resume_from_checkpoint"]):
        print(f"\nResuming from checkpoint: {output_config['resume_from_checkpoint']}")
        pretrainer.load_checkpoint(output_config["resume_from_checkpoint"])
    
    # =========================================================================
    # Run Pre-training
    # =========================================================================
    
    print(f"\n{'='*60}")
    print("Starting JEPA pre-training...")
    print(f"{'='*60}")
    print(f"  - Dataset: {dataset_name}")
    print(f"  - Epochs: {training_config['num_epochs']}")
    print(f"  - Batch size: {training_config['batch_size']}")
    print(f"  - Effective batch: {training_config['batch_size'] * training_config['gradient_accumulation_steps']}")
    print(f"  - Objectives: tokens_jepa={jepa_config['tokens_jepa']}, cls_jepa={jepa_config['cls_jepa']}, tokens_mlm={jepa_config['tokens_mlm']}")
    print(f"  - Mask ratio: scheduled from {min_mask_ratio_start}-{max_mask_ratio_start} to {min_mask_ratio_end}-{max_mask_ratio_end}")
    print(f"  - EMA: {jepa_config['ema_start']} -> {jepa_config['ema_end']}")
    print()
    print("  Phase 1 (Freeze encoder):")
    print(f"    - Steps: {training_config['freeze_encoder_steps']}")
    print(f"    - Predictor LR: {training_config['freeze_encoder_lr']}")
    print()
    print("  Phase 2 (Full training):")
    print(f"    - Warmup steps: {training_config['warmup_steps']}")
    print(f"    - LR schedule: {training_config['warmup_start_lr']} -> {training_config['warmup_max_lr']} -> {training_config['final_lr']}")
    print()
    print(f"  - Checkpoints: {output_dir}")
    print()
    
    stats = pretrainer.pretrain(
        num_epochs=training_config["num_epochs"],
        save_path=output_dir,
        save_every_steps=output_config["save_every_steps"],
        print_every=output_config["print_every"],
    )
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    print(f"\n{'='*60}")
    print("JEPA Pre-training Summary")
    print(f"{'='*60}")
    print(f"  - Dataset: {dataset_name}")
    print(f"  - Total epochs: {training_config['num_epochs']}")
    print(f"  - Initial loss: {stats['losses'][0]:.4f}")
    print(f"  - Final loss: {stats['losses'][-1]:.4f}")
    if jepa_config['tokens_jepa']:
        print(f"  - Final token loss: {stats['token_losses'][-1]:.4f}")
    if jepa_config['cls_jepa']:
        print(f"  - Final CLS loss: {stats['cls_losses'][-1]:.4f}")
    if jepa_config['tokens_mlm']:
        print(f"  - Final MLM loss: {stats['mlm_losses'][-1]:.4f}")
    print(f"  - Checkpoints: {output_dir}")
    print()
    print("Saved checkpoints:")
    print(f"  - Context encoder: {output_dir}/context_encoder_final.pt")
    if jepa_config['tokens_mlm']:
        print(f"    (includes MLM head weights)")
    print(f"  - Target encoder: {output_dir}/target_encoder_final.pt")
    print(f"  - Predictor: {output_dir}/predictor_final.pt")
    print()
    print("To use the pre-trained encoder in benchmarks:")
    if encoder_model_type == "DNABERT-2":
        print("  from jepa_dna.models.encoders.dna_bert2_model import DNABERT2Model")
        print("  model = DNABERT2Model(device='cuda')")
    elif encoder_model_type in ["NTv3", "NTv3_100M"]:
        print("  from jepa_dna.models.encoders.ntv3 import NucleotideTransformerV3Model")
        print("  model = NucleotideTransformerV3Model(device='cuda', model_name='NTv3_8M_pre')  # or NTv3_100M_pre")
    elif encoder_model_type == "HyenaDNA":
        print("  from jepa_dna.models.encoders.hyena_dna_model import HyenaDNAModel")
        print("  model = HyenaDNAModel(device='cuda')")
    print(f"  model.load_checkpoint('{output_dir}/context_encoder_final.pt')")


if __name__ == "__main__":
    main()
    print("\nJEPA pre-training completed!")
