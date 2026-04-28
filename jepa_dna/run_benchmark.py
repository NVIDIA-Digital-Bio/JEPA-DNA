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

import argparse
import logging
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from gfmbench_api.utils import logutils

from gfmbench_api.benchmark_report import BenchmarkReport
from gfmbench_api.tasks.concrete.bend_vep_disease_task import BendVEPDisease
from gfmbench_api.tasks.concrete.bend_vep_expression_task import BendVEPExpression
from gfmbench_api.tasks.concrete.gue_promoter_all_task import GuePromoterAllTask
from gfmbench_api.tasks.concrete.gue_splice_site_task import GueSpliceSiteTask
from gfmbench_api.tasks.concrete.gue_tf_all_task import GueTranscriptionFactorTask
from gfmbench_api.tasks.concrete.lrb_causal_eqtl_task import LRBCausalEqtlTask
from gfmbench_api.tasks.concrete.lrb_pathogenic_omim_task import LrbVariantEffectPathogenicOmimTask
from gfmbench_api.tasks.concrete.songlab_clinvar_task import SonglabClinvarTask
from gfmbench_api.tasks.concrete.traitgym_complex_task import TraitGymComplexTask
from gfmbench_api.tasks.concrete.traitgym_mendelian_task import TraitGymMendelianTask
from gfmbench_api.tasks.concrete.variant_benchmarks_coding_task import VariantBenchmarksCodingTask
from gfmbench_api.tasks.concrete.variant_benchmarks_common_vs_rare_task import VariantBenchmarksCommonVsRareTask
from gfmbench_api.tasks.concrete.variant_benchmarks_expression_task import VariantBenchmarksExpressionTask
from gfmbench_api.tasks.concrete.variant_benchmarks_meqtl_task import VariantBenchmarksMEQTLTask
from gfmbench_api.tasks.concrete.variant_benchmarks_non_coding_task import VariantBenchmarksNonCodingTask
from gfmbench_api.tasks.concrete.variant_benchmarks_sqtl_task import VariantBenchmarksSQTLTask
from gfmbench_api.tasks.concrete.brca1_task import BRCA1Task
from gfmbench_api.tasks.concrete.clinvar_vepeval_task import VepevalClinvarTask
from gfmbench_api.tasks.concrete.clinvar_indel_task import IndelClinvarTask
from gfmbench_api.tasks.concrete.loleve_causal_eqtl_task import LoleveCausalEqtlTask

from jepa_dna.train.finetune import GLMFinetuner
from jepa_dna.models.baseline_models.caduceus_model import CaduceusModel
from jepa_dna.models.baseline_models.dnabert_model import DNABERTModel
from jepa_dna.models.encoders.dna_bert2_model import DNABERT2Model
from jepa_dna.models.encoders.hyena_dna_model import HyenaDNAModel
from jepa_dna.models.encoders.ntv3 import NucleotideTransformerV3Model


# Mapping of model names to model classes and their default max sequence lengths
MODEL_REGISTRY = {
    "DNABERT2": {"class": DNABERT2Model, "max_length": 2500},
    "DNABERT": {"class": DNABERTModel, "max_length": 512},
    "NTv3_8M": {
        "class": NucleotideTransformerV3Model,
        "max_length": 8192,
        "model_kwargs": {"model_name": "NTv3_8M_pre"},
    },
    "NTv3_100M": {
        "class": NucleotideTransformerV3Model,
        "max_length": 8192,
        "model_kwargs": {"model_name": "NTv3_100M_pre"},
    },
    "Caduceus": {"class": CaduceusModel, "max_length": 8192},
    "HyenaDNA": {"class": HyenaDNAModel, "max_length": 8192},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run benchmark tasks on a model")
    parser.add_argument(
        "--csv_path",
        type=str,
        default="/efs/alarey/projects/sense/resutls/jepa/benchmark_DNABERT2_160225.csv",
        help="CSV path for the benchmark report (loads existing if present, saves here)"
    )
    parser.add_argument(
        "--report_algo_name",
        type=str,
        default="temp",
        help="Name for this model in the report"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Checkpoint to load (set to None to use default HuggingFace weights)"
    )
    parser.add_argument(
        "--linear_prob",
        action="store_true",
        help="If set, train only the projection layer for supervised tasks (linear probing). "
             "Otherwise, run full fine-tuning."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="DNABERT2",
        help="Model to use for benchmarking. Supported: DNABERT2, DNABERT, NTv3_8M, NTv3_100M, Caduceus, HyenaDNA"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of epochs to fine-tune for supervised tasks (default: 3)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic benchmark evaluation (default: 0)"
    )
    parser.add_argument(
        "--disable_safe_model_call",
        action="store_true",
        help="If set, model methods are called directly without try-except wrapper, "
             "allowing exceptions to propagate for debugging."
    )
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility across all random number generators.
    
    This ensures reproducible:
    - Weight initialization
    - Data shuffling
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
    except AttributeError:
        # Fallback for older PyTorch versions
        try:
            torch.set_deterministic(True)
        except AttributeError:
            pass  # API not available in this PyTorch version
    
    # Ensure CUBLAS_WORKSPACE_CONFIG is set (should be set before torch import, but check here too)
    if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Set environment variable for potential hash-based operations
    os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    # Initialize logging
    logutils.init_logger()
    
    args = parse_args()
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logging.info(f"Using device: {device}")
    
    # =========================================================================
    # Sanity check mode: use minimal data for quick testing
    # =========================================================================
    sanity_check_mode = False  # Set to True for quick testing with 100 samples
    
    # =========================================================================
    # Set seed for deterministic evaluation
    # =========================================================================
    seed = args.seed
    set_seed(seed)
    logging.info(f"Random seed set to: {seed} (deterministic evaluation)")
    
    # Path to the root data directory
    root_data_dir_path = "/data/sense/common/data"
    
    # CSV path for the benchmark report (loads existing if present, saves here)
    csv_path = args.csv_path

    # Initialize the benchmark report
    report = BenchmarkReport(csv_path=csv_path)

    # Model configuration
    report_algo_name = args.report_algo_name
    
    checkpoint_path = args.checkpoint_path

    # Get model class and max_length from registry
    if args.model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {args.model}. Supported models: {list(MODEL_REGISTRY.keys())}")
    model_entry = MODEL_REGISTRY[args.model]
    ModelClass = model_entry["class"]
    max_length = model_entry["max_length"]
    model_init_kwargs = model_entry.get("model_kwargs", {})
    
    logging.info(f"Model: {args.model}, Max sequence length: {max_length}")
    
    # Initialize model (will be reinitialized per task)
    model = ModelClass(device=device, max_length=max_length, **model_init_kwargs)
    if checkpoint_path:
        model.load_checkpoint(checkpoint_path)

    # Task configuration (max_sequence_length follows MODEL_REGISTRY defaults unless overridden above)
    # Supported keys: max_sequence_length, batch_size, max_num_samples, disable_safe_model_call
    # Set to None for models with no sequence length limit (e.g., HyenaDNA)
    task_config = {
        "max_sequence_length": max_length,
        "batch_size": 32,
        "max_num_samples": None,
        "disable_safe_model_call": args.disable_safe_model_call,
    }
    
    # Apply sanity check mode
    if sanity_check_mode:
        task_config["max_num_samples"] = 100
        logging.info("SANITY CHECK MODE: Limiting to 100 samples per dataset")

    # Define all tasks to run
    tasks = [
        VepevalClinvarTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        IndelClinvarTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        LoleveCausalEqtlTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        BRCA1Task(root_data_dir_path=root_data_dir_path, task_config=task_config),
        GueTranscriptionFactorTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        GuePromoterAllTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        GueSpliceSiteTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        BendVEPExpression(root_data_dir_path=root_data_dir_path, task_config=task_config),
        BendVEPDisease(root_data_dir_path=root_data_dir_path, task_config=task_config),
        SonglabClinvarTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksCodingTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksNonCodingTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksExpressionTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksCommonVsRareTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksMEQTLTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        VariantBenchmarksSQTLTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        TraitGymComplexTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        TraitGymMendelianTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        LrbVariantEffectPathogenicOmimTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
        LRBCausalEqtlTask(root_data_dir_path=root_data_dir_path, task_config=task_config),
    ]

    # Training parameters for fine-tuning tasks
    training_params = {
        "num_epochs": args.epochs,
        "lr": 3e-5,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "only_proj_layer": args.linear_prob,
        "batch_size": 32,
    }

    logging.info(f"********* Number of tasks: {len(tasks)} *********")
    logging.info(f"Model: {args.model}")
    logging.info(f"Training mode: {'Linear Probing' if args.linear_prob else 'Full Fine-tuning'}")
    logging.info(f"Fine-tuning epochs: {args.epochs}")

    # Run each task
    for task in tasks:
        task_name = task.get_task_name()
        logging.info(f"{'='*50}")
        logging.info(f"Running task: {task_name}")
        logging.info(f"{'='*50}")

        # Get task attributes
        task_attrs = task.get_task_attributes()
        has_finetuning_data = task_attrs.get("has_finetuning_data", False)

        # Re-seed before each task for deterministic model/projection initialization
        # This ensures that projection layer initialization is deterministic
        set_seed(seed)

        # Reinitialize model for each task to start fresh
        model = ModelClass(device=device, max_length=max_length, **model_init_kwargs)
        if checkpoint_path:
            logging.info(f"Loading checkpoint: {checkpoint_path}")
            model.load_checkpoint(checkpoint_path)

        if has_finetuning_data:
            # Fine-tune for classification tasks
            hidden_dim = model.get_hidden_dim()
            num_labels = task_attrs["num_labels"]
            is_variant_effect = task_attrs.get("is_variant_effect_prediction", False)
            
            train_dataset = task.get_finetune_dataset()
            
            # Create seeded generator for deterministic DataLoader shuffling
            generator = torch.Generator()
            generator.manual_seed(seed)
            
            train_loader = DataLoader(
                train_dataset, 
                batch_size=training_params.get("batch_size", 32), 
                shuffle=True,
                generator=generator  # Use seeded generator for deterministic shuffling
            )
            
            finetuner = GLMFinetuner(
                model=model,
                train_loader=train_loader,
                hidden_dim=hidden_dim,
                num_labels=num_labels,
                num_epochs=training_params["num_epochs"],
                lr=training_params["lr"],
                optimizer_name=training_params["optimizer"],
                weight_decay=training_params["weight_decay"],
                only_proj_layer=training_params["only_proj_layer"],
                is_variant_effect_prediction=is_variant_effect,
                device=device
            )
            
            logging.info("Fine-tuning...")
            test_model = finetuner.fine_tune()
        else:
            # For zero-shot tasks, use model directly
            logging.info("Zero-shot task detected. Skipping fine-tuning.")
            test_model = model

        # Evaluate on test set
        logging.info("Evaluating...")
        test_model.eval()
        scores = task.eval_test_set(test_model)
        logging.info(f"Test scores for {task_name}: {scores}")

        # Add scores to report and save immediately
        report.add_scores(task_name, report_algo_name, scores)
        report.save_csv()
        logging.info(f"Saved progress to: {csv_path}")

    # Print final report
    logging.info(f"{'='*50}")
    logging.info(f"Benchmark complete! Report saved to: {csv_path}")
    logging.info(f"{'='*50}")
    logging.info(report)


if __name__ == "__main__":
    main()
    logging.info("Benchmark completed!")

