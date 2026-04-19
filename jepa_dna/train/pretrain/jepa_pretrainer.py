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

"""JEPA pretraining for DNA: masked context encoder, EMA target encoder, optional token/CLS/MLM losses."""

import copy
import os
import random
import sys
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm.auto import tqdm
import math
import logging
from datetime import datetime
from adabelief_pytorch import AdaBelief

from ...jepa_data.jepa_dataset_factory import get_jepa_dataset_getter
from ...models.jepa_encoder_factory import (
    encoder_collator_model_type,
    encoder_eval_init_kwargs,
    encoder_jepa_mask_token_id,
)

from .jepa_losses import variance_loss, covariance_loss, diversity_loss, cosine_distance_mean_loss
from .jepa_schedulers import CosineWDSchedule, LinearMaskingSchedule
from ...jepa_data.jepa_mask_sampler import DNAMaskSampler
from ...models.predictors import JEPAPredictor
from ...jepa_data.jepa_collator import JEPACollator


class JEPAPretrainer:
    """Context encoder (masked), frozen EMA target encoder, JEPAPredictor, masking schedule, optional VICReg."""

    PHASE_FREEZE_ENCODER = "FREEZE_ENCODER"
    PHASE_WARMUP = "WARMUP"
    PHASE_COSINE_DECAY = "COSINE_DECAY"
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        tokens_jepa: bool = True,
        cls_jepa: bool = True,
        tokens_mlm: bool = False,
        var_cov_loss: bool = False,
        observe_var_loss: bool = False,
        start_weight_decay: float = 0.04,
        final_weight_decay: float = 0.4,  # Same as start_weight_decay for constant
        weight_decay_filter_layers_list: Optional[List[str]] = None,  # Layers to exclude from WD
        optimizer_name: str = "AdamW",
        adam_beta1: float = 0.9,                  # Beta1 for Adam/AdamW
        adam_beta2: float = 0.999,                # Beta2 for Adam/AdamW
        sgd_momentum: float = 0.9,                # Momentum for SGD
        sgd_momentum_ema: bool = False,           # If True, use momentum as dampening (EMA-style like Adam)
        max_length: int = 512,
        batch_size: int = 32,
        device: str = 'cpu',
        gradient_accumulation_steps: int = 1,
        # =====================================================================
        # JEPA-specific params
        # =====================================================================
        max_num_regions_start: int = 3,
        max_num_regions_end: int = 3,
        min_mask_ratio_start: float = 0.2,
        min_mask_ratio_end: float = 0.4,
        max_mask_ratio_start: float = 0.4,
        max_mask_ratio_end: float = 0.6,
        # =====================================================================
        # EMA params
        # =====================================================================
        ema_start: float = 0.996,
        ema_end: float = 1.0,
        ema_update_every: int = 1,              # Update target encoder every N steps
        # =====================================================================
        # Transformer Predictor params
        # =====================================================================
        predictor_embed_dim: Optional[int] = None,  # Internal dim (default: embed_dim // 2)
        predictor_depth: int = 6,                   # Number of transformer layers
        predictor_num_heads: int = 12,              # Number of attention heads
        # =====================================================================
        # Phase 1: Freeze encoder training (train only predictor)
        # =====================================================================
        freeze_encoder_steps: int = 5000,       # Number of steps to freeze encoder (0 = disabled)
        freeze_encoder_lr: float = 1e-4,        # Learning rate for predictor during frozen phase
        # =====================================================================
        # Phase 2: Full training with warmup + cosine decay
        # Aggressive LR to escape local minima, then decay for fine-tuning
        # =====================================================================
        warmup_steps: int = 1000,               # Warmup period (ramp up to high LR)
        warmup_start_lr: float = 1e-5,          # Start low to avoid shock when unfreezing
        warmup_max_lr: float = 3e-4,            # HIGH LR to escape local minima
        final_lr: float = 1e-6,                 # Decay to low for stable fine-tuning
        # =====================================================================
        # Diversity loss to prevent collapse
        # =====================================================================
        diversity_loss_weight: float = 25.0,    # Weight for diversity loss (prevents collapse)
        diversity_loss_type: str = "hinge",     # Type: "hinge", "log", or "cosine"
        covariance_loss_weight: float = 0.04,   # Weight for covariance loss (decorrelation)
        # =====================================================================
        # CLS predictor architecture
        # =====================================================================
        cls_predictor_type: str = "attention",  # "attention" or "mlp" for CLS prediction
        # =====================================================================
        # JEPA loss type
        # =====================================================================
        jepa_loss_type: str = "smooth_l1",      # Loss type: "smooth_l1" or "cosine"
        # =====================================================================
        # Checkpoint evaluation (optional)
        # =====================================================================
        eval_data_dir: Optional[str] = None,    # If set, run 3 gfmbench_api eval tasks after each checkpoint (root data dir)
        eval_max_num_samples: Optional[int] = None,  # Limit samples per eval task (for quick testing)
        eval_disable_safe_model_call: bool = False,  # Passed to gfmbench task_config (same as run_benchmark.py)
        # =====================================================================
        # =====================================================================
        # Random seed for reproducibility
        # =====================================================================
        seed: Optional[int] = None,             # Seed for DataLoader shuffling (None = non-deterministic)
        # =====================================================================
        # Data configuration
        # =====================================================================
        chunk_size: Optional[int] = None,       # Chunk size for sequences (used for NTv3 max_tokens)
        dataset_name: str = "multi-species",    # Dataset to use: "multi-species" or "open-genome2"
        root_data_dir: Optional[str] = None,    # Root data directory (required for get_dataset)
        data_config: Optional[Dict[str, Any]] = None,  # Data configuration dict (optional, for dataset-specific params)
    ):
        """
        Initialize the JEPA pretrainer.
        
        Args:
            model: The base model (e.g., DNABERT2Model) - becomes context encoder
            tokenizer: Tokenizer for the model
            tokens_jepa: Enable token-level prediction objective
            cls_jepa: Enable CLS-level prediction objective
            tokens_mlm: Enable MLM loss on masked tokens (uses DNA-BERT2's MLM head)
            var_cov_loss: Enable variance and covariance losses (prevents collapse)
            observe_var_loss: Monitor variance losses without training (when var_cov_loss=False)
            start_weight_decay: Starting weight decay for regularization
            final_weight_decay: Final weight decay (same as start for constant)
                               Uses cosine schedule: start_weight_decay -> final_weight_decay
            optimizer_name: Optimizer name ('Adam', 'AdamW', 'SGD', 'AdaBelief')
            max_length: Maximum sequence length
            batch_size: Batch size for training
            device: Device to train on
            gradient_accumulation_steps: Number of steps to accumulate gradients
            
            # JEPA-specific params
            max_num_regions_start/end: Max target regions at start/end of training (linear schedule)
            min_mask_ratio_start/end: Min mask ratio at start/end (linear schedule)
            max_mask_ratio_start/end: Max mask ratio at start/end (linear schedule)
            
            # EMA params
            ema_start: Initial EMA momentum (default: 0.996)
            ema_end: Final EMA momentum (default: 1.0)
            
            # Transformer Predictor params
            predictor_embed_dim: Internal predictor dimension (default: embed_dim // 2)
            predictor_depth: Number of transformer layers (default: 6)
            predictor_num_heads: Number of attention heads (default: 12)
            
            # Phase 1: Freeze encoder (train predictor only)
            freeze_encoder_steps: Number of steps to freeze encoder (0 = skip phase 1)
            freeze_encoder_lr: Learning rate for predictor during frozen phase
            
            # Phase 2: Full training with warmup + cosine decay
            warmup_steps: Number of warmup steps
            warmup_start_lr: Starting learning rate for warmup
            warmup_max_lr: Maximum learning rate at end of warmup
            final_lr: Final learning rate after cosine decay
            
            # Diversity loss to prevent collapse
            diversity_loss_weight: Weight for diversity loss (default: 25.0)
            diversity_loss_type: Type of diversity loss - "hinge", "log", or "cosine" (default: "hinge")
            covariance_loss_weight: Weight for covariance loss (default: 0.04)
            
            # Checkpoint evaluation
            eval_data_dir: If set, run three gfmbench_api tasks (GUE promoter, GUE splice, BendVEP expression) after each checkpoint save
            eval_max_num_samples: Limit samples per eval task (for quick testing)
            eval_disable_safe_model_call: If True, task eval calls the model without try/except wrapper
        
        Training Schedule:
            Phase 1 (if freeze_encoder_steps > 0):
                - Encoder frozen, only predictor trains
                - Constant LR = freeze_encoder_lr
                
            Phase 2:
                - Warmup: warmup_start_lr → warmup_max_lr (linear, warmup_steps)
                - Decay: warmup_max_lr → final_lr (cosine, remaining steps)
        """
        if not tokens_jepa and not cls_jepa and not tokens_mlm:
            raise ValueError(
                "At least one of tokens_jepa, cls_jepa, or tokens_mlm must be True"
            )
        
        self.tokenizer = tokenizer
        self.tokens_jepa = tokens_jepa
        self.cls_jepa = cls_jepa
        self.tokens_mlm = tokens_mlm
        self.var_cov_loss = var_cov_loss
        self.observe_var_loss = observe_var_loss
        self.start_weight_decay = start_weight_decay
        self.final_weight_decay = final_weight_decay
        self.weight_decay_filter_layers_list = weight_decay_filter_layers_list or []
        self.optimizer_name = optimizer_name
        self.adam_beta1 = adam_beta1
        self.adam_beta2 = adam_beta2
        self.sgd_momentum = sgd_momentum
        self.sgd_momentum_ema = sgd_momentum_ema
        self.max_length = max_length
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_steps = warmup_steps
        self.device = device
        self.chunk_size = chunk_size
        self.dataset_name = dataset_name
        self.root_data_dir = root_data_dir
        self.data_config = data_config or {}
        
        self.get_dataset = get_jepa_dataset_getter(dataset_name)
        
        # JEPA masking params (linear schedule from start to end)
        self.max_num_regions_start = max_num_regions_start
        self.max_num_regions_end = max_num_regions_end
        self.min_mask_ratio_start = min_mask_ratio_start
        self.min_mask_ratio_end = min_mask_ratio_end
        self.max_mask_ratio_start = max_mask_ratio_start
        self.max_mask_ratio_end = max_mask_ratio_end
        self.ema_start = ema_start
        self.ema_end = ema_end
        self.ema_update_every = ema_update_every
        
        # Phase 1: Freeze encoder params
        self.freeze_encoder_steps = freeze_encoder_steps
        self.freeze_encoder_lr = freeze_encoder_lr
        
        # Phase 2: Warmup + cosine decay params
        self.warmup_start_lr = warmup_start_lr
        self.warmup_max_lr = warmup_max_lr
        self.final_lr = final_lr
        
        self.diversity_loss_weight = diversity_loss_weight
        self.covariance_loss_weight = covariance_loss_weight
        if diversity_loss_type not in ("hinge", "log", "cosine"):
            raise ValueError(f"diversity_loss_type must be 'hinge', 'log', or 'cosine', got: {diversity_loss_type}")
        self.diversity_loss_type = diversity_loss_type
        
        # CLS predictor architecture
        if cls_predictor_type not in ("attention", "mlp"):
            raise ValueError(f"cls_predictor_type must be 'attention' or 'mlp', got: {cls_predictor_type}")
        self.cls_predictor_type = cls_predictor_type
        
        # JEPA loss type
        if jepa_loss_type not in ("smooth_l1", "cosine"):
            raise ValueError(f"jepa_loss_type must be 'smooth_l1' or 'cosine', got: {jepa_loss_type}")
        self.jepa_loss_type = jepa_loss_type
        
        # Initialize JEPA loss function
        if jepa_loss_type == "cosine":
            self.jepa_loss = cosine_distance_mean_loss
        else:
            self.jepa_loss = F.smooth_l1_loss
        
        # Optional gfmbench eval after checkpoints (see eval_* fields)
        self.eval_data_dir = eval_data_dir
        self.eval_max_num_samples = eval_max_num_samples
        self.eval_disable_safe_model_call = eval_disable_safe_model_call

        self.seed = seed

        self.model_class = type(model)
        self.model_init_kwargs = encoder_eval_init_kwargs(model)

        self.context_encoder = model
        self.target_encoder = copy.deepcopy(model)

        for param in self.target_encoder.parameters():
            param.requires_grad = False

        self.hidden_dim = model.get_hidden_dim()

        self.predictor_embed_dim = predictor_embed_dim
        self.predictor_depth = predictor_depth
        self.predictor_num_heads = predictor_num_heads

        self.predictor = JEPAPredictor(
            embed_dim=self.hidden_dim,
            predictor_embed_dim=predictor_embed_dim,
            predictor_depth=predictor_depth,
            predictor_num_heads=predictor_num_heads,
            max_seq_len=max_length,
            cls_predictor_type=cls_predictor_type,
            cls_jepa=cls_jepa,
            tokens_jepa=tokens_jepa,
        )
        
        # Start of linear mask schedule (require max_mask_ratio >= min_mask_ratio)
        initial_max_ratio = max(max_mask_ratio_start, min_mask_ratio_start)
        self.mask_sampler = DNAMaskSampler(
            max_num_regions=max_num_regions_start,
            min_mask_ratio=min_mask_ratio_start,
            max_mask_ratio=initial_max_ratio,
        )
        
        self.context_encoder.to(device)
        self.target_encoder.to(device)
        self.predictor.to(device)

        self.use_data_parallel = False
        if device == 'cuda' and torch.cuda.device_count() > 1:
            num_gpus = torch.cuda.device_count()
            print(f"Found {num_gpus} GPUs! Using DataParallel for multi-GPU training.")

            self.context_encoder = nn.DataParallel(self.context_encoder)
            self.target_encoder = nn.DataParallel(self.target_encoder)
            self.predictor = nn.DataParallel(self.predictor)
            
            self.use_data_parallel = True
        
        print(f"Initialized JEPAPretrainer with device={device}")
        print(f"  - tokens_jepa: {tokens_jepa}")
        print(f"  - cls_jepa: {cls_jepa}")
        print(f"  - tokens_mlm: {tokens_mlm}")
        print(f"  - var_cov_loss: {var_cov_loss}")
        print(f"  - observe_var_loss: {observe_var_loss}")
        print(f"  - jepa_loss_type: {jepa_loss_type}")
        print(f"  - EMA: {ema_start} -> {ema_end}")
        if freeze_encoder_steps > 0:
            print(f"  - Phase 1 (freeze encoder): {freeze_encoder_steps} steps, LR={freeze_encoder_lr}")
        print(f"  - Phase 2 (full training): warmup {warmup_steps} steps, LR={warmup_start_lr} -> {warmup_max_lr} -> {final_lr}")
    
    def _get_params_list(self, named_params: List[Tuple[str, torch.nn.Parameter]]) -> List[torch.nn.Parameter]:
        """Get list of parameters in deterministic order.
        
        Args:
            named_params: List of (name, parameter) tuples from named_parameters()
            
        Returns:
            List of parameters sorted by name for deterministic optimizer state initialization
        """
        # Sort by name to ensure deterministic parameter ordering
        # This is critical for deterministic optimizer state initialization
        sorted_named_params = sorted(named_params, key=lambda x: x[0])
        
        # Deduplicate parameters by object identity (same parameter object should only appear once)
        # This prevents the "duplicate parameters" warning from PyTorch
        seen_params = set()
        unique_named_params = []
        for name, param in sorted_named_params:
            param_id = id(param)
            if param_id not in seen_params:
                seen_params.add(param_id)
                unique_named_params.append((name, param))
            else:
                # Log warning if we find a duplicate
                import warnings
                warnings.warn(f"Duplicate parameter detected: {name} (param_id: {param_id}). Skipping duplicate.")
        
        # Extract just the parameters, filtering out non-trainable ones
        params = [param for name, param in unique_named_params if param.requires_grad]
        
        return params
    
    
    def _get_predictor_optimizer(self, lr: float):
        """Create optimizer for predictors only (Phase 1: frozen encoder)."""
        # Collect named parameters
        predictor = self._get_module(self.predictor)
        named_params = list(predictor.named_parameters())
        
        # MLM head parameters are part of encoder, not included in Phase 1 (predictor-only) optimizer
        
        # Get parameters in deterministic order
        params = self._get_params_list(named_params)
        
        optimizer_name = self.optimizer_name.lower()
        
        if optimizer_name == 'adam':
            return torch.optim.Adam(params, lr=lr, weight_decay=self.start_weight_decay,
                                    betas=(self.adam_beta1, self.adam_beta2))
        elif optimizer_name == 'adamw':
            return torch.optim.AdamW(params, lr=lr, weight_decay=self.start_weight_decay,
                                     betas=(self.adam_beta1, self.adam_beta2))
        elif optimizer_name == 'sgd':
            # If sgd_momentum_ema is True, use dampening to get EMA-style updates like Adam
            # With dampening=momentum: v = momentum*v + (1-momentum)*g (same ratio as Adam beta1)
            dampening = self.sgd_momentum if self.sgd_momentum_ema else 0.0
            return torch.optim.SGD(params, lr=lr, weight_decay=self.start_weight_decay,
                                   momentum=self.sgd_momentum, dampening=dampening)
        elif optimizer_name == 'adabelief':
            return AdaBelief(params, lr=lr,
                             betas=(self.adam_beta1, self.adam_beta2),
                             eps=1e-16,
                             weight_decouple=True,
                             rectify=True,
                             print_change_log=False)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _get_full_optimizer(self, lr: float):
        """Create optimizer for encoder + predictors (Phase 2: full training)."""
        # Collect named parameters
        # Context encoder parameters (handles DataParallel internally)
        context_encoder = self._get_module(self.context_encoder)
        named_params = list(context_encoder.named_parameters())
        
        # Predictor parameters (JEPAPredictor includes all sub-predictors)
        predictor = self._get_module(self.predictor)
        named_params += list(predictor.named_parameters())
        
        # MLM head parameters are already included in encoder parameters
        # No need to add them separately
        
        # Get parameters in deterministic order
        params = self._get_params_list(named_params)
        
        optimizer_name = self.optimizer_name.lower()
        
        if optimizer_name == 'adam':
            return torch.optim.Adam(params, lr=lr, weight_decay=self.start_weight_decay,
                                    betas=(self.adam_beta1, self.adam_beta2))
        elif optimizer_name == 'adamw':
            return torch.optim.AdamW(params, lr=lr, weight_decay=self.start_weight_decay,
                                     betas=(self.adam_beta1, self.adam_beta2))
        elif optimizer_name == 'sgd':
            # If sgd_momentum_ema is True, use dampening to get EMA-style updates like Adam
            # With dampening=momentum: v = momentum*v + (1-momentum)*g (same ratio as Adam beta1)
            dampening = self.sgd_momentum if self.sgd_momentum_ema else 0.0
            return torch.optim.SGD(params, lr=lr, weight_decay=self.start_weight_decay,
                                   momentum=self.sgd_momentum, dampening=dampening)
        elif optimizer_name == 'adabelief':
            return AdaBelief(params, lr=lr,
                             betas=(self.adam_beta1, self.adam_beta2),
                             eps=1e-16,
                             weight_decouple=True,
                             rectify=True,
                             print_change_log=False)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _get_cosine_lr(
        self,
        step: int,
        warmup_steps: int,
        total_steps: int,
        warmup_start_lr: float,
        warmup_max_lr: float,
        final_lr: float,
    ) -> float:
        """
        Calculate learning rate with linear warmup + cosine decay.
        
        Args:
            step: Current step (0-indexed)
            warmup_steps: Number of warmup steps
            total_steps: Total number of training steps
            warmup_start_lr: Starting LR for warmup
            warmup_max_lr: Max LR at end of warmup
            final_lr: Final LR after cosine decay
        
        Returns:
            Learning rate for the current step
        """
        if step < warmup_steps:
            # Linear warmup: warmup_start_lr -> warmup_max_lr
            if warmup_steps == 0:
                return warmup_max_lr
            progress = step / warmup_steps
            return warmup_start_lr + progress * (warmup_max_lr - warmup_start_lr)
        else:
            # Cosine decay: warmup_max_lr -> final_lr
            decay_steps = total_steps - warmup_steps
            if decay_steps <= 0:
                return final_lr
            progress = (step - warmup_steps) / decay_steps
            progress = min(progress, 1.0)  # Clamp to [0, 1]
            # Cosine annealing
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return final_lr + (warmup_max_lr - final_lr) * cosine_decay
    
    def _set_lr(self, optimizer, lr: float):
        """Set learning rate for all parameter groups in optimizer."""
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    
    def _setup_logger(self, save_path: Optional[str] = None) -> logging.Logger:
        """
        Setup logger with both console and file handlers.
        
        Args:
            save_path: Directory to save log file (if None, only console logging)
        
        Returns:
            Configured logger instance
        """
        # Create logger with unique name for this pretrainer instance
        logger = logging.getLogger(f"JEPAPretrainer_{id(self)}")
        logger.setLevel(logging.INFO)
        
        # Remove any existing handlers
        logger.handlers = []
        
        # Create formatter
        formatter = logging.Formatter(
            fmt='%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler - always add
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler - add if save_path provided
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = os.path.join(save_path, f"training_log_{timestamp}.txt")
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            logger.info(f"Log file: {log_file}")
        
        return logger
    
    def _log_config(self, logger: logging.Logger, dataset_size: int, total_training_steps: int,
                    phase2_total_steps: int, print_every: int, save_every_steps: int,
                    num_epochs: int):
        """
        Log training configuration parameters.
        
        Args:
            logger: Logger instance
            dataset_size: Number of sequences in dataset
            total_training_steps: Total number of training steps
            phase2_total_steps: Number of steps in Phase 2
            print_every: Log frequency
            save_every_steps: Checkpoint save frequency
            num_epochs: Number of epochs
        """
        logger.info("=" * 70)
        logger.info("JEPA Pre-training Configuration")
        logger.info("=" * 70)
        
        logger.info("--- Model Configuration ---")
        pretrained = getattr(self.context_encoder, 'pretrained', True)
        logger.info(f"  Pretrained weights: {pretrained}")
        if not pretrained:
            logger.info("  -> Training from scratch (random initialization)")
        
        logger.info("--- Training Objectives ---")
        logger.info(f"  tokens_jepa: {self.tokens_jepa}")
        logger.info(f"  cls_jepa: {self.cls_jepa}")
        if self.cls_jepa:
            logger.info(f"    cls_predictor_type: {self.cls_predictor_type}")
        logger.info(f"  tokens_mlm: {self.tokens_mlm}")
        logger.info(f"  var_cov_loss: {self.var_cov_loss}")
        logger.info(f"  observe_var_loss: {self.observe_var_loss}")
        
        logger.info("--- Dataset & Batch Configuration ---")
        logger.info(f"  Dataset size: {dataset_size:,}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Gradient accumulation steps: {self.gradient_accumulation_steps}")
        logger.info(f"  Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        logger.info(f"  Max sequence length: {self.max_length}")
        logger.info(f"  Number of epochs: {num_epochs}")
        logger.info(f"  Total training steps: {total_training_steps:,}")
        
        logger.info("--- JEPA Parameters ---")
        logger.info(
            f"  Masking (linear schedule): max_num_regions {self.max_num_regions_start} -> {self.max_num_regions_end}, "
            f"min_ratio {self.min_mask_ratio_start} -> {self.min_mask_ratio_end}, "
            f"max_ratio {self.max_mask_ratio_start} -> {self.max_mask_ratio_end}"
        )
        logger.info(f"  EMA momentum: {self.ema_start} -> {self.ema_end}")
        logger.info(f"  EMA update every: {self.ema_update_every} steps")
        logger.info(f"  JEPA loss type: {self.jepa_loss_type}")
        
        logger.info("--- Collapse Prevention ---")
        logger.info(f"  Diversity loss weight: {self.diversity_loss_weight}")
        logger.info(f"  Diversity loss type: {self.diversity_loss_type}")
        logger.info(f"  Covariance loss weight: {self.covariance_loss_weight}")
        
        logger.info("--- Phase 1: Freeze Encoder ---")
        logger.info(f"  Freeze encoder steps: {self.freeze_encoder_steps}")
        logger.info(f"  Predictor LR: {self.freeze_encoder_lr}")
        
        logger.info("--- Phase 2: Full Training ---")
        logger.info(f"  Phase 2 total steps: {phase2_total_steps:,}")
        logger.info(f"  Warmup steps: {self.warmup_steps}")
        logger.info(f"  LR schedule: {self.warmup_start_lr} -> {self.warmup_max_lr} -> {self.final_lr}")
        
        logger.info("--- Optimizer & Logging ---")
        logger.info(f"  Optimizer: {self.optimizer_name}")
        if self.start_weight_decay == self.final_weight_decay:
            logger.info(f"  Weight decay: {self.start_weight_decay} (constant)")
        else:
            logger.info(f"  Weight decay: {self.start_weight_decay} -> {self.final_weight_decay} (cosine schedule)")
        # Note: weight_decay_filter_layers_list is ignored (all params get same weight decay)
        if self.seed is not None:
            logger.info(f"  Seed: {self.seed} (reproducible)")
        else:
            logger.info(f"  Seed: None (non-reproducible)")
        logger.info(f"  Log every: {print_every} steps")
        logger.info(f"  Save checkpoint every: {save_every_steps} steps")
        logger.info(f"  Device: {self.device}")
        
        # Log system info for cross-environment reproducibility tracking
        logger.info("--- System Info ---")
        import socket
        logger.info(f"  Hostname: {socket.gethostname()}")
        logger.info(f"  PyTorch version: {torch.__version__}")
        logger.info(f"  CUDA version: {torch.version.cuda}")
        cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'all')
        logger.info(f"  CUDA_VISIBLE_DEVICES: {cuda_visible}")
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            logger.info(f"  GPU count (visible): {gpu_count}")
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_mem = torch.cuda.get_device_properties(i).total_memory // (1024**3)
                logger.info(f"  GPU {i}: {gpu_name} ({gpu_mem}GB)")
        logger.info("=" * 70)
    
    def _get_collator(self):
        """Get JEPA data collator."""
        encoder_model_type = encoder_collator_model_type(self.context_encoder)
        return JEPACollator(
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            encoder_model_type=encoder_model_type,
        )
    
    def _update_target_encoder(self, momentum: float):
        """Update target encoder via EMA."""
        with torch.no_grad():
            for param_ctx, param_tgt in zip(
                self.context_encoder.parameters(),
                self.target_encoder.parameters()
            ):
                param_tgt.data.mul_(momentum).add_((1 - momentum) * param_ctx.data)
    
    def _set_dropout(self, module: nn.Module, enabled: bool = True, dropout_rate: float = 0.1):
        """Set all nn.Dropout layers to ``dropout_rate`` or 0 (used so diversity loss sees dropout-off activations)."""
        for child in module.modules():
            if isinstance(child, nn.Dropout):
                child.p = dropout_rate if enabled else 0.0
    
    def _apply_mask_to_input(
        self,
        input_ids: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply mask to input_ids by replacing target positions with [MASK] token.
        
        Args:
            input_ids: Original input token IDs [batch, seq_len]
            target_mask: Boolean mask indicating target positions [batch, seq_len]
        
        Returns:
            Masked input_ids with [MASK] tokens at target positions
        """
        masked_input_ids = input_ids.clone()
        mask_token_id = encoder_jepa_mask_token_id(self.context_encoder, self.tokenizer)
        masked_input_ids[target_mask] = mask_token_id
        return masked_input_ids
    
    def _forward_encoder(
        self,
        encoder,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            sequence_embeddings [batch, seq_len, hidden_dim], cls_embedding [batch, hidden_dim]
        """
        sequence_embeddings, cls_embedding = encoder.infer_sequence_to_sequence_representative(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        return sequence_embeddings, cls_embedding
    
    def _compute_full_input_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full-sequence (unmasked) encoder pass plus predictor CLS path. Used for diversity / covariance.

        Returns:
            Encoder seq embeddings, encoder rep embedding, predictor CLS rep embedding.
        """
        enc_embeddings, _ = self.context_encoder.forward(input_ids, attention_mask)
        enc_rep_emb = self.context_encoder.embeddings_to_representative(enc_embeddings, attention_mask)

        no_mask = torch.zeros_like(target_mask)
        predictor_module = self._get_module(self.predictor)
        pred_rep_emb = predictor_module.forward_cls_only(
            enc_embeddings, no_mask, attention_mask,
            embeddings_to_representative=self.context_encoder.embeddings_to_representative
        )

        return enc_embeddings, enc_rep_emb, pred_rep_emb
    
    def _compute_diversity_loss(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Scalar diversity loss: hinge / log variance, or cosine pairwise (see ``diversity_loss_type``)."""
        if self.diversity_loss_type == "hinge":
            return variance_loss(embeddings, log=False)
        elif self.diversity_loss_type == "log":
            return variance_loss(embeddings, log=True)
        elif self.diversity_loss_type == "cosine":
            return diversity_loss(embeddings)
        else:
            raise ValueError(f"Unknown diversity_loss_type: {self.diversity_loss_type}")
    
    def pretrain(
        self,
        sequences: Optional[List[str]] = None,
        file_path: Optional[str] = None,
        num_epochs: int = 1,
        save_path: Optional[str] = None,
        save_every_steps: int = 20000,
        print_every: int = 2500,
    ):
        """
        Pre-train the model using JEPA objectives.
        
        Two-phase training:
            Phase 1 (if freeze_encoder_steps > 0): Train predictor only with frozen encoder
            Phase 2: Full training with warmup + cosine decay
        
        Args:
            sequences: Deprecated - not used (dataset is loaded via self.get_dataset)
            file_path: Deprecated - not used (dataset is loaded via self.get_dataset)
            num_epochs: Number of training epochs
            save_path: Path to save checkpoints (also saves training log here)
            save_every_steps: Save checkpoint every N steps (default: 20000)
            print_every: Print/log loss every N iterations (default: 2500)
        
        Returns:
            dict: Training statistics
        """
        # Create dataset using polymorphic get_dataset method
        dataset = self.get_dataset(
            root_data_dir=self.root_data_dir,
            tokenizer=self.tokenizer,
            chunk_size=self.chunk_size or 512,
            data_config=self.data_config,
        )
        
        # Create data loader with explicit generator for reproducibility
        collator = self._get_collator()
        # Use a seeded generator for deterministic shuffling if seed is provided
        generator = None
        if self.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(self.seed)
        
        # Determine if we should shuffle based on dataset type
        # IterableDataset (open-genome2) doesn't support shuffle, regular Dataset (multi-species) does
        should_shuffle = not isinstance(dataset, IterableDataset)
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=should_shuffle,
            collate_fn=collator,
            num_workers=0,
            generator=generator,
        )
        
        # Calculate total training steps and dataset size
        # For IterableDataset, use underlying HuggingFace dataset size
        if isinstance(dataset, IterableDataset):
            # Use underlying dataset size (OpenGenome2SequenceDataset stores ds_len = len(hf_dataset))
            if hasattr(dataset, 'ds_len'):
                dataset_size = dataset.ds_len
                # Use full hf_dataset length - filtering happens during iteration
                steps_per_epoch = dataset.ds_len // (self.batch_size * self.gradient_accumulation_steps)
            else:
                dataset_size = 0  # Unknown size
                # Fallback: use a large estimate (will be updated during training)
                steps_per_epoch = 100000 // self.gradient_accumulation_steps
        else:
            dataset_size = len(dataset)
            steps_per_epoch = len(dataloader) // self.gradient_accumulation_steps
        
        total_training_steps = steps_per_epoch * num_epochs
        
        # Phase 2 steps (full training after freeze phase)
        phase2_total_steps = total_training_steps - self.freeze_encoder_steps
        if phase2_total_steps < 0:
            phase2_total_steps = 0
        
        # Training statistics
        stats = {
            'losses': [],
            'token_losses': [],
            'cls_losses': [],
            'mlm_losses': [],
            'learning_rates': [],
            'ema_momentums': [],
        }
        
        # Setup logger (console + file if save_path provided)
        logger = self._setup_logger(save_path)
        
        # Log configuration
        self._log_config(
            logger=logger,
            dataset_size=dataset_size,
            total_training_steps=total_training_steps,
            phase2_total_steps=phase2_total_steps,
            print_every=print_every,
            save_every_steps=save_every_steps,
            num_epochs=num_epochs,
        )
        
        # =====================================================================
        # Initialize training state
        # =====================================================================
        global_step = 0
        
        # Current phase tracking using named constants
        if self.freeze_encoder_steps > 0:
            current_phase = self.PHASE_FREEZE_ENCODER
        else:
            current_phase = self.PHASE_WARMUP if self.warmup_steps > 0 else self.PHASE_COSINE_DECAY
        
        # Initialize optimizer based on current phase
        if current_phase == self.PHASE_FREEZE_ENCODER:
            optimizer = self._get_predictor_optimizer(lr=self.freeze_encoder_lr)
            # Freeze encoder
            for param in self.context_encoder.parameters():
                param.requires_grad = False
            logger.info(f"Starting phase: {self.PHASE_FREEZE_ENCODER} - Encoder FROZEN, training predictor only")
        else:
            optimizer = self._get_full_optimizer(lr=self.warmup_start_lr)
            # Ensure encoder is trainable
            for param in self.context_encoder.parameters():
                param.requires_grad = True
            logger.info(f"Starting phase: {current_phase} - Full training (encoder + predictor)")
        
        # Initialize weight decay scheduler (cosine schedule from start_weight_decay to final_weight_decay)
        wd_scheduler = CosineWDSchedule(
            optimizer=optimizer,
            ref_wd=self.start_weight_decay,
            final_wd=self.final_weight_decay,
            T_max=total_training_steps
        )
        current_wd = self.start_weight_decay  # Track current weight decay for logging

        # Linear masking schedule (max_num_regions, min_mask_ratio, max_mask_ratio from start to end)
        masking_scheduler = LinearMaskingSchedule(
            T_max=total_training_steps,
            max_num_regions_start=self.max_num_regions_start,
            max_num_regions_end=self.max_num_regions_end,
            min_mask_ratio_start=self.min_mask_ratio_start,
            min_mask_ratio_end=self.min_mask_ratio_end,
            max_mask_ratio_start=self.max_mask_ratio_start,
            max_mask_ratio_end=self.max_mask_ratio_end,
        )
        
        # Training mode for predictor
        self.predictor.train()
        
        # Context encoder mode depends on phase
        if current_phase == self.PHASE_FREEZE_ENCODER:
            self.context_encoder.eval()  # Frozen, but we still forward through it
        else:
            self.context_encoder.train()
        
        # Target encoder stays in eval mode
        self.target_encoder.eval()
        
        # =====================================================================
        # Save initial checkpoint and evaluate (step 0)
        # =====================================================================
        if save_path:
            logger.info("Saving initial checkpoint (step 0)...")
            self.save_checkpoint(save_path, step=0)
            # Run downstream evaluation on initial checkpoint if configured
            if self.eval_data_dir:
                target_ckpt = os.path.join(save_path, "target_encoder_step_0.pt")
                logger.info("Running initial evaluation on untrained model...")
                self._evaluate_checkpoint(target_ckpt, step=0, logger=logger)
        
        # =====================================================================
        # Training loop
        # =====================================================================
        for epoch in range(num_epochs):
            total_loss = 0.0
            total_token_loss = 0.0
            total_cls_loss = 0.0
            total_mlm_loss = 0.0
            total_enc_div_loss = 0.0   # Encoder diversity loss
            total_pred_div_loss = 0.0  # Predictor diversity loss
            total_cov_loss = 0.0
            num_batches = 0
            
            progress_bar = tqdm(
                dataloader,
                desc=f"Epoch {epoch+1}/{num_epochs}",
                dynamic_ncols=True,
                leave=True,
                file=sys.stdout,
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                # =============================================================
                # Check for phase transition (FREEZE_ENCODER -> WARMUP)
                # =============================================================
                if current_phase == self.PHASE_FREEZE_ENCODER and global_step >= self.freeze_encoder_steps:
                    # Calculate losses at transition
                    transition_loss = total_loss / max(1, num_batches)
                    transition_token_loss = total_token_loss / max(1, num_batches)
                    transition_cls_loss = total_cls_loss / max(1, num_batches)
                    
                    next_phase = self.PHASE_WARMUP if self.warmup_steps > 0 else self.PHASE_COSINE_DECAY
                    
                    transition_enc_div_loss = total_enc_div_loss / max(1, num_batches)
                    transition_pred_div_loss = total_pred_div_loss / max(1, num_batches)
                    
                    logger.info("=" * 60)
                    logger.info(f"PHASE TRANSITION: {self.PHASE_FREEZE_ENCODER} -> {next_phase} at step {global_step}")
                    logger.info(f"  Loss at end of {self.PHASE_FREEZE_ENCODER}: {transition_loss:.6f}")
                    logger.info(f"  Token Loss: {transition_token_loss:.6f}")
                    logger.info(f"  CLS Loss: {transition_cls_loss:.6f}")
                    logger.info(f"  EncDiv Loss: {transition_enc_div_loss:.6f}")
                    logger.info(f"  PredDiv Loss: {transition_pred_div_loss:.6f}")
                    logger.info("=" * 60)
                    
                    current_phase = next_phase
                    
                    # Reset loss accumulators for accurate per-phase statistics
                    total_loss = 0.0
                    total_token_loss = 0.0
                    total_cls_loss = 0.0
                    total_mlm_loss = 0.0
                    total_enc_div_loss = 0.0
                    total_pred_div_loss = 0.0
                    total_cov_loss = 0.0
                    num_batches = 0
                    
                    # Unfreeze encoder
                    for param in self.context_encoder.parameters():
                        param.requires_grad = True
                    self.context_encoder.train()
                    
                    # Create new optimizer for full training
                    optimizer = self._get_full_optimizer(lr=self.warmup_start_lr)
                    
                    # Update WD scheduler with new optimizer (continue from current step)
                    wd_scheduler = CosineWDSchedule(
                        optimizer=optimizer,
                        ref_wd=self.start_weight_decay,
                        final_wd=self.final_weight_decay,
                        T_max=total_training_steps
                    )
                    wd_scheduler._step = global_step  # Continue from current step
                    
                    logger.info(f"Phase {current_phase}: Encoder UNFROZEN, full training starting")
                    logger.info(f"  Starting LR: {self.warmup_start_lr}")
                    logger.info(f"  (Loss statistics reset for accurate per-phase tracking)")
                
                # =============================================================
                # Calculate learning rate based on phase
                # =============================================================
                if current_phase in (self.PHASE_WARMUP, self.PHASE_COSINE_DECAY):
                    # Step within full training (after freeze phase)
                    phase2_step = global_step - self.freeze_encoder_steps
                    current_lr = self._get_cosine_lr(
                        step=phase2_step,
                        warmup_steps=self.warmup_steps,
                        total_steps=phase2_total_steps,
                        warmup_start_lr=self.warmup_start_lr,
                        warmup_max_lr=self.warmup_max_lr,
                        final_lr=self.final_lr,
                    )
                    self._set_lr(optimizer, current_lr)
                    
                    # Transition from WARMUP to COSINE_DECAY when warmup completes
                    if current_phase == self.PHASE_WARMUP and phase2_step >= self.warmup_steps:
                        warmup_end_loss = total_loss / max(1, num_batches)
                        warmup_end_token_loss = total_token_loss / max(1, num_batches)
                        warmup_end_cls_loss = total_cls_loss / max(1, num_batches)
                        warmup_end_enc_div_loss = total_enc_div_loss / max(1, num_batches)
                        warmup_end_pred_div_loss = total_pred_div_loss / max(1, num_batches)
                        
                        logger.info("=" * 60)
                        logger.info(f"PHASE TRANSITION: {self.PHASE_WARMUP} -> {self.PHASE_COSINE_DECAY} at step {global_step}")
                        logger.info(f"  Loss at end of {self.PHASE_WARMUP}: {warmup_end_loss:.6f}")
                        logger.info(f"  Token Loss: {warmup_end_token_loss:.6f}")
                        logger.info(f"  CLS Loss: {warmup_end_cls_loss:.6f}")
                        logger.info(f"  EncDiv Loss: {warmup_end_enc_div_loss:.6f}")
                        logger.info(f"  PredDiv Loss: {warmup_end_pred_div_loss:.6f}")
                        logger.info(f"  Max LR reached: {self.warmup_max_lr}")
                        logger.info(f"  Now starting cosine decay to {self.final_lr}")
                        logger.info("=" * 60)
                        
                        current_phase = self.PHASE_COSINE_DECAY
                        
                        # Reset loss accumulators for accurate per-phase statistics
                        total_loss = 0.0
                        total_token_loss = 0.0
                        total_cls_loss = 0.0
                        total_mlm_loss = 0.0
                        total_enc_div_loss = 0.0
                        total_pred_div_loss = 0.0
                        total_cov_loss = 0.0
                        num_batches = 0
                else:
                    # FREEZE_ENCODER phase: constant LR
                    current_lr = self.freeze_encoder_lr
                
                # =============================================================
                # Forward pass
                # =============================================================
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_size, seq_len = input_ids.shape

                # Update mask sampler with current step's scheduled values
                max_nr, min_r, max_r = masking_scheduler.get_values(global_step)
                self.mask_sampler.set_params(max_nr, min_r, max_r)
                
                # Sample target masks
                target_mask = self.mask_sampler.sample_batch_masks(
                    batch_size=batch_size,
                    seq_len=seq_len,
                    attention_mask=attention_mask,
                ).to(self.device)
                
                # Create masked input for context encoder
                context_input_ids = self._apply_mask_to_input(input_ids, target_mask)
                
                # Forward pass through target encoder (full sequence, no grad)
                with torch.no_grad():
                    target_embeddings, target_logits = self.target_encoder.forward(
                        input_ids, attention_mask
                    )
                    # Normalize over feature dimension (like I-JEPA)
                    target_seq_emb = F.layer_norm(
                        target_embeddings,
                        (target_embeddings.size(-1),)
                    )
                    # Extract sequence representative
                    target_rep_emb = self.target_encoder.embeddings_to_representative(target_seq_emb, attention_mask)
                
                # Forward pass through context encoder (masked sequence)
                # In FREEZE_ENCODER phase, encoder is frozen but we still need forward pass
                if current_phase == self.PHASE_FREEZE_ENCODER:
                    with torch.no_grad():
                        context_embeddings, context_logits = self.context_encoder.forward(
                            context_input_ids, attention_mask
                        )
                    context_seq_emb = context_embeddings.detach()
                    context_rep_emb = self.context_encoder.embeddings_to_representative(context_seq_emb, attention_mask).detach()
                else:
                    context_embeddings, context_logits = self.context_encoder.forward(
                        context_input_ids, attention_mask
                    )
                    context_seq_emb = context_embeddings
                    context_rep_emb = self.context_encoder.embeddings_to_representative(context_seq_emb, attention_mask)

                # Token auxiliary: MLM logits from masked forward, or NTP (causal) logits from unmasked forward
                # get_original_pretrain_method: DataParallel forwards unknown attrs to .module
                if not self.tokens_mlm:
                    mlm_logits = None
                else:
                    token_aux_is_ntp = (self.context_encoder.get_original_pretrain_method() == "NTP")
                    if token_aux_is_ntp:
                        if current_phase == self.PHASE_FREEZE_ENCODER:
                            with torch.no_grad():
                                _, mlm_logits = self.context_encoder.forward(
                                    input_ids, attention_mask
                                )
                            mlm_logits = mlm_logits.detach()
                        else:
                            _, mlm_logits = self.context_encoder.forward(
                                input_ids, attention_mask
                            )
                    else:
                        mlm_logits = context_logits.detach() if current_phase == self.PHASE_FREEZE_ENCODER else context_logits
                
                # =============================================================
                # Compute losses
                # =============================================================
                loss = 0.0
                token_loss_val = 0.0
                cls_loss_val = 0.0
                mlm_loss_val = 0.0
                enc_div_loss_val = 0.0   # Encoder diversity loss
                pred_div_loss_val = 0.0  # Predictor diversity loss
                cov_loss_val = 0.0
                
                pred_rep, pred_seq = self.predictor(
                    context_embeddings=context_seq_emb,
                    target_mask=target_mask,
                    attention_mask=attention_mask,
                    embeddings_to_representative=self.context_encoder.embeddings_to_representative,
                )

                if self.tokens_jepa and pred_seq is not None:
                    pred_masked = pred_seq[target_mask]
                    target_masked = target_seq_emb[target_mask]
                    token_loss = self.jepa_loss(pred_masked, target_masked)
                    loss = loss + token_loss
                    token_loss_val = token_loss.item()
                
                if self.cls_jepa and pred_rep is not None:
                    cls_loss = self.jepa_loss(pred_rep, target_rep_emb)
                    loss = loss + cls_loss
                    cls_loss_val = cls_loss.item()
                
                # tokens_mlm: cross-entropy on MLM logits (BERT-style) or NTP (HyenaDNA)
                if self.tokens_mlm and mlm_logits is not None:
                    if token_aux_is_ntp:
                        shift_logits = mlm_logits[:, :-1, :].contiguous()
                        shift_labels = input_ids[:, 1:].contiguous()
                        valid_next = attention_mask[:, 1:].bool()
                        labels_ntp = shift_labels.clone()
                        labels_ntp[~valid_next] = -100
                        mlm_loss = F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            labels_ntp.view(-1),
                            ignore_index=-100,
                        )
                    else:
                        mlm_labels = input_ids.clone()
                        mlm_labels[~target_mask] = -100
                        mlm_loss = F.cross_entropy(
                            mlm_logits.view(-1, mlm_logits.size(-1)),
                            mlm_labels.view(-1),
                            ignore_index=-100,
                        )
                    loss = loss + mlm_loss
                    mlm_loss_val = mlm_loss.item()
                
                # Diversity / covariance: extra full-sequence forward; dropout off for honest variance
                pred_div_cls_emb = None

                if self.var_cov_loss or self.observe_var_loss:
                    context_encoder = self._get_module(self.context_encoder)
                    self._set_dropout(context_encoder, enabled=False)
                    self._set_dropout(self.predictor, enabled=False)
                    
                    compute_with_grad = self.var_cov_loss and current_phase != self.PHASE_FREEZE_ENCODER

                    if compute_with_grad:
                        enc_div_embeddings, enc_div_rep_emb, pred_div_cls_emb = \
                            self._compute_full_input_embeddings(
                                input_ids, attention_mask, target_mask
                            )

                        if self.diversity_loss_weight > 0 and enc_div_rep_emb is not None:
                            enc_div_loss = self._compute_diversity_loss(enc_div_rep_emb)
                            pred_div_loss = self._compute_diversity_loss(pred_div_cls_emb) if pred_div_cls_emb is not None else 0.0
                            loss = loss + self.diversity_loss_weight * (enc_div_loss + pred_div_loss)
                            enc_div_loss_val = enc_div_loss.item()
                            pred_div_loss_val = pred_div_loss.item()
                        
                        if self.covariance_loss_weight > 0 and enc_div_rep_emb.size(0) > 1:
                            cov_loss = covariance_loss(enc_div_rep_emb)
                            loss = loss + self.covariance_loss_weight * cov_loss
                            cov_loss_val = cov_loss.item()
                    else:
                        with torch.no_grad():
                            enc_div_embeddings, enc_div_rep_emb, pred_div_cls_emb = \
                                self._compute_full_input_embeddings(
                                    input_ids, attention_mask, target_mask
                                )

                        enc_div_loss_val = self._compute_diversity_loss(enc_div_rep_emb).item()
                        if pred_div_cls_emb is not None:
                            pred_div_loss_val = self._compute_diversity_loss(pred_div_cls_emb).item()
                        if self.covariance_loss_weight > 0 and enc_div_rep_emb.size(0) > 1:
                            cov_loss_val = covariance_loss(enc_div_rep_emb).item()

                    self._set_dropout(context_encoder, enabled=True)
                    self._set_dropout(self.predictor, enabled=True)
                
                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                # =============================================================
                # Update weights and EMA
                # =============================================================
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    
                    # Update weight decay schedule
                    current_wd = wd_scheduler.step()
                    
                    # Update target encoder via EMA every ema_update_every steps
                    if global_step % self.ema_update_every == 0:
                        # Calculate EMA momentum for this step (based on total progress)
                        momentum = self.ema_start + global_step * (self.ema_end - self.ema_start) / max(1, total_training_steps)
                        momentum = min(momentum, self.ema_end)
                        
                        # Update target encoder via EMA (even in Phase 1)
                        self._update_target_encoder(momentum)
                    
                    global_step += 1
                    
                    # Save checkpoint every save_every_steps iterations
                    # NOTE: Must be inside the gradient accumulation block to avoid
                    # running multiple times for each microbatch while global_step is unchanged
                    if save_path and global_step > 0 and global_step % save_every_steps == 0:
                        self.save_checkpoint(save_path, global_step)
                        # Run downstream evaluation if configured
                        if self.eval_data_dir:
                            target_ckpt = os.path.join(save_path, f"target_encoder_step_{global_step}.pt")
                            self._evaluate_checkpoint(target_ckpt, global_step, logger)
                
                # =============================================================
                # Update stats and logging
                # =============================================================
                total_loss += loss.item() * self.gradient_accumulation_steps
                total_token_loss += token_loss_val
                total_cls_loss += cls_loss_val
                total_mlm_loss += mlm_loss_val
                total_enc_div_loss += enc_div_loss_val
                total_pred_div_loss += pred_div_loss_val
                total_cov_loss += cov_loss_val
                num_batches += 1
                
                avg_loss = total_loss / num_batches
                
                # Log loss every print_every iterations (and first iteration)
                if batch_idx == 0 or (batch_idx + 1) % print_every == 0:
                    phase_str = current_phase
                    avg_token_loss = total_token_loss / num_batches if num_batches > 0 else 0
                    avg_cls_loss = total_cls_loss / num_batches if num_batches > 0 else 0
                    avg_mlm_loss = total_mlm_loss / num_batches if num_batches > 0 else 0
                    avg_enc_div_loss = total_enc_div_loss / num_batches if num_batches > 0 else 0
                    avg_pred_div_loss = total_pred_div_loss / num_batches if num_batches > 0 else 0
                    
                    msg = f"Step {global_step:>7} | {phase_str} | Loss: {avg_loss:.6f} | LR: {current_lr:.2e} | WD: {current_wd:.2e}"
                    msg += f" | Mask: regions=1-{self.mask_sampler.max_num_regions}, ratio={self.mask_sampler.min_mask_ratio:.2f}-{self.mask_sampler.max_mask_ratio:.2f}"
                    if self.tokens_jepa:
                        msg += f" | Token: {avg_token_loss:.6f}"
                    if self.cls_jepa:
                        msg += f" | CLS: {avg_cls_loss:.6f}"
                    if self.tokens_mlm:
                        msg += f" | MLM: {avg_mlm_loss:.6f}"
                    if self.var_cov_loss or self.observe_var_loss:
                        msg += f" | EncDiv: {avg_enc_div_loss:.4f} | PredDiv: {avg_pred_div_loss:.4f}"
                    logger.info(msg)
                
                # Update progress bar
                phase_str = f"P{current_phase}"
                postfix = {'phase': phase_str, 'loss': f'{avg_loss:.4f}', 'lr': f'{current_lr:.2e}'}
                if self.tokens_jepa:
                    postfix['tok'] = f'{total_token_loss/num_batches:.4f}'
                if self.cls_jepa:
                    postfix['cls'] = f'{total_cls_loss/num_batches:.4f}'
                if self.tokens_mlm:
                    postfix['mlm'] = f'{total_mlm_loss/num_batches:.4f}'
                progress_bar.set_postfix(postfix)
            
            # End of epoch stats
            epoch_loss = total_loss / num_batches
            stats['losses'].append(epoch_loss)
            stats['token_losses'].append(total_token_loss / num_batches if num_batches > 0 else 0)
            stats['cls_losses'].append(total_cls_loss / num_batches if num_batches > 0 else 0)
            stats['mlm_losses'].append(total_mlm_loss / num_batches if num_batches > 0 else 0)
            stats['learning_rates'].append(current_lr)
            
            logger.info(f"Epoch {epoch+1}/{num_epochs} complete - Loss: {epoch_loss:.4f}, LR: {current_lr:.2e}, Phase: {current_phase}")
            
            # Save checkpoint at end of epoch
            if save_path:
                is_final = (epoch == num_epochs - 1)
                self.save_checkpoint(save_path, global_step, is_final=is_final)
                # Run downstream evaluation if configured
                if self.eval_data_dir:
                    suffix = "final" if is_final else f"step_{global_step}"
                    target_ckpt = os.path.join(save_path, f"target_encoder_{suffix}.pt")
                    self._evaluate_checkpoint(target_ckpt, global_step, logger)
        
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Total steps: {global_step:,}")
        logger.info(f"  Final loss: {stats['losses'][-1]:.6f}")
        if stats['token_losses']:
            logger.info(f"  Final token loss: {stats['token_losses'][-1]:.6f}")
        if stats['cls_losses']:
            logger.info(f"  Final CLS loss: {stats['cls_losses'][-1]:.6f}")
        if stats['mlm_losses']:
            logger.info(f"  Final MLM loss: {stats['mlm_losses'][-1]:.6f}")
        logger.info("=" * 60)
        
        return stats
    
    def _get_module(self, module: nn.Module) -> nn.Module:
        """Unwrap DataParallel module if needed."""
        if isinstance(module, nn.DataParallel):
            return module.module
        return module
    
    def save_checkpoint(
        self,
        save_path: str,
        step: int,
        is_final: bool = False,
    ):
        """
        Save checkpoints for all components.
        
        Saves separate files for:
        - context_encoder
        - target_encoder
        - predictor (unified transformer predictor)
        - training_state (optimizer, scheduler, step)
        """
        os.makedirs(save_path, exist_ok=True)
        
        suffix = "final" if is_final else f"step_{step}"
        
        # Save context encoder (entire model state_dict including MLM head)
        # Unwrap DataParallel if needed
        context_encoder = self._get_module(self.context_encoder)
        context_path = os.path.join(save_path, f"context_encoder_{suffix}.pt")
        
        # Build checkpoint dict - entire model state_dict and masking schedule params for resume
        context_ckpt = {
            'model_state_dict': context_encoder.state_dict(),
            'step': step,
            'max_num_regions_start': self.max_num_regions_start,
            'max_num_regions_end': self.max_num_regions_end,
            'min_mask_ratio_start': self.min_mask_ratio_start,
            'min_mask_ratio_end': self.min_mask_ratio_end,
            'max_mask_ratio_start': self.max_mask_ratio_start,
            'max_mask_ratio_end': self.max_mask_ratio_end,
        }
        
        torch.save(context_ckpt, context_path)
        
        # Save target encoder (entire model state_dict including MLM head)
        target_encoder = self._get_module(self.target_encoder)
        target_path = os.path.join(save_path, f"target_encoder_{suffix}.pt")
        torch.save({
            'model_state_dict': target_encoder.state_dict(),
            'step': step,
        }, target_path)
        
        # Save unified predictor (includes both MLP and attention sub-predictors)
        predictor = self._get_module(self.predictor)
        predictor_path = os.path.join(save_path, f"predictor_{suffix}.pt")
        torch.save({
            'model_state_dict': predictor.state_dict(),
            'step': step,
        }, predictor_path)
        
        print(f"Saved checkpoint at step {step} to {save_path}")
    
    def _evaluate_checkpoint(self, checkpoint_path: str, step: int, logger: logging.Logger):
        """
        Run evaluation tasks on a saved checkpoint.
        
        Uses gfmbench_api tasks (same API as run_benchmark.py) for three
        lightweight checks: GUE promoter, GUE splice, BendVEP expression.
        
        This method ensures deterministic evaluation by re-seeding before each
        task, ensuring reproducible results for model/projection initialization
        and DataLoader shuffling regardless of when evaluation is called during training.
        
        Args:   
            checkpoint_path: Path to the target encoder checkpoint file
            step: Current training step (for logging)
            logger: Logger instance for recording final results
        """
        # Lazy imports to avoid circular dependencies and heavy benchmark deps at module import time
        from gfmbench_api.tasks.concrete.bend_vep_expression_task import BendVEPExpression
        from gfmbench_api.tasks.concrete.gue_promoter_all_task import GuePromoterAllTask
        from gfmbench_api.tasks.concrete.gue_splice_site_task import GueSpliceSiteTask

        from ..finetune import GLMFinetuner
        from torch.utils.data import DataLoader

        root = self.eval_data_dir
        task_config = {
            "max_sequence_length": self.max_length,
            "batch_size": 32,
            "max_num_samples": self.eval_max_num_samples,
            "disable_safe_model_call": self.eval_disable_safe_model_call,
        }

        # Fine-tuning parameters (aligned with run_benchmark.py defaults)
        training_params = {
            "num_epochs": 3,
            "lr": 3e-5,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "only_proj_layer": True,
            "batch_size": 32,
        }

        # Lightweight checkpoint eval (same 3 tasks as before; implementations from gfmbench_api)
        tasks = [
            GuePromoterAllTask(root_data_dir_path=root, task_config=task_config),
            GueSpliceSiteTask(root_data_dir_path=root, task_config=task_config),
            BendVEPExpression(root_data_dir_path=root, task_config=task_config),
        ]
        
        all_scores = {}
        num_tasks = len(tasks)
        
        print(f"\n{'='*60}")
        print(f"[Eval @ step {step}] Running {num_tasks} evaluation tasks...")
        if self.seed is not None:
            print(f"[Eval @ step {step}] Using seed={self.seed} for deterministic evaluation")
        print(f"{'='*60}")
        
        for i, task in enumerate(tasks, 1):
            task_name = task.get_task_name()
            task_attrs = task.get_task_attributes()
            has_finetuning_data = task_attrs.get("has_finetuning_data", False)
            
            print(f"\n[Task {i}/{num_tasks}] {task_name}...")
            
            try:
                # Re-seed before each task for deterministic model/projection initialization
                # This ensures that projection layer initialization is deterministic
                if self.seed is not None:
                    random.seed(self.seed)
                    np.random.seed(self.seed)
                    torch.manual_seed(self.seed)
                    torch.cuda.manual_seed(self.seed)
                    torch.cuda.manual_seed_all(self.seed)
                
                # Load fresh model for each task - use stored model class
                eval_model = self.model_class(
                    device=self.device,
                    max_length=self.max_length,
                    pretrained=True,  # We'll override from checkpoint
                    **self.model_init_kwargs,
                )
                if self.model_init_kwargs:
                    print(f"[Task {i}/{num_tasks}] Eval model kwargs: {self.model_init_kwargs}")
                
                eval_model.load_checkpoint(checkpoint_path)
                
                if has_finetuning_data:
                    # Fine-tune for supervised tasks
                    num_labels = task_attrs["num_labels"]
                    is_variant_effect = task_attrs.get("is_variant_effect_prediction", False)
                    
                    train_dataset = task.get_finetune_dataset()
                    
                    # Create seeded generator for deterministic DataLoader shuffling
                    generator = None
                    if self.seed is not None:
                        generator = torch.Generator()
                        generator.manual_seed(self.seed)
                    
                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=training_params.get("batch_size", 32),
                        shuffle=True,
                        generator=generator  # Use seeded generator for deterministic shuffling
                    )
                    
                    finetuner = GLMFinetuner(
                        model=eval_model,
                        train_loader=train_loader,
                        hidden_dim=eval_model.get_hidden_dim(),
                        num_labels=num_labels,
                        num_epochs=training_params["num_epochs"],
                        lr=training_params["lr"],
                        optimizer_name=training_params["optimizer"],
                        weight_decay=training_params["weight_decay"],
                        only_proj_layer=training_params["only_proj_layer"],
                        is_variant_effect_prediction=is_variant_effect,
                        device=self.device
                    )
                    test_model = finetuner.fine_tune()
                else:
                    # Zero-shot evaluation
                    test_model = eval_model
                
                # Evaluate
                test_model.eval()
                scores = task.eval_test_set(test_model)
                
                all_scores[task_name] = scores
                logger.info(f"[Eval @ step {step}] {task_name}: {scores}")
                print(f"[Task {i}/{num_tasks}] {task_name} scores: {scores}")
                
            except Exception as e:
                print(f"[Task {i}/{num_tasks}] {task_name} failed: {e}")
                logger.warning(f"[Eval @ step {step}] {task_name} failed: {e}")
                all_scores[task_name] = None
        
        print(f"\n{'='*60}")
        print(f"[Eval @ step {step}] All {num_tasks} tasks complete")
        print(f"{'='*60}\n")
        
        return all_scores
    
    def load_checkpoint(
        self,
        save_path: str,
        step: Optional[int] = None,
        load_predictors: bool = True,
    ):
        """
        Load checkpoints for all components.
        
        Args:
            save_path: Path to checkpoint directory
            step: Step number to load (None for 'final')
            load_predictors: Whether to load predictor weights
        """
        suffix = "final" if step is None else f"step_{step}"
        
        # Load context encoder (unwrap DataParallel if needed)
        context_path = os.path.join(save_path, f"context_encoder_{suffix}.pt")
        if os.path.exists(context_path):
            state = torch.load(context_path, map_location=self.device)
            context_encoder = self._get_module(self.context_encoder)
            context_encoder.load_state_dict(state['model_state_dict'], strict=False)
            # Restore masking schedule params if present (for consistent resume)
            if 'max_num_regions_start' in state:
                self.max_num_regions_start = state['max_num_regions_start']
                self.max_num_regions_end = state['max_num_regions_end']
                self.min_mask_ratio_start = state['min_mask_ratio_start']
                self.min_mask_ratio_end = state['min_mask_ratio_end']
                self.max_mask_ratio_start = state['max_mask_ratio_start']
                self.max_mask_ratio_end = state['max_mask_ratio_end']
            print(f"Loaded context encoder from {context_path}")
        
        # Load target encoder (unwrap DataParallel if needed)
        target_path = os.path.join(save_path, f"target_encoder_{suffix}.pt")
        if os.path.exists(target_path):
            state = torch.load(target_path, map_location=self.device)
            target_encoder = self._get_module(self.target_encoder)
            target_encoder.load_state_dict(state['model_state_dict'], strict=False)
            print(f"Loaded target encoder from {target_path}")
        
        if load_predictors:
            # Load unified predictor (includes both MLP and attention sub-predictors)
            predictor_path = os.path.join(save_path, f"predictor_{suffix}.pt")
            if os.path.exists(predictor_path):
                state = torch.load(predictor_path, map_location=self.device)
                predictor = self._get_module(self.predictor)
                predictor.load_state_dict(state['model_state_dict'])
                print(f"Loaded predictor from {predictor_path}")
    
    def get_context_encoder(self):
        """Get the context encoder."""
        return self.context_encoder
    
    def get_target_encoder(self):
        """Get the target encoder."""
        return self.target_encoder

