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
Data collation utilities for JEPA training.

Includes collators for uniform token length per batch to prevent padding variance.
"""

import random
from typing import Any, Dict, List, Optional

import torch


class JEPACollator:
    """
    Collator for JEPA training with uniform token length per batch.
    
    To prevent the model from exploiting padding patterns to satisfy variance loss,
    this collator ensures all sequences in a batch have the same number of valid tokens:
    
    1. Tokenize all sequences (which may produce different token counts)
    2. Sample a random target length L ∈ [min_tokens, max_tokens] for this batch
    3. Truncate ALL sequences to exactly L tokens
    4. Pad to max_length so the model sees padding tokens
    
    This eliminates padding variance within batches - any embedding variance must
    come from actual sequence content, not padding patterns.
    """
    
    def __init__(
        self,
        tokenizer: Any,
        max_length: int = 512,
        min_tokens: int = 100,
        max_tokens: Optional[int] = None,
        uniform_length: bool = True,
        encoder_model_type: str = "DNABERT-2",
    ):
        """
        Args:
            tokenizer: The tokenizer to use
            max_length: Maximum sequence length for padding (default: 512)
            min_tokens: Minimum number of tokens to keep (default: 100)
            max_tokens: Maximum number of tokens to keep (default: max_length, or chunk_size for NTv3)
            uniform_length: If True, all sequences in batch have same valid token count
            encoder_model_type: "DNABERT-2", "NTv3", or "HyenaDNA" (Hyena uses same chunk/pad rules as NTv3)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_tokens = min_tokens
        # If max_tokens not provided, use max_length (DNABERT-2 behavior)
        # For NTv3, this should be set to chunk_size by the caller
        self.max_tokens = max_tokens if max_tokens is not None else max_length
        self.uniform_length = uniform_length
        self.encoder_model_type = encoder_model_type
    
    def __call__(self, sequences: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize sequences with uniform token length per batch.
        
        Returns:
            dict with input_ids, attention_mask
        """
        if not self.uniform_length:
            # Original behavior: variable token lengths
            encoded = self.tokenizer(
                sequences,
                return_tensors="pt",
                padding='max_length',
                truncation=True,
                max_length=self.max_length,
                return_attention_mask=True,  # Explicitly request attention mask
            )
            return {
                'input_ids': encoded['input_ids'],
                'attention_mask': encoded['attention_mask'],
            }
        
        # Step 1: Tokenize without padding (to get actual token counts)
        encoded = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,  # Pad to batch max first
            truncation=True,
            max_length=self.max_length * 2,  # Allow longer for truncation
            return_attention_mask=True,  # Explicitly request attention mask
        )
        
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        batch_size, seq_len = input_ids.shape
        
        # Step 2: Find the minimum valid token count in this batch
        valid_counts = attention_mask.sum(dim=1)  # [batch_size]
        min_valid = valid_counts.min().item()
        
        # Step 3: For NTv3, extract chunk_size from sequence DNA length
        # Sequences are pre-chunked, so their DNA length is the chunk_size
        if self.encoder_model_type in ("NTv3", "HyenaDNA") and sequences:
            # Get DNA sequence length (before tokenization) - this is the chunk_size
            # All sequences in batch should have same length (pre-chunked)
            chunk_size_dna = len(sequences[0]) if sequences else self.max_length
            # Use chunk_size as max_tokens for NTv3 / Hyena (single-nucleotide chunks)
            effective_max_tokens = chunk_size_dna
        else:
            # DNABERT-2: use configured max_tokens
            effective_max_tokens = self.max_tokens
        
        # Step 4: Sample a random target length for this batch
        # Clamp to ensure we don't exceed available tokens
        sample_max = min(effective_max_tokens, min_valid)
        sample_min = min(self.min_tokens, sample_max)
        target_length = random.randint(sample_min, sample_max)
        
        # Step 5: Truncate all sequences to exactly target_length tokens
        # Keep first target_length tokens (includes [CLS])
        truncated_ids = input_ids[:, :target_length]
        truncated_mask = torch.ones(batch_size, target_length, dtype=attention_mask.dtype)
        
        # Step 6: Determine final length based on model type
        if self.encoder_model_type in ("NTv3", "HyenaDNA"):
            # Pad to nearest multiple of 128, but not exceed max_length
            pad_to_length = ((target_length + 127) // 128) * 128
            final_length = min(pad_to_length, self.max_length)
        else:
            # DNABERT-2: Truncate/pad to max_length
            final_length = self.max_length
        
        # Step 7: Truncate if target_length exceeds final_length, or pad if less
        if target_length > final_length:
            # Truncate to final_length
            final_ids = truncated_ids[:, :final_length]
            final_mask = truncated_mask[:, :final_length]
        elif target_length < final_length:
            # Pad to final_length
            pad_length = final_length - target_length
            pad_token_id = self.tokenizer.pad_token_id
            
            # Pad input_ids with pad_token_id
            padding_ids = torch.full((batch_size, pad_length), pad_token_id, dtype=input_ids.dtype)
            final_ids = torch.cat([truncated_ids, padding_ids], dim=1)
            
            # Pad attention_mask with 0s
            padding_mask = torch.zeros(batch_size, pad_length, dtype=attention_mask.dtype)
            final_mask = torch.cat([truncated_mask, padding_mask], dim=1)
        else:
            # target_length == final_length, no padding/truncation needed
            final_ids = truncated_ids
            final_mask = truncated_mask
        
        return {
            'input_ids': final_ids,
            'attention_mask': final_mask,
        }
