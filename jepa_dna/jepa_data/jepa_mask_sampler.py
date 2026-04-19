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
Mask sampling utilities for JEPA training.

Includes utilities for sampling target regions for masked prediction.
"""

import random
from typing import List, Optional

import torch


class DNAMaskSampler:
    """
    Samples target regions for JEPA training.
    
    Samples 1 to max_num_regions contiguous regions that together
    cover min_mask_ratio to max_mask_ratio of the sequence.
    """
    
    def __init__(
        self,
        max_num_regions: int = 3,
        min_mask_ratio: float = 0.2,
        max_mask_ratio: float = 0.4,
    ):
        """
        Args:
            max_num_regions: Maximum number of target regions per sequence
            min_mask_ratio: Minimum fraction of sequence to mask (default: 0.2)
            max_mask_ratio: Maximum fraction of sequence to mask (default: 0.4)
        """
        self.max_num_regions = max_num_regions
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio

    def set_params(
        self,
        max_num_regions: int,
        min_mask_ratio: float,
        max_mask_ratio: float,
    ) -> None:
        """Set masking parameters (e.g. from a scheduler)."""
        self.max_num_regions = max_num_regions
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio

    def sample_mask(
        self,
        seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Sample a target mask for a single sequence.
        
        Args:
            seq_len: Length of the tokenized sequence
            attention_mask: Optional attention mask to respect padding
        
        Returns:
            Boolean tensor of shape [seq_len] where True indicates target positions
        """
        # Determine valid positions (exclude CLS at 0, SEP at end, and padding)
        if attention_mask is not None:
            valid_length = attention_mask.sum().item()
        else:
            valid_length = seq_len
        
        # Exclude CLS (position 0) and SEP (last valid position)
        maskable_start = 1
        maskable_end = valid_length - 1
        maskable_length = maskable_end - maskable_start
        
        if maskable_length <= 0:
            # Sequence too short, return empty mask
            return torch.zeros(seq_len, dtype=torch.bool)
        
        # Sample total mask ratio
        total_mask_ratio = random.uniform(self.min_mask_ratio, self.max_mask_ratio)
        total_mask_tokens = int(maskable_length * total_mask_ratio)
        
        if total_mask_tokens <= 0:
            return torch.zeros(seq_len, dtype=torch.bool)
        
        # Sample number of target regions (1 to max_num_regions)
        num_regions = random.randint(1, self.max_num_regions)
        
        # Distribute tokens across regions
        tokens_per_region = self._distribute_tokens(total_mask_tokens, num_regions)
        
        # Sample independent region positions (regions CAN overlap)
        mask = torch.zeros(seq_len, dtype=torch.bool)
        
        for region_tokens in tokens_per_region:
            # Sample random start position for this region
            max_start = maskable_end - region_tokens
            if max_start <= maskable_start:
                continue
            
            start_pos = random.randint(maskable_start, max_start)
            
            # Mark positions in mask (overlapping regions just OR together)
            mask[start_pos:start_pos + region_tokens] = True
        
        return mask
    
    def sample_batch_masks(
        self,
        batch_size: int,
        seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Sample target masks for a batch of sequences.
        
        Args:
            batch_size: Number of sequences in batch
            seq_len: Length of tokenized sequences
            attention_mask: Optional attention mask [batch_size, seq_len]
        
        Returns:
            Boolean tensor of shape [batch_size, seq_len] indicating target positions
        """
        masks = []
        for i in range(batch_size):
            attn_mask = attention_mask[i] if attention_mask is not None else None
            mask = self.sample_mask(seq_len, attn_mask)
            masks.append(mask)
        
        return torch.stack(masks)
    
    def _distribute_tokens(self, total_tokens: int, num_regions: int) -> List[int]:
        """Distribute total tokens across regions with some randomness."""
        if num_regions == 1:
            return [total_tokens]
        
        # Random distribution with minimum of 1 token per region
        tokens_per_region = []
        remaining = total_tokens
        
        for i in range(num_regions - 1):
            # Each remaining region needs at least 1 token
            min_tokens = 1
            max_tokens = remaining - (num_regions - i - 1)
            
            if max_tokens <= min_tokens:
                tokens_per_region.append(min_tokens)
                remaining -= min_tokens
            else:
                tokens = random.randint(min_tokens, max_tokens)
                tokens_per_region.append(tokens)
                remaining -= tokens
        
        tokens_per_region.append(remaining)
        random.shuffle(tokens_per_region)
        
        return tokens_per_region
