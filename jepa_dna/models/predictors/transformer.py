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
Transformer predictor for JEPA training.

Implements a transformer-based predictor for predicting target representations
from context representations using attention mechanisms.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def get_1d_sincos_pos_embed(embed_dim: int, max_len: int) -> np.ndarray:
    """
    Generate 1D sinusoidal positional embeddings.
    
    Args:
        embed_dim: Dimension of the embeddings
        max_len: Maximum sequence length
    
    Returns:
        pos_embed: [max_len, embed_dim] positional embeddings
    """
    position = np.arange(max_len, dtype=np.float32)[:, np.newaxis]  # [max_len, 1]
    
    # Create dimension indices
    dim_indices = np.arange(embed_dim, dtype=np.float32)  # [embed_dim]
    
    # Compute the divisor term: 10000^(2i/d)
    div_term = np.exp(dim_indices * (-np.log(10000.0) / embed_dim))  # [embed_dim]
    
    # Compute positional embeddings
    pos_embed = np.zeros((max_len, embed_dim), dtype=np.float32)
    pos_embed[:, 0::2] = np.sin(position * div_term[0::2])  # Even dimensions: sin
    pos_embed[:, 1::2] = np.cos(position * div_term[1::2])  # Odd dimensions: cos
    
    return pos_embed


class TransformerPredictor(nn.Module):
    """
    Transformer-based predictor for JEPA objectives.
    
    Similar to I-JEPA's VisionTransformerPredictor, adapted for 1D DNA sequences.
    Uses re-masking and positional embeddings to enable position-aware predictions.
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        predictor_embed_dim: Optional[int] = None,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 512,
        dropout: float = 0.0,
    ):
        """
        Args:
            embed_dim: Dimension of input/output embeddings (from encoder)
            predictor_embed_dim: Internal predictor dimension (default: embed_dim // 2)
            depth: Number of transformer layers (default: 6)
            num_heads: Number of attention heads (default: 12)
            mlp_ratio: MLP hidden dimension ratio (default: 4.0)
            max_seq_len: Maximum sequence length (default: 512)
            dropout: Dropout rate (default: 0.0)
        """
        super().__init__()
        
        if predictor_embed_dim is None:
            predictor_embed_dim = embed_dim // 2
        
        self.embed_dim = embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.max_seq_len = max_seq_len
        
        # Project from encoder dimension to predictor dimension
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        
        # Learnable mask token for re-masking
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        
        # 1D sinusoidal positional embeddings (frozen)
        self.predictor_pos_embed = nn.Parameter(
            torch.zeros(1, max_seq_len, predictor_embed_dim),
            requires_grad=False
        )
        pos_embed = get_1d_sincos_pos_embed(predictor_embed_dim, max_seq_len)
        self.predictor_pos_embed.data.copy_(torch.from_numpy(pos_embed).unsqueeze(0))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=predictor_embed_dim,
            nhead=num_heads,
            dim_feedforward=int(predictor_embed_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm architecture
        )
        self.predictor_blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
        )
        
        # Final layer norm
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        
        # Project back to encoder dimension
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with truncated normal distribution."""
        # Initialize mask token
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        
        # Initialize linear layers
        nn.init.trunc_normal_(self.predictor_embed.weight, std=0.02)
        nn.init.zeros_(self.predictor_embed.bias)
        nn.init.trunc_normal_(self.predictor_proj.weight, std=0.02)
        nn.init.zeros_(self.predictor_proj.bias)
    
    def forward(
        self,
        context_embeddings: torch.Tensor,
        target_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the transformer predictor.
        
        Args:
            context_embeddings: Output from context encoder [batch, seq_len, embed_dim]
            target_mask: Boolean mask indicating positions that were masked in input
                         [batch, seq_len], True = position was masked (needs re-masking)
            attention_mask: Padding mask [batch, seq_len], 1 = valid token, 0 = padding
        
        Returns:
            Predicted embeddings for all positions [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = context_embeddings.shape
        
        # Step 1: Project to predictor dimension (half size)
        x = self.predictor_embed(context_embeddings)  # [batch, seq_len, predictor_dim]
        
        # Step 2: Re-mask - replace masked positions with learnable mask token
        # Expand mask token to match shape
        mask_token_expanded = self.mask_token.expand(batch_size, seq_len, -1)
        
        # Where target_mask is True, use mask_token; otherwise keep projected embedding
        target_mask_expanded = target_mask.unsqueeze(-1)  # [batch, seq_len, 1]
        x = torch.where(target_mask_expanded, mask_token_expanded, x)
        
        # Step 3: Add positional embeddings (AFTER re-masking)
        x = x + self.predictor_pos_embed[:, :seq_len, :]
        
        # Step 4: Forward through transformer blocks
        # Convert attention_mask to transformer format: True = ignore (padding)
        src_key_padding_mask = (attention_mask == 0)  # [batch, seq_len]
        
        x = self.predictor_blocks(x, src_key_padding_mask=src_key_padding_mask)
        
        # Step 5: Apply final layer norm
        x = self.predictor_norm(x)
        
        # Step 6: Project back to original dimension
        x = self.predictor_proj(x)  # [batch, seq_len, embed_dim]
        
        return x
