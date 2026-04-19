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
Unified predictor for JEPA training.

Implements a wrapper that handles both MLP and Transformer-based prediction
for JEPA objectives.
"""

from typing import Optional, Tuple, Callable

import torch
import torch.nn as nn

from .mlp import PredictorMLP
from .transformer import TransformerPredictor


class JEPAPredictor(nn.Module):
    """
    Unified predictor wrapper for JEPA that handles both MLP and Attention prediction.
    
    Receives full sequence embeddings from the context encoder and routes them
    appropriately based on the prediction configuration.
    
    Prediction logic:
        - cls_predictor_type="mlp" + tokens_jepa=False: MLP for CLS only
        - cls_predictor_type="mlp" + tokens_jepa=True: MLP for CLS + Attention for tokens
        - cls_predictor_type="attention": Attention for everything, extract CLS from output
    """
    
    def __init__(
        self,
        embed_dim: int,
        predictor_embed_dim: Optional[int] = None,
        predictor_depth: int = 6,
        predictor_num_heads: int = 12,
        max_seq_len: int = 512,
        cls_predictor_type: str = "attention",
        cls_jepa: bool = True,
        tokens_jepa: bool = True,
    ):
        """
        Args:
            embed_dim: Embedding dimension from encoder
            predictor_embed_dim: Internal predictor dimension (default: embed_dim // 2)
            predictor_depth: Number of layers
            predictor_num_heads: Attention heads (for attention predictor)
            max_seq_len: Maximum sequence length
            cls_predictor_type: "mlp" or "attention" for CLS prediction
            cls_jepa: Whether CLS prediction is enabled
            tokens_jepa: Whether token prediction is enabled
        """
        super().__init__()
        
        self.cls_predictor_type = cls_predictor_type
        self.cls_jepa = cls_jepa
        self.tokens_jepa = tokens_jepa
        
        # Build attention predictor if needed (for tokens, or for CLS when type="attention")
        need_attention = tokens_jepa or cls_predictor_type == "attention"
        if need_attention:
            self.attention_predictor = TransformerPredictor(
                embed_dim=embed_dim,
                predictor_embed_dim=predictor_embed_dim,
                depth=predictor_depth,
                num_heads=predictor_num_heads,
                max_seq_len=max_seq_len,
            )
        else:
            self.attention_predictor = None
        
        # Build MLP predictor if needed (only when cls_jepa=True and type="mlp")
        if cls_jepa and cls_predictor_type == "mlp":
            self.mlp_predictor = PredictorMLP(
                embed_dim=embed_dim,
                hidden_dim=embed_dim * 2,
                num_layers=predictor_depth,
            )
        else:
            self.mlp_predictor = None
    
    def forward(
        self,
        context_embeddings: torch.Tensor,
        target_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        embeddings_to_representative: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass through the predictor.
        
        Args:
            context_embeddings: [B, L, D] from context encoder
            target_mask: [B, L] mask for target regions
            attention_mask: [B, L] padding mask
            embeddings_to_representative: Method to convert sequence embeddings to representative
        
        Returns:
            cls_pred: [B, D] predicted representative embedding, or None if cls_jepa=False
            token_pred: [B, L, D] predicted token embeddings, or None if tokens_jepa=False
        """
        cls_pred = None
        token_pred = None
        
        if self.cls_predictor_type == "mlp" and self.cls_jepa:
            # MLP path for CLS
            cls_emb = embeddings_to_representative(context_embeddings, attention_mask)  # [B, D]
            cls_pred = self.mlp_predictor(cls_emb)  # [B, D]
            
            # Attention for tokens if needed
            if self.tokens_jepa and self.attention_predictor is not None:
                token_pred = self.attention_predictor(
                    context_embeddings, target_mask, attention_mask
                )  # [B, L, D]
        else:
            # Attention path for everything
            if self.attention_predictor is not None:
                seq_pred = self.attention_predictor(
                    context_embeddings, target_mask, attention_mask
                )  # [B, L, D]
                
                if self.cls_jepa:
                    cls_pred = embeddings_to_representative(seq_pred, attention_mask)  # [B, D]
                if self.tokens_jepa:
                    token_pred = seq_pred  # [B, L, D]
        
        return cls_pred, token_pred
    
    def forward_cls_only(
        self,
        context_embeddings: torch.Tensor,
        target_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        embeddings_to_representative: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        Forward pass for representative prediction only (used in diversity loss computation).
        
        Args:
            context_embeddings: [B, L, D] from context encoder
            target_mask: [B, L] mask for target regions
            attention_mask: [B, L] padding mask
            embeddings_to_representative: Method to convert sequence embeddings to representative
        
        Returns:
            cls_pred: [B, D] predicted representative embedding
        """
        if not self.cls_jepa:
            return None
        
        if self.cls_predictor_type == "mlp" and self.mlp_predictor is not None:
            # MLP path
            cls_emb = embeddings_to_representative(context_embeddings, attention_mask)
            return self.mlp_predictor(cls_emb)
        elif self.attention_predictor is not None:
            # Attention path - need full forward pass, extract representative
            seq_pred = self.attention_predictor(
                context_embeddings, target_mask, attention_mask
            )
            return embeddings_to_representative(seq_pred, attention_mask)
        
        return None
