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
MLP predictor for JEPA training.

Implements a multi-layer perceptron predictor for predicting target representations
from context representations.
"""

from typing import Optional

import torch
import torch.nn as nn


class PredictorMLP(nn.Module):
    """
    MLP predictor for JEPA objectives (GENE-JEPA style with LayerNorm).
    
    Used for both token-level and CLS-level prediction.
    Predicts target representations from context representations.
    
    Architecture (matching GENE-JEPA):
        LayerNorm -> Linear -> GELU -> LayerNorm -> [Linear -> GELU]* -> Linear -> LayerNorm
    """
    
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
    ):
        """
        Args:
            embed_dim: Dimension of input/output embeddings
            hidden_dim: Hidden layer dimension (default: 2 * embed_dim)
            num_layers: Number of hidden layers (default: 2)
        """
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = embed_dim * 2
        
        # Input LayerNorm
        layers = [nn.LayerNorm(embed_dim)]
        
        if num_layers <= 1:
            # Single layer case: Linear -> LayerNorm
            layers.append(nn.Linear(embed_dim, embed_dim))
            layers.append(nn.LayerNorm(embed_dim))
        else:
            # First hidden layer: Linear -> GELU -> LayerNorm
            layers.append(nn.Linear(embed_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(hidden_dim))
            
            # Intermediate hidden layers: Linear -> GELU (no LayerNorm)
            for i in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
            
            # Output layer: Linear -> LayerNorm
            layers.append(nn.Linear(hidden_dim, embed_dim))
            layers.append(nn.LayerNorm(embed_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input representations. Can be:
               - Token representations: [num_masked, embed_dim] or [batch, seq_len, embed_dim]
               - CLS representations: [batch, embed_dim]
        
        Returns:
            Predicted representations, same shape as input
        """
        return self.mlp(x)
