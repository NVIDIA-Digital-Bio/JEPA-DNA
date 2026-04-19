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

"""JEPA losses: VICReg-style variance/covariance/diversity and cosine prediction loss."""

import torch
import torch.nn.functional as F


def variance_loss(embeddings: torch.Tensor, eps: float = 1e-4, target_std: float = 1.0, log: bool = True) -> torch.Tensor:
    """
    Compute variance regularization loss (from VICReg).
    
    Encourages the embeddings to have non-zero variance (prevents collapse).
    
    Args:
        embeddings: Tensor of shape [batch, embed_dim] or [num_tokens, embed_dim]
        eps: Small constant for numerical stability
        target_std: Target standard deviation (default: 1.0)
        log: If True, use log-based loss with non-vanishing gradients.
             If False, use hinge-based loss (original VICReg formulation).
    
    Returns:
        Variance loss (scalar). Lower when std is close to or above target_std.
        
    Log-based gradient behavior (log=True):
        - At std=1.0: gradient ≈ -1 (similar to hinge)
        - At std=0.1: gradient ≈ -10 (10x stronger than hinge)
        - At std=0.01: gradient ≈ -100 (100x stronger, can recover from near-collapse)
        
    Hinge-based gradient behavior (log=False):
        - Constant gradient of -1 when std < target_std
        - Zero gradient when std >= target_std
    """
    # Compute std across the batch dimension
    std = embeddings.std(dim=0)  # [embed_dim]
    
    if log:
        # Log-based loss: strong gradient as std → 0, enabling collapse recovery
        var_loss = F.relu(-torch.log(std / target_std + eps)).mean()
    else:
        # Hinge loss: only penalize if std is below target (original VICReg)
        var_loss = F.relu(target_std - std + eps).mean()
    
    return var_loss


def covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Compute covariance regularization loss (from VICReg).
    
    Encourages different dimensions to be decorrelated (prevents dimensional collapse).
    
    Args:
        embeddings: Tensor of shape [batch, embed_dim]
    
    Returns:
        Covariance loss (scalar).
    """
    batch_size, embed_dim = embeddings.shape
    
    # Center the embeddings
    embeddings = embeddings - embeddings.mean(dim=0, keepdim=True)
    
    # Compute covariance matrix
    cov = (embeddings.T @ embeddings) / (batch_size - 1)  # [embed_dim, embed_dim]
    
    # Off-diagonal elements (we want these to be zero)
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    
    # Normalize by number of off-diagonal elements
    cov_loss = off_diag / (embed_dim * (embed_dim - 1))
    
    return cov_loss


def diversity_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Compute diversity loss using pairwise cosine similarity.
    
    Encourages embeddings to be diverse (different from each other) to prevent collapse.
    Unlike variance_loss, the gradient does NOT vanish at collapse!
    
    When all embeddings are identical:
    - All pairwise cosine similarities = 1.0
    - Gradient pushes each embedding to be different from others
    
    Args:
        embeddings: Tensor of shape [batch, embed_dim]
    
    Returns:
        Diversity loss (scalar). Range [0, 1]:
        - 0: All embeddings are orthogonal (maximum diversity)
        - 1: All embeddings are identical (complete collapse)
    """
    # Normalize embeddings to unit vectors
    emb_norm = F.normalize(embeddings, dim=1)  # [batch, dim]
    
    # Pairwise cosine similarity matrix
    sim_matrix = emb_norm @ emb_norm.T  # [batch, batch]
    
    # Mask diagonal (self-similarity = 1, not informative)
    batch_size = embeddings.size(0)
    mask = ~torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    
    # Mean of off-diagonal similarities
    # High similarity = collapse, we want to minimize this
    off_diag_sim = sim_matrix[mask]
    loss = off_diag_sim.mean()
    
    return loss




def cosine_distance_loss(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute cosine distance (1 - cosine similarity) per sample.
    
    Takes tensors of shape [batch, vector_dim] and returns scalar distance per sample [batch, 1].
    Normalizes both tensors to unit vectors along the vector_dim dimension, then computes
    1 - cosine_similarity.
    
    Args:
        x: First tensor [batch, vector_dim]
        y: Second tensor [batch, vector_dim] (same shape as x)
        eps: Small constant for numerical stability in normalization
    
    Returns:
        Cosine distance per sample [batch, 1]. Range [0, 2], where 0 = identical directions.
    """
    x_norm = F.normalize(x.float(), dim=1, eps=eps)
    y_norm = F.normalize(y.float(), dim=1, eps=eps)
    distance = 1 - F.cosine_similarity(x_norm, y_norm, dim=1)  # [batch]
    return distance.unsqueeze(-1)  # [batch, 1]


def cosine_distance_mean_loss(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute cosine distance (1 - cosine similarity) and return mean (scalar).
    
    Takes tensors of shape [batch, vector_dim] and returns mean cosine distance as a scalar.
    This is equivalent to cosine_distance_loss followed by .mean(), useful for JEPA loss.
    
    Args:
        x: First tensor [batch, vector_dim]
        y: Second tensor [batch, vector_dim] (same shape as x)
        eps: Small constant for numerical stability in normalization
    
    Returns:
        Mean cosine distance (scalar). Range [0, 2], where 0 = identical directions.
    """
    return cosine_distance_loss(x, y, eps=eps).mean()
