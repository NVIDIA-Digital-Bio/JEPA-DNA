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

"""Factory for JEPA pre-training encoders (DNABERT-2, NTv3, HyenaDNA)."""

from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from .encoders.dna_bert2_model import DNABERT2Model
from .encoders.hyena_dna_model import HyenaDNAModel
from .encoders.ntv3 import NucleotideTransformerV3Model

SUPPORTED_ENCODER_TYPES = frozenset({"DNABERT-2", "NTv3", "NTv3_100M", "HyenaDNA"})


def encoder_eval_init_kwargs(model: nn.Module) -> Dict[str, Any]:
    """
    ``**kwargs`` to pass when re-instantiating the encoder for mid-training checkpoint eval
    (see ``JEPAPretrainer._evaluate_checkpoint``), so NTv3 / Hyena pick the same HF checkpoint id.

    DNABERT-2 and other encoders return ``{}`` (default constructor + ``load_checkpoint`` suffice).
    """
    if not hasattr(model, "model_name"):
        return {}
    raw_model_name = getattr(model, "model_name")
    if not isinstance(raw_model_name, str):
        return {}
    if raw_model_name.endswith("NTv3_100M_pre"):
        return {"model_name": "NTv3_100M_pre"}
    if raw_model_name.endswith("NTv3_8M_pre"):
        return {"model_name": "NTv3_8M_pre"}
    if isinstance(model, HyenaDNAModel):
        return {"model_name": raw_model_name}
    return {}


def encoder_collator_model_type(model: nn.Module) -> str:
    """
    Label for ``JEPACollator.encoder_model_type`` (chunk-length and pad-to-128 behavior).

    Accepts a bare encoder or ``DataParallel`` wrapper.
    """
    if isinstance(model, nn.DataParallel):
        model = model.module
    if isinstance(model, NucleotideTransformerV3Model):
        return "NTv3"
    if isinstance(model, HyenaDNAModel):
        return "HyenaDNA"
    if isinstance(model, DNABERT2Model):
        return "DNABERT-2"
    name = type(model).__name__
    if "NucleotideTransformer" in name or "NTv3" in name:
        return "NTv3"
    if "HyenaDNA" in name:
        return "HyenaDNA"
    return "DNABERT-2"


def encoder_jepa_mask_token_id(encoder: nn.Module, tokenizer: Any) -> int:
    """
    Token id to write at JEPA masked positions in ``input_ids``.

    Prefer ``encoder.jepa_mask_token_id`` (e.g. Hyena causal LM without a HF mask token),
    else ``tokenizer.mask_token_id``. Raises if neither is set.

    Accepts a bare encoder or ``DataParallel`` wrapper.
    """
    if isinstance(encoder, nn.DataParallel):
        encoder = encoder.module
    mask_token_id = getattr(encoder, "jepa_mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        raise ValueError(
            "No mask token for JEPA masking: set encoder.jepa_mask_token_id or use a tokenizer with mask_token_id"
        )
    return int(mask_token_id)


def validate_encoder_model_type(encoder_model_type: str) -> None:
    if encoder_model_type not in SUPPORTED_ENCODER_TYPES:
        raise ValueError(
            f"Unsupported encoder_model_type: {encoder_model_type}. "
            f"Must be one of: {', '.join(sorted(SUPPORTED_ENCODER_TYPES))}"
        )


def build_jepa_encoder(
    encoder_model_type: str,
    device: str,
    max_length: int,
    jepa_config: Dict[str, Any],
) -> Tuple[nn.Module, Optional[str]]:
    """
    Build the encoder module used as context/target network in JEPA pre-training.

    Args:
        encoder_model_type: One of SUPPORTED_ENCODER_TYPES.
        device: Torch device string.
        max_length: Max sequence length (tokenizer / model cap).
        jepa_config: Params ``jepa_config`` block; uses ``pretrained``, ``hyena_model_name``.

    Returns:
        (model, ntv3_variant_log_name): ``ntv3_variant_log_name`` is ``NTv3_8M_pre`` /
        ``NTv3_100M_pre`` for NTv3 runs (for logging); otherwise ``None``.
    """
    validate_encoder_model_type(encoder_model_type)
    pretrained = jepa_config.get("pretrained", True)

    if encoder_model_type == "DNABERT-2":
        model = DNABERT2Model(
            device=device,
            max_length=max_length,
            pretrained=pretrained,
        )
        return model, None

    if encoder_model_type == "NTv3":
        name = "NTv3_8M_pre"
        model = NucleotideTransformerV3Model(
            device=device,
            max_length=max_length,
            pretrained=pretrained,
            model_name=name,
        )
        return model, name

    if encoder_model_type == "NTv3_100M":
        name = "NTv3_100M_pre"
        model = NucleotideTransformerV3Model(
            device=device,
            max_length=max_length,
            pretrained=pretrained,
            model_name=name,
        )
        return model, name

    if encoder_model_type == "HyenaDNA":
        model = HyenaDNAModel(
            device=device,
            max_length=max_length,
            pretrained=pretrained,
            model_name=jepa_config.get("hyena_model_name"),
        )
        return model, None

    raise ValueError(f"Unsupported encoder_model_type: {encoder_model_type}")
