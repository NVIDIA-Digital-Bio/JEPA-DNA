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

# Third-party URL notices for this file (Python packages: THIRD_PARTY_NOTICES.md):
# - https://huggingface.co/InstaDeepAI/NTv3_8M_pre — Custom license (non-commercial); see Hub model card
# - https://huggingface.co/InstaDeepAI/NTv3_100M_pre — Custom license (non-commercial); see Hub model card

from typing import List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import traceback
from transformers import AutoModelForMaskedLM, AutoTokenizer, AutoModel, AutoConfig


class NucleotideTransformerV3Model(nn.Module):
    """InstaDeep NTv3 (MLM): full HF model as encoder, ``get_mlm_head()`` for MLM/JEPA; ``infer_*`` for variant scoring."""

    @staticmethod
    def _resolve_hf_model_id(model_name: Optional[str]) -> str:
        if model_name is None:
            model_name = "NTv3_8M_pre"
        if model_name == "NTv3_8M_pre":
            return "InstaDeepAI/NTv3_8M_pre"
        if model_name == "NTv3_100M_pre":
            return "InstaDeepAI/NTv3_100M_pre"
        raise ValueError(
            f"Unknown model_name={model_name!r}. Expected 'NTv3_8M_pre', 'NTv3_100M_pre', or None."
        )

    def __init__(
        self,
        device: str = 'cuda',
        max_length: int = 2500,
        pretrained: bool = True,
        model_name: Optional[str] = None,
    ):
        """
        Initialize NTv3 model for JEPA training.
        
        Args:
            device: torch device ('cpu' or 'cuda')
            max_length: maximum sequence length for tokenization
            pretrained: if True, load pre-trained weights from HuggingFace.
                       if False, initialize with random weights (for training from scratch).
            model_name: ``NTv3_8M_pre`` or ``NTv3_100M_pre`` (``None`` defaults to 8M _pre).
        """
        super().__init__()
        self.device = device
        self.model_name = self._resolve_hf_model_id(model_name)
        self.max_length = max_length
        self.pretrained = pretrained
        self.default_species = 'human'
        self.mlm_head_loaded = True  # Track if MLM head has valid weights (True by default since we load from HuggingFace)
        self.sequence_representative_type = "mean"  # Options: "CLS" or "mean"
        self.cls_index = 0  # Position of CLS token (first token when CLS is prepended)

        print(f"Loading NucleotideTransformerV3 model: {self.model_name} (pretrained={pretrained})")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

        if pretrained:
            mlm_full = AutoModelForMaskedLM.from_pretrained(self.model_name, trust_remote_code=True)
        else:
            config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
            mlm_full = AutoModelForMaskedLM.from_config(config, trust_remote_code=True)
            print("  -> Initialized with random weights (training from scratch)")

        self.model = mlm_full
        self.add_module('model', mlm_full)
        self.model.to(self.device)
        self.model.eval()

        self.hidden_dim = mlm_full.core.config.embed_dim
        
        print(f"NucleotideTransformerV3 loaded. hidden_dim={self.hidden_dim}")

    def get_original_pretrain_method(self) -> str:
        """JEPA token auxiliary loss uses masked LM head logits."""
        return "MLM"

    def _get_species_ids(self, sequences: List[str], conditional_input=None):
        """Helper to generate species_ids tensor (not used for standard NTv3 MLM model)."""
        return None

    def _add_cls_token_if_needed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """If CLS rep: prepend CLS and drop last token (length fixed; pad-to-128 layouts)."""
        if self.sequence_representative_type == "CLS":
            cls_token_id = self.tokenizer.cls_token_id
            if cls_token_id is None:
                raise ValueError("CLS token ID not found in tokenizer. Cannot add CLS token.")
            
            batch_size = input_ids.shape[0]
            device = input_ids.device
            cls_tokens = torch.full((batch_size, 1), cls_token_id, dtype=input_ids.dtype, device=device)
            input_ids_with_cls = torch.cat([cls_tokens, input_ids[:, :-1]], dim=1)
            cls_mask = torch.ones((batch_size, 1), dtype=attention_mask.dtype, device=device)
            attention_mask_with_cls = torch.cat([cls_mask, attention_mask[:, :-1]], dim=1)
            return input_ids_with_cls, attention_mask_with_cls
        else:
            return input_ids, attention_mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the model for JEPA training.

        Returns:
            embeddings: [batch, seq_len, hidden_dim] (last hidden state)
            logits: [batch, seq_len, vocab_size] (MLM logits)
        """
        if self.sequence_representative_type == "CLS":
            input_ids, attention_mask = self._add_cls_token_if_needed(input_ids, attention_mask)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        embeddings = outputs['hidden_states'][-1]
        logits = outputs['logits']

        return embeddings, logits

    def embeddings_to_representative(self, embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Convert sequence embeddings to representative embeddings.
        
        Args:
            embeddings: Tensor of shape [batch_size, sequence_length, embedding_dim]
            attention_mask: Optional attention mask of shape [batch_size, sequence_length]
                          (required for mean pooling, ignored for CLS extraction)
        
        Returns:
            Tensor of shape [batch_size, embedding_dim] containing representative embeddings
        """
        if self.sequence_representative_type == "CLS":
            # Extract CLS token embeddings (assumed to be at position cls_index)
            return embeddings[:, self.cls_index, :]
        elif self.sequence_representative_type == "mean":
            # Mean pooling over sequence length (masked)
            if attention_mask is None:
                # If no attention mask, use all tokens
                attention_mask = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.float)
            else:
                attention_mask = attention_mask.float()
            
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size())
            sum_embeddings = torch.sum(embeddings * input_mask_expanded, dim=1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask
            return mean_embeddings
        else:
            raise ValueError(f"Unknown sequence_representative_type: {self.sequence_representative_type}. Must be 'CLS' or 'mean'.")

    def sequence_pos_to_prob_pos(self, sequences: List[str], pos: int) -> np.ndarray:
        """
        Convert sequence position to probability position.
        
        When sequence_representative_type == "CLS", the sequence is shifted by 1 position
        (CLS token is prepended, last padding token is removed). So original position i
        becomes position i+1 in the tokenized sequence.
        
        Args:
            sequences: List of DNA sequences
            pos: Position in original sequence
        
        Returns:
            Array of probability positions (adjusted for CLS token shift if needed)
        """
        if self.sequence_representative_type == "CLS":
            # Sequence is shifted by 1: original position i becomes position i+1 (after CLS at position 0)
            return np.full(len(sequences), pos + 1, dtype=np.int32)
        else:
            # No shift for mean pooling
            return np.full(len(sequences), pos, dtype=np.int32)

    def infer_masked_sequence_to_token_probs(
        self, 
        sequences: List[str], 
        variant_pos: int, 
        variant_letters: List[str], 
        reference_letters: List[str],
        conditional_input=None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Computes probabilities for variant and reference tokens using MLM.
        """
        try:
            batch_size = len(sequences)
            variant_probs_list = []
            reference_probs_list = []
            
            # --- 1. MLM / Pre-trained Inference ---
            encoded_inputs = self.tokenizer(
                sequences,
                add_special_tokens=False,
                padding=True,
                pad_to_multiple_of=128,
                return_tensors="pt",
                return_attention_mask=True
            )
            
            input_ids = encoded_inputs["input_ids"].to(self.device)
            attention_mask = encoded_inputs.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
            
            # Add CLS token if needed (for CLS-based representative extraction)
            # This removes last token (padding) and prepends CLS, shifting sequence by 1
            input_ids, attention_mask = self._add_cls_token_if_needed(input_ids, attention_mask)
            
            mask_token_id = self.tokenizer.mask_token_id
            
            # Adjust variant_pos for shifted sequence
            # Original position i becomes position i+1 after CLS is prepended
            if self.sequence_representative_type == "CLS":
                shifted_variant_pos = variant_pos + 1
            else:
                shifted_variant_pos = variant_pos
            
            masked_input_ids = input_ids.clone()
            valid_indices = []

            for i in range(batch_size):
                # Check bounds in original sequence
                if variant_pos < 0 or variant_pos >= len(sequences[i]):
                    continue
                # Check bounds in shifted sequence (with CLS)
                if shifted_variant_pos >= input_ids.shape[1]:
                    continue
                masked_input_ids[i, shifted_variant_pos] = mask_token_id
                valid_indices.append(i)

            if not valid_indices:
                return np.zeros(batch_size), np.zeros(batch_size)

            forward_kwargs = {
                "input_ids": masked_input_ids,
                "attention_mask": attention_mask,
                "output_hidden_states": True
            }

            with torch.no_grad():
                # Forward through full model
                outputs = self.model(**forward_kwargs)
                # Extract hidden states and logits
                hidden_states = outputs['hidden_states'][-1]
                logits = outputs['logits']
                
                probs = torch.softmax(logits, dim=-1)
            
            for i in range(batch_size):
                if i not in valid_indices:
                    variant_probs_list.append(0.0)
                    reference_probs_list.append(0.0)
                    continue

                ref_id = self.tokenizer.convert_tokens_to_ids(reference_letters[i])
                var_id = self.tokenizer.convert_tokens_to_ids(variant_letters[i])
                
                if ref_id == self.tokenizer.unk_token_id or var_id == self.tokenizer.unk_token_id:
                    variant_probs_list.append(0.0)
                    reference_probs_list.append(0.0)
                else:
                    # Use shifted position for CLS mode
                    variant_probs_list.append(probs[i, shifted_variant_pos, var_id].item())
                    reference_probs_list.append(probs[i, shifted_variant_pos, ref_id].item())
            
            variant_probs_np = np.array(variant_probs_list)
            reference_probs_np = np.array(reference_probs_list)

            return variant_probs_np, reference_probs_np

        except Exception as e:
            print(f"Error in infer_masked_sequence_to_token_probs: {e}")
            traceback.print_exc()
            return None, None

    def infer_sequence_to_sequence(self, sequences: List[str], conditional_input=None):
        """
        Get sequence-level outputs (embeddings).
        """
        try:
            encoded_inputs = self.tokenizer(
                sequences,
                add_special_tokens=False,
                padding=True,
                pad_to_multiple_of=128,
                return_tensors="pt",
                return_attention_mask=True
            )
            
            input_ids = encoded_inputs["input_ids"].to(self.device)
            attention_mask = encoded_inputs.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
            
            # Add CLS token if needed (for CLS-based representative extraction)
            # This removes last token (padding) and prepends CLS, shifting sequence by 1
            input_ids, attention_mask = self._add_cls_token_if_needed(input_ids, attention_mask)
            
            with torch.no_grad():
                forward_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": True
                }
                
                # Forward through full model
                outputs = self.model(**forward_kwargs)
                # Extract hidden states
                hidden_states = outputs['hidden_states'][-1]
                
                # Use embeddings_to_representative to get representative embeddings
                representative_embeddings = self.embeddings_to_representative(hidden_states, attention_mask)
                
            return None, hidden_states.cpu().numpy(), representative_embeddings.cpu().numpy()
            
        except Exception as e:
            print(f"Error in infer_sequence_to_sequence: {e}")
            traceback.print_exc()
            return None, None, None


    def infer_variant_ref_sequences_to_labels_probs(self, variant_sequences: List[str], ref_sequences: List[str], conditional_input=None) -> Optional[np.ndarray]:
        return None

    def infer_sequence_to_sequence_representative(self, sequences: List[str], conditional_input=None, require_grad: bool = False):
        _, seq_emb, rep = self.infer_sequence_to_sequence(sequences, conditional_input)
        return seq_emb, rep

    def _sequence_to_representative(self, sequences: List[str], conditional_input=None) -> torch.Tensor:
        """
        Get representative embeddings as torch tensors for fine-tuning.
        
        This method is used by the GLMFinetuner for supervised classification tasks.
        Unlike infer_sequence_to_sequence, this returns torch tensors (not numpy)
        to allow gradient backpropagation during training.
        """
        encoded_inputs = self.tokenizer(
            sequences,
            add_special_tokens=False,
            padding=True,
            pad_to_multiple_of=128,
            return_tensors="pt",
            return_attention_mask=True
        )
        
        input_ids = encoded_inputs["input_ids"].to(self.device)
        attention_mask = encoded_inputs.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
        
        # Add CLS token if needed (for CLS-based representative extraction)
        input_ids, attention_mask = self._add_cls_token_if_needed(input_ids, attention_mask)
        
        forward_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True
        }
        
        # Forward through full model
        outputs = self.model(**forward_kwargs)
        # Extract hidden states
        last_hidden_state = outputs['hidden_states'][-1]
        
        # Use embeddings_to_representative to get representative embeddings
        representative_embeddings = self.embeddings_to_representative(last_hidden_state, attention_mask)
        
        return representative_embeddings
    
    def infer_sequence_to_labels_probs(self, sequences: List[str], conditional_input=None) -> Optional[np.ndarray]:
        return None
    
    def eval(self):
        self.model.eval()
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def to(self, device: str):
        self.model.to(device)
        self.device = device
        return self

    def parameters(self, recurse: bool = True):
        """Return all model parameters."""
        return self.model.parameters(recurse=recurse)
    
    def named_parameters(self, prefix: str = '', recurse: bool = True):
        """Return named parameters from the internal model."""
        # Since self.model is registered as a submodule, we can use it directly
        # But we want to strip the "model." prefix to make it cleaner
        for name, param in self.model.named_parameters(prefix='', recurse=recurse):
            yield name, param
    
    def state_dict(self, prefix: str = '', keep_vars: bool = False):
        """Return state dict from the internal model."""
        # Return the internal model's state dict directly
        return self.model.state_dict(prefix=prefix, keep_vars=keep_vars)
    
    def load_state_dict(self, state_dict, strict: bool = True):
        """Load state dict into the internal model."""
        return self.model.load_state_dict(state_dict, strict=strict)
    
    def get_tokenizer(self):
        """Get the tokenizer."""
        return self.tokenizer
    
    def get_mlm_head(self):
        """
        Get the MLM prediction head for JEPA training.
        
        Returns:
            nn.Module: the MLM prediction head (from model.core.lm_head.head)
        """
        # MLM head is part of the full model
        return self.model.core.lm_head.head
    
    def freeze_token_embeddings(self):
        """Freeze the token embeddings layer."""
        # NTv3 uses embed_layer in model.core
        for param in self.model.core.embed_layer.parameters():
            param.requires_grad = False
        print("  -> Token embeddings frozen (requires_grad=False)")
    
    def load_pretrained_embeddings(self, model_name: str = None):
        """
        Load pretrained token embeddings into current model.
        
        This is useful when training from scratch (pretrained=False) but wanting
        to use pretrained token embeddings (e.g., to prevent mode collapse).
        
        Args:
            model_name: Optional model name to load from (defaults to class model_name)
        """
        model_name = model_name or self.model_name
        print(f"Loading pretrained token embeddings from: {model_name}")
        
        try:
            # Load pretrained model temporarily
            pretrained = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
            
            # Copy embeddings (NTv3 uses embed_layer in model.core)
            self.model.core.embed_layer.load_state_dict(pretrained.core.embed_layer.state_dict())
            print("  -> Pretrained token embeddings loaded successfully")
            
            del pretrained
        except Exception as e:
            print(f"  -> Error loading pretrained embeddings: {e}")
            print("  -> Continuing without pretrained embeddings")

    def load_checkpoint(self, checkpoint_path: str, load_mlm_head: bool = True):
        """
        Load a checkpoint for the model.
        
        Checkpoint format:
        - model_state_dict: Full model weights (AutoModelForMaskedLM state_dict)
        
        Args:
            checkpoint_path: path to checkpoint file (.pt)
            load_mlm_head: kept for compatibility, but model always includes MLM head
        """
        print(f"Loading checkpoint from: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=self.device)
        
        # Load entire model state_dict
        if 'model_state_dict' in state:
            self.model.load_state_dict(state['model_state_dict'], strict=False)
            self.mlm_head_loaded = True
            print("Loaded model weights (including MLM head)")
        else:
            # Fallback: try loading state directly (for old format compatibility)
            self.model.load_state_dict(state, strict=False)
            self.mlm_head_loaded = True
            print("Loaded model weights (direct state_dict)")

    def save_checkpoint(self, checkpoint_path: str, save_mlm_head: bool = True, extra_state: dict = None):
        """
        Save a checkpoint for the model.
        
        Saves the entire model state_dict (including MLM head).
        
        Args:
            checkpoint_path: path to checkpoint file (.pt)
            save_mlm_head: kept for compatibility, but model always includes MLM head
            extra_state: optional additional state to save (e.g., step, epoch)
        """
        import os
        os.makedirs(os.path.dirname(checkpoint_path) if os.path.dirname(checkpoint_path) else '.', exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
        }
        
        if extra_state:
            checkpoint.update(extra_state)
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def get_hidden_dim(self) -> int:
        return self.hidden_dim
