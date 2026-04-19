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
# - https://huggingface.co/zhihan1996/DNABERT-2-117M — Apache-2.0

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoTokenizer, AutoConfig


class DNABERT2Model(nn.Module):
    """zhihan1996/DNABERT-2-117M as ``AutoModelForMaskedLM`` (encoder + MLM head) for JEPA and ``infer_*``."""
    
    def __init__(self, device='cpu', model_name="zhihan1996/DNABERT-2-117M", max_length=512, pretrained=True, use_flash_attention=False):
        """
        Args:
            device: torch device ('cpu' or 'cuda')
            model_name: HuggingFace model identifier for DNABERT-2
            max_length: int - maximum sequence length for tokenization (default: 512)
                        DNABERT-2 was trained on 512 tokens but can extrapolate to longer
                        sequences thanks to ALiBi positional encoding.
            pretrained: bool - if True (default), load pre-trained weights from HuggingFace.
                        If False, initialize model with random weights (for training from scratch).
        
        Note:
            On CUDA devices, DNABERT-2 uses flash attention (via the flash-attn package) 
            for faster inference. The cached model code has been patched to use the 
            flash-attn package instead of the original triton implementation.
            Requires: conda activate sense-env-att
        """
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.pretrained = pretrained
        
        # Disable flash attention for CPU - must be set BEFORE model loads
        import os
        if device == 'cpu':
            os.environ['FLASH_ATTN_SKIP_CUDA_BUILD'] = '1'
            os.environ['DNABERT2_DISABLE_FLASH'] = '1'  # Custom flag for patched bert_layers
        
        # Load tokenizer (always from pre-trained, needed for vocab)
        print(f"Loading DNA-BERT2 model: {model_name} (pretrained={pretrained})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # CRITICAL: Patch flash attention BEFORE model loads
        # DNABERT-2's bert_layers.py checks FLASH_ATTN_AVAILABLE during model initialization
        # We need to patch it before from_pretrained() is called
        if device == 'cuda' and not use_flash_attention:
            import sys
            # Find and patch bert_layers module if it's already loaded (may be loaded by tokenizer)
            for module_name, module in list(sys.modules.items()):
                if 'bert_layers' in module_name and hasattr(module, 'FLASH_ATTN_AVAILABLE'):
                    module.FLASH_ATTN_AVAILABLE = False
                    if hasattr(module, 'flash_attn_qkvpacked_func'):
                        module.flash_attn_qkvpacked_func = None
                    print(f"  -> Pre-patched {module_name} to disable flash attention")
                    break
        
        # Load full MLM model, either pre-trained or from scratch
        # For CPU, use eager attention implementation (flash attention is GPU-only)
        load_kwargs = {"trust_remote_code": True}
        if device == 'cpu':
            load_kwargs["attn_implementation"] = "eager"
        # On CUDA, set eager if flash attention is disabled
        elif not use_flash_attention:
            load_kwargs["attn_implementation"] = "eager"
        
        if pretrained:
            # Load pre-trained weights from HuggingFace
            mlm_full = AutoModelForMaskedLM.from_pretrained(model_name, **load_kwargs)
        else:
            # Initialize with random weights (train from scratch)
            config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            mlm_full = AutoModelForMaskedLM.from_config(config, **load_kwargs)
            print("  -> Initialized with random weights (training from scratch)")
        
        self.model = mlm_full
        self.add_module('model', mlm_full)
        self.model.to(device)
        
        self.cls_index = 0
        self.hidden_dim = self.model.bert.config.hidden_size
        self.mlm_head_loaded = True
        
        # Handle flash attention - patch AFTER model load (for verification and fallback)
        import sys
        attn_module = self.model.bert.encoder.layer[0].attention.self.__class__.__module__
        bert_layers = sys.modules.get(attn_module)
        module_file = bert_layers.__file__ if bert_layers else "unknown"
        
        # Force disable flash attention on CPU only (flash attention is GPU-only)
        # On CUDA, patch if explicitly disabled (fallback in case pre-patch didn't work)
        if bert_layers is not None:
            if device == 'cpu':
                bert_layers.FLASH_ATTN_AVAILABLE = False
                bert_layers.flash_attn_qkvpacked_func = None
                print("  -> Flash attention disabled for CPU (using eager attention)")
            elif not use_flash_attention:
                # Patch on CUDA if explicitly requested to disable (fallback)
                bert_layers.FLASH_ATTN_AVAILABLE = False
                bert_layers.flash_attn_qkvpacked_func = None
                print("  -> Flash attention disabled for CUDA (using eager attention)")
        
        flash_available = getattr(bert_layers, 'FLASH_ATTN_AVAILABLE', None) if bert_layers else None
        
        if device == 'cpu':
            attn_type = "PyTorch attention (CPU)"
        elif flash_available is True:
            attn_type = "✓ FLASH ATTENTION ENABLED"
        elif flash_available is False:
            attn_type = "PyTorch attention (flash-attn unavailable/disabled)"
        elif flash_available is None:
            attn_type = "✗ UNPATCHED bert_layers.py - may use triton"
        else:
            attn_type = "unknown attention mode"
        
        # Check if using /efs cache
        hf_home = os.environ.get('HF_HOME', 'not set')
        cache_status = "✓ /efs cache" if '/efs/' in module_file else f"✗ NOT /efs (HF_HOME={hf_home})"
        
        print(f"DNA-BERT2 loaded successfully. Hidden dim: {self.hidden_dim}, max_length: {self.max_length}")
        print(f"  Attention: {attn_type}")
        print(f"  Cache: {cache_status}")
        print(f"  Module: {module_file}")

    def get_original_pretrain_method(self) -> str:
        """JEPA token auxiliary loss uses masked LM head logits."""
        return "MLM"
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the model for JEPA training.

        Returns:
            embeddings: [batch, seq_len, hidden_dim] (last hidden state)
            logits: [batch, seq_len, vocab_size] (MLM logits)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        embeddings = outputs['hidden_states']
        logits = outputs['logits']

        return embeddings, logits

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
        return self
    
    def train(self, mode=True):
        """Set model to training mode."""
        self.model.train(mode)
        return self
    
    def to(self, device):
        """Move model to device."""
        self.model.to(device)
        self.device = device
        return self
    
    def embeddings_to_representative(self, embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """CLS token at index 0 (``attention_mask`` ignored for API parity with other encoders)."""
        return embeddings[:, self.cls_index, :]
    
    def get_hidden_dim(self):
        """Return the hidden dimension of the model."""
        return self.hidden_dim
    
    def parameters(self, recurse: bool = True):
        """Return all model parameters."""
        return self.model.parameters(recurse=recurse)
    
    def named_parameters(self, prefix: str = '', recurse: bool = True):
        """HF inner module names (no ``model.`` prefix)."""
        for name, param in self.model.named_parameters(prefix='', recurse=recurse):
            yield name, param
    
    def state_dict(self, prefix: str = '', keep_vars: bool = False):
        """Return state dict from the internal model."""
        # Return the internal model's state dict directly
        return self.model.state_dict(prefix=prefix, keep_vars=keep_vars)
    
    def load_state_dict(self, state_dict, strict: bool = True):
        """Load state dict into the internal model."""
        return self.model.load_state_dict(state_dict, strict=strict)
    
    def tokenize(self, sequences):
        """
        Tokenize DNA sequences using DNABERT-2 tokenizer.
        
        Args:
            sequences: list of DNA strings
            
        Returns:
            dict with input_ids and attention_mask tensors
        """
        # DNABERT-2 tokenizer handles DNA sequences directly
        encoded = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        
        # Move to device
        encoded = {key: val.to(self.device) for key, val in encoded.items()}
        return encoded
    
    def _sequence_to_representative(self, sequences):
        """
        Internal method for training: get representative embeddings as torch tensors.
        
        Args:
            sequences: list of DNA strings
            
        Returns:
            torch.Tensor: representative embeddings of shape [batch, hidden_dim]
        """
        # Tokenize sequences
        encoded = self.tokenize(sequences)
        
        # Forward pass through model
        outputs = self.model.bert(**encoded)
        # BERT returns tuple: (last_hidden_state, pooler_output)
        sequence_embeddings = outputs[0]
        
        # Extract CLS token embeddings (first token) as representative embeddings
        representative_embeddings = sequence_embeddings[:, self.cls_index, :]
        
        return representative_embeddings
    
    def infer_sequence_to_sequence(self, sequences, conditional_input=None, is_diploid: bool = False):
        """
        Get sequence-level outputs including probabilities, embeddings, and representative embeddings.
        For DNABERT-2 with bidirectional attention, all positions see full context.
        
        Args:
            sequences: list of str - batch of DNA sequences (e.g., ["ATCG", "GCTA"])
            conditional_input: Optional metadata inputs (not used for DNABERT-2)
            is_diploid: bool, whether to use diploid mode (not used for DNABERT-2, kept for compatibility)
        
        Returns:
            tuple: (sequence_probs, sequence_embeddings, sequence_representative)
                - sequence_probs: np.ndarray [batch_size, seq_len] or None if MLM head not loaded
                                 Probability for each nucleotide.
                - sequence_embeddings: np.ndarray [batch_size, seq_len, hidden_dim]
                                      Embeddings before vocab projection
                - sequence_representative: np.ndarray [batch_size, hidden_dim]
                                          CLS token embedding
        
        Note:
            For DNABERT-2:
            - All positions have bidirectional context
            - sequence_representative uses the CLS token (position 0)
            - If mlm_head_loaded=False, sequence_probs will be None
        """
        # Tokenize sequences
        encoded = self.tokenize(sequences)
        
        # Forward pass through encoder
        with torch.no_grad():
            outputs = self.model.bert(**encoded)
        # BERT returns tuple: (last_hidden_state, pooler_output)
        hidden_states = outputs[0]
        
        # Sequence representative is CLS token (position 0)
        sequence_representative = hidden_states[:, self.cls_index, :]  # [batch_size, hidden_dim]
        
        # Remove CLS and SEP tokens from hidden states
        hidden_states_seq = hidden_states[:, 1:-1, :]
        
        # Compute sequence probabilities only if MLM head was loaded
        if self.mlm_head_loaded:
            # Use MLM head to get logits (from model.cls)
            logits = self.model.cls(hidden_states)  # [batch, seq_len, vocab_size]
            
            # Get probabilities for each position
            probs = torch.softmax(logits, dim=-1)  # [batch, seq_len, vocab_size]
            
            # Extract probability for each actual token at each position
            input_ids = encoded['input_ids']
            attention_mask = encoded['attention_mask']
            batch_size, seq_len = input_ids.shape
            
            # Get probabilities for actual tokens (move indices to same device)
            sequence_probs = probs[
                torch.arange(batch_size, device=self.device).unsqueeze(1),
                torch.arange(seq_len, device=self.device).unsqueeze(0),
                input_ids
            ]  # [batch_size, seq_len]
            
            # Remove CLS and SEP tokens
            sequence_probs = sequence_probs[:, 1:-1]
            
            # Apply attention mask to zero out padding
            attention_mask_seq = attention_mask[:, 1:-1]
            sequence_probs = sequence_probs * attention_mask_seq
            
            sequence_probs_np = sequence_probs.detach().cpu().numpy()
        else:
            # MLM head not loaded, cannot compute token probabilities
            sequence_probs_np = None
        
        # Convert to numpy (detach in case we're in training mode)
        return (
            sequence_probs_np,
            hidden_states_seq.detach().cpu().numpy(),
            sequence_representative.detach().cpu().numpy()
        )
    
    def sequence_pos_to_prob_pos(self, sequences, pos):
        """
        Map input DNA sequence position to output position for DNABERT-2.
        
        DNABERT-2 uses BPE tokenization, which means the output position depends on
        how each specific sequence is tokenized. This method analyzes each sequence
        to find which token contains the nucleotide at position `pos`.
        
        Args:
            sequences: List[str] - batch of DNA sequences
            pos: int - position in the input DNA sequence (0-based)
        
        Returns:
            np.ndarray: array of shape [batch_size] with output positions for each sequence
                       Returns -1 for sequences where the position cannot be determined
        
        Note:
            Since BPE tokenization is sequence-dependent, different sequences may have
            different output positions even for the same input position.
        """
        batch_size = len(sequences)
        output_positions = np.zeros(batch_size, dtype=np.int32)
        
        for i, seq in enumerate(sequences):
            try:
                # Tokenize the sequence
                encoded = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
                input_ids = encoded['input_ids'][0].tolist()
                
                # Get the character span for each token
                # Note: offset_mapping tells us which characters each token corresponds to
                encoded_with_offsets = self.tokenizer(seq, return_offsets_mapping=True, add_special_tokens=True)
                offset_mapping = encoded_with_offsets['offset_mapping']
                
                # Find which token contains position `pos`
                # offset_mapping is a list of (start, end) tuples for each token
                token_idx = -1
                for idx, (start, end) in enumerate(offset_mapping):
                    if start <= pos < end:
                        token_idx = idx
                        break
                
                # Account for special tokens (CLS is at position 0, need to remove it from output position)
                if token_idx > 0:  # token_idx=0 is CLS, actual sequence tokens start at 1
                    output_positions[i] = token_idx - 1  # Subtract 1 to account for CLS token removal
                else:
                    output_positions[i] = -1  # Invalid position
                    
            except Exception as e:
                # If tokenization fails, mark as invalid
                output_positions[i] = -1
        
        return output_positions
    
    def infer_sequence_to_labels_probs(self, sequences, conditional_input=None):
        """Not implemented for this model."""
        return None
    
    def infer_variant_ref_sequences_to_labels_probs(self, variant_sequences, ref_sequences, conditional_input=None):
        """Not implemented for this model."""
        return None
    
    def infer_masked_sequence_to_token_probs(
        self, 
        sequences: List[str], 
        variant_pos: int,
        variant_letters: List[str], 
        reference_letters: List[str],
        conditional_input=None,
        is_diploid: bool = False
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get token probabilities at a specific position using masked prediction for DNABERT-2.
        
        For DNABERT-2's BPE tokenization, we mask the token containing the variant position
        and predict probabilities. Since BPE tokens may span multiple nucleotides, we find
        the tokens that would result in the variant vs reference nucleotide at that position.
        
        Args:
            sequences: List[str] - batch of DNA sequences
            variant_pos: int - position of the variant in the input sequence (0-based)
            variant_letters: List[str] - variant nucleotide for each sequence
            reference_letters: List[str] - reference nucleotide for each sequence
        
        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
                - variant_token_probs: Array of shape [batch_size] with probabilities for variant, or None if MLM head not loaded
                - reference_token_probs: Array of shape [batch_size] with probabilities for reference, or None if MLM head not loaded
        
        Note:
            Returns (None, None) if mlm_head_loaded=False since this method requires the MLM head.
        """
        # Check if MLM head is available
        if not self.mlm_head_loaded:
            return None, None
        
        batch_size = len(sequences)
        
        # Create masked sequences - replace nucleotide at variant_pos with [MASK] token
        masked_sequences = []
        for seq in sequences:
            # Create masked sequence by replacing the nucleotide at variant_pos
            masked_seq = seq[:variant_pos] + self.tokenizer.mask_token + seq[variant_pos + 1:]
            masked_sequences.append(masked_seq)
        
        # Tokenize masked sequences
        encoded = self.tokenizer(
            masked_sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        encoded = {key: val.to(self.device) for key, val in encoded.items()}
        
        # Find positions of [MASK] tokens
        mask_token_id = self.tokenizer.mask_token_id
        mask_positions = (encoded['input_ids'] == mask_token_id).nonzero(as_tuple=True)
        
        if len(mask_positions[0]) != batch_size:
            # Masking didn't work as expected
            return None, None
        
        # Forward pass through full model to get predictions
        with torch.no_grad():
            outputs = self.model(**encoded, output_hidden_states=True)
            # Extract hidden states and logits
            hidden_states = outputs['hidden_states'][-1]  # Last layer
            logits = outputs['logits']
            probs = torch.softmax(logits, dim=-1)  # [batch, seq_len, vocab_size]
        
        # Get token IDs for single nucleotides
        # DNABERT-2 should have tokens for A, T, C, G
        nucleotide_token_ids = {}
        for nuc in ['A', 'T', 'C', 'G']:
            # Encode single nucleotide to get its token ID
            tokens = self.tokenizer.encode(nuc, add_special_tokens=False)
            if len(tokens) == 1:
                nucleotide_token_ids[nuc] = tokens[0]
            else:
                # Fallback: try lowercase
                tokens = self.tokenizer.encode(nuc.lower(), add_special_tokens=False)
                if len(tokens) == 1:
                    nucleotide_token_ids[nuc] = tokens[0]
        
        if len(nucleotide_token_ids) < 4:
            # Can't find single nucleotide tokens
            return None, None
        
        # Extract probabilities for variant and reference nucleotides
        variant_probs_list = []
        reference_probs_list = []
        
        for i in range(batch_size):
            # Get the mask position for this sequence
            batch_mask_indices = (mask_positions[0] == i).nonzero(as_tuple=True)[0]
            if len(batch_mask_indices) == 0:
                variant_probs_list.append(0.0)
                reference_probs_list.append(0.0)
                continue
            
            mask_pos = mask_positions[1][batch_mask_indices[0]]
            
            # Get variant and reference nucleotides
            var_nuc = variant_letters[i].upper()
            ref_nuc = reference_letters[i].upper()
            
            # Get token IDs
            var_token_id = nucleotide_token_ids.get(var_nuc)
            ref_token_id = nucleotide_token_ids.get(ref_nuc)
            
            if var_token_id is None or ref_token_id is None:
                variant_probs_list.append(0.0)
                reference_probs_list.append(0.0)
                continue
            
            # Extract probabilities
            variant_prob = probs[i, mask_pos, var_token_id].item()
            reference_prob = probs[i, mask_pos, ref_token_id].item()
            
            variant_probs_list.append(variant_prob)
            reference_probs_list.append(reference_prob)
        
        # Convert to numpy arrays
        variant_token_probs = np.array(variant_probs_list, dtype=np.float32)
        reference_token_probs = np.array(reference_probs_list, dtype=np.float32)
        
        return variant_token_probs, reference_token_probs
    
    def get_hidden_dim(self):
        """
        Get the hidden dimension size of the model.
        
        Returns:
            int: hidden dimension size
        """
        return self.hidden_dim
    
    def load_checkpoint(self, checkpoint_path: str, load_mlm_head: bool = True):
        """
        Load a checkpoint for the model.
        
        Handles different checkpoint formats:
        - MLM checkpoint (mlm_model_state_dict): Load encoder + MLM head weights
        - Base checkpoint (model_state_dict): Load only encoder weights
        - MLM head checkpoint (mlm_head_state_dict): Load MLM head weights
        
        Args:
            checkpoint_path: path to checkpoint file (.pt)
            load_mlm_head: if True and MLM head weights available, load them
        
        Note:
            Sets self.mlm_head_loaded = True if MLM head weights were loaded from checkpoint,
            False otherwise. Methods that require MLM head will return None when mlm_head_loaded=False.
        """
        print(f"Loading checkpoint from: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=self.device)
        
        # Track whether we loaded MLM head weights from the checkpoint
        mlm_head_was_loaded = False
        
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
            checkpoint_path: path to save checkpoint (.pt)
            save_mlm_head: kept for compatibility, but model always includes MLM head
            extra_state: additional state to save (e.g., optimizer, epoch)
        """
        import os
        os.makedirs(os.path.dirname(checkpoint_path) if os.path.dirname(checkpoint_path) else '.', exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
        }
        
        if extra_state:
            checkpoint.update(extra_state)
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to: {checkpoint_path}")
    
    def get_mlm_head(self):
        """
        Get the MLM prediction head for JEPA training.
        
        Returns:
            nn.Module: the MLM prediction head (from model.cls)
        """
        # MLM head is part of the full model
        return self.model.cls
    
    def get_tokenizer(self):
        """
        Get the tokenizer.
        
        Returns:
            tokenizer: the model's tokenizer
        """
        return self.tokenizer
    
    def load_pretrained_embeddings(self, model_name: str = None):
        """
        Load pretrained token embeddings into current model.
        
        This is useful when training from scratch (pretrained=False) but wanting
        to use pretrained token embeddings (e.g., to prevent mode collapse).
        
        Args:
            model_name: HuggingFace model identifier. If None, uses self.model_name.
        """
        model_name = model_name or self.model_name
        print(f"Loading pretrained token embeddings from: {model_name}")
        
        # Load pretrained model temporarily
        pretrained = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
        
        # Copy word embeddings from pretrained to current model
        self.model.bert.embeddings.word_embeddings.load_state_dict(
            pretrained.bert.embeddings.word_embeddings.state_dict()
        )
        
        # Clean up pretrained model
        del pretrained
        print("  -> Pretrained token embeddings loaded successfully")
    
    def freeze_token_embeddings(self):
        """
        Freeze the token embeddings layer (word_embeddings).
        
        Sets requires_grad=False for all parameters in the word embeddings layer.
        """
        for param in self.model.bert.embeddings.word_embeddings.parameters():
            param.requires_grad = False
        print("  -> Token embeddings frozen (requires_grad=False)")
    
    def mlm_head_parameters(self):
        """
        Get parameters of the MLM head only (for training MLM head separately).
        
        Returns:
            Iterator of MLM head parameters
        """
        return self.model.cls.parameters()
    
    def all_parameters(self):
        """
        Get all parameters (encoder + MLM head).
        
        Returns:
            Iterator of all model parameters
        """
        # model already includes both encoder and MLM head (cls)
        return self.model.parameters()

