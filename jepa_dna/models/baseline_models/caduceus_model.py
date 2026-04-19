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
# - https://huggingface.co/kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16 — Apache-2.0
# - https://huggingface.co/kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 — Apache-2.0
# - https://huggingface.co/collections/kuleshov-group/caduceus — Apache-2.0 (collection; model cards apply)

import numpy as np
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForMaskedLM

CAD_PS = "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16"
CAD_PH = "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"


class CaduceusModel(nn.Module):
    """
    Caduceus model with single-nucleotide tokenization.
    Uses pre-trained models from https://huggingface.co/collections/kuleshov-group/caduceus
    Caduceus-Ph: kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16
      (Trained with reverse-complement data augmentation)
    Caduceus-Ps: kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16
      (Model is RC equivariant, hence no RC data augmentation is required)

    Reference: https://arxiv.org/pdf/2403.03234.pdf, https://github.com/kuleshov-group/caduceceus
    Original Paper: Schiff, Y., et al. "Caduceus: Bi-Directional Equivariant Long-Range DNA Sequence Modeling"
    """

    def __init__(
        self,
        device: str = "cpu",
        model_name: str = CAD_PS,
        max_length: int = 8192, 
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.max_length = int(max_length)

        print(f"Loading Caduceus model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)

        # RC augmentation / conjoining defaults
        self.rc_aug_at_train = False
        # Paper recommends post-hoc conjoining at inference for Caduceus-Ph.
        self.rc_aug_at_eval = (model_name == CAD_PH)
        self.rc_aug_state = False

        # Padding behavior: prefer a dedicated PAD token. If we must fall back to EOS,
        # we build attention masks from pre-pad lengths (not id comparisons).
        self._pad_fallback_is_eos = False

        # Ensure there is a usable pad token id for batching/padding.
        self._ensure_pad_token()

        # Infer the actual embedding dimensionality from a forward pass (more reliable than config heuristics).
        self.hidden_dim = 256
        #self._infer_hidden_dim()

        print(f"Caduceus loaded successfully. Hidden dim: {self.hidden_dim}, max_length: {self.max_length}")

    def eval(self):
        self.model.eval()
        self.rc_aug_state = self.rc_aug_at_eval
        return self

    def train(self, mode: bool = True):
        # Important: keep the torch.nn.Module train(mode) signature; many trainers call train(False).
        self.model.train(mode)
        self.rc_aug_state = self.rc_aug_at_train if mode else self.rc_aug_at_eval
        return self

    def to(self, device: str):
        self.device = device
        self.model.to(device)
        return self

    def parameters(self):
        return self.model.parameters()

    def get_hidden_dim(self):
        if self.hidden_dim is None:
            self._infer_hidden_dim()
        return self.hidden_dim

    def _ensure_pad_token(self):
        """
        Ensure tokenizer has a pad_token_id. Prefer adding a dedicated PAD token; otherwise fall back to EOS.
        """
        tok = self.tokenizer

        if getattr(tok, "pad_token_id", None) is not None:
            return

        # Prefer adding an explicit PAD token (resizes embeddings).
        try:
            tok.add_special_tokens({"pad_token": "[PAD]"})
            self.model.resize_token_embeddings(len(tok))
            self._pad_fallback_is_eos = False
            return
        except Exception:
            pass

        # Fallback: reuse EOS as PAD (no resize), but do NOT build masks from pad id comparisons.
        eos_id = getattr(tok, "eos_token_id", None)
        if eos_id is None:
            # Last resort fallback.
            tok.pad_token = tok.unk_token if getattr(tok, "unk_token", None) is not None else "[PAD]"
            if getattr(tok, "pad_token_id", None) is None:
                # If still None, set to 0.
                tok.pad_token_id = 0
            self._pad_fallback_is_eos = True
            return

        tok.pad_token = tok.eos_token
        self._pad_fallback_is_eos = True

    def _infer_hidden_dim(self):
        """
        Best-effort inference of hidden dim from a tiny forward pass.
        """
        try:
            h, _, _ = self._forward_embeddings(["ACGT"], use_special_tokens=False, require_grad=False)
            self.hidden_dim = int(h.shape[-1])
        except Exception:
            # Fall back to config if a forward pass fails.
            d = int(getattr(self.model.config, "d_model", 0)) or None
            self.hidden_dim = d

    def _ps_conjoin_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """
        Caduceus-PS paper-aligned conjoining (split hidden dim and average halves).
        If hidden dim is odd, we leave it unchanged (best effort).
        """
        if h is None or h.numel() == 0:
            return h

        # Only applies to PS; safe no-op for PH.
        if self.model_name != CAD_PS:
            return h

        D = h.shape[-1]
        if D % 2 != 0:
            return h

        h1, h2 = torch.split(h, D // 2, dim=-1)
        return 0.5 * (h1 + h2)

    def _align_rc_embeddings(
        self,
        h_rc: torch.Tensor,
        attention_mask: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Align RC embeddings to the forward coordinate system.

        - For sequences without special tokens: reverse along the token dimension.
        - For sequences with special tokens: keep leading/trailing special tokens in place,
          and reverse only the contiguous non-special interior segment (best effort).
        """
        if h_rc is None or h_rc.numel() == 0:
            return h_rc

        B, T, D = h_rc.shape
        h_aligned = h_rc.clone()

        for b in range(B):
            L = int(attention_mask[b].sum().item())
            if L <= 1:
                continue

            if special_tokens_mask is None:
                # No info: reverse everything in the real (unpadded) span.
                h_aligned[b, :L, :] = torch.flip(h_rc[b, :L, :], dims=[0])
                continue

            stm = special_tokens_mask[b, :L].long()
            # Count leading specials.
            start = 0
            while start < L and stm[start].item() == 1:
                start += 1
            # Count trailing specials.
            end = 0
            while end < (L - start) and stm[L - 1 - end].item() == 1:
                end += 1

            mid_len = L - start - end
            if mid_len <= 1:
                continue

            mid = h_rc[b, start : start + mid_len, :]
            h_aligned[b, start : start + mid_len, :] = torch.flip(mid, dims=[0])

        # Preserve zeroed padding (just in case)
        h_aligned = h_aligned * attention_mask.unsqueeze(-1).to(h_aligned.dtype)
        return h_aligned

    def tokenize_sequence(self, sequence: str, use_special_tokens: bool = False) -> List[int]:
        """
        Tokenize a single DNA sequence and return token ids.
        """
        seq = (sequence or "").upper()
        ids = self.tokenizer.encode(seq, add_special_tokens=use_special_tokens)
        return ids[: self.max_length]  # hard truncate

    def tokenize(self, sequences: List[str], add_special_tokens: bool = False) -> Dict[str, torch.Tensor]:
        """
        Tokenize and pad a batch.
        """
        return self._tokenize_and_pad_caduceus(
            sequences=sequences,
            use_special_tokens=add_special_tokens,
            truncate_to_max_length=True,
        )

    def infer_variant_ref_sequences_to_labels_probs(self, variant_sequences, ref_sequences, conditional_input=None):
        """Not implemented for this model."""
        return None

    def _tokenize_and_pad_caduceus(
        self,
        sequences: List[str],
        use_special_tokens: bool,
        truncate_to_max_length: bool = True,
        return_special_tokens_mask: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            input_ids: [B, T]
            attention_mask: [B, T]  (1 for real tokens, 0 for padding)

        If return_special_tokens_mask=True, also returns:
            special_tokens_mask: [B, T] (1 for special tokens, 0 otherwise; padding is 0)
        """
        tok = self.tokenizer
        pad_id = getattr(tok, "pad_token_id", 0)
        if pad_id is None:
            pad_id = 0

        id_tensors: List[torch.Tensor] = []
        lengths: List[int] = []
        special_masks: List[torch.Tensor] = []

        for s in sequences:
            s = (s or "").upper()
            ids = tok.encode(s, add_special_tokens=use_special_tokens)

            if truncate_to_max_length and len(ids) > self.max_length:
                ids = ids[: self.max_length]

            lengths.append(len(ids))
            id_tensors.append(torch.tensor(ids, dtype=torch.long))

            if return_special_tokens_mask:
                stm = None
                # Best effort: use tokenizer's helper if available.
                if hasattr(tok, "get_special_tokens_mask"):
                    try:
                        stm_list = tok.get_special_tokens_mask(ids, already_has_special_tokens=use_special_tokens)
                        stm = torch.tensor(stm_list, dtype=torch.long)
                    except Exception:
                        stm = None

                # Fallback heuristic: if we asked for special tokens, assume first and last are special.
                if stm is None:
                    if use_special_tokens and len(ids) >= 2:
                        stm = torch.zeros(len(ids), dtype=torch.long)
                        stm[0] = 1
                        stm[-1] = 1
                    else:
                        stm = torch.zeros(len(ids), dtype=torch.long)

                special_masks.append(stm)

        if len(id_tensors) == 0:
            input_ids = torch.empty((0, 0), dtype=torch.long, device=self.device)
            attention_mask = torch.empty((0, 0), dtype=torch.long, device=self.device)
            out = {"input_ids": input_ids, "attention_mask": attention_mask}
            if return_special_tokens_mask:
                out["special_tokens_mask"] = torch.empty((0, 0), dtype=torch.long, device=self.device)
            return out

        input_ids = pad_sequence(id_tensors, batch_first=True, padding_value=pad_id)

        # Build attention masks from pre-pad lengths (robust even if PAD id collides with real tokens).
        T = input_ids.shape[1]
        len_tensor = torch.tensor(lengths, dtype=torch.long).unsqueeze(1)  # [B,1]
        positions = torch.arange(T, dtype=torch.long).unsqueeze(0)  # [1,T]
        attention_mask = (positions < len_tensor).long()

        out = {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }

        if return_special_tokens_mask:
            special_padded = pad_sequence(special_masks, batch_first=True, padding_value=0)
            out["special_tokens_mask"] = special_padded.to(self.device)

        return out

    def _forward_embeddings(
        self,
        sequences: List[str],
        use_special_tokens: bool = False,
        require_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Embedding forward:
            - add_special_tokens=False by default
            - returns per-token embeddings [B, T, D], attention_mask [B, T],
            and (optionally) special_tokens_mask [B, T] if use_special_tokens=True.
        """
        encoded = self._tokenize_and_pad_caduceus(
            sequences=sequences,
            use_special_tokens=use_special_tokens,
            truncate_to_max_length=True,
            return_special_tokens_mask=use_special_tokens,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        special_tokens_mask = encoded.get("special_tokens_mask", None)

        def _do_forward():
            out = self.model(
                input_ids=input_ids,
                output_hidden_states=True,
                return_dict=True,
            )

            # Prefer hidden_states[-1] if present, otherwise last_hidden_state.
            if getattr(out, "hidden_states", None) is not None and out.hidden_states is not None:
                h = out.hidden_states[-1]
            else:
                h = out.last_hidden_state

            # Zero out pad positions for safe downstream use.
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)
            return h

        if require_grad:
            h = _do_forward()
        else:
            with torch.no_grad():
                h = _do_forward()

        return h, attention_mask, special_tokens_mask

    def infer_sequence_to_sequence_representative(
        self,
        sequences: List[str],
        use_special_tokens: bool = False,
        pool: str = "mean",
        exclude_special_tokens: bool = False,
        rc_ensemble: Optional[bool] = None,
        require_grad: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            sequence_embeddings:       [B, T, D] (pad positions zeroed)
            representative_embeddings: [B, D]    (pooled)

        Notes:
            - For Caduceus-Ph, the paper recommends post-hoc conjoining at inference:
            run forward + reverse-complement and average outputs.
            - For Caduceus-PS, the paper recommends RC invariance by splitting the final
            hidden state into two halves and averaging them (no RC forward needed).
        """
        if rc_ensemble is None:
            rc_ensemble = bool(self.rc_aug_state)

        seqs = [(s or "").upper() for s in sequences]
        h_fwd, m_fwd, stm_fwd = self._forward_embeddings(
            seqs, use_special_tokens=use_special_tokens, require_grad=require_grad
        )

        if rc_ensemble:
            comp = str.maketrans({"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"})
            rc_seqs = [s.translate(comp)[::-1] for s in seqs]
            h_rc, m_rc, stm_rc = self._forward_embeddings(
                rc_seqs, use_special_tokens=use_special_tokens, require_grad=require_grad
            )

            # Align RC embeddings back to the forward coordinate system before averaging.
            h_rc_aligned = self._align_rc_embeddings(h_rc, m_rc, stm_rc)
            h = 0.5 * (h_fwd + h_rc_aligned)
            m = m_fwd
            stm = stm_fwd
        else:
            h, m, stm = h_fwd, m_fwd, stm_fwd

        # Caduceus-PS paper-aligned conjoining (split hidden dim and average halves).
        h = self._ps_conjoin_hidden(h)

        # Pooling
        if exclude_special_tokens and use_special_tokens and stm is not None:
            m_pool = m * (1 - stm.long())
        else:
            m_pool = m

        if pool == "mean":
            denom = m_pool.sum(dim=1, keepdim=True).to(h.dtype).clamp_min(1.0)
            rep = (h * m_pool.unsqueeze(-1).to(h.dtype)).sum(dim=1) / denom
        elif pool == "last":
            # last token with mask==1
            B, T = m_pool.shape
            positions = torch.arange(T, device=m_pool.device).unsqueeze(0).expand(B, -1)
            masked_pos = positions.masked_fill(m_pool == 0, -1)
            idx = masked_pos.max(dim=1).values.clamp_min(0)
            rep = h[torch.arange(B, device=h.device), idx, :]
        else:
            raise ValueError(f"Unsupported pool='{pool}'. Use 'mean' or 'last'.")

        return h, rep

    def _sequence_to_representative(self, sequences: List[str], conditional_input=None) -> torch.Tensor:
        """
        Get representative embeddings as torch tensors for fine-tuning.

        This method is used by the GLMFinetuner for supervised classification tasks.
        Unlike infer_sequence_to_sequence_representative (often used in eval), this returns torch tensors
        to allow gradient backpropagation during training.

        Args:
            sequences: List of DNA sequences
            conditional_input: Optional metadata (unused for Caduceus)

        Returns:
            torch.Tensor: Representative embeddings of shape [batch_size, hidden_dim]
        """
        # NOTE: For finetuning you typically do NOT want RC ensembling here; let the trainer decide.
        _, rep = self.infer_sequence_to_sequence_representative(
            sequences=sequences,
            use_special_tokens=False,
            pool="mean",
            exclude_special_tokens=False,
            rc_ensemble=False,
            require_grad=True,
        )
        return rep

    def infer_sequence_to_sequence(self, sequences, conditional_input):
        """
        Not applicable for Caduceus (MLM).
        """
        seq_emb, sequence_repr = self.infer_sequence_to_sequence_representative(sequences)
        return None, seq_emb.cpu().numpy(), sequence_repr.cpu().numpy()

    def infer_masked_sequence_to_token_probs(
        self,
        sequences: List[str],
        variant_pos: int,
        variant_letters: List[str],
        reference_letters: List[str],
        use_special_tokens: bool = False,  # BEND default off
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        MLM-style single-position scoring.

        This supports tokenizers that add both leading and trailing special tokens by using
        the tokenizer's special_tokens_mask when available, rather than assuming a fixed offset.
        """
        if len(sequences) == 0:
            return None, None

        seqs = [(s or "").upper() for s in sequences]

        mask_id = getattr(self.tokenizer, "mask_token_id", None)
        if mask_id is None:
            raise ValueError("Tokenizer has no mask_token_id; cannot do MLM masking.")

        def nuc_to_id(n: str) -> int:
            ids = self.tokenizer.encode(n.upper(), add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Tokenizer does not map nucleotide '{n}' to a single token: {ids}")
            return int(ids[0])

        def compute_token_positions(attention_mask: torch.Tensor, special_tokens_mask: Optional[torch.Tensor]) -> torch.Tensor:
            """
            Returns token positions [B] for the forward strand corresponding to variant_pos in raw coordinates.
            """
            B, T = attention_mask.shape
            token_pos = torch.full((B,), -1, dtype=torch.long, device=attention_mask.device)
            for b in range(B):
                L = int(attention_mask[b].sum().item())
                if L <= 0:
                    continue
                if special_tokens_mask is None:
                    start = 0
                else:
                    stm = special_tokens_mask[b, :L].long()
                    start = 0
                    while start < L and stm[start].item() == 1:
                        start += 1
                tp = start + int(variant_pos)
                if 0 <= tp < L:
                    token_pos[b] = tp
            return token_pos

        def compute_rc_token_positions(attention_mask: torch.Tensor, special_tokens_mask: Optional[torch.Tensor]) -> torch.Tensor:
            """
            Returns token positions [B] for the reverse-complement strand corresponding to the same
            raw forward coordinate variant_pos.
            """
            B, T = attention_mask.shape
            token_pos = torch.full((B,), -1, dtype=torch.long, device=attention_mask.device)
            for b in range(B):
                L = int(attention_mask[b].sum().item())
                if L <= 0:
                    continue
                if special_tokens_mask is None:
                    start, end = 0, 0
                    mid_len = L
                else:
                    stm = special_tokens_mask[b, :L].long()
                    start = 0
                    while start < L and stm[start].item() == 1:
                        start += 1
                    end = 0
                    while end < (L - start) and stm[L - 1 - end].item() == 1:
                        end += 1
                    mid_len = L - start - end
                if mid_len <= 0:
                    continue
                rc_var = (mid_len - 1) - int(variant_pos)
                tp = start + rc_var
                if 0 <= tp < L:
                    token_pos[b] = tp
            return token_pos

        def forward_probs(seqs_in: List[str], token_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            encoded = self._tokenize_and_pad_caduceus(
                sequences=seqs_in,
                use_special_tokens=use_special_tokens,
                truncate_to_max_length=True,
                return_special_tokens_mask=use_special_tokens,
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]

            B, T = input_ids.shape
            masked = input_ids.clone()

            valid = (token_pos >= 0) & (token_pos < attention_mask.sum(dim=1))
            # Also require that the target token is not padding.
            for b in range(B):
                if valid[b].item():
                    tp = int(token_pos[b].item())
                    if attention_mask[b, tp].item() != 1:
                        valid[b] = False
                    else:
                        masked[b, tp] = mask_id

            with torch.no_grad():
                out = self.model(input_ids=masked, return_dict=True)
                logits = out.logits  # [B, T, V]
                probs_all = torch.softmax(logits, dim=-1)  # [B, T, V]

            # Gather probs at per-sample positions.
            b_idx = torch.arange(B, device=input_ids.device)
            tp_safe = token_pos.clamp(min=0)  # dummy 0 for invalid; will be zeroed later
            probs = probs_all[b_idx, tp_safe, :]  # [B, V]

            var_ids = torch.tensor([nuc_to_id(n) for n in variant_letters], device=input_ids.device)
            ref_ids = torch.tensor([nuc_to_id(n) for n in reference_letters], device=input_ids.device)

            var_p = probs.gather(1, var_ids.unsqueeze(1)).squeeze(1)
            ref_p = probs.gather(1, ref_ids.unsqueeze(1)).squeeze(1)

            var_p = var_p * valid.to(var_p.dtype)
            ref_p = ref_p * valid.to(ref_p.dtype)

            return var_p, ref_p

        # Forward
        encoded_fwd = self._tokenize_and_pad_caduceus(
            sequences=seqs,
            use_special_tokens=use_special_tokens,
            truncate_to_max_length=True,
            return_special_tokens_mask=use_special_tokens,
        )
        token_pos_fwd = compute_token_positions(encoded_fwd["attention_mask"], encoded_fwd.get("special_tokens_mask", None))

        var_p_fwd, ref_p_fwd = forward_probs(seqs, token_pos_fwd)

        if self.rc_aug_state:
            # Reverse-complement conjoining: average probabilities from forward and RC.
            comp = str.maketrans({"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"})
            rc_seqs = [s.translate(comp)[::-1] for s in seqs]

            encoded_rc = self._tokenize_and_pad_caduceus(
                sequences=rc_seqs,
                use_special_tokens=use_special_tokens,
                truncate_to_max_length=True,
                return_special_tokens_mask=use_special_tokens,
            )
            token_pos_rc = compute_rc_token_positions(encoded_rc["attention_mask"], encoded_rc.get("special_tokens_mask", None))

            var_p_rc, ref_p_rc = forward_probs(rc_seqs, token_pos_rc)

            var_p = 0.5 * (var_p_fwd + var_p_rc)
            ref_p = 0.5 * (ref_p_fwd + ref_p_rc)
        else:
            var_p, ref_p = var_p_fwd, ref_p_fwd

        return (
            var_p.detach().cpu().numpy().astype(np.float32),
            ref_p.detach().cpu().numpy().astype(np.float32),
        )

    def sequence_pos_to_prob_pos(self, sequences, pos, use_special_tokens: bool = False):
        """
        For MLM, the prediction for token at position `pos` comes from logits at that same token position.

        If special tokens are enabled, we compute the true token index using the tokenizer's
        special_tokens_mask (best effort) rather than assuming a fixed +1 offset.
        """
        if not use_special_tokens:
            return np.full(len(sequences), pos, dtype=np.int32)

        encoded = self._tokenize_and_pad_caduceus(
            sequences=[(s or "").upper() for s in sequences],
            use_special_tokens=True,
            truncate_to_max_length=True,
            return_special_tokens_mask=True,
        )
        attn = encoded["attention_mask"]
        stm = encoded.get("special_tokens_mask", None)

        B, T = attn.shape
        token_pos = np.full(B, -1, dtype=np.int32)

        for b in range(B):
            L = int(attn[b].sum().item())
            if L <= 0:
                continue
            start = 0
            if stm is not None:
                while start < L and int(stm[b, start].item()) == 1:
                    start += 1
            tp = start + int(pos)
            if 0 <= tp < L:
                token_pos[b] = tp

        return token_pos

    def infer_sequence_to_labels_probs(self, sequences: List[str], conditional_input=None) -> Optional[np.ndarray]:
        return None

    def load_checkpoint(self, checkpoint_path: str):
        print(f"Loading checkpoint from: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(state, dict) and "model_state_dict" in state:
            self.model.load_state_dict(state["model_state_dict"])
        else:
            self.model.load_state_dict(state)
        print("Checkpoint loaded successfully")
