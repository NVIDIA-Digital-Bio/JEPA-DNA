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
Reference genome chunks for JEPA pre-training (e.g. hg38), HyenaDNA-style single reference.

Data layout: {root_data_dir}/pretrain/reference_genome/{reference_fasta_filename}
Default FASTA: hg38.fa (download via ensure_reference_genome if missing).
"""

import os
import random
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

from .data_utils import ensure_reference_genome
from .multi_species_datasets import DNASequenceDataset


def _filter_atcg(seq: str) -> str:
    valid = set("ATCG")
    return "".join(b for b in seq.upper() if b in valid)


def _parse_fasta_contigs(fasta_path: str) -> List[tuple]:
    """Return list of (header_line, sequence_string) for each contig."""
    contigs: List[tuple] = []
    current_header: Optional[str] = None
    parts: List[str] = []
    with open(fasta_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None and parts:
                    contigs.append((current_header, "".join(parts)))
                current_header = line[1:].split()[0] if len(line) > 1 else ""
                parts = []
            else:
                parts.append(line.upper())
        if current_header is not None and parts:
            contigs.append((current_header, "".join(parts)))
    return contigs


def load_reference_genome_chunks(
    root_data_dir: str,
    chunk_size: int = 512,
    data_config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Load overlapping chunks from a reference FASTA (same stride idea as multi-species human loader).

    Args:
        root_data_dir: Root data directory (e.g. /data/sense/common/data/)
        chunk_size: DNA bases per chunk
        data_config: Optional keys:
            - reference_fasta_path: absolute path override
            - reference_fasta_filename: file under pretrain/reference_genome/ (default hg38.fa)
            - reference_chromosomes: list of contig name substrings to keep (None = all)
            - chunk_stride: override stride (default chunk_size // 2)
            - max_chunks_per_source: max chunks per contig (None = unlimited)
            - test_mode: if True, small subset for sanity checks
    """
    if data_config is None:
        data_config = {}

    ref_dir = os.path.join(root_data_dir, "pretrain", "reference_genome")
    os.makedirs(ref_dir, exist_ok=True)

    fasta_path = data_config.get("reference_fasta_path")
    if not fasta_path:
        fname = data_config.get("reference_fasta_filename", "hg38.fa")
        fasta_path = os.path.join(ref_dir, fname)

    if not os.path.isfile(fasta_path):
        print(f"Reference FASTA not found at {fasta_path}, downloading hg38...")
        ensure_reference_genome(fasta_path)

    stride = data_config.get("chunk_stride")
    if stride is None:
        stride = max(1, chunk_size // 2)

    chrom_filter: Optional[List[str]] = data_config.get("reference_chromosomes")
    max_per_contig: Optional[int] = data_config.get("max_chunks_per_source")
    test_mode = bool(data_config.get("test_mode", False))

    if test_mode:
        chrom_filter = chrom_filter or ["chr22"]
        max_per_contig = min(max_per_contig or 5000, 5000)
        print("SANITY CHECK MODE (reference_genome): limiting contigs/chunks for quick runs")

    contigs = _parse_fasta_contigs(fasta_path)
    sequences: List[str] = []

    for header, raw in contigs:
        if chrom_filter:
            if not any(c in header for c in chrom_filter):
                continue
        clean = _filter_atcg(raw)
        if len(clean) < chunk_size:
            if len(clean) >= 10:
                sequences.append(clean)
            continue
        n = 0
        for i in range(0, len(clean) - chunk_size + 1, stride):
            if max_per_contig is not None and n >= max_per_contig:
                break
            sequences.append(clean[i : i + chunk_size])
            n += 1

    if test_mode and len(sequences) > 10000:
        random.shuffle(sequences)
        sequences = sequences[:10000]
        print(f"SANITY CHECK: truncated reference_genome to {len(sequences)} chunks")

    print(f"Reference genome: {len(sequences):,} chunks from {fasta_path} (chunk_size={chunk_size}, stride={stride})")
    return sequences


def get_reference_genome_dataset(
    root_data_dir: str,
    tokenizer: Any = None,
    chunk_size: int = 512,
    data_config: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Build a DNASequenceDataset of pre-chunked reference sequences (collator handles token lengths)."""
    if data_config is None:
        data_config = {}
    sequences = load_reference_genome_chunks(
        root_data_dir=root_data_dir,
        chunk_size=chunk_size,
        data_config=data_config,
    )
    return DNASequenceDataset(
        sequences=sequences,
        tokenizer=tokenizer,
        max_length=None,
        mlm_probability=0.0,
    )
