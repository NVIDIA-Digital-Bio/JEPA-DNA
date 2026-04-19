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
# - https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks — CC-BY-NC-SA-4.0
# - https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes (chr*.fa.gz) — LicenseRef-UCSC-Genome-Browser
# - https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.fa.gz — LicenseRef-UCSC-Genome-Browser
# - https://hgdownload.soe.ucsc.edu/goldenPath/danRer11/bigZips/danRer11.fa.gz — LicenseRef-UCSC-Genome-Browser
# - https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.fa.gz — LicenseRef-UCSC-Genome-Browser
# - https://hgdownload.soe.ucsc.edu/goldenPath/ce11/bigZips/ce11.fa.gz — LicenseRef-UCSC-Genome-Browser
# - https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-57/fasta/arabidopsis_thaliana/dna/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz — Apache-2.0

"""
Dataset module for multi-species genomic language model pre-training.

Supports loading data from:
- HuggingFace datasets (e.g., InstaDeepAI/nucleotide_transformer_downstream_tasks)
- Local FASTA files
- UCSC Genome Browser downloads

Based on DNABERT-2 pre-training approach:
- Human Genome Dataset: 2.75B bases
- Multi-Species Genome Dataset: 32.49B bases from 135 species
- Filtered to include only A, T, C, G (excluding N bases)
"""

import os
import random
from typing import List, Optional, Dict, Any

from torch.utils.data import Dataset


def load_sequences_from_huggingface(
    dataset_name: str = "InstaDeepAI/nucleotide_transformer_downstream_tasks",
    subset: str = None,
    split: str = "train",
    sequence_column: str = "sequence",
    max_sequences: int = None,
) -> List[str]:
    """
    Load DNA sequences from a HuggingFace dataset.
    
    Args:
        dataset_name: HuggingFace dataset name
        subset: Dataset subset/config name (optional)
        split: Dataset split ("train", "test", "validation")
        sequence_column: Column name containing sequences
        max_sequences: Maximum number of sequences to load (None for all)
    
    Returns:
        List of DNA sequences
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")
    
    print(f"Loading dataset from HuggingFace: {dataset_name}")
    if subset:
        dataset = load_dataset(dataset_name, subset, split=split)
    else:
        dataset = load_dataset(dataset_name, split=split)
    
    sequences = []
    for i, item in enumerate(dataset):
        if max_sequences and i >= max_sequences:
            break
        if sequence_column in item:
            sequences.append(item[sequence_column])
    
    print(f"Loaded {len(sequences)} sequences from HuggingFace")
    return sequences


def download_human_genome(
    output_dir: str,
    chromosomes: List[str] = None,
    chunk_size: int = 512,
    max_chunks_per_chrom: int = None,
    stride: int = None,
) -> List[str]:
    """
    Download human genome (GRCh38/hg38) from UCSC for pre-training.
    
    DNABERT-2 used 2.75 billion bases from the human genome.
    
    Args:
        output_dir: Directory to cache downloaded chromosome files
        chromosomes: List of chromosomes (default: all autosomes + X, Y)
        chunk_size: Size of each sequence chunk (default: 512, matching DNABERT-2)
        max_chunks_per_chrom: Maximum chunks per chromosome (None for all)
        stride: Stride between chunks (default: chunk_size // 2 for 50% overlap)
    
    Returns:
        List of DNA sequence chunks
    """
    import urllib.request
    import gzip
    
    os.makedirs(output_dir, exist_ok=True)
    
    if chromosomes is None:
        # Full human genome - all chromosomes used by DNABERT-2
        chromosomes = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
    
    if stride is None:
        stride = chunk_size // 2  # 50% overlap
    
    sequences = []
    base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes"
    
    total_bases = 0
    
    for chrom in chromosomes:
        local_path = os.path.join(output_dir, f"{chrom}.fa.gz")
        
        # Download if not cached
        if not os.path.exists(local_path):
            url = f"{base_url}/{chrom}.fa.gz"
            print(f"Downloading {chrom} from UCSC...")
            try:
                urllib.request.urlretrieve(url, local_path)
                print(f"  Downloaded: {local_path}")
            except Exception as e:
                print(f"  Warning: Could not download {chrom}: {e}")
                continue
        else:
            print(f"Using cached: {local_path}")
        
        # Read and chunk the sequence
        print(f"Processing {chrom}...")
        try:
            with gzip.open(local_path, 'rt') as f:
                seq_parts = []
                for line in f:
                    if line.startswith('>'):
                        continue
                    seq_parts.append(line.strip().upper())
                
                full_seq = ''.join(seq_parts)
                
                # Filter to valid bases only (A, T, C, G - like DNABERT-2)
                valid_bases = set('ATCG')
                clean_seq = ''.join(base for base in full_seq if base in valid_bases)
                
                total_bases += len(clean_seq)
                print(f"  {chrom}: {len(clean_seq):,} valid bases")
                
                # Chunk the sequence with overlap
                num_chunks = 0
                for i in range(0, len(clean_seq) - chunk_size + 1, stride):
                    if max_chunks_per_chrom and num_chunks >= max_chunks_per_chrom:
                        break
                    sequences.append(clean_seq[i:i + chunk_size])
                    num_chunks += 1
                
                print(f"  {chrom}: {num_chunks:,} chunks extracted")
                    
        except Exception as e:
            print(f"  Warning: Could not process {chrom}: {e}")
            continue
    
    print(f"\nHuman genome summary:")
    print(f"  Total valid bases: {total_bases:,}")
    print(f"  Total chunks: {len(sequences):,}")
    print(f"  Chunk size: {chunk_size}")
    return sequences


def download_multispecies_genome(
    output_dir: str,
    species_list: List[Dict[str, str]] = None,
    chunk_size: int = 512,
    max_chunks_per_species: int = None,
    stride: int = None,
) -> List[str]:
    """
    Download multi-species genome data for pre-training.
    
    DNABERT-2 used 32.49 billion bases from 135 species across 7 categories:
    - Mammals, Birds, Fish, Reptiles, Amphibians, Invertebrates, Plants
    
    This function provides access to commonly used reference genomes.
    For the full 135-species dataset, see DNABERT-2 paper supplementary.
    
    Args:
        output_dir: Directory to cache downloaded files
        species_list: List of species configs with 'name', 'url', 'filename'
        chunk_size: Size of each sequence chunk
        max_chunks_per_species: Maximum chunks per species
        stride: Stride between chunks
    
    Returns:
        List of DNA sequence chunks
    """
    import urllib.request
    import gzip
    
    os.makedirs(output_dir, exist_ok=True)
    
    if stride is None:
        stride = chunk_size // 2
    
    # Default: commonly used model organisms (subset of DNABERT-2's 135 species)
    if species_list is None:
        species_list = [
            # Mammals
            {
                "name": "mouse",
                "url": "https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.fa.gz",
                "filename": "mm39.fa.gz",
            },
            # Fish
            {
                "name": "zebrafish", 
                "url": "https://hgdownload.soe.ucsc.edu/goldenPath/danRer11/bigZips/danRer11.fa.gz",
                "filename": "danRer11.fa.gz",
            },
            # Invertebrates
            {
                "name": "fly",
                "url": "https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.fa.gz",
                "filename": "dm6.fa.gz",
            },
            {
                "name": "worm",
                "url": "https://hgdownload.soe.ucsc.edu/goldenPath/ce11/bigZips/ce11.fa.gz",
                "filename": "ce11.fa.gz",
            },
            # Plants
            {
                "name": "arabidopsis",
                "url": "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-57/fasta/arabidopsis_thaliana/dna/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
                "filename": "arabidopsis.fa.gz",
            },
        ]
    
    sequences = []
    total_bases = 0
    
    for species in species_list:
        name = species["name"]
        url = species["url"]
        filename = species["filename"]
        local_path = os.path.join(output_dir, filename)
        
        # Download if not cached
        if not os.path.exists(local_path):
            print(f"Downloading {name} genome...")
            try:
                urllib.request.urlretrieve(url, local_path)
                print(f"  Downloaded: {local_path}")
            except Exception as e:
                print(f"  Warning: Could not download {name}: {e}")
                continue
        else:
            print(f"Using cached: {local_path}")
        
        # Process the genome
        print(f"Processing {name}...")
        try:
            with gzip.open(local_path, 'rt') as f:
                current_seq = []
                species_bases = 0
                species_chunks = 0
                
                for line in f:
                    if line.startswith('>'):
                        # Process previous sequence
                        if current_seq:
                            full_seq = ''.join(current_seq)
                            valid_bases = set('ATCG')
                            clean_seq = ''.join(b for b in full_seq if b in valid_bases)
                            species_bases += len(clean_seq)
                            
                            for i in range(0, len(clean_seq) - chunk_size + 1, stride):
                                if max_chunks_per_species and species_chunks >= max_chunks_per_species:
                                    break
                                sequences.append(clean_seq[i:i + chunk_size])
                                species_chunks += 1
                            
                            current_seq = []
                    else:
                        current_seq.append(line.strip().upper())
                
                # Process last sequence
                if current_seq:
                    full_seq = ''.join(current_seq)
                    valid_bases = set('ATCG')
                    clean_seq = ''.join(b for b in full_seq if b in valid_bases)
                    species_bases += len(clean_seq)
                    
                    for i in range(0, len(clean_seq) - chunk_size + 1, stride):
                        if max_chunks_per_species and species_chunks >= max_chunks_per_species:
                            break
                        sequences.append(clean_seq[i:i + chunk_size])
                        species_chunks += 1
                
                total_bases += species_bases
                print(f"  {name}: {species_bases:,} bases, {species_chunks:,} chunks")
                
        except Exception as e:
            print(f"  Warning: Could not process {name}: {e}")
            continue
    
    print(f"\nMulti-species genome summary:")
    print(f"  Species processed: {len(species_list)}")
    print(f"  Total valid bases: {total_bases:,}")
    print(f"  Total chunks: {len(sequences):,}")
    return sequences


def load_dnabert2_pretraining_data(
    root_data_dir: str,
    include_human: bool = True,
    include_multispecies: bool = True,
    human_chromosomes: List[str] = None,
    chunk_size: int = 512,
    max_chunks_per_source: int = None,
    test_mode: bool = False,
) -> List[str]:
    """
    Load pre-training data following DNABERT-2's approach.
    
    DNABERT-2 was pre-trained on:
    - Human Genome: 2.75 billion bases (GRCh38)
    - Multi-Species: 32.49 billion bases from 135 species
    
    Args:
        root_data_dir: Root directory for data storage
        include_human: Include human genome
        include_multispecies: Include multi-species genomes
        human_chromosomes: Specific chromosomes (None for all)
        chunk_size: Sequence chunk size (default: 512)
        max_chunks_per_source: Limit chunks per source for testing
        test_mode: If True, use minimal data for testing
    
    Returns:
        List of DNA sequence chunks
    """
    all_sequences = []
    
    # Create subdirectories
    human_dir = os.path.join(root_data_dir, "pretrain", "human_genome")
    multispecies_dir = os.path.join(root_data_dir, "pretrain", "multispecies_genome")
    
    max_total_samples = None  # Will be set in test_mode
    if test_mode:
        # Minimal data for sanity check - limit downloads upfront
        human_chromosomes = ["chr22"]  # Only chr22 (smallest autosome)
        max_chunks_per_source = 10000  # Limit chunks during extraction (not after)
        include_multispecies = False   # Skip multi-species entirely
        max_total_samples = 10000      # Final safety cap
        print("SANITY CHECK MODE: Using chr22 only, max 10k samples, no multi-species")
    
    if include_human:
        print("\n" + "="*60)
        print("Loading Human Genome (GRCh38)")
        print("="*60)
        human_seqs = download_human_genome(
            output_dir=human_dir,
            chromosomes=human_chromosomes,
            chunk_size=chunk_size,
            max_chunks_per_chrom=max_chunks_per_source,
        )
        all_sequences.extend(human_seqs)
    
    if include_multispecies:
        print("\n" + "="*60)
        print("Loading Multi-Species Genomes")
        print("="*60)
        multispecies_seqs = download_multispecies_genome(
            output_dir=multispecies_dir,
            chunk_size=chunk_size,
            max_chunks_per_species=max_chunks_per_source,
        )
        all_sequences.extend(multispecies_seqs)
    
    # Limit total samples in test mode
    if max_total_samples and len(all_sequences) > max_total_samples:
        import random
        random.shuffle(all_sequences)
        all_sequences = all_sequences[:max_total_samples]
        print(f"\nSANITY CHECK: Truncated to {max_total_samples:,} samples")
    
    print(f"\n{'='*60}")
    print(f"TOTAL: {len(all_sequences):,} sequence chunks loaded")
    print(f"{'='*60}")
    
    return all_sequences


class DNASequenceDataset(Dataset):
    """
    Dataset for DNA sequences for MLM pre-training.
    
    Can load sequences from:
    - List of strings
    - FASTA files
    - Text files (one sequence per line)
    """
    
    def __init__(
        self,
        sequences: Optional[List[str]] = None,
        file_path: Optional[str] = None,
        tokenizer: Any = None,
        max_length: Optional[int] = 512,
        mlm_probability: float = 0.15,
    ):
        """
        Initialize the dataset.
        
        Args:
            sequences: List of DNA sequences (if not loading from file)
            file_path: Path to FASTA or text file containing sequences
            tokenizer: Tokenizer to use for encoding sequences
            max_length: Maximum sequence length (None = no truncation, use pre-chunked sequences as-is)
            mlm_probability: Probability of masking tokens for MLM (default: 0.15)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        
        # Load sequences
        if sequences is not None:
            self.sequences = sequences
        elif file_path is not None:
            self.sequences = self._load_from_file(file_path)
        else:
            raise ValueError("Either sequences or file_path must be provided")
        
        # Filter sequences - keep only A, T, C, G (like DNABERT-2)
        self.sequences = self._filter_sequences(self.sequences)
        
        print(f"Loaded {len(self.sequences)} sequences for MLM pre-training")
    
    def _load_from_file(self, file_path: str) -> List[str]:
        """Load sequences from FASTA or text file."""
        sequences = []
        
        if file_path.endswith(('.fa', '.fasta', '.fna')):
            # FASTA format
            current_seq = []
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('>'):
                        if current_seq:
                            sequences.append(''.join(current_seq))
                            current_seq = []
                    else:
                        current_seq.append(line.upper())
                if current_seq:
                    sequences.append(''.join(current_seq))
        else:
            # Text file - one sequence per line
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip().upper()
                    if line and not line.startswith('>'):
                        sequences.append(line)
        
        return sequences
    
    def _filter_sequences(self, sequences: List[str]) -> List[str]:
        """Filter sequences to keep only valid DNA (A, T, C, G)."""
        valid_bases = set('ATCG')
        filtered = []
        for seq in sequences:
            # Check if sequence contains only valid bases
            if all(base in valid_bases for base in seq):
                filtered.append(seq)
            else:
                # Remove invalid characters
                clean_seq = ''.join(base for base in seq if base in valid_bases)
                if len(clean_seq) >= 10:  # Keep if at least 10bp remain
                    filtered.append(clean_seq)
        return filtered
    
    def _chunk_sequence(self, sequence: str) -> List[str]:
        """Split long sequence into chunks of max_length."""
        chunks = []
        # Calculate stride with 50% overlap
        stride = self.max_length // 2
        for i in range(0, len(sequence) - self.max_length + 1, stride):
            chunks.append(sequence[i:i + self.max_length])
        # Add the last chunk if there's remaining sequence
        if len(sequence) % stride != 0 and len(sequence) >= self.max_length:
            chunks.append(sequence[-self.max_length:])
        elif len(sequence) < self.max_length:
            chunks.append(sequence)  # Keep short sequences as is
        return chunks
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        
        # Truncate to max_length if specified (random crop for data augmentation)
        # If max_length is None, return sequence as-is (for pre-chunked data)
        if self.max_length is not None and len(sequence) > self.max_length:
            start = random.randint(0, len(sequence) - self.max_length)
            sequence = sequence[start:start + self.max_length]
        
        return sequence


def get_multi_species_dataset(
    root_data_dir: str,
    tokenizer: Any = None,
    chunk_size: int = 512,
    data_config: Optional[Dict[str, Any]] = None,
) -> DNASequenceDataset:
    """
    Get multi-species dataset for JEPA pre-training.
    
    Loads sequences using load_dnabert2_pretraining_data (which handles chunking at bp level),
    then creates DNASequenceDataset with max_length=None (no truncation in dataset).
    
    Args:
        root_data_dir: Root directory for data storage
        tokenizer: Tokenizer instance (optional, can be None)
        chunk_size: Sequence chunk size (used in load_dnabert2_pretraining_data)
        data_config: Data configuration dictionary with dataset-specific parameters
    
    Returns:
        DNASequenceDataset instance with max_length=None
    """
    if data_config is None:
        data_config = {}
    
    # Load sequences (chunking happens here at bp level)
    sequences = load_dnabert2_pretraining_data(
        root_data_dir=root_data_dir,
        include_human=data_config.get("include_human", True),
        include_multispecies=data_config.get("include_multispecies", True),
        human_chromosomes=data_config.get("human_chromosomes"),
        chunk_size=chunk_size,
        max_chunks_per_source=data_config.get("max_chunks_per_source"),
        test_mode=data_config.get("test_mode", False),
    )
    
    # Create dataset with max_length=None (no truncation - sequences are pre-chunked)
    dataset = DNASequenceDataset(
        sequences=sequences,
        tokenizer=tokenizer,
        max_length=None,  # No truncation - collator handles token truncation
        mlm_probability=0.0,  # No MLM masking, JEPA does its own
    )
    
    return dataset
