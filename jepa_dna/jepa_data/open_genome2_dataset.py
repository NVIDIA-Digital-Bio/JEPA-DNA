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
# - https://huggingface.co/datasets/arcinstitute/opengenome2 — Apache-2.0

"""
Dataset module for Open-Genome2 pre-training data.

Loads sequences using load_dataset from the datasets library, matching the reference implementation.
Uses IterableDataset for efficient multi-worker data loading with on-the-fly truncation via random crop.

Data location: {root_data_dir}/pretrain/open-genome2/datasets--arcinstitute--opengenome2/
"""

import os
import glob
import random
import torch
from typing import List, Optional, Any, Dict

try:
    from datasets import load_dataset, Features, Value, Dataset
except ImportError:
    raise ImportError("Please install datasets: pip install datasets")

from torch.utils.data import IterableDataset


def load_opengenome2_dataset(
    root_data_dir: str,
    num_proc: int = 64,
    test_mode: bool = False,
) -> Dataset:
    """Load OpenGenome2 dataset into memory-mapped Arrow format.
    
    First call takes ~10 min with num_proc=64. Subsequent calls load from cache instantly.
    
    Args:
        root_data_dir: Root directory for data storage
        num_proc: Number of processes for loading (default: 64)
        test_mode: If True, use fewer processes for faster testing
    
    Returns:
        HuggingFace Dataset object (memory-mapped Arrow format)
    """
    # Path to the cached HuggingFace dataset
    cache_dir = os.path.join(root_data_dir, "pretrain", "open-genome2")
    dataset_cache_path = os.path.join(cache_dir, "datasets--arcinstitute--opengenome2")
    
    if not os.path.exists(dataset_cache_path):
        raise FileNotFoundError(
            f"Open-Genome2 dataset cache not found at: {dataset_cache_path}\n"
            f"Please ensure the dataset is cached at this location."
        )
    
    print(f"\n{'='*60}")
    print("Loading Open-Genome2 Dataset")
    print(f"{'='*60}")
    print(f"Cache directory: {dataset_cache_path}")
    
    # Find the snapshot directory (should be only one)
    snapshots_dir = os.path.join(dataset_cache_path, "snapshots")
    if not os.path.exists(snapshots_dir):
        raise FileNotFoundError(f"Snapshots directory not found: {snapshots_dir}")
    
    snapshot_dirs = [d for d in os.listdir(snapshots_dir) 
                     if os.path.isdir(os.path.join(snapshots_dir, d))]
    
    if not snapshot_dirs:
        raise FileNotFoundError(f"No snapshot directories found in {snapshots_dir}")
    
    # Use the first snapshot (typically there's only one)
    snapshot_path = os.path.join(snapshots_dir, snapshot_dirs[0])
    json_base_path = os.path.join(snapshot_path, "json", "pretraining_or_both_phases")
    
    if not os.path.exists(json_base_path):
        raise FileNotFoundError(f"JSON directory not found: {json_base_path}")
    
    print(f"Loading from snapshot: {snapshot_dirs[0]}")
    print(f"JSON base path: {json_base_path}")
    
    # Find all JSON files in subdirectories (including gzipped)
    json_files = []
    for subdir in os.listdir(json_base_path):
        subdir_path = os.path.join(json_base_path, subdir)
        if os.path.isdir(subdir_path):
            # Find JSON/JSONL files (including gzipped)
            json_files.extend(glob.glob(os.path.join(subdir_path, "*.json")))
            json_files.extend(glob.glob(os.path.join(subdir_path, "*.jsonl")))
            json_files.extend(glob.glob(os.path.join(subdir_path, "*.json.gz")))
            json_files.extend(glob.glob(os.path.join(subdir_path, "*.jsonl.gz")))
            # Also check train subdirectory if it exists
            train_path = os.path.join(subdir_path, "train")
            if os.path.exists(train_path):
                json_files.extend(glob.glob(os.path.join(train_path, "*.json")))
                json_files.extend(glob.glob(os.path.join(train_path, "*.jsonl")))
                json_files.extend(glob.glob(os.path.join(train_path, "*.json.gz")))
                json_files.extend(glob.glob(os.path.join(train_path, "*.jsonl.gz")))
    
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {json_base_path}")
    
    print(f"Found {len(json_files)} JSON files")
    
    # Use load_dataset like the reference code
    print("Loading dataset using load_dataset...")
    
    # Define features schema (matching reference)
    features = Features({
        "record": Value("string"),
        "text": Value("string"),
    })
    
    # Adjust num_proc for test mode
    if test_mode:
        num_proc = min(num_proc, 4)  # Use fewer processes in test mode
    
    # Use load_dataset with json format and data_files
    # This handles gzipped files automatically and can use multiprocessing
    try:
        dataset = load_dataset(
            "json",
            data_files=json_files,
            split="train",
            num_proc=num_proc,
            features=features,
        )
        
        print(f"Dataset loaded successfully")
        print(f"Dataset columns: {dataset.column_names}")
        print(f"Dataset size: {len(dataset):,} examples")
        
    except Exception as e:
        raise RuntimeError(
            f"Failed to load Open-Genome2 dataset using load_dataset.\n"
            f"Error: {str(e)}\n"
            f"Please ensure the datasets library is installed and files are accessible."
        ) from e
    
    return dataset


class OpenGenome2SequenceDataset(IterableDataset):
    """
    IterableDataset wrapper for Open-Genome2 HuggingFace dataset.
    
    Efficient multi-worker data loading with on-the-fly truncation via random crop.
    Each worker processes its shard of the dataset independently.
    """
    
    def __init__(
        self,
        hf_dataset: Dataset,
        chunk_size: int = 512,
        tokenizer: Any = None,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        """
        Initialize the IterableDataset wrapper.
        
        Args:
            hf_dataset: HuggingFace Dataset object
            chunk_size: Maximum sequence length in base pairs (truncation via random crop)
            tokenizer: Tokenizer instance (optional, for compatibility)
            seed: Random seed for reproducibility
            rank: Process rank for distributed training (default: 0)
            world_size: Total number of processes (default: 1)
        """
        self.hf_dataset = hf_dataset
        self.chunk_size = chunk_size
        self.tokenizer = tokenizer
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.ds_len = len(hf_dataset)
        self.valid_bases = set('ATCG')
        
        print(f"Dataset size: {self.ds_len:,} examples")
        print(f"Chunk size: {chunk_size} bp")
        print(f"Rank: {rank}, World size: {world_size}")
    
    def __iter__(self):
        """Iterate over dataset with per-worker sharding and random cropping.
        
        Deterministic behavior: For the same seed, rank, world_size, and num_workers,
        this will produce the same sequence order and random crops.
        """
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1
        
        # Calculate sharding: each worker processes its portion
        total_slots = self.world_size * num_workers
        my_slot = self.rank * num_workers + worker_id
        
        # Per-worker RNG seed for reproducibility
        # Note: num_workers must be constant across runs for full determinism
        seed = self.seed + self.rank * 1000 + worker_id
        rng = random.Random(seed)
        
        # Each worker iterates over its shard of the dataset
        for idx in range(my_slot, self.ds_len, total_slots):
            ex = self.hf_dataset[idx]
            text = ex.get("text") or ex.get("sequence") or ""
            
            if not text or len(text) < self.chunk_size:
                continue
            
            # Filter to valid bases only (A, T, C, G)
            clean_seq = ''.join(base for base in text.upper() if base in self.valid_bases)
            
            # Skip if too short after cleaning
            if len(clean_seq) < self.chunk_size:
                continue
            
            # Skip sequences with 'N' after cleaning (shouldn't happen, but safety check)
            if "N" in clean_seq:
                continue
            
            # Random crop truncation (data augmentation)
            start = rng.randint(0, len(clean_seq) - self.chunk_size)
            seq = clean_seq[start:start + self.chunk_size]
            
            yield seq


def get_open_genome2_dataset(
    root_data_dir: str,
    tokenizer: Any = None,
    chunk_size: int = 512,
    data_config: Optional[Dict[str, Any]] = None,
) -> OpenGenome2SequenceDataset:
    """
    Get Open-Genome2 dataset for JEPA pre-training.
    
    Loads the HuggingFace dataset object, then wraps it in OpenGenome2SequenceDataset
    which applies truncation via sampling in __iter__ with multi-worker support.
    
    Args:
        root_data_dir: Root directory for data storage
        tokenizer: Tokenizer instance (optional, for compatibility)
        chunk_size: Maximum sequence length in base pairs (truncation via random crop)
        data_config: Data configuration dictionary with dataset-specific parameters.
                     Can include: num_proc, test_mode, seed, rank, world_size
    
    Returns:
        OpenGenome2SequenceDataset instance (IterableDataset) with truncation via sampling
    """
    if data_config is None:
        data_config = {}
    
    num_proc = data_config.get("num_proc", 64)
    test_mode = data_config.get("test_mode", False)
    seed = data_config.get("seed", 42)
    rank = data_config.get("rank", 0)
    world_size = data_config.get("world_size", 1)
    
    # Load HuggingFace dataset object (memory-mapped Arrow format)
    hf_dataset = load_opengenome2_dataset(
        root_data_dir=root_data_dir,
        num_proc=num_proc,
        test_mode=test_mode,
    )
    
    # Wrap in IterableDataset with truncation via sampling and multi-worker support
    dataset = OpenGenome2SequenceDataset(
        hf_dataset=hf_dataset,
        chunk_size=chunk_size,  # Truncate to chunk_size at bp level
        tokenizer=tokenizer,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    
    return dataset
