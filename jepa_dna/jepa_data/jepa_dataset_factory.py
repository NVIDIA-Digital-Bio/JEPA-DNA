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

"""Registry / factory for JEPA pre-training dataset loaders by ``dataset_name``."""

from typing import Any, Callable, Dict, FrozenSet

from .multi_species_datasets import get_multi_species_dataset
from .open_genome2_dataset import get_open_genome2_dataset
from .reference_genome_dataset import get_reference_genome_dataset

# dataset_name -> getter(root_data_dir, tokenizer, chunk_size, data_config) -> Dataset
_DATASET_GETTERS: Dict[str, Callable[..., Any]] = {
    "multi-species": get_multi_species_dataset,
    "open-genome2": get_open_genome2_dataset,
    "reference_genome": get_reference_genome_dataset,
}

SUPPORTED_DATASET_NAMES: FrozenSet[str] = frozenset(_DATASET_GETTERS.keys())


def validate_dataset_name(dataset_name: str) -> None:
    if dataset_name not in SUPPORTED_DATASET_NAMES:
        allowed = ", ".join(sorted(SUPPORTED_DATASET_NAMES))
        raise ValueError(
            f"Unknown dataset_name: {dataset_name}. Must be one of: {allowed}"
        )


def get_jepa_dataset_getter(dataset_name: str) -> Callable[..., Any]:
    """
    Return the loader function for the given ``dataset_name``.

    The returned callable matches ``get_multi_species_dataset``'s signature:
    ``(root_data_dir, tokenizer=None, chunk_size=512, data_config=None)``.
    """
    validate_dataset_name(dataset_name)
    return _DATASET_GETTERS[dataset_name]
