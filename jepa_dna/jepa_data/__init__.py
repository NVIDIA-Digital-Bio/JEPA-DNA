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

"""Data utilities for JEPA pre-training.

Includes dataset classes, data loaders, collators, and mask samplers.
"""

from .multi_species_datasets import (
    get_multi_species_dataset,
)
from .open_genome2_dataset import (
    get_open_genome2_dataset,
)
from .reference_genome_dataset import (
    get_reference_genome_dataset,
)
from .jepa_dataset_factory import (
    SUPPORTED_DATASET_NAMES,
    get_jepa_dataset_getter,
    validate_dataset_name,
)
from .jepa_collator import JEPACollator
from .jepa_mask_sampler import DNAMaskSampler


__all__ = [
    'get_multi_species_dataset',
    'get_open_genome2_dataset',
    'get_reference_genome_dataset',
    'SUPPORTED_DATASET_NAMES',
    'get_jepa_dataset_getter',
    'validate_dataset_name',
    'JEPACollator',
    'DNAMaskSampler',
]

