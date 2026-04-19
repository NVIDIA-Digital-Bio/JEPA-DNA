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
Schedulers for JEPA training.

Includes weight decay scheduling utilities and linear masking schedule.
"""

import math
from typing import Tuple

import torch


class CosineWDSchedule:
    """
    Cosine weight decay schedule from ref_wd to final_wd.
    
    Similar to i-JEPA's weight decay scheduling. If final_wd == ref_wd,
    weight decay stays constant throughout training.
    """
    
    def __init__(self, optimizer, ref_wd: float, final_wd: float, T_max: int):
        """
        Args:
            optimizer: The optimizer to modify
            ref_wd: Starting weight decay (reference)
            final_wd: Final weight decay at end of training
            T_max: Total number of steps
        """
        self.optimizer = optimizer
        self.ref_wd = ref_wd
        self.final_wd = final_wd
        self.T_max = T_max
        self._step = 0
        self._current_wd = ref_wd  # Track current value
    
    def step(self) -> float:
        """
        Step the scheduler and update optimizer's weight decay.
        
        Returns:
            The new weight decay value
        """
        self._step += 1
        progress = self._step / max(1, self.T_max)
        
        # Cosine interpolation between ref_wd and final_wd
        new_wd = self.final_wd + (self.ref_wd - self.final_wd) * 0.5 * (1. + math.cos(math.pi * progress))
        
        # Clamp based on direction of change
        if self.final_wd <= self.ref_wd:
            new_wd = max(self.final_wd, new_wd)
        else:
            new_wd = min(self.final_wd, new_wd)
        
        # Update weight decay for all parameter groups
        for group in self.optimizer.param_groups:
                group['weight_decay'] = new_wd
        
        self._current_wd = new_wd
        return new_wd
    
    def get_wd(self) -> float:
        """Get current weight decay without stepping."""
        return self._current_wd


class LinearMaskingSchedule:
    """
    Linear schedule for JEPA masking parameters over training.

    Interpolates max_num_regions, min_mask_ratio, and max_mask_ratio from
    start to end values. Ensures min_mask_ratio <= max_mask_ratio at all steps.
    """

    def __init__(
        self,
        T_max: int,
        max_num_regions_start: int,
        max_num_regions_end: int,
        min_mask_ratio_start: float,
        min_mask_ratio_end: float,
        max_mask_ratio_start: float,
        max_mask_ratio_end: float,
    ):
        """
        Args:
            T_max: Total number of training steps.
            max_num_regions_start: Maximum number of regions at step 0.
            max_num_regions_end: Maximum number of regions at step T_max.
            min_mask_ratio_start: Minimum mask ratio at step 0.
            min_mask_ratio_end: Minimum mask ratio at step T_max.
            max_mask_ratio_start: Maximum mask ratio at step 0.
            max_mask_ratio_end: Maximum mask ratio at step T_max.
        """
        self.T_max = T_max
        self.max_num_regions_start = max_num_regions_start
        self.max_num_regions_end = max_num_regions_end
        self.min_mask_ratio_start = min_mask_ratio_start
        self.min_mask_ratio_end = min_mask_ratio_end
        self.max_mask_ratio_start = max_mask_ratio_start
        self.max_mask_ratio_end = max_mask_ratio_end

    def get_values(self, step: int) -> Tuple[int, float, float]:
        """
        Return (max_num_regions, min_mask_ratio, max_mask_ratio) for the given step.

        Uses linear interpolation. Ensures max_mask_ratio >= min_mask_ratio.
        """
        progress = step / max(1, self.T_max)
        progress = max(0.0, min(1.0, progress))

        max_num_regions_raw = (
            self.max_num_regions_start
            + (self.max_num_regions_end - self.max_num_regions_start) * progress
        )
        lo_nr = min(self.max_num_regions_start, self.max_num_regions_end)
        hi_nr = max(self.max_num_regions_start, self.max_num_regions_end)
        max_num_regions = max(lo_nr, min(hi_nr, int(round(max_num_regions_raw))))

        min_mask_ratio = (
            self.min_mask_ratio_start
            + (self.min_mask_ratio_end - self.min_mask_ratio_start) * progress
        )
        max_mask_ratio = (
            self.max_mask_ratio_start
            + (self.max_mask_ratio_end - self.max_mask_ratio_start) * progress
        )
        # Constraint: actual min cannot be larger than max
        max_mask_ratio = max(max_mask_ratio, min_mask_ratio)

        return (max_num_regions, min_mask_ratio, max_mask_ratio)
