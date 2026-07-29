# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Lightweight package for the ocean-diffusion training example.

Kept alongside ``train_ocean_diffusion.py`` rather than installed as a
proper cbottle subpackage so this example stays self-contained and easy
to hack on. ``train_ocean_diffusion.py`` adds this ``src/`` directory to
``sys.path`` so ``import ocean_diffusion`` just works.
"""

from ocean_diffusion.build import build_model
from ocean_diffusion.config import Config, load_config
from ocean_diffusion.datasets import (
    LLC4320Adapter,
    OceanDataset,
)
from ocean_diffusion.registry import (
    available_datasets,
    build_dataset,
    register_dataset,
)
from ocean_diffusion.utils import (
    get_learning_rate,
    sinusoidal_time_encoding,
)

__all__ = [
    "Config",
    "load_config",
    "OceanDataset",
    "LLC4320Adapter",
    "build_dataset",
    "register_dataset",
    "available_datasets",
    "build_model",
    "sinusoidal_time_encoding",
    "get_learning_rate",
]
