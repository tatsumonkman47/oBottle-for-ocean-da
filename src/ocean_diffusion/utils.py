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
"""Small utility helpers used by the ocean-diffusion training example."""

from __future__ import annotations

import torch


def sinusoidal_time_encoding(offsets: torch.Tensor, n_channels: int) -> torch.Tensor:
    """Encode scalar time offsets into sinusoidal features.

    Args:
        offsets:    (T,) — time offset per frame (e.g. hours since reference)
        n_channels: number of output channels (must be even)

    Returns:
        (n_channels, T) — sin/cos encoding, broadcast-ready for spatial dims.
    """
    assert n_channels % 2 == 0, "n_channels must be even for sin/cos pairs"
    n_freq = n_channels // 2
    # Log-spaced frequencies: longest period ≈ 720 h (30 days), shortest ≈ 1 h
    freqs = torch.logspace(-1, 2, n_freq)
    angles = 2.0 * torch.pi * freqs[:, None] * offsets[None, :] / 720.0
    return torch.cat([angles.sin(), angles.cos()], dim=0)


def span_label_encoding(
    span_hours: float, n_channels: int, max_hours: float = 720.0
) -> torch.Tensor:
    """Encode a scalar window-span (in hours) into sinusoidal label features.

    The window span is the max-minus-min time offset across the frames of a
    single sample. We compress it to a bounded value via
    ``log1p(span_hours) / log1p(max_hours)`` and then spread that scalar
    across ``n_channels`` sin/cos features at log-spaced frequencies, so the
    downstream ``map_label`` linear projection has a multi-scale signal to
    work with rather than a single raw number.

    Args:
        span_hours: window span (hours); clamped to ``[0, max_hours]``.
        n_channels: number of output dims (must be even).
        max_hours:  span value that maps to the top of the [0, 1] range.

    Returns:
        (n_channels,) tensor of sin/cos features in [-1, 1].
    """
    assert n_channels % 2 == 0, "n_channels must be even for sin/cos pairs"
    span_clamped = max(0.0, min(float(span_hours), float(max_hours)))
    norm = torch.log1p(torch.tensor(span_clamped, dtype=torch.float32)) / torch.log1p(
        torch.tensor(float(max_hours), dtype=torch.float32)
    )
    n_freq = n_channels // 2
    # Log-spaced frequencies: 1 cycle over the full [0, 1] range up to ~32 cycles.
    freqs = torch.logspace(0, 1.5, n_freq)
    angles = 2.0 * torch.pi * freqs * norm
    return torch.cat([angles.sin(), angles.cos()], dim=0)


def get_learning_rate(
    step: int, warmup_steps: int, lr_max: float, lr_min: float
) -> float:
    """Linear warmup from ``lr_min`` → ``lr_max`` over ``warmup_steps``, then constant."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return lr_max
    t = float(step) / float(warmup_steps)
    return lr_min + t * (lr_max - lr_min)
