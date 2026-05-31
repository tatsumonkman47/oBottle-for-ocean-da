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
# SPDX-License-Identifier: Apache-2.0
"""Model builder: SongUNet + EDMPrecond for the ocean-diffusion example.

Kept as a plain importable module (no sys.argv handling, no top-level
side effects) so ``ocean-inference/`` can reuse it without running the
training script's CLI-parsing entrypoint.
"""

from __future__ import annotations

import torch

from cbottle.domain import Plane
from cbottle.models.networks import EDMPrecond, SongUNet


def build_model(cfg, device: torch.device) -> torch.nn.Module:
    """Construct ``EDMPrecond(SongUNet)`` for a standard 2-D (H×W) grid.

    The UNet's ``in_channels`` equals
    ``num_channels + condition_channels + temporal_offset_channels`` because
    EDMPrecond concatenates the condition along the channel axis.
    ``label_dim`` controls the size of the global label-vector pathway.

    This matches the config surface of ``ocean-examples`` exactly — see
    ``train_ocean_diffusion.py`` for the full knob documentation.
    """
    domain = Plane(nx=cfg.W, ny=cfg.H)

    # Placeholder longitude for CalendarEmbedding — the real per-tile
    # longitude is applied to second_of_day inside the data adapter.
    calendar_lon = (
        torch.zeros(cfg.H * cfg.W) if cfg.calendar_embed_channels > 0 else None
    )

    # Combined label width: base label_dim plus any extra sinusoidal dims
    # carrying the per-sample window-span scalar.  When span_label_channels=0
    # (default) this is identical to cfg.label_dim, so existing checkpoints
    # load under strict=True without change.
    effective_label_dim = cfg.label_dim + cfg.span_label_channels

    architecture = SongUNet(
        domain=domain,
        in_channels=(
            cfg.num_channels + cfg.condition_channels + cfg.temporal_offset_channels
        ),
        out_channels=cfg.num_channels,
        label_dim=effective_label_dim,
        label_dropout=cfg.label_dropout,
        model_channels=cfg.model_channels,
        channel_mult=list(cfg.channel_mult),
        num_blocks=cfg.num_blocks,
        attn_resolutions=list(cfg.attn_resolutions),
        dropout=cfg.dropout,
        time_length=cfg.time_length,
        mixing_type=cfg.mixing_type,
        calendar_embed_channels=cfg.calendar_embed_channels,
        calendar_lon=calendar_lon,
        temporal_attention_resolutions=(
            cfg.temporal_attn_resolutions if cfg.time_length > 1 else None
        ),
        decoder_start_with_temporal_attention=(
            cfg.decoder_start_temporal_attn and cfg.time_length > 1
        ),
        upsample_temporal_attention=(
            cfg.upsample_temporal_attn and cfg.time_length > 1
        ),
        use_per_frame_adagn=cfg.use_per_frame_adagn,
    )

    net = EDMPrecond(
        model=architecture,
        domain=domain,
        img_channels=cfg.num_channels,
        time_length=cfg.time_length,
        label_dim=effective_label_dim,
        condition_channels=cfg.condition_channels + cfg.temporal_offset_channels,
        sigma_data=cfg.sigma_data,
    )

    return net.to(device)
