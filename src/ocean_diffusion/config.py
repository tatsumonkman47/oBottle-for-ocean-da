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
"""Structured config for the ocean-diffusion training example.

``Config`` holds every tuneable parameter. Layered loading order (later
sources override earlier ones):

    1. Dataclass defaults defined in this file
    2. ``examples/train/config/default.yaml``  (if it exists)
    3. An optional ``config=path/to/experiment.yaml`` CLI arg
    4. Remaining CLI dotlist overrides (``lr=1e-4 llc_dtime_choices='[12]'``)

Example::

    python train_ocean_diffusion.py config=config/my_experiment.yaml lr=1e-4
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass
class Config:
    """All tuneable parameters for the ocean-diffusion training example."""

    # ── Grid ──
    H: int = 128
    W: int = 128

    # ── Channels ──
    num_channels: int = 2
    condition_channels: int = 2
    temporal_offset_channels: int = 0

    # ── Label / scalar conditioning ──
    label_dim: int = 8
    label_dropout: float = 0.1
    # Extra sinusoidal label dims carrying log(window-span-in-hours).
    # 0 (default) = off: class_labels stays entirely zero, map_label shape
    # is unchanged, and existing checkpoints load under strict=True.
    # >0 = append that many sin/cos dims to class_labels (trains from scratch).
    span_label_channels: int = 0
    span_label_max_hours: float = 720.0

    # ── Temporal ──
    time_length: int = 5
    temporal_attn_resolutions: list = field(default_factory=lambda: [16])
    decoder_start_temporal_attn: bool = True
    upsample_temporal_attn: bool = False
    use_per_frame_adagn: bool = False

    # ── Diffusion noise schedule / preconditioning ──
    sigma_data: float = 1.0
    sigma_min: float = 0.0002
    sigma_max: float = 200.0
    noise_distribution: str = "log_uniform"

    # ── Experiment identity ──
    # Human-readable tag mixed into the output directory name so concurrent
    # runs don't collide on outputs/<timestamp>/.  Empty = timestamp only.
    experiment_name: str = ""

    # ── Output directory ──
    # If non-empty, use this path directly instead of generating a new
    # timestamped directory.  Set automatically when resuming from a
    # checkpoint so all legs of a chain write to the same folder.
    output_dir: str = ""

    # ── Reproducibility ──
    # Base seed used to initialise torch / numpy / python RNGs in train().
    # Each DDP rank offsets this by its rank, and each DataLoader worker
    # offsets further by its worker id, so parallel workers do not collide
    # but any single (seed, rank, worker) triple is deterministic.
    seed: int = 0

    # ── Training ──
    batch_size: int = 240
    lr: float = 2e-4
    lr_min: float = 1e-6
    lr_rampup_steps: int = 5000
    num_steps: int = 2_000_000
    log_every: int = 5
    ema_decay: float = 0.999

    # ── Checkpoint & resume ──
    checkpoint_every: int = 20_000
    resume_from: str = ""

    # ── Sample visualisation ──
    visualize_every: int = 5_000
    visualize_n_samples: int = 1
    visualize_sampler_steps: int = 128

    # ── Model architecture ──
    model_channels: int = 64
    channel_mult: list = field(default_factory=lambda: [1, 2, 2, 2])
    num_blocks: int = 2
    attn_resolutions: list = field(default_factory=lambda: [16])
    dropout: float = 0.0
    mixing_type: str = "spatial"
    calendar_embed_channels: int = 8

    # ── Wandb ──
    wandb_project: str = "ocean-diffusion"
    wandb_enabled: bool = True
    wandb_id: str = ""
    wandb_name: str = ""

    # ── Dataset selection ──
    # Which dataset to train on.  Either a registered short name ("llc4320",
    # "dummy") or a dotted path to your own factory ("my_project.data:build").
    # See ``ocean_diffusion.registry`` for how to plug in your own data.
    # Defaults to "dummy" so a fresh clone trains out of the box with no data;
    # set dataset=llc4320 (plus data_dir / patch_coords_path) for real runs.
    dataset: str = "dummy"
    # Legacy boolean, superseded by ``dataset``.  Kept so old configs and
    # checkpoints still load; ``load_config`` keeps the two consistent.
    use_real_data: bool = False

    # ── Real data (llc4320) ──
    # No defaults: these are site- and dataset-specific.  Set them in your
    # experiment YAML, on the CLI, or via OBOTTLE_DATA_DIR / OBOTTLE_PATCH_COORDS.
    data_dir: str = ""
    patch_coords_path: str = ""
    # SST daily climatology for seasonal de-meaning.  Empty = use the copy
    # packaged with cbottle (or $OBOTTLE_CLIMATOLOGY).
    climatology_path: str = ""
    mid_timestep: int = 100
    infields: list = field(
        default_factory=lambda: [
            "FULL_PACIFIC_zarr_llc4320_SSH_minus_300km_filtered_fullt",
            "FULL_PACIFIC_zarr_llc4320_SST_tiles_4km_unfiltered_fullt",
        ]
    )
    outfields: list = field(
        default_factory=lambda: [
            "FULL_PACIFIC_zarr_llc4320_SSH_minus_300km_filtered_fullt",
            "FULL_PACIFIC_zarr_llc4320_SST_tiles_4km_unfiltered_fullt",
        ]
    )
    in_mask_list: list = field(default_factory=lambda: ["None", "None"])
    out_mask_list: list = field(default_factory=lambda: ["None", "None"])
    in_transform_list: list = field(
        default_factory=lambda: ["std_ssh_norm", "std_seasonal_mean_sst_norm"]
    )
    out_transform_list: list = field(
        default_factory=lambda: ["std_ssh_norm", "std_seasonal_mean_sst_norm"]
    )
    llc_standards: dict = field(
        default_factory=lambda: {
            "mean_ssh": 0.0,
            "std_ssh": 0.05,
            "mean_sst": 0.0,
            "std_sst": 5.5,
            "extra_mean_tuning": 0.0,
        }
    )
    llc_n: int = 128
    llc_l_x: float = 512e3
    llc_l_y: float = 512e3
    llc_dtime: int = 12
    llc_dtime_choices: list = field(default_factory=lambda: [6, 12, 24])
    # Empty list ⇒ default inverse-dtime weighting (each underlying hour
    # equally likely across strides). Explicit values are auto-normalised.
    llc_dtime_weights: list = field(default_factory=list)

    # ── Non-uniform time stepping ──
    # Selects how frames are placed within each training sample.
    #   "uniform_stride": draw one dtime from llc_dtime_choices per sample;
    #       frames at equal spacing.  (Default — back-compat with existing ckpts.)
    #   "nonuniform_offsets": build a per-sample grid {0, min, 2*min, ..., sample_max}
    #       where sample_max is drawn uniformly from grid points in
    #       [min*(T-1), nonuniform_max_span_hours]; draw T-1 offsets from that grid
    #       without replacement, prepend 0, sort ascending.
    time_sampling_mode: str = "uniform_stride"
    # Minimum time discretization (hours) for nonuniform_offsets mode.
    # The allowed offsets for each sample are multiples of this value.
    nonuniform_minimum_offset_hours: int = 12
    # Cap on total window span (hours) for nonuniform_offsets mode.
    # Must be >= nonuniform_minimum_offset_hours * (time_length - 1) so that at
    # least T-1 distinct non-zero grid points exist.
    nonuniform_max_span_hours: float = 0.0

    # ── Conflict-free gradient (ConFIG) ──
    # When True, compute per-channel gradients (e.g. SSH vs SST) and combine
    # them with the ConFIG method so that no channel's gradient conflicts with
    # another.  Requires the ConFIG library: ``pip install conflictfree``.
    use_conflict_free_grad: bool = False
    # Optional path to a ConFIG *source checkout* to prepend to sys.path.
    # Leave empty when conflictfree is pip-installed (the normal case).
    conflict_free_lib_path: str = ""

    # ── Temporal coverage ──
    random_time_sampling: bool = True
    use_concat_time: bool = True
    time_range_start: int = 48
    time_range_end: int = 9000
    time_range_step: int = 80


def load_config(default_yaml: str | None = None) -> Any:
    """Build the final config by layering dataclass defaults, YAML, and CLI.

    Args:
        default_yaml: path to a YAML file applied *before* CLI args. Typically
            ``examples/train/config/default.yaml``. If the file does not
            exist it is silently skipped.

    Returns:
        An ``OmegaConf`` DictConfig that duck-types as ``Config``.
    """
    cfg: DictConfig = OmegaConf.structured(Config)

    if default_yaml is not None and os.path.exists(default_yaml):
        cfg = OmegaConf.merge(cfg, OmegaConf.load(default_yaml))  # type: ignore[assignment]

    cli = OmegaConf.from_cli()
    # Support `config=path/to/file.yaml` as a pseudo-arg that loads another YAML.
    extra_yaml = cli.pop("config", None)
    if extra_yaml is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(str(extra_yaml)))  # type: ignore[assignment]

    cfg = OmegaConf.merge(cfg, cli)  # type: ignore[assignment]
    _reconcile_dataset_selection(cfg, sources=[default_yaml, extra_yaml, cli])
    return cfg


def _reconcile_dataset_selection(cfg: DictConfig, sources: list) -> None:
    """Keep ``cfg.dataset`` and the legacy ``cfg.use_real_data`` in agreement.

    ``dataset`` is the current knob; ``use_real_data`` is the boolean it
    replaced. Configs in the wild set one, the other, or both, so we settle on
    a single answer here — once — rather than making every downstream reader
    guess.

    Precedence: an explicitly-set ``dataset`` wins. Otherwise an explicitly-set
    ``use_real_data`` selects between the two built-ins. ``use_real_data`` is
    then rewritten to match ``dataset`` so the training script's existing
    ``if cfg.use_real_data`` branches stay correct.

    Args:
        cfg: The merged config, modified in place.
        sources: The YAML paths / CLI dict that were merged in, used to tell
            "explicitly set" from "left at the dataclass default".
    """
    explicitly_set = set()
    for src in sources:
        if src is None:
            continue
        try:
            keys = (
                set(src.keys())
                if isinstance(src, DictConfig)
                else set(OmegaConf.load(str(src)).keys())
            )
        except Exception:  # noqa: BLE001 - a bad source already failed above
            continue
        explicitly_set |= keys

    if "dataset" not in explicitly_set and "use_real_data" in explicitly_set:
        cfg.dataset = "llc4320" if cfg.use_real_data else "dummy"

    # Downstream code reads use_real_data to mean "not the dummy dataset".
    cfg.use_real_data = str(cfg.dataset).strip() != "dummy"
