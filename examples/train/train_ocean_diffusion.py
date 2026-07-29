#!/usr/bin/env python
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
"""
Minimal example: train a diffusion model on ocean data using cBottle's
grid-based UNet (SongUNet with ``mixing_type="spatial"`` + ``Plane`` domain).

The network operates on tensors of shape ``(B, C, T, H*W)`` internally, where
  B = batch, C = channels, T = time frames, H*W = spatial pixels.

This script demonstrates:
  1. A dummy ``OceanDataset`` that returns (channel, time, height, width) data —
     swap this out for your real zarr-backed loader later.
  2. Building a ``SongUNet`` + ``EDMPrecond`` for standard 2-D grids.
  3. A training loop using ``cbottle.loss.EDMLoss``.
  4. **Wandb logging** for loss curves, sigma distributions, and throughput.
  5. **Two conditioning mechanisms** built into cBottle:
     a) Scalar / vector conditioning via ``class_labels`` (label_dim)
     b) Spatial conditioning via ``condition`` channels
  6. **Temporal attention** for multi-frame (video) ocean state prediction.
  7. **Per-frame time-offset encoding** for irregular temporal spacing.

How cBottle handles conditioning
================================

**Scalar conditioning (class_labels / label_dim)**
  The ``SongUNet`` constructor creates a ``Linear(label_dim → noise_channels)``
  layer called ``map_label``.  During the forward pass the class-label vector
  ``(B, label_dim)`` is projected into the same embedding space as the
  diffusion-time embedding and *added* to it:

      emb = map_noise(σ)           # positional / Fourier encoding of σ
      emb = emb + map_label(y)     # add projected label vector

  This combined embedding is then injected into every residual block via
  adaptive group-norm (scale + shift), giving the UNet *global* knowledge of
  the scalar/vector conditioning.

  **Classifier-free guidance** is supported natively: set ``label_dropout > 0``
  and, during training, the label vector is randomly zeroed out with that
  probability.  At inference time you can combine the conditional and
  unconditional predictions with a guidance scale.

**Spatial conditioning (condition channels)**
  ``EDMPrecond.forward`` concatenates the condition tensor *channel-wise* with
  the noise-scaled input before feeding it to the UNet:

      arg = cat([c_in * x, condition], dim=1)   # channel concat
      out = model(arg, ...)

  So the UNet's ``in_channels`` must equal ``out_channels + condition_channels``.
  The condition channels are *not* scaled by ``c_in`` — they are passed as-is,
  which is appropriate for things like observation masks, bathymetry, or
  low-resolution fields that don't participate in the diffusion noise schedule.

**Temporal attention**
  ``SongUNet`` has built-in temporal attention via three parameters:

  - ``temporal_attention_resolutions``:  list of UNet resolutions (e.g. [32, 16])
      at which to add ``TemporalAttention`` blocks in the encoder.  These blocks
      perform self-attention across the T frames at each spatial location,
      with learned *relative* positional embeddings, enabling the network to
      learn temporal correlations between frames.

  - ``decoder_start_with_temporal_attention``:  if True, the bottleneck decoder
      block also includes temporal attention.

  - ``upsample_temporal_attention``:  if True, each upsampling decoder block
      includes temporal attention.

  The temporal attention uses the shape ``(B, C, T, X)`` — frames are the
  sequence dimension, and attention is performed independently per pixel.

**Per-frame time-offset encoding (for irregular temporal spacing)**
  cBottle does not have a built-in "irregular timestep" encoder, but we can
  encode this information using *extra condition channels*.  For each frame
  we provide a scalar time-offset (e.g. hours since reference time), which we
  broadcast to the full spatial grid ``(1, T, H*W)`` and concatenate as an
  additional condition channel.  This way the network "sees" how far apart
  each frame is at every pixel, even when SSH and SST observations arrive at
  different times.

  See ``TEMPORAL_OFFSET_CHANNELS`` below.

Usage (single GPU):
    python train_ocean_diffusion.py

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 train_ocean_diffusion.py
"""

import sys
import os
import copy
import random
import time
import shutil
import signal

import torch
import torch.utils.data
import numpy as np

# ── Make the cbottle / ocean_diffusion packages importable ─────────────────
# These are installed by `pip install -e .`.  As a fallback for running from a
# source checkout without installing, also prepend the repo's ``src/`` so this
# thin entry point keeps working.  The script's own directory (examples/train)
# is already on sys.path[0], which is how ``import sample_visualizer`` resolves.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "src")))

# ── cBottle imports ──────────────────────────────────────────────────────────
from cbottle.models.networks import SongUNet, EDMPrecond
from cbottle.domain import Plane
from cbottle.loss import EDMLoss
from cbottle.datasets.samplers import InfiniteSequentialSampler
import cbottle.distributed

# ── Local package (config, datasets, helpers) ──────────────────────────────
from ocean_diffusion import (
    Config,
    LLC4320Adapter,
    build_dataset,
    build_model,
    get_learning_rate,
    load_config,
)

# ── Sample visualisation during training ─────────────────────────────────────
from sample_visualizer import SampleVisualizer

# ── Weights & Biases (optional) ─────────────────────────────────────────────
try:
    import wandb
except ImportError:
    wandb = None

# ── OmegaConf (only used here for to_container / CLI merge output) ─────────
from omegaconf import OmegaConf

# Build the config: dataclass defaults → config/default.yaml → optional
# config=path.yaml CLI arg → remaining CLI dotlist overrides.
cfg: Config = load_config(
    default_yaml=os.path.join(_HERE, "config", "default.yaml")
)  # type: ignore[assignment]

# ── ConFIG (conflict-free gradients) — optional ─────────────────────────
# Import only when the feature is enabled so existing runs are unaffected.
if cfg.use_conflict_free_grad:
    # conflict_free_lib_path is an optional escape hatch for running against a
    # ConFIG source checkout; normally the package is just pip-installed.
    _cfg_lib = getattr(cfg, "conflict_free_lib_path", "")
    if _cfg_lib and _cfg_lib not in sys.path:
        sys.path.insert(0, _cfg_lib)
    try:
        from conflictfree.grad_operator import ConFIG_update_double, ConFIG_update
        from conflictfree.utils import get_gradient_vector, apply_gradient_vector
    except ImportError as e:
        raise ImportError(
            "use_conflict_free_grad=true requires the ConFIG library:\n"
            "    pip install conflictfree\n"
            "(or set conflict_free_lib_path=/path/to/ConFIG for a source "
            "checkout). Set use_conflict_free_grad=false to train without it."
        ) from e

# ════════════════════════════════════════════════════════════════════════════
# 4.  Training loop
# ════════════════════════════════════════════════════════════════════════════
# build_model() lives in ocean_diffusion.build so it can be reused from
# ocean-inference/ without importing this script's top-level CLI parsing.

def train():
    # ── Distributed init (works for single-GPU too) ──
    cbottle.distributed.init()
    rank = cbottle.distributed.get_rank()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if rank == 0:
        if cfg.output_dir:
            # Explicit override: use as-is (resolves relative paths against cwd).
            base_output_dir = os.path.abspath(cfg.output_dir)
            print(f"[INFO] Reusing output directory: {base_output_dir}")
        elif cfg.resume_from and os.path.isfile(cfg.resume_from):
            # Resuming: keep all outputs in the same directory as the original
            # run so checkpoints and samples don't scatter across new folders.
            # Checkpoint lives at <base_output_dir>/checkpoints/<name>.pt, so
            # go up two levels.
            base_output_dir = os.path.dirname(os.path.dirname(os.path.abspath(cfg.resume_from)))
            print(f"[INFO] Resuming — reusing output directory: {base_output_dir}")
        else:
            timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            # Sanitise the experiment name (no slashes / spaces) and append it
            # to the timestamp so concurrent runs land in distinct directories.
            _exp = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_"
                for ch in (cfg.experiment_name or "")
            ).strip("_")
            run_dirname = f"{timestamp}_{_exp}" if _exp else timestamp
            base_output_dir = os.path.join(os.path.dirname(__file__), "outputs", run_dirname)
            print(f"[INFO] Outputs will be written to: {base_output_dir}")
        checkpoints_dir = os.path.join(base_output_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)
        # Write a human-readable config snapshot on the first leg so the
        # run's architecture / hyperparameters are inspectable without
        # loading a multi-GB checkpoint.  Skip on resumed legs to preserve
        # the original config (per-checkpoint ckpt["config"] records any
        # per-leg differences).
        config_path = os.path.join(base_output_dir, "config.yaml")
        if not os.path.exists(config_path):
            with open(config_path, "w") as f:
                f.write(OmegaConf.to_yaml(cfg))
            print(f"[INFO] Config saved: {config_path}")
        else:
            print(f"[INFO] Config file already exists (not overwritten): {config_path}")
    else:
        base_output_dir = None
        checkpoints_dir = None
    # Broadcast output dirs to all ranks
    #base_output_dir = cbottle.distributed.broadcast_object(base_output_dir)
    #checkpoints_dir = cbottle.distributed.broadcast_object(checkpoints_dir)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = torch.device("cuda", rank % torch.cuda.device_count())

    # ── Seed RNGs ──
    # Per-rank base seed so DDP ranks don't produce identical data draws.
    # DataLoader workers further offset this in worker_init_fn below, and
    # the per-instance np.random.default_rng in _RandomTimeLLCWrapper picks
    # up torch.initial_seed() (which is unique per worker) on first use.
    rank_seed = int(cfg.seed) + rank
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)
    if rank == 0:
        print(f"[INFO] Base seed: {cfg.seed} (rank 0 uses {rank_seed})")

    # ── Recover wandb_id from checkpoint (before W&B init) ──
    # If resuming and no wandb_id was explicitly provided, read it from the
    # checkpoint's saved config so we automatically continue the same W&B run.
    # Only inherit the id when the checkpoint's experiment_name matches the
    # current run; otherwise `submit_chain.sh`'s fallback search can resume an
    # unrelated checkpoint and silently overwrite that run's W&B history.
    if cfg.resume_from and not cfg.wandb_id and os.path.isfile(cfg.resume_from):
        try:
            _ckpt_meta = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
            _saved_cfg = _ckpt_meta.get("config", {})
            _saved_wandb_id = _saved_cfg.get("wandb_id", "")
            _saved_exp = _saved_cfg.get("experiment_name", "")
            if _saved_wandb_id and _saved_exp == cfg.experiment_name:
                cfg.wandb_id = _saved_wandb_id  # type: ignore[attr-defined]
                if rank == 0:
                    print(f"[INFO] Recovered wandb_id={_saved_wandb_id!r} from checkpoint")
            elif _saved_wandb_id and rank == 0:
                print(
                    f"[INFO] Checkpoint's experiment_name={_saved_exp!r} differs from "
                    f"cfg.experiment_name={cfg.experiment_name!r}; starting a fresh W&B run "
                    f"instead of inheriting wandb_id={_saved_wandb_id!r}."
                )
            del _ckpt_meta  # free memory; full checkpoint is loaded later
        except Exception as e:
            if rank == 0:
                print(f"[WARN] Could not read wandb_id from checkpoint: {e}")

    # ── Wandb init (rank 0 only) ──
    use_wandb = cfg.wandb_enabled and wandb is not None and rank == 0
    if use_wandb:
        try:
            # Determine the W&B run ID: use cfg.wandb_id if set (from CLI or
            # checkpoint), else auto-generate a new one.
            wandb_id = cfg.wandb_id if cfg.wandb_id else wandb.util.generate_id()
            wandb_resume = "must" if cfg.wandb_id else "allow"
            wandb_kwargs = dict(
                project=cfg.wandb_project,
                id=wandb_id,
                resume=wandb_resume,
                config=OmegaConf.to_container(cfg, resolve=True),
                tags=["ocean", "diffusion", "cbottle"],
            )
            if cfg.wandb_name:
                wandb_kwargs["name"] = cfg.wandb_name
            wandb.init(**wandb_kwargs)
            # Store the resolved ID so checkpoints can propagate it
            cfg.wandb_id = wandb_id  # type: ignore[attr-defined]
            print(f"[INFO] W&B run ID: {wandb_id} (resume={wandb_resume})")
        except Exception as e:
            print(f"[WARN] wandb init failed ({e}), continuing without wandb")
            use_wandb = False

    if rank == 0:
        print(f"Device: {device}")
        print(f"Grid: {cfg.H}x{cfg.W}, Channels: {cfg.num_channels}, Time: {cfg.time_length}")
        print(f"Condition channels: {cfg.condition_channels} (+ {cfg.temporal_offset_channels} temporal = {cfg.condition_channels + cfg.temporal_offset_channels} total)")
        print(f"Label dim: {cfg.label_dim}, Label dropout: {cfg.label_dropout}")
        print(f"Model channels: {cfg.model_channels}, Batch size: {cfg.batch_size}")
        print(f"LR: {cfg.lr}, LR min: {cfg.lr_min}, warmup steps: {cfg.lr_rampup_steps}")
        print(f"Calendar embed channels: {cfg.calendar_embed_channels}")
        print(f"Wandb: {'enabled' if use_wandb else 'disabled'}")
        if cfg.use_conflict_free_grad:
            print(f"[INFO] ConFIG conflict-free gradients ENABLED ({cfg.num_channels} channels)")

    # ── Dataset & DataLoader ──
    train_dataset = build_dataset(cfg, split="train")

    if rank == 0:
        # These summaries describe llc4320's time-sampling wrappers, so they
        # key off the dataset that was actually built rather than off config
        # flags — dummy and user-registered datasets take the generic branch.
        is_llc = isinstance(train_dataset, LLC4320Adapter)
        if is_llc and cfg.random_time_sampling:
            resolved_probs = getattr(train_dataset._ds, "_dtime_probs", None)
            probs_str = (
                "[" + ", ".join(f"{p:.3f}" for p in resolved_probs) + "]"
                if resolved_probs is not None
                else "n/a"
            )
            weights_src = "explicit" if cfg.llc_dtime_weights else "default (1/dtime)"
            print(
                f"RandomTimeLLC: {len(train_dataset)} patches, mid_t ∈ "
                f"[{cfg.time_range_start}, {cfg.time_range_end}), "
                f"dtime ∈ {list(cfg.llc_dtime_choices)}, "
                f"probs={probs_str} ({weights_src})"
            )
        elif is_llc and cfg.use_concat_time:
            n_timesteps = len(range(cfg.time_range_start, cfg.time_range_end, cfg.time_range_step))
            print(f"ConcatDataset: {n_timesteps} timesteps × {len(np.load(cfg.patch_coords_path))} patches = {len(train_dataset)} samples")
        else:
            print(
                f"Dataset: {type(train_dataset).__name__} "
                f"[{cfg.dataset}], {len(train_dataset)} samples"
            )

    # When using llc4320 real data the condition channel count is determined
    # by the dataset (2 × n_input_fields + temporal_offset_channels) and the
    # output channel count equals the number of output fields.  Override the
    # config values so the model is built with matching dimensions.
    if cfg.use_real_data and isinstance(train_dataset, LLC4320Adapter):
        n_out = len(cfg.outfields)
        # When all masks are "None", no spatial condition is built from invar,
        # so condition_channels from data = 0.  Otherwise 2 × n_input_fields.
        all_masks_none = all(m.lower() == "none" for m in cfg.in_mask_list)
        data_cond_ch = 0 if all_masks_none else train_dataset._cond_channels
        if n_out != cfg.num_channels:
            if rank == 0:
                print(f"[auto] Overriding num_channels: {cfg.num_channels} → {n_out} (from outfields)")
            cfg.num_channels = n_out  # type: ignore[attr-defined]
        if data_cond_ch != cfg.condition_channels:
            if rank == 0:
                print(f"[auto] Overriding condition_channels: {cfg.condition_channels} → {data_cond_ch} (from infields)")
            cfg.condition_channels = data_cond_ch  # type: ignore[attr-defined]

    def _worker_init_fn(worker_id: int) -> None:
        # Each worker gets a deterministic stream offset by its id, layered
        # on top of the per-rank seed.  numpy.random.seed and random.seed
        # are explicitly set so any code path that uses the legacy global
        # APIs is also reproducible.  torch already sets a per-worker seed
        # when the parent process called torch.manual_seed().
        worker_seed = (rank_seed * 1_000_003 + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=InfiniteSequentialSampler(train_dataset),
        num_workers=8,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        worker_init_fn=_worker_init_fn,
    )
    train_iter = iter(train_loader)

    # ── Model ──
    net = build_model(cfg, device)
    ema_net = copy.deepcopy(net).eval().requires_grad_(False)

    if rank == 0:
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"Trainable parameters: {n_params:,}")
        if use_wandb:
            wandb.config.update({"trainable_params": n_params})

    # ── Optimizer & Loss ──
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    loss_fn = EDMLoss(
        distribution=cfg.noise_distribution,
        sigma_data=cfg.sigma_data,
        sigma_min=cfg.sigma_min,
        sigma_max=cfg.sigma_max,
    )

    # ── Resume from checkpoint ──
    start_step = 0
    if cfg.resume_from and os.path.isfile(cfg.resume_from):
        if rank == 0:
            print(f"[INFO] Resuming from checkpoint: {cfg.resume_from}")
        ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model_state_dict"])
        ema_net.load_state_dict(ckpt["ema_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = ckpt.get("step", 0)
        if rank == 0:
            print(f"[INFO] Resumed at step {start_step}, will train to step {cfg.num_steps}")
    elif cfg.resume_from:
        if rank == 0:
            print(f"[WARN] resume_from={cfg.resume_from!r} not found, training from scratch")

    # ── Mixed precision (bf16 on L40S / A100; fp16 fallback) ──
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    if rank == 0:
        print(f"[INFO] AMP: {use_amp}, dtype: {amp_dtype}")

    # ── Training ──
    net.train()
    t0 = time.time()
    latest_ckpt_path = None

    # ── Empirical sigma_data tracking (EMA-smoothed) ─────────────────────
    # sigma_data should match std(target) after normalisation.  We track the
    # running EMA of the batch-level std (overall and per-channel) so we can
    # compare with the configured cfg.sigma_data.
    _ema_sigma_data = None          # scalar EMA (overall)
    _ema_sigma_data_ch = None       # per-channel EMA, shape (C,)
    _sigma_data_ema_decay = 0.99    # smoothing factor

    # Resolve human-readable channel names for per-channel logging
    if cfg.use_real_data:
        _channel_names = []
        for f in cfg.outfields:
            upper = f.upper()
            if "SSH" in upper:
                short = "SSH"
            elif "SST" in upper:
                short = "SST"
            else:
                short = f.rsplit("_", 1)[-1] if "_" in f else f
            _channel_names.append(short)
    else:
        _channel_names = [f"ch{i}" for i in range(cfg.num_channels)]

    # ── Register SLURM preemption handler — save checkpoint on SIGUSR1/SIGTERM ──
    # SLURM sends SIGUSR1 120 s before wall-time (#SBATCH --signal=B:USR1@120).
    # On preemption/cancellation SIGTERM is sent.  Either way we save a
    # checkpoint so the next job (submitted via dependency chain) can resume.
    def _save_preemption_checkpoint(signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[preempt] Received {sig_name} at step {step} — saving checkpoint")
        if checkpoints_dir is None:
            sys.exit(0)
        ckpt_path = os.path.join(checkpoints_dir, f"checkpoint_step{step}_preempt.pt")
        torch.save(
            {
                "step": step,
                "model_state_dict": net.state_dict(),
                "ema_state_dict": ema_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            ckpt_path,
        )
        # Write pointer BEFORE copying to checkpoint_latest.pt so that a
        # mid-copy container kill leaves the pointer pointing at the intact
        # numbered file rather than a truncated checkpoint_latest.pt.
        pointer_path = (os.environ.get("CHECKPOINT_POINTER") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "latest_checkpoint.txt"))
        os.makedirs(os.path.dirname(pointer_path), exist_ok=True)
        with open(pointer_path, "w") as _pf:
            _pf.write(ckpt_path + "\n")
        print(f"[preempt] Checkpoint saved: {ckpt_path}")
        print(f"[preempt] Pointer file updated: {pointer_path}")
        latest_path = os.path.join(checkpoints_dir, "checkpoint_latest.pt")
        shutil.copy2(ckpt_path, latest_path)
        print(f"[preempt] Latest checkpoint updated: {latest_path}")
        # Cleanly close the wandb run so the next leg in the chain can
        # resume="must" without contending with a still-"running" ghost run.
        try:
            if use_wandb:
                wandb.finish(exit_code=0)
                print("[preempt] wandb.finish() called")
        except Exception as e:
            print(f"[preempt] wandb.finish() failed: {e}")
        sys.exit(0)

    if rank == 0 and checkpoints_dir:
        signal.signal(signal.SIGTERM, _save_preemption_checkpoint)
        signal.signal(signal.SIGUSR1, _save_preemption_checkpoint)

    # ── Sample visualiser (rank 0 only) ──
    visualizer = None
    if rank == 0 and cfg.visualize_every > 0 and base_output_dir:
        visualizer = SampleVisualizer(
            cfg=cfg,
            ema_net=ema_net,
            device=device,
            output_dir=base_output_dir,
            channel_names=_channel_names,
            n_samples=cfg.visualize_n_samples,
            num_sampler_steps=cfg.visualize_sampler_steps,
        )
        print(f"[INFO] Sample visualisation every {cfg.visualize_every} steps "
              f"({cfg.visualize_n_samples} sample(s), {cfg.visualize_sampler_steps} sampler steps)")

    for step in range(start_step + 1, cfg.num_steps + 1):
        batch = next(train_iter)

        # Stage to device
        target = batch["target"].to(device)          # (B, C, T, H*W)

        # ── Scalar conditioning ──
        class_labels = batch.get("class_labels")
        if class_labels is not None and class_labels.numel() > 0:
            class_labels = class_labels.to(device)   # (B, label_dim)
        else:
            class_labels = None

        # ── Spatial conditioning ──
        condition = batch.get("condition")
        if condition is not None:
            condition = condition.to(device)          # (B, C_cond, T, H*W)

        # ── Calendar conditioning ──
        second_of_day = batch.get("second_of_day")
        day_of_year = batch.get("day_of_year")
        if second_of_day is not None:
            second_of_day = second_of_day.to(device)  # (B, T)
        if day_of_year is not None:
            day_of_year = day_of_year.to(device)      # (B, T)

        # ── Temporal attention: continuous sinusoidal bias ──
        # time_offsets_hours is (B, T): offset of each frame from frame 0 in
        # hours.  Passed through EDMPrecond → SongUNet → TemporalAttention so
        # each attention head learns a continuous function of the actual
        # inter-frame gap rather than a discrete frame-index embedding.
        time_offsets = batch.get("time_offsets_hours")
        if time_offsets is not None:
            time_offsets = time_offsets.to(device)    # (B, T)

        # EDMLoss expects a callable  net(images, sigma) -> Output
        # We curry the extra args (class_labels, condition) following the same
        # pattern used in cbottle's train_coarse.py  (_curry_net).
        def eval_net(images, sigma):
            return net(
                images, sigma,
                class_labels=class_labels,
                condition=condition,
                second_of_day=second_of_day,
                day_of_year=day_of_year,
                time_offsets=time_offsets,
            )

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            loss_output = loss_fn(eval_net, images=target)
            loss_val = loss_output.total.mean()

        # ── Learning rate warmup ──
        current_lr = get_learning_rate(step, cfg.lr_rampup_steps, cfg.lr, cfg.lr_min)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        if cfg.use_conflict_free_grad:
            # ── ConFIG: per-channel backward + conflict-free gradient ──
            n_ch = cfg.num_channels
            per_ch_losses = [
                loss_output.total[:, ch, :, :].mean() for ch in range(n_ch)
            ]
            grads = []
            for i, ch_loss in enumerate(per_ch_losses):
                optimizer.zero_grad(set_to_none=True)
                retain = i < n_ch - 1
                scaler.scale(ch_loss).backward(retain_graph=retain)
                grads.append(get_gradient_vector(net))
            loss_items = [l.item() for l in per_ch_losses]
            if n_ch == 2:
                g_config = ConFIG_update_double(
                    grads[0], grads[1], losses=loss_items,
                )
            else:
                g_config = ConFIG_update(grads, losses=loss_items)
            # Measure gradient conflict before overwriting
            with torch.no_grad():
                _grad_cos_sim = (
                    torch.dot(grads[0], grads[1])
                    / (grads[0].norm() * grads[1].norm() + 1e-8)
                ).item() if n_ch == 2 else None
                _per_ch_loss_vals = loss_items
            apply_gradient_vector(net, g_config)
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss_val).backward()
            scaler.step(optimizer)
            scaler.update()
            _grad_cos_sim = None
            _per_ch_loss_vals = None

        # EMA update
        with torch.no_grad():
            for p_ema, p in zip(ema_net.parameters(), net.parameters()):
                p_ema.lerp_(p, 1.0 - cfg.ema_decay)

        # ── Stop-file check (graceful shutdown when signal can't reach Python) ──
        # Apptainer intercepts SIGUSR1 and tears down the container before
        # Python's signal handler fires.  The SLURM bash wrapper creates a
        # "stop file" as a fallback; we check for it every log_every steps.
        _stop_file = os.environ.get("STOP_FILE", "")
        if (
            rank == 0
            and _stop_file
            and step % cfg.log_every == 0
            and os.path.exists(_stop_file)
        ):
            print(
                f"\n[stop-file] Detected {_stop_file} at step {step}"
                " — saving checkpoint and exiting"
            )
            if checkpoints_dir is not None:
                _sf_path = os.path.join(
                    checkpoints_dir, f"checkpoint_step{step}_preempt.pt"
                )
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": net.state_dict(),
                        "ema_state_dict": ema_net.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": OmegaConf.to_container(cfg, resolve=True),
                    },
                    _sf_path,
                )
                # Write pointer BEFORE copying to checkpoint_latest.pt (same
                # reasoning as the signal handler above).
                _ptr = os.environ.get("CHECKPOINT_POINTER") or os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "outputs",
                    "latest_checkpoint.txt",
                )
                os.makedirs(os.path.dirname(_ptr), exist_ok=True)
                with open(_ptr, "w") as _pf:
                    _pf.write(_sf_path + "\n")
                print(f"[stop-file] Checkpoint saved: {_sf_path}")
                print(f"[stop-file] Pointer file updated: {_ptr}")
                _sf_latest = os.path.join(checkpoints_dir, "checkpoint_latest.pt")
                shutil.copy2(_sf_path, _sf_latest)
            try:
                if use_wandb:
                    wandb.finish(exit_code=0)
            except Exception:
                pass
            try:
                os.remove(_stop_file)
            except OSError:
                pass
            sys.exit(0)

        # ── Periodic checkpoint ──
        if rank == 0 and cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0:
            periodic_path = os.path.join(checkpoints_dir, f"checkpoint_step{step}.pt")
            ckpt_data = {
                "step": step,
                "model_state_dict": net.state_dict(),
                "ema_state_dict": ema_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            torch.save(ckpt_data, periodic_path)
            latest_path = os.path.join(checkpoints_dir, "checkpoint_latest.pt")
            shutil.copy2(periodic_path, latest_path)
            latest_ckpt_path = periodic_path
            print(f"[INFO] Periodic checkpoint saved: {periodic_path}")
            print(f"[INFO] Latest checkpoint updated: {latest_path}")
            # Write pointer file so chained SLURM jobs can find this
            # checkpoint.  Previously this only happened in the preemption
            # handler, which never fires because Apptainer intercepts
            # SIGUSR1 before Python sees it.
            _ptr = os.environ.get("CHECKPOINT_POINTER") or os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "outputs",
                "latest_checkpoint.txt",
            )
            os.makedirs(os.path.dirname(_ptr), exist_ok=True)
            with open(_ptr, "w") as _pf:
                _pf.write(latest_path + "\n")
            print(f"[INFO] Pointer file updated: {_ptr}")

        # ── Sample visualisation ──
        if visualizer is not None and step % cfg.visualize_every == 0:
            net.eval()
            visualizer.generate_and_log(step, batch, use_wandb=use_wandb)
            net.train()

        # ── Logging ──
        if rank == 0 and step % cfg.log_every == 0:
            elapsed = time.time() - t0
            imgs_per_sec = (step * cfg.batch_size) / elapsed
            loss_scalar = loss_val.item()
            sigma_mean = loss_output.sigma.mean().item()

            # ── Compute empirical sigma_data on this logging step ────────
            # Moved here (out of the hot loop) so we only pay the CUDA→CPU
            # sync cost every log_every steps, not every iteration.
            with torch.no_grad():
                batch_sigma_data = target.std().item()
                batch_sigma_data_ch = target.std(dim=(0, 2, 3))  # (C,)
                if _ema_sigma_data is None:
                    _ema_sigma_data = batch_sigma_data
                    _ema_sigma_data_ch = batch_sigma_data_ch.cpu()
                else:
                    _ema_sigma_data = (
                        _sigma_data_ema_decay * _ema_sigma_data
                        + (1 - _sigma_data_ema_decay) * batch_sigma_data
                    )
                    _ema_sigma_data_ch = (
                        _sigma_data_ema_decay * _ema_sigma_data_ch
                        + (1 - _sigma_data_ema_decay) * batch_sigma_data_ch.cpu()
                    )

            _config_extra = ""
            if _per_ch_loss_vals is not None:
                ch_str = ", ".join(
                    f"{n}={v:.4f}" for n, v in zip(_channel_names, _per_ch_loss_vals)
                )
                cos_str = f", cos={_grad_cos_sim:.3f}" if _grad_cos_sim is not None else ""
                _config_extra = f" | ConFIG[{ch_str}{cos_str}]"
            print(
                f"Step {step:5d}/{cfg.num_steps} | "
                f"loss: {loss_scalar:.4f} | "
                f"lr: {current_lr:.2e} | "
                f"sigma_mean: {sigma_mean:.2f} | "
                f"σ_data(empirical): {_ema_sigma_data:.4f} (cfg: {cfg.sigma_data}) | "
                f"{imgs_per_sec:.1f} img/s"
                f"{_config_extra}"
            )

            if use_wandb:
                log_dict = {
                    "train/loss": loss_scalar,
                    "train/denoising_loss": loss_output.denoising.mean().item(),
                    "train/lr": current_lr,
                    "train/sigma_mean": sigma_mean,
                    "train/sigma_min": loss_output.sigma.min().item(),
                    "train/sigma_max": loss_output.sigma.max().item(),
                    "data/sigma_data_empirical": _ema_sigma_data,
                    "data/sigma_data_configured": cfg.sigma_data,
                    "data/sigma_data_batch": batch_sigma_data,
                    "perf/imgs_per_sec": imgs_per_sec,
                    "step": step,
                }
                # Per-channel empirical sigma_data
                for ch_idx, ch_name in enumerate(_channel_names):
                    log_dict[f"data/sigma_data_{ch_name}"] = _ema_sigma_data_ch[ch_idx].item()
                    log_dict[f"data/sigma_data_{ch_name}_batch"] = batch_sigma_data_ch[ch_idx].item()

                if loss_output.classification is not None:
                    log_dict["train/classification_loss"] = (
                        loss_output.classification.mean().item()
                    )
                # ConFIG per-channel losses and gradient conflict
                if _per_ch_loss_vals is not None:
                    for ch_idx, ch_name in enumerate(_channel_names):
                        log_dict[f"train/loss_{ch_name}"] = _per_ch_loss_vals[ch_idx]
                if _grad_cos_sim is not None:
                    log_dict["train/grad_cos_similarity"] = _grad_cos_sim
                wandb.log(log_dict, step=step)

    # ── Save final checkpoint ──
    if rank == 0:
        ckpt_path = os.path.join(checkpoints_dir, "ocean_diffusion_checkpoint.pt")
        torch.save(
            {
                "step": cfg.num_steps,
                "model_state_dict": net.state_dict(),
                "ema_state_dict": ema_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            ckpt_path,
        )
        latest_path = os.path.join(checkpoints_dir, "checkpoint_latest.pt")
        shutil.copy2(ckpt_path, latest_path)
        latest_ckpt_path = ckpt_path
        total_time = time.time() - t0
        print(f"\nCheckpoint saved to {ckpt_path}")
        print(f"[INFO] Latest checkpoint updated: {latest_path}")
        print(f"Total training time: {total_time:.1f}s")

        # ── Write a pointer file so the next chained job knows where to resume ──
        # submit_chain.sh reads this file via the SLURM batch script to pass
        # resume_from to the next job in the dependency chain.
        pointer_path = os.environ.get("CHECKPOINT_POINTER") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "outputs", "latest_checkpoint.txt"
        )
        os.makedirs(os.path.dirname(pointer_path), exist_ok=True)
        with open(pointer_path, "w") as _pf:
            _pf.write(ckpt_path + "\n")
        print(f"[INFO] Latest checkpoint pointer written: {pointer_path}")

        if use_wandb:
            wandb.log({"total_training_time_s": total_time}, step=cfg.num_steps)
            wandb.finish()


# ════════════════════════════════════════════════════════════════════════════
# 6.  Entry point
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train()
