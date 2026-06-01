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
"""Beginner-friendly wrapper around the ocean-diffusion training loop.

This is the *simple* entry point for learning and experimenting.  It keeps
only the parts that matter when you are getting to know the model and strips
out the cluster machinery (multi-GPU / DDP, SLURM preemption, ConFIG
gradients, checkpoint chaining, mixed precision) that lives in the full
``train_ocean_diffusion.py``.

The five design choices you will actually want to change all have a single,
obvious place to do it:

    * which DATASET feeds the model        ->  dataset_factory  (Recipe A)
    * which NETWORK architecture is used   ->  model_factory    (Recipe B)
    * the LEARNING-RATE schedule           ->  lr_schedule      (Recipe C)
    * the DIFFUSION loss / noise range     ->  loss_factory + cfg.sigma_*
    * logging to Weights & Biases          ->  cfg.wandb_enabled

Everything else (batch size, number of steps, model width, EMA decay, ...)
is a field on the ``Config`` object you build in ``__main__``.

Quick start (runs anywhere, no data files needed)::

    python examples/train/train_quickstart.py

When you outgrow this script — you need multiple GPUs, preemptible SLURM
jobs, or per-channel (ConFIG) gradients — graduate to the production
entry point ``examples/train/train_ocean_diffusion.py``.  The two share the
same building blocks (``build_model``, ``build_dataset``, ``EDMLoss``), so
checkpoints and configs are compatible.


Background & references
=======================
Almost every design choice below comes from two papers; read them to
understand *why* the knobs are set the way they are:

    [1] Karras, Aittala, Aila, Laine. "Elucidating the Design Space of
        Diffusion-Based Generative Models." NeurIPS 2022.  (the "EDM" paper)
        https://arxiv.org/abs/2206.00364
    [2] Brenowitz et al. "Climate in a Bottle" (cBottle): a generative
        foundation model for global km-scale climate data. 2025.
        https://arxiv.org/abs/2505.06474

EDM [1] supplies the *training recipe* — how noise is added, how the network
is preconditioned, and how the loss is weighted.  cBottle [2] supplies the
*network* — the ``SongUNet`` backbone, its grid-aware "mixing", the temporal
attention blocks, and the ``EDMPrecond`` wrapper, which this repo adapts from
global atmospheric fields to ocean surface fields (SSH / SST).

How the model learns — the EDM picture (ref [1])
------------------------------------------------
* **Denoising *is* generation.**  A training sample is a clean field ``y`` with
  Gaussian noise added at a random scale ``sigma``:  ``x = y + sigma * n``,
  ``n ~ N(0, I)``.  The network is trained to recover ``y`` from ``x`` (a
  "denoiser").  To *generate* a new field you start from pure noise and apply
  the denoiser repeatedly while lowering ``sigma`` toward 0.

* **Predicting the noise and predicting the clean image are the same task.**
  Given ``x`` and ``sigma``, knowing ``y`` is equivalent to knowing ``n``,
  because ``n = (x - y) / sigma``.  So an "epsilon-prediction" network, an
  "x0-prediction" network, and a "v-prediction" network are interchangeable —
  they differ only by a ``sigma``-dependent rescaling, which simply reappears
  as a per-noise-level weight in the loss.  EDM phrases everything as
  predicting the clean field ``y`` and folds that rescaling into the
  preconditioning below, so you never have to choose a parameterisation.

* **Preconditioning keeps every noise level unit-scale.**  Instead of letting
  the raw network ``F`` output ``y`` directly, EDM wraps it as
  ``D(x; sigma) = c_skip(sigma) * x + c_out(sigma) * F(c_in(sigma) * x; ...)``
  (this wrapper is ``EDMPrecond``).  The coefficients are chosen so the
  network's input and its effective target both have ~unit variance at *every*
  ``sigma``.  That keeps activations and gradients well-scaled across the huge
  range of noise levels and is the main reason EDM trains more stably than
  earlier formulations.  Intuitively: at small ``sigma`` the input is already
  almost clean so ``c_skip ~ 1`` (the network just copies it and predicts a
  small correction); at large ``sigma`` it must predict ``y`` from near-pure
  noise.

* **The noise schedule puts effort where it matters.**  During *training*,
  ``sigma`` is drawn so most samples land at *intermediate* noise — that is
  where denoising carries the most learnable signal (at tiny ``sigma`` the
  answer is ~the input; at huge ``sigma`` it is ~the dataset mean).  During
  *sampling*, the ``sigma`` steps are spaced with a polynomial (rho=7)
  schedule that concentrates steps at low noise, where the denoising
  trajectory curves the most.  ``sigma_data`` anchors all of this to the scale
  of your (normalised) data.  See the ``sigma_*`` knobs in ``__main__``.
"""

import copy
import os
import sys
import time

# ── Make the cbottle / ocean_diffusion packages importable ──────────────────
# These are installed by ``pip install -e .``.  As a fallback for running from
# a fresh source checkout we also prepend the repo's ``src/`` directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "src")))

import torch
from torch.utils.data import DataLoader

from cbottle.datasets.samplers import InfiniteSequentialSampler
from cbottle.loss import EDMLoss
from ocean_diffusion import (
    Config,
    build_dataset,
    build_model,
    get_learning_rate,
)

# Weights & Biases is optional; the script runs fine without it installed.
try:
    import wandb
except ImportError:
    wandb = None


# ════════════════════════════════════════════════════════════════════════════
# Default plug-in points
# ════════════════════════════════════════════════════════════════════════════
# Each of these is a small function that ``run_training`` calls to build one
# piece of the pipeline.  To customise a piece, write your own function with
# the same signature and pass it to ``run_training`` (see the recipes in
# ``__main__`` below) — you never have to edit the training loop itself.


def default_dataset_factory(cfg):
    """Build the training dataset.

    Must return a ``torch.utils.data.Dataset`` whose ``__getitem__`` yields a
    ``dict``.  The only required key is ``"target"`` with shape
    ``(C, T, H*W)`` = (channels, time frames, flattened H×W pixels).  These
    optional keys are forwarded to the network as conditioning when present:

        condition          (C_cond, T, H*W)   spatial conditioning channels
        class_labels       (label_dim,)       global scalar/vector label
        second_of_day      (T,)               calendar conditioning
        day_of_year        (T,)               calendar conditioning
        time_offsets_hours (T,)               per-frame time offset (hours)

    See ``OceanDataset`` in ``src/ocean_diffusion/datasets.py`` for a minimal
    reference implementation you can copy.
    """
    return build_dataset(cfg, split="train")


def default_model_factory(cfg, device):
    """Build the network.

    Must return an ``nn.Module`` callable as
    ``net(images, sigma, class_labels=..., condition=..., second_of_day=...,
    day_of_year=..., time_offsets=...) -> Output``.  Wrapping any UNet in
    cBottle's ``EDMPrecond`` gives you this signature (and the EDM
    preconditioning) for free — see Recipe B below.

    ``build_model`` constructs ``EDMPrecond(SongUNet(...))``.  ``SongUNet`` and
    its grid-aware mixing / temporal-attention blocks come from cBottle (ref
    [2]); ``EDMPrecond`` is the c_skip / c_out / c_in preconditioning wrapper
    from Karras 2022 (ref [1]) — see the module docstring for what that does.
    """
    return build_model(cfg, device)


def default_loss_factory(cfg):
    """Build the diffusion loss (EDM, ref [1]).

    ``EDMLoss`` samples a noise level sigma per example (between ``sigma_min``
    and ``sigma_max``, drawn from ``noise_distribution``), adds that much
    noise to ``target``, and asks the network to denoise it.

    Two EDM details worth knowing (see the module docstring for the longer
    version):

      * Because predicting the clean image and predicting the noise are
        equivalent, EDM trains the *denoiser* directly and applies a per-sigma
        loss weight ``lambda(sigma) = (sigma^2 + sigma_data^2)/(sigma*sigma_data)^2``.
        That weight exactly cancels the preconditioner's ``c_out``, so the
        effective training target is unit-variance at every noise level and no
        single sigma dominates the gradient.
      * ``noise_distribution`` controls how sigma is sampled each step.  EDM's
        recommendation is a log-normal centred on intermediate noise levels;
        the default here, ``"log_uniform"``, instead spreads effort evenly
        across noise scales — a robust, simpler choice.

    Change the noise range / distribution via the ``cfg.sigma_*`` knobs, or
    swap in a different loss entirely by passing your own ``loss_factory``.
    """
    return EDMLoss(
        distribution=cfg.noise_distribution,
        sigma_data=cfg.sigma_data,
        sigma_min=cfg.sigma_min,
        sigma_max=cfg.sigma_max,
    )


def default_lr_schedule(step, cfg):
    """Learning rate for a given step: linear warmup, then constant.

    Replace with any ``schedule(step, cfg) -> float`` (e.g. cosine decay —
    see Recipe C) to change how the learning rate evolves.
    """
    return get_learning_rate(step, cfg.lr_rampup_steps, cfg.lr, cfg.lr_min)


# ════════════════════════════════════════════════════════════════════════════
# Training loop
# ════════════════════════════════════════════════════════════════════════════


def run_training(
    cfg,
    *,
    dataset_factory=default_dataset_factory,
    model_factory=default_model_factory,
    loss_factory=default_loss_factory,
    lr_schedule=default_lr_schedule,
    device=None,
    output_dir="outputs/quickstart",
):
    """Train an ocean-diffusion model on a single device.

    Args:
        cfg: a ``Config`` (or any object with the same attributes) holding the
            hyperparameters.  Build one in ``__main__`` and edit the fields.
        dataset_factory: ``fn(cfg) -> Dataset``.            (Recipe A)
        model_factory:   ``fn(cfg, device) -> nn.Module``.  (Recipe B)
        loss_factory:    ``fn(cfg) -> loss``.
        lr_schedule:     ``fn(step, cfg) -> float``.        (Recipe C)
        device: torch device; defaults to CUDA if available, else CPU.
        output_dir: where checkpoints are written.

    Returns:
        The EMA network (use this for sampling / inference, not the raw net).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)
    print(f"[quickstart] device={device}  output_dir={os.path.abspath(output_dir)}")
    print(
        f"[quickstart] grid={cfg.H}x{cfg.W}  channels={cfg.num_channels}  "
        f"time_length={cfg.time_length}  batch_size={cfg.batch_size}"
    )

    # ── 1. Data ──────────────────────────────────────────────────────────────
    # InfiniteSequentialSampler turns the dataset into a never-ending stream so
    # the loop below can simply ask for `num_steps` batches without worrying
    # about epoch boundaries.
    dataset = dataset_factory(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        sampler=InfiniteSequentialSampler(dataset),
        num_workers=4,
        pin_memory=True,
    )
    data_iter = iter(loader)

    # ── 2. Model + EMA + optimizer + loss ────────────────────────────────────
    # We keep two copies of the weights: `net` is trained by the optimizer, and
    # `ema_net` is an exponential moving average that is much smoother and is
    # what you should use for sampling/inference.
    net = model_factory(cfg, device)
    ema_net = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    loss_fn = loss_factory(cfg)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[quickstart] trainable parameters: {n_params:,}")

    # ── 3. Optional Weights & Biases ─────────────────────────────────────────
    use_wandb = cfg.wandb_enabled and wandb is not None
    if cfg.wandb_enabled and wandb is None:
        print("[quickstart] wandb_enabled=True but wandb is not installed; "
              "continuing without it.")
    if use_wandb:
        wandb.init(project=cfg.wandb_project, config=_config_to_dict(cfg))

    # ── 4. Training loop ─────────────────────────────────────────────────────
    net.train()
    t0 = time.time()
    for step in range(1, cfg.num_steps + 1):
        batch = next(data_iter)
        target = batch["target"].to(device)  # (B, C, T, H*W)

        # Move whatever optional conditioning the dataset provided to the
        # device; any of these may be absent for a simpler dataset.
        def _to(key):
            value = batch.get(key)
            return value.to(device) if value is not None else None

        class_labels = _to("class_labels")
        condition = _to("condition")
        second_of_day = _to("second_of_day")
        day_of_year = _to("day_of_year")
        time_offsets = _to("time_offsets_hours")

        # EDMLoss expects a callable `net(images, sigma) -> Output`, so we
        # curry the conditioning arguments into a small closure.
        def eval_net(images, sigma):
            return net(
                images,
                sigma,
                class_labels=class_labels,
                condition=condition,
                second_of_day=second_of_day,
                day_of_year=day_of_year,
                time_offsets=time_offsets,
            )

        loss = loss_fn(eval_net, images=target).total.mean()

        # Apply the learning-rate schedule for this step.
        lr = lr_schedule(step, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # EMA update: nudge the averaged weights a little toward the new ones.
        with torch.no_grad():
            for p_ema, p in zip(ema_net.parameters(), net.parameters()):
                p_ema.lerp_(p, 1.0 - cfg.ema_decay)

        # ── Logging ──
        if step % cfg.log_every == 0:
            imgs_per_sec = step * cfg.batch_size / (time.time() - t0)
            print(
                f"step {step:6d}/{cfg.num_steps} | loss {loss.item():.4f} "
                f"| lr {lr:.2e} | {imgs_per_sec:.0f} img/s"
            )
            if use_wandb:
                wandb.log({"train/loss": loss.item(), "train/lr": lr}, step=step)

        # ── Periodic checkpoint (set cfg.checkpoint_every > 0 to enable) ──
        if cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0:
            _save_checkpoint(
                output_dir, f"step{step}.pt", step, net, ema_net, optimizer, cfg
            )

    # ── Final checkpoint ──
    _save_checkpoint(
        output_dir, "final.pt", cfg.num_steps, net, ema_net, optimizer, cfg
    )
    if use_wandb:
        wandb.finish()
    print(f"[quickstart] done in {time.time() - t0:.1f}s")
    return ema_net


def _config_to_dict(cfg):
    """Best-effort conversion of a Config / OmegaConf object to a plain dict.

    Used for the wandb config and the checkpoint metadata so a checkpoint is
    self-describing regardless of whether ``cfg`` is a dataclass instance or
    an OmegaConf ``DictConfig`` (what ``load_config`` returns).
    """
    try:  # OmegaConf DictConfig
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass
    import dataclasses

    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return dataclasses.asdict(cfg)
    return dict(vars(cfg))


def _save_checkpoint(out_dir, name, step, net, ema_net, optimizer, cfg):
    """Save a checkpoint compatible with the production loading code.

    The saved ``config`` lets ``ocean_inference`` reconstruct the exact
    architecture later via ``build_model``.
    """
    path = os.path.join(out_dir, name)
    torch.save(
        {
            "step": step,
            "model_state_dict": net.state_dict(),
            "ema_state_dict": ema_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": _config_to_dict(cfg),
        },
        path,
    )
    print(f"[quickstart] saved checkpoint -> {path}")


# ════════════════════════════════════════════════════════════════════════════
# Example usage
# ════════════════════════════════════════════════════════════════════════════
# Edit the Config below and run `python examples/train/train_quickstart.py`.
# The three commented recipes show how to plug in your own pieces.

if __name__ == "__main__":
    cfg = Config(
        # ════════════════════════════════════════════════════════════════════
        # DATA SOURCE
        # ════════════════════════════════════════════════════════════════════
        # use_real_data=False uses the built-in dummy OceanDataset (random
        # tensors) so this script runs anywhere with no data files.  Flip to
        # True (and set data_dir / patch_coords_path / *fields) to train on the
        # bundled LLC4320 ocean data, or pass your own dataset_factory.  For a
        # realistic on-disk example, see zarr_dataset_example.py (Recipe D).
        use_real_data=False,

        # ════════════════════════════════════════════════════════════════════
        # SHAPES  — must match what your dataset produces AND what the network
        # is built for.  Mismatches here are the #1 source of beginner errors.
        # ════════════════════════════════════════════════════════════════════
        # num_channels: how many physical fields the model generates per pixel
        #   (e.g. 2 = sea-surface height + temperature).  This is both the
        #   network's output width and the channel count of "target".
        num_channels=2,
        # condition_channels: extra spatial channels concatenated to the input
        #   as *conditioning* (observation masks, bathymetry, a coarse field to
        #   super-resolve, ...).  They steer the generation but are NOT denoised.
        #   0 = unconditional generation.  More condition channels give the model
        #   more context but widen the first conv layer.
        condition_channels=2,
        # time_length (T): number of time frames per sample.  T=1 is a plain
        #   2-D image model; T>1 turns on temporal attention so the model learns
        #   correlations across frames (a short "video" of the ocean state).
        #   Larger T = more temporal context but more memory and compute.
        time_length=5,

        # ════════════════════════════════════════════════════════════════════
        # NETWORK SIZE  — these set capacity (and therefore memory & speed).
        # The backbone is cBottle's SongUNet (ref [2]); these are its standard
        # capacity knobs.
        # ════════════════════════════════════════════════════════════════════
        # model_channels: base width of the UNet.  Every resolution level uses a
        #   multiple of this (see channel_mult).  Bigger = more capacity and
        #   usually better samples, but VRAM and step time grow roughly with its
        #   square.  Typical real runs: 64–192.
        model_channels=64,
        # channel_mult: width multiplier per resolution level, and implicitly the
        #   *depth* of the UNet.  [1, 2, 2, 2] means 4 levels at widths
        #   1x, 2x, 2x, 2x of model_channels, with a 2x spatial downsample
        #   between each.  More entries = a deeper net that sees larger spatial
        #   context (good for big tiles) but costs more.  The number of levels
        #   must be compatible with H, W (each level halves the resolution).
        channel_mult=[1, 2, 2, 2],
        # num_blocks: residual blocks per resolution level.  More blocks = more
        #   capacity per level without changing the spatial pyramid.  2 is a
        #   solid default; 4 is common for larger models.
        num_blocks=2,
        # attn_resolutions: spatial grid sizes (in pixels) at which to insert
        #   self-attention.  Attention is expensive at high resolution, so it is
        #   usually only applied once the feature map is small (e.g. [16] means
        #   "attend when the grid is 16x16").  Helps the model capture long-range
        #   spatial structure (fronts, eddies) the convolutions miss.
        attn_resolutions=[16],
        # dropout: regularisation inside the residual blocks.  0.0 is fine for
        #   large datasets; raise toward 0.1–0.2 if you see overfitting (train
        #   loss dropping while held-out samples look worse).
        dropout=0.0,

        # ════════════════════════════════════════════════════════════════════
        # DIFFUSION NOISE SCHEDULE  (EDM preconditioning; Karras 2022, ref [1])
        # ════════════════════════════════════════════════════════════════════
        # Training works by adding a random amount of Gaussian noise (a "noise
        # level" sigma) to each sample and asking the network to denoise it.
        # sigma is drawn per-example between sigma_min and sigma_max.  The
        # specific ranges, the rho=7 sampling schedule, and the unit-variance
        # preconditioning are all from EDM (ref [1]); see the module docstring.
        #
        # sigma_data: the expected standard deviation of your NORMALISED data.
        #   The EDM preconditioning is calibrated around this value, so it should
        #   match std(target) after your dataset's normalisation.  If you z-score
        #   your fields, 1.0 is correct.  The training log prints an empirical
        #   sigma_data so you can check the configured value against reality.
        sigma_data=1.0,
        # sigma_min: smallest noise level seen in training.  Governs the finest
        #   details the model learns to reconstruct.  Too large and outputs look
        #   blurry; the EDM default 0.002 is rarely worth changing.
        sigma_min=0.0002,
        # sigma_max: largest noise level — effectively "pure noise" relative to
        #   the data scale.  Should be well above sigma_data (here 200 >> 1) so
        #   the model learns to generate structure starting from near-pure noise.
        #   If your data has a much larger dynamic range, scale this up too.
        sigma_max=200.0,
        # noise_distribution: how sigma is sampled between min and max each step.
        #   "log_uniform" spreads training effort evenly across noise scales and
        #   is a robust default.  (EDM's original choice is a log-normal centred
        #   on the mid noise range.)
        noise_distribution="log_uniform",

        # ════════════════════════════════════════════════════════════════════
        # OPTIMISATION KNOBS
        # ════════════════════════════════════════════════════════════════════
        # batch_size: samples per gradient step.  Larger = less gradient noise
        #   and better hardware utilisation, but more VRAM; you typically scale
        #   lr up with batch size.  8 is for this CPU demo — real GPU runs use
        #   hundreds (the production default is 240).
        batch_size=8,
        # lr: peak (maximum) learning rate after warmup.  Too high diverges (loss
        #   spikes to NaN); too low trains slowly.  2e-4 is a safe diffusion
        #   default for Adam.
        lr=2e-4,
        # lr_min: learning rate at step 0; the schedule ramps lr_min -> lr over
        #   lr_rampup_steps, then holds at lr (see default_lr_schedule).
        lr_min=1e-6,
        # lr_rampup_steps: length of the linear warmup.  Warmup avoids early
        #   instability while the EMA and feature statistics settle.  Scale it
        #   down for short runs (a 5000-step warmup is pointless in a 200-step
        #   demo, so the loss below barely moves — that is expected).
        lr_rampup_steps=100,
        # num_steps: total optimiser steps.  Tiny here by design; real ocean
        #   models train for hundreds of thousands to millions of steps.
        num_steps=200,
        # ema_decay: the inference weights are an exponential moving average of
        #   the training weights, p_ema += (1 - ema_decay) * (p - p_ema).  Closer
        #   to 1.0 = smoother, more stable samples but slower to track progress.
        #   0.999 means each step nudges the average by 0.1%.
        ema_decay=0.999,

        # ════════════════════════════════════════════════════════════════════
        # BOOKKEEPING
        # ════════════════════════════════════════════════════════════════════
        # log_every: print (and optionally wandb-log) every N steps.
        log_every=10,
        # checkpoint_every: save a numbered checkpoint every N steps (0 = only
        #   save the final checkpoint).  Each checkpoint stores the net, the EMA
        #   net, the optimiser state, and the full config.
        checkpoint_every=0,
        # wandb_enabled: stream loss/lr to Weights & Biases.  Left off here; set
        #   True (optionally with WANDB_MODE=offline) to try it.
        wandb_enabled=False,
    )

    run_training(cfg)

    # ── Recipe A: plug in YOUR dataset ───────────────────────────────────────
    # Return a dict per item; only "target" (C, T, H*W) is required.  Make sure
    # cfg.num_channels / condition_channels / time_length match its shapes.
    #
    # import torch
    # class MyDataset(torch.utils.data.Dataset):
    #     def __len__(self):
    #         return 1000
    #     def __getitem__(self, i):
    #         return {
    #             "target": torch.randn(
    #                 cfg.num_channels, cfg.time_length, cfg.H * cfg.W
    #             ),
    #         }
    # run_training(cfg, dataset_factory=lambda c: MyDataset())

    # ── Recipe B: plug in YOUR network ───────────────────────────────────────
    # Wrap any UNet in EDMPrecond so it gets the (images, sigma, ...) -> Output
    # contract and EDM preconditioning.  in_channels must account for the
    # concatenated condition: num_channels + condition_channels.
    #
    # from cbottle.domain import Plane
    # from cbottle.models.networks import EDMPrecond
    # def my_model_factory(c, device):
    #     unet = MyUNet(
    #         in_channels=c.num_channels + c.condition_channels,
    #         out_channels=c.num_channels,
    #         # ... your architecture's own args ...
    #     )
    #     net = EDMPrecond(
    #         model=unet,
    #         domain=Plane(nx=c.W, ny=c.H),
    #         img_channels=c.num_channels,
    #         time_length=c.time_length,
    #         condition_channels=c.condition_channels,
    #         sigma_data=c.sigma_data,
    #     )
    #     return net.to(device)
    # run_training(cfg, model_factory=my_model_factory)

    # ── Recipe C: swap the learning-rate schedule (e.g. cosine decay) ────────
    # import math
    # def cosine_schedule(step, c):
    #     progress = step / c.num_steps
    #     return c.lr_min + 0.5 * (c.lr - c.lr_min) * (1 + math.cos(math.pi * progress))
    # run_training(cfg, lr_schedule=cosine_schedule)

    # ── Recipe D: train from a real on-disk .zarr store of tiled samples ─────
    # zarr_dataset_example.py creates a small synthetic .zarr store and defines
    # a ZarrTileDataset that streams tiles from it — the realistic pattern for
    # plugging in your own data.  Run it directly:
    #
    #     python examples/train/zarr_dataset_example.py
    #
    # or reuse its pieces here:
    #
    # from zarr_dataset_example import make_dummy_zarr_store, ZarrTileDataset
    # store = make_dummy_zarr_store("outputs/dummy_tiles.zarr", cfg)
    # run_training(cfg, dataset_factory=lambda c: ZarrTileDataset(store, c))
