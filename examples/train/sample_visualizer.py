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
Sample-visualization helper for ocean diffusion training.

Generates a small batch of diffusion samples from the EMA model every N steps,
saves them as PNG images, and (optionally) logs them to Weights & Biases.

Usage from train_ocean_diffusion.py::

    from sample_visualizer import SampleVisualizer

    visualizer = SampleVisualizer(cfg, ema_net, device, output_dir, channel_names)

    # inside training loop, every `visualize_every` steps:
    visualizer.generate_and_log(step, batch, use_wandb=True)

Overhead
--------
With ``num_sampler_steps=18`` (Heun 2nd-order → 35 NFEs) and ``n_samples=1``,
a single visualisation pass takes roughly the same wall-clock time as ~35
training iterations *but* only happens every ``visualize_every`` steps (default
5 000).  On an H100 with a 128×128 grid this is ~2-4 seconds per call —
negligible compared to the thousands of seconds between calls.
"""

import os
import time
from typing import Sequence

import torch
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend — no display needed
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    import wandb
except ImportError:
    wandb = None

from cbottle.diffusion_samplers import edm_sampler


# ────────────────────────────────────────────────────────────────────────────
# Helper: curry the denoiser so edm_sampler gets a simple (x, sigma) → Tensor
# ────────────────────────────────────────────────────────────────────────────

def _curry_net(net, **kwargs):
    """Wrap ``EDMPrecond`` so the sampler sees ``f(x, sigma) -> Tensor``."""

    def _denoiser(x, sigma):
        out = net(x, sigma, **kwargs)
        return out.out  # Output dataclass → raw tensor

    # edm_sampler inspects these attributes
    _denoiser.sigma_min = net.sigma_min
    _denoiser.sigma_max = net.sigma_max
    _denoiser.round_sigma = net.round_sigma
    return _denoiser


# ────────────────────────────────────────────────────────────────────────────
# Main class
# ────────────────────────────────────────────────────────────────────────────

class SampleVisualizer:
    """Generate and save example outputs during training.

    Parameters
    ----------
    cfg : Config
        The training configuration (needs H, W, num_channels, time_length,
        sigma_min, sigma_max, label_dim, condition_channels, etc.)
    ema_net : torch.nn.Module
        The EMA-averaged ``EDMPrecond`` model (used in eval mode).
    device : torch.device
        GPU / CPU device to run sampling on.
    output_dir : str
        Directory under which a ``samples/`` subfolder will be created.
    channel_names : list[str]
        Human-readable names for each output channel (e.g. ["SSH", "SST"]).
    n_samples : int
        How many independent samples to generate per visualisation call.
    num_sampler_steps : int
        Number of discretisation steps for the EDM sampler (18 ≈ 35 NFEs).
    """

    def __init__(
        self,
        cfg,
        ema_net: torch.nn.Module,
        device: torch.device,
        output_dir: str,
        channel_names: Sequence[str],
        n_samples: int = 1,
        num_sampler_steps: int = 18,
    ):
        self.cfg = cfg
        self.ema_net = ema_net
        self.device = device
        self.channel_names = list(channel_names)
        self.n_samples = n_samples
        self.num_sampler_steps = num_sampler_steps

        self.samples_dir = os.path.join(output_dir, "samples")
        os.makedirs(self.samples_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate_and_log(
        self,
        step: int,
        batch: dict,
        use_wandb: bool = False,
    ) -> None:
        """Generate samples, save PNGs, and optionally log to W&B.

        Parameters
        ----------
        step : int
            Current training step (used in filenames and W&B step).
        batch : dict
            A training batch dict (with "target", and optionally "condition",
            "class_labels", "second_of_day", "day_of_year").  Only the first
            ``self.n_samples`` items are used — the rest of the batch is
            ignored.  The condition/labels from this batch are reused so the
            generated sample is *conditioned on the same inputs*.
        use_wandb : bool
            Whether to log image panels to Weights & Biases.
        """
        if plt is None:
            return  # matplotlib not installed — skip silently

        t0 = time.time()
        cfg = self.cfg
        n = min(self.n_samples, batch["target"].shape[0])

        # ── Prepare conditioning tensors (first n items) ─────────────
        kwargs = {}
        class_labels = batch.get("class_labels")
        if class_labels is not None and class_labels.numel() > 0:
            kwargs["class_labels"] = class_labels[:n].to(self.device)

        condition = batch.get("condition")
        if condition is not None:
            kwargs["condition"] = condition[:n].to(self.device)

        second_of_day = batch.get("second_of_day")
        if second_of_day is not None:
            kwargs["second_of_day"] = second_of_day[:n].to(self.device)

        day_of_year = batch.get("day_of_year")
        if day_of_year is not None:
            kwargs["day_of_year"] = day_of_year[:n].to(self.device)

        time_offsets = batch.get("time_offsets_hours")
        if time_offsets is not None:
            kwargs["time_offsets"] = time_offsets[:n].to(self.device)

        # ── Sample from pure noise ───────────────────────────────────
        latents = torch.randn(
            n,
            cfg.num_channels,
            cfg.time_length,
            cfg.H * cfg.W,
            device=self.device,
        )

        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_amp = self.device.type == "cuda"

        denoiser = _curry_net(self.ema_net, **kwargs)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            samples = edm_sampler(
                denoiser,
                latents,
                num_steps=self.num_sampler_steps,
                sigma_min=cfg.sigma_min,
                sigma_max=cfg.sigma_max,
            )  # (n, C, T, H*W)

        # Also grab the ground-truth target for side-by-side comparison
        target = batch["target"][:n].to(self.device)

        # Reshape to spatial grids: (n, C, T, H, W)
        samples_grid = samples.float().cpu().reshape(n, cfg.num_channels, cfg.time_length, cfg.H, cfg.W)
        target_grid = target.float().cpu().reshape(n, cfg.num_channels, cfg.time_length, cfg.H, cfg.W)

        # ── Plot & save ──────────────────────────────────────────────
        wandb_images = {}
        for sample_idx in range(n):
            fig = self._plot_comparison(
                target_grid[sample_idx],   # (C, T, H, W)
                samples_grid[sample_idx],  # (C, T, H, W)
                step=step,
                sample_idx=sample_idx,
            )
            fname = f"sample_step{step:07d}_{sample_idx}.png"
            fpath = os.path.join(self.samples_dir, fname)
            fig.savefig(fpath, dpi=150, bbox_inches="tight")
            plt.close(fig)

            if use_wandb and wandb is not None:
                wandb_images[f"samples/sample_{sample_idx}"] = wandb.Image(
                    fpath, caption=f"step {step}"
                )

        if use_wandb and wandb is not None and wandb_images:
            wandb.log(wandb_images, step=step)

        elapsed = time.time() - t0
        print(f"[SampleVisualizer] step {step}: generated {n} sample(s) in {elapsed:.1f}s → {self.samples_dir}")

    # ------------------------------------------------------------------ #
    #  Plotting                                                           #
    # ------------------------------------------------------------------ #

    def _plot_comparison(
        self,
        truth: torch.Tensor,    # (C, T, H, W)
        generated: torch.Tensor,  # (C, T, H, W)
        step: int,
        sample_idx: int,
    ):
        """Create a figure with truth (top) and generated (bottom) for each
        channel, showing a subset of time frames. Colour range is NOT shared between truth and generated."""
        C, T, H, W = truth.shape
        # Show at most 5 evenly-spaced frames
        max_frames = min(T, 5)
        frame_indices = np.linspace(0, T - 1, max_frames, dtype=int)

        n_rows = 2 * C  # truth + generated per channel
        n_cols = max_frames
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3 * n_cols, 2.8 * n_rows),
            squeeze=False,
        )

        for ch_idx in range(C):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f"ch{ch_idx}"

            row_truth = 2 * ch_idx
            row_gen = 2 * ch_idx + 1

            im_truth = None
            im_gen = None

            for col, t_idx in enumerate(frame_indices):
                # Compute colour range for truth
                vmin_truth = truth[ch_idx, t_idx].min().item()
                vmax_truth = truth[ch_idx, t_idx].max().item()
                if vmin_truth == vmax_truth:
                    vmin_truth -= 0.5
                    vmax_truth += 0.5

                # Compute colour range for generated
                vmin_gen = generated[ch_idx, t_idx].min().item()
                vmax_gen = generated[ch_idx, t_idx].max().item()
                if vmin_gen == vmax_gen:
                    vmin_gen -= 0.5
                    vmax_gen += 0.5

                # Truth
                ax_t = axes[row_truth, col]
                im_truth = ax_t.imshow(
                    truth[ch_idx, t_idx].numpy(),
                    origin="lower", cmap="RdBu_r", vmin=vmin_truth, vmax=vmax_truth,
                )
                ax_t.set_xticks([])
                ax_t.set_yticks([])
                if col == 0:
                    ax_t.set_ylabel(f"{ch_name}\nTruth", fontsize=9)
                if row_truth == 0:
                    ax_t.set_title(f"t={t_idx}", fontsize=9)

                # Generated
                ax_g = axes[row_gen, col]
                im_gen = ax_g.imshow(
                    generated[ch_idx, t_idx].numpy(),
                    origin="lower", cmap="RdBu_r", vmin=vmin_gen, vmax=vmax_gen,
                )
                ax_g.set_xticks([])
                ax_g.set_yticks([])
                if col == 0:
                    ax_g.set_ylabel(f"{ch_name}\nGenerated", fontsize=9)

                # Colour bars for each image (rightmost column only)
                if col == n_cols - 1:
                    fig.colorbar(im_truth, ax=ax_t, shrink=0.8)
                    fig.colorbar(im_gen, ax=ax_g, shrink=0.8)

        fig.suptitle(f"Step {step} — sample {sample_idx}", fontsize=12, y=1.01)
        fig.tight_layout()
        return fig
