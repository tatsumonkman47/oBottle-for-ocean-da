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
"""Example: train from a real on-disk ``.zarr`` store of tiled samples.

The built-in ``OceanDataset`` makes random tensors *on the fly*; that is handy
for a smoke test but it is not how you train on real data.  In practice you
have a dataset sitting on disk — most commonly a `Zarr <https://zarr.dev>`_
store of pre-cut spatial tiles — and you stream samples from it.

This module shows that end-to-end with two small pieces:

    1. ``make_dummy_zarr_store`` — writes a synthetic ``.zarr`` store so the
       example runs with no external data.  Replace this with your own data.
    2. ``ZarrTileDataset`` — a ``torch.utils.data.Dataset`` that lazily reads
       one tile per ``__getitem__`` and returns it in the dict format the
       training loop expects.

Run it directly to create the store and train a tiny model on it::

    python examples/train/zarr_dataset_example.py

To adapt this to YOUR data you typically only touch ``ZarrTileDataset``:
point it at your store and map your variable names / array layout onto the
``target`` (and optionally ``condition`` / ``time_offsets_hours``) keys.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "src")))

import numpy as np
import torch
import xarray as xr

from ocean_diffusion import Config

# run_training and the wrapper live in train_quickstart.py (same directory).
from train_quickstart import run_training


# ════════════════════════════════════════════════════════════════════════════
# 1. Build a synthetic .zarr store  (stand-in for your real data)
# ════════════════════════════════════════════════════════════════════════════


def make_dummy_zarr_store(path, cfg, n_samples=256, seed=0, overwrite=False):
    """Write a small synthetic store of tiled training samples and return ``path``.

    The store mimics the layout you would build from real data: one tile per
    "sample", each tile a little space-time cube.  Variables (named dimensions
    in parentheses):

        target          (sample, channel, time, y, x)  the fields to generate
        condition       (sample, cond_channel, time, y, x)  conditioning (optional)
        time_offsets_hours (sample, time)               hours of each frame from frame 0

    Real ocean data would be physically meaningful and *normalised* (roughly
    zero-mean, unit-variance per channel); here we just draw standard normals,
    which conveniently already match the default ``sigma_data=1.0``.

    Args:
        path: output ``.zarr`` directory.
        cfg: a ``Config`` — we read num_channels, condition_channels,
            time_length, H and W from it so the store matches the model.
        n_samples: number of tiles to generate.
        seed: RNG seed for reproducibility.
        overwrite: if False (default) and ``path`` already exists, reuse it.
    """
    if os.path.exists(path) and not overwrite:
        print(f"[zarr] reusing existing store: {path}")
        return path

    rng = np.random.default_rng(seed)
    C, T, H, W = cfg.num_channels, cfg.time_length, cfg.H, cfg.W

    # The fields to generate, shaped as small (y, x) tiles over a few frames.
    target = rng.standard_normal((n_samples, C, T, H, W)).astype("float32")

    data_vars = {
        "target": (("sample", "channel", "time", "y", "x"), target),
    }

    # Optional spatial conditioning channels (e.g. masks / coarse fields).
    if cfg.condition_channels > 0:
        condition = rng.standard_normal(
            (n_samples, cfg.condition_channels, T, H, W)
        ).astype("float32")
        data_vars["condition"] = (
            ("sample", "cond_channel", "time", "y", "x"),
            condition,
        )

    # Per-frame time offsets in hours (frame 0 anchored at 0), ascending — this
    # lets the model handle irregular spacing between frames.  Drawn in [0, 72).
    offsets = np.sort(rng.uniform(0.0, 72.0, size=(n_samples, T)), axis=1)
    offsets[:, 0] = 0.0
    data_vars["time_offsets_hours"] = (("sample", "time"), offsets.astype("float32"))

    ds = xr.Dataset(data_vars)

    # Chunk along the sample axis so each tile is stored (and compressed)
    # independently — that is what makes the per-sample lazy reads below cheap.
    encoding = {name: {"chunks": (1,) + arr.shape[1:]} for name, (_, arr) in data_vars.items()}

    if os.path.exists(path):
        import shutil

        shutil.rmtree(path)
    ds.to_zarr(path, mode="w", encoding=encoding)
    print(f"[zarr] wrote {n_samples} tiles -> {path}  "
          f"(target shape per tile: {(C, T, H, W)})")
    return path


# ════════════════════════════════════════════════════════════════════════════
# 2. A Dataset that streams tiles from the store
# ════════════════════════════════════════════════════════════════════════════


class ZarrTileDataset(torch.utils.data.Dataset):
    """Read tiles from a ``.zarr`` store and yield them in the training format.

    Each ``__getitem__`` returns a dict with:

        target              (C, T, H*W)   required
        condition           (C_cond, T, H*W)   present iff the store has it
        time_offsets_hours  (T,)          present iff the store has it

    Note the spatial flattening: the network operates on ``(C, T, H*W)`` (a flat
    list of pixels), so we reshape the stored ``(C, T, H, W)`` tiles here.  Make
    sure ``cfg.num_channels`` / ``condition_channels`` / ``time_length`` /
    ``H`` / ``W`` match the store, or the model will be built for the wrong shape.
    """

    def __init__(self, store_path, cfg):
        self.store_path = store_path
        self.cfg = cfg
        # Open lazily just to read metadata (sizes), without loading any data.
        meta = xr.open_zarr(store_path)
        self._n = meta.sizes["sample"]
        self._has_condition = "condition" in meta
        self._has_offsets = "time_offsets_hours" in meta
        meta.close()
        # The actual data handle is opened lazily, once per worker process, in
        # __getitem__.  Opening it here and pickling it across the DataLoader's
        # fork is fragile, so we defer it and cache per-process instead.
        self._ds = None

    def __len__(self):
        return self._n

    def _dataset(self):
        # Re-open inside whichever (possibly forked) process is reading.
        if self._ds is None:
            self._ds = xr.open_zarr(self.store_path)
        return self._ds

    def __getitem__(self, idx):
        ds = self._dataset()
        c = self.cfg

        # .isel(sample=idx) selects one tile; .values triggers reading just
        # that tile's chunk(s) off disk.  Reshape (C, T, H, W) -> (C, T, H*W).
        target = ds["target"].isel(sample=idx).values  # (C, T, H, W)
        target = target.reshape(c.num_channels, c.time_length, c.H * c.W)

        sample = {"target": torch.from_numpy(np.ascontiguousarray(target)).float()}

        if self._has_condition:
            cond = ds["condition"].isel(sample=idx).values
            cond = cond.reshape(-1, c.time_length, c.H * c.W)
            sample["condition"] = torch.from_numpy(np.ascontiguousarray(cond)).float()

        if self._has_offsets:
            offs = ds["time_offsets_hours"].isel(sample=idx).values  # (T,)
            sample["time_offsets_hours"] = torch.from_numpy(
                np.ascontiguousarray(offs)
            ).float()

        return sample


# ════════════════════════════════════════════════════════════════════════════
# 3. Train on it
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Demo-sized config (small + CPU-friendly).  See train_quickstart.py for a
    # fully-commented walkthrough of what each knob does.
    cfg = Config(
        num_channels=2,
        condition_channels=2,
        time_length=3,
        H=32,
        W=32,
        model_channels=32,
        channel_mult=[1, 2],
        num_blocks=1,
        attn_resolutions=[16],
        # Calendar conditioning (solar time / day-of-year) is ocean-specific and
        # off here, so we don't need to store second_of_day / day_of_year.  Set
        # this > 0 and add those arrays to the store to enable it.
        calendar_embed_channels=0,
        batch_size=8,
        lr=2e-4,
        lr_rampup_steps=50,
        num_steps=100,
        log_every=10,
        wandb_enabled=False,
    )

    store = make_dummy_zarr_store("outputs/dummy_tiles.zarr", cfg, n_samples=256)
    run_training(
        cfg,
        dataset_factory=lambda c: ZarrTileDataset(store, c),
        output_dir="outputs/zarr_example",
    )
