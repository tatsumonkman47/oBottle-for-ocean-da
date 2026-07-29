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
"""Dataset classes for the ocean-diffusion training example.

Provides:

- ``OceanDataset``: a dummy random-tensor dataset that matches the cBottle
  sample dict format, useful for smoke tests and debugging without data.
- ``LLC4320Adapter``: wraps ``cbottle.ocean_datasets.llc4320_dataset`` so it
  returns the same sample dict format.
- ``_RandomTimeLLCWrapper``: draws a fresh ``(mid_timestep, dtime)`` per
  sample from a user-specified range and a list of stride choices.
- ``build_dataset``: factory that picks between the real and dummy datasets
  based on ``cfg.use_real_data``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.utils.data

from cbottle.datasets.base import BatchInfo, TimeUnit
from cbottle.ocean_datasets.paths import (
    resolve_data_dir,
    resolve_patch_coords_path,
)

from ocean_diffusion.registry import build_dataset, register_dataset
from ocean_diffusion.utils import sinusoidal_time_encoding, span_label_encoding

try:
    from cbottle.ocean_datasets import llc4320_dataset
except ImportError:
    llc4320_dataset = None


# ════════════════════════════════════════════════════════════════════════════
# Dummy dataset
# ════════════════════════════════════════════════════════════════════════════

class OceanDataset(torch.utils.data.Dataset):
    """Random-tensor stand-in for a real ocean loader.

    Each sample is a dict with::

        target:         (C, T, H*W)
        condition:      (C_cond + C_time, T, H*W)
        class_labels:   (label_dim,)
        second_of_day:  (T,)
        day_of_year:    (T,)
    """

    def __init__(self, cfg, num_samples: int = 1000, split: str = "train"):
        self.cfg = cfg
        self.num_samples = num_samples
        self.split = split
        self.batch_info = BatchInfo(
            channels=[f"ocean_var_{i}" for i in range(cfg.num_channels)],
            time_step=1,
            time_unit=TimeUnit.HOUR,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        c = self.cfg
        target = torch.randn(c.num_channels, c.time_length, c.H * c.W)

        # Random sorted offsets: simulate irregular frame spacing (0–72 h range)
        offsets_hours = torch.sort(torch.rand(c.time_length) * 72.0).values
        offsets_hours[0] = 0.0  # anchor frame 0 at t=0

        sample: dict = {
            "target": target,
            "second_of_day": torch.zeros(c.time_length),
            "day_of_year": torch.zeros(c.time_length),
            "time_offsets_hours": offsets_hours,
        }

        total_label_dim = c.label_dim + c.span_label_channels
        if total_label_dim > 0:
            labels = torch.zeros(total_label_dim)
            if c.label_dim > 0:
                labels[idx % c.label_dim] = 1.0
            if c.span_label_channels > 0:
                span_hours = float(offsets_hours.max() - offsets_hours.min())
                labels[c.label_dim:] = span_label_encoding(
                    span_hours, c.span_label_channels, c.span_label_max_hours
                )
            sample["class_labels"] = labels

        cond_parts = []

        if c.condition_channels > 0:
            cond_parts.append(
                torch.randn(c.condition_channels, c.time_length, c.H * c.W)
            )

        if c.temporal_offset_channels > 0:
            time_enc = sinusoidal_time_encoding(offsets_hours, c.temporal_offset_channels)
            cond_parts.append(time_enc.unsqueeze(-1).expand(-1, -1, c.H * c.W))

        if cond_parts:
            sample["condition"] = torch.cat(cond_parts, dim=0)

        return sample


# ════════════════════════════════════════════════════════════════════════════
# llc4320 random-time wrapper
# ════════════════════════════════════════════════════════════════════════════

class _RandomTimeLLCWrapper(torch.utils.data.Dataset):
    """Wrap a single ``llc4320_dataset`` and redraw ``(mid_timestep, dtime)``
    on every ``__getitem__``.

    ``llc4320_dataset`` stores ``mid_timestep`` / ``dtime`` as plain attributes
    and reads them inside ``__getitem__``, so mutating them in place is safe
    as long as ``__getitem__`` is not re-entrant on the same instance.
    DataLoader worker processes each hold their own copy of the dataset and
    iterate sequentially, so this holds.
    """

    def __init__(
        self,
        base_ds,
        dtime_choices,
        time_range_start: int,
        time_range_end: int,
        dtime_weights=None,
        total_time_steps: int = 9030,
    ):
        self._ds = base_ds
        self._dtime_choices = list(dtime_choices)
        assert len(self._dtime_choices) > 0, "dtime_choices must be non-empty"
        self._lo = int(time_range_start)
        self._hi = int(time_range_end)
        self._total_time_steps = int(total_time_steps)
        self._N_t = base_ds.N_t

        # Resolve per-dtime sampling probabilities once.
        #
        # If the caller did not pass explicit weights, default to 1/dtime so
        # each underlying hour has the same probability of being the centre
        # of a sample across all strides.  Without this correction, a long
        # stride (which yields fewer distinct non-overlapping windows) would
        # see each of its windows drawn many more times than a short-stride
        # window.
        if dtime_weights is None or len(dtime_weights) == 0:
            w = np.asarray([1.0 / float(d) for d in self._dtime_choices], dtype=np.float64)
        else:
            if len(dtime_weights) != len(self._dtime_choices):
                raise ValueError(
                    f"dtime_weights length {len(dtime_weights)} does not match "
                    f"dtime_choices length {len(self._dtime_choices)}"
                )
            w = np.asarray(dtime_weights, dtype=np.float64)
            if (w < 0).any():
                raise ValueError(f"dtime_weights must be non-negative, got {list(w)}")
            if w.sum() <= 0:
                raise ValueError(f"dtime_weights must sum to > 0, got {list(w)}")
        w = w / w.sum()
        self._dtime_probs = w

        # Per-instance RNG.  Initialised lazily from torch.initial_seed() so
        # each DataLoader worker gets a distinct, deterministic stream when
        # torch is seeded (which the training script does via seed +
        # worker_init_fn).  Outside a worker, falls back to OS entropy.
        self._rng = None

    def _get_rng(self):
        if self._rng is None:
            try:
                seed = int(torch.initial_seed()) % (2**32)
            except Exception:
                seed = None
            self._rng = np.random.default_rng(seed)
        return self._rng

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int):
        rng = self._get_rng()
        dtime = int(rng.choice(self._dtime_choices, p=self._dtime_probs))
        half_window = dtime * (self._N_t // 2 + (self._N_t % 2))
        lo = max(self._lo, half_window)
        hi = min(self._hi, self._total_time_steps - half_window - 1)
        if hi <= lo:
            raise ValueError(
                f"Empty mid_timestep range for dtime={dtime}, N_t={self._N_t}: "
                f"[{lo}, {hi}). Shrink llc_dtime_choices or widen time_range."
            )
        mid_t = int(rng.integers(lo, hi))  # uniform in [lo, hi)
        self._ds.dtime = dtime
        self._ds.mid_timestep = mid_t
        return self._ds[idx]


# ════════════════════════════════════════════════════════════════════════════
# Non-uniform time wrapper
# ════════════════════════════════════════════════════════════════════════════

class _NonUniformTimeLLCWrapper(torch.utils.data.Dataset):
    """Wrap a single ``llc4320_dataset`` and draw non-uniform per-frame offsets.

    Each ``__getitem__``:
      1. Draws a per-sample max span ``sample_max`` uniformly over the discrete
         grid ``{min*(T-1), min*T, ..., max_span_hours}`` of valid span lengths
         (snapped down to the ``minimum_offset_hours`` grid).
      2. Samples ``T-1`` distinct offsets from ``{min, 2*min, ..., sample_max}``
         without replacement, prepends 0, and sorts ascending.
      3. Draws a valid anchor timestep such that all resolved absolute time
         indices stay in ``[time_range_start, total_time_steps)``.
      4. Sets ``self._ds.time_indices = anchor + offsets`` and delegates to
         the base dataset.  The base dataset uses ``time_indices`` in place of
         the usual ``mid_t ± dtime * N_t // 2`` arithmetic.
    """

    def __init__(
        self,
        base_ds,
        minimum_offset_hours: int,
        time_range_start: int,
        time_range_end: int,
        total_time_steps: int = 9030,
        max_span_hours: float = 0.0,
    ):
        self._ds = base_ds
        N_t = base_ds.N_t
        min_off = int(minimum_offset_hours)
        if min_off <= 0:
            raise ValueError(f"minimum_offset_hours must be > 0, got {min_off}")
        if max_span_hours <= 0:
            raise ValueError(
                f"max_span_hours must be > 0 for nonuniform_offsets mode, got {max_span_hours}"
            )
        max_span = int(max_span_hours) - int(max_span_hours) % min_off
        min_span = min_off * (N_t - 1)
        if max_span < min_span:
            raise ValueError(
                f"max_span_hours={max_span_hours} (snapped to {max_span}) is smaller "
                f"than minimum_offset_hours*(N_t-1)={min_span}; not enough grid points "
                f"to draw {N_t - 1} distinct non-zero offsets."
            )
        self._min_off = min_off
        self._max_span = max_span
        self._min_span = min_span
        self._N_t = N_t
        self._lo = int(time_range_start)
        self._hi = int(time_range_end)
        self._total = int(total_time_steps)
        self._rng = None

    def _get_rng(self):
        if self._rng is None:
            try:
                seed = int(torch.initial_seed()) % (2**32)
            except Exception:
                seed = None
            self._rng = np.random.default_rng(seed)
        return self._rng

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int):
        rng = self._get_rng()

        span_grid = np.arange(self._min_span, self._max_span + 1, self._min_off)
        sample_max = int(rng.choice(span_grid))
        choices = np.arange(self._min_off, sample_max + 1, self._min_off)
        picks = rng.choice(choices, size=self._N_t - 1, replace=False)
        offsets = np.concatenate([[0], np.sort(picks)])

        max_off = int(offsets[-1])
        hi = min(self._hi, self._total - max_off)
        if hi <= self._lo:
            raise ValueError(
                f"Empty anchor range for max_offset={max_off}h, total={self._total}: "
                f"[{self._lo}, {hi}). Widen time_range or reduce max_span_hours."
            )
        anchor = int(rng.integers(self._lo, hi))
        self._ds.time_indices = anchor + offsets
        return self._ds[idx]


# ════════════════════════════════════════════════════════════════════════════
# Fixed-offset wrapper (inference)
# ════════════════════════════════════════════════════════════════════════════

class _FixedOffsetLLCWrapper(torch.utils.data.Dataset):
    """Wrap ``llc4320_dataset`` with user-specified, fixed per-frame offsets.

    Unlike ``_NonUniformTimeLLCWrapper``, the offsets are **not** drawn
    randomly each call — they are fixed at construction time.  A random anchor
    timestep is still drawn per ``__getitem__`` so that different tiles span
    different parts of the dataset.

    Parameters
    ----------
    base_ds : llc4320_dataset
        Base dataset whose ``time_indices`` attribute is overwritten each call.
    offsets_hours : array-like, length N_t
        Integer (or float, rounded to nearest integer) hour-offsets from
        frame 0.  ``offsets_hours[0]`` must be 0.
    time_range_start, time_range_end : int
        Inclusive lower / exclusive upper bound on valid anchor timesteps.
    total_time_steps : int
        Total number of timesteps in the dataset (default 9030 for llc4320).
    """

    def __init__(
        self,
        base_ds,
        offsets_hours,
        time_range_start: int,
        time_range_end: int,
        total_time_steps: int = 9030,
    ):
        self._ds = base_ds
        offsets = np.round(np.asarray(offsets_hours, dtype=np.float64)).astype(int)
        if offsets[0] != 0:
            raise ValueError(f"offsets_hours[0] must be 0, got {offsets[0]}")
        if len(offsets) != base_ds.N_t:
            raise ValueError(
                f"offsets_hours length {len(offsets)} does not match N_t={base_ds.N_t}"
            )
        self._offsets = offsets
        self._lo = int(time_range_start)
        self._hi = int(time_range_end)
        self._total = int(total_time_steps)
        self._rng = None

    def _get_rng(self):
        if self._rng is None:
            try:
                seed = int(torch.initial_seed()) % (2**32)
            except Exception:
                seed = None
            self._rng = np.random.default_rng(seed)
        return self._rng

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int):
        rng = self._get_rng()
        max_off = int(self._offsets[-1])
        hi = min(self._hi, self._total - max_off)
        if hi <= self._lo:
            raise ValueError(
                f"Empty anchor range for max_offset={max_off}h, total={self._total}: "
                f"[{self._lo}, {hi}). Reduce max offset or widen time_range."
            )
        anchor = int(rng.integers(self._lo, hi))
        self._ds.time_indices = anchor + self._offsets
        return self._ds[idx]


# ════════════════════════════════════════════════════════════════════════════
# llc4320 → cBottle adapter
# ════════════════════════════════════════════════════════════════════════════

class LLC4320Adapter(torch.utils.data.Dataset):
    """Wrap ``llc4320_dataset`` so it returns the cBottle sample dict format.

    The adapter:
      - Permutes ``outvar`` from ``(T, C, H, W)`` → ``(C, T, H*W)``.
      - Builds ``condition`` from ``invar * inmask`` + the observation mask
        (when any in-mask is configured), plus an optional sinusoidal time
        encoding when ``temporal_offset_channels > 0``.
      - Forwards per-tile calendar info (``second_of_day`` in local solar
        time, ``day_of_year``).
    """

    def __init__(self, cfg, fixed_offsets_hours=None):
        """Create an LLC4320 adapter.

        Parameters
        ----------
        cfg : OmegaConf config
            Training / inference config loaded from a checkpoint.
        fixed_offsets_hours : list[float] | None
            If provided, override the config's time-sampling mode and use
            these exact per-frame hour-offsets from frame 0 for every sample.
            ``fixed_offsets_hours[0]`` must be 0 and the list must have length
            ``cfg.time_length``.  A random anchor timestep is still drawn per
            ``__getitem__``.  Useful at inference time when you want to evaluate
            a model at a specific temporal structure.
        """
        if llc4320_dataset is None:
            raise ImportError(
                "llc4320_dataset not found.  Install cbottle (pip install -e .) "
                "so that cbottle.ocean_datasets.llc4320_dataset is importable."
            )

        # Resolved rather than read straight off cfg so a missing/unset path
        # raises a message naming the config field and env var to set, instead
        # of a bare FileNotFoundError from inside np.load.  data_dir first: it
        # is the more fundamental setting, so it is the more useful thing to be
        # told about when neither is configured.
        data_dir = resolve_data_dir(cfg.data_dir)
        patch_coords = np.load(resolve_patch_coords_path(cfg.patch_coords_path))[:-7, :]
        standards = dict(cfg.llc_standards) if cfg.llc_standards else None

        dtime_choices = (
            list(cfg.llc_dtime_choices) if cfg.llc_dtime_choices else [cfg.llc_dtime]
        )

        common_kwargs = dict(
            data_dir=data_dir,
            N_t=cfg.time_length,
            climatology_path=getattr(cfg, "climatology_path", "") or None,
            patch_coords=patch_coords,
            infields=list(cfg.infields),
            outfields=list(cfg.outfields),
            in_mask_list=list(cfg.in_mask_list),
            out_mask_list=list(cfg.out_mask_list),
            in_transform_list=list(cfg.in_transform_list),
            out_transform_list=list(cfg.out_transform_list),
            standards=standards,
            N=cfg.llc_n,
            L_x=cfg.llc_l_x,
            L_y=cfg.llc_l_y,
            squeeze=False,
            return_masks=True,
        )

        if fixed_offsets_hours is not None:
            base = llc4320_dataset(
                mid_timestep=cfg.time_range_start,
                dtime=1,
                randomize_time=False,
                **common_kwargs,
            )
            self._ds = _FixedOffsetLLCWrapper(
                base,
                offsets_hours=fixed_offsets_hours,
                time_range_start=cfg.time_range_start,
                time_range_end=cfg.time_range_end,
            )
            self._representative_ds = base
        elif cfg.random_time_sampling:
            time_sampling_mode = getattr(cfg, "time_sampling_mode", "uniform_stride")
            if time_sampling_mode == "nonuniform_offsets":
                min_off = int(getattr(cfg, "nonuniform_minimum_offset_hours", 0))
                max_span = float(getattr(cfg, "nonuniform_max_span_hours", 0.0))
                if min_off <= 0 or max_span <= 0:
                    raise ValueError(
                        "time_sampling_mode=nonuniform_offsets requires both "
                        "nonuniform_minimum_offset_hours and nonuniform_max_span_hours "
                        f"to be > 0, got min={min_off}, max_span={max_span}"
                    )
                # Anchor dtime=1 so the base dataset's safety guards pass; the
                # wrapper overwrites time_indices before each __getitem__ anyway.
                base = llc4320_dataset(
                    mid_timestep=cfg.time_range_start,
                    dtime=1,
                    randomize_time=False,
                    **common_kwargs,
                )
                self._ds = _NonUniformTimeLLCWrapper(
                    base,
                    minimum_offset_hours=min_off,
                    time_range_start=cfg.time_range_start,
                    time_range_end=cfg.time_range_end,
                    max_span_hours=max_span,
                )
                self._representative_ds = base
            else:
                max_dtime = max(dtime_choices)
                base = llc4320_dataset(
                    mid_timestep=max(
                        cfg.time_range_start,
                        max_dtime * (cfg.time_length // 2 + cfg.time_length % 2),
                    ),
                    dtime=max_dtime,
                    randomize_time=False,
                    **common_kwargs,
                )
                self._ds = _RandomTimeLLCWrapper(
                    base,
                    dtime_choices=dtime_choices,
                    dtime_weights=(
                        list(cfg.llc_dtime_weights) if cfg.llc_dtime_weights else None
                    ),
                    time_range_start=cfg.time_range_start,
                    time_range_end=cfg.time_range_end,
                )
                self._representative_ds = base
        elif cfg.use_concat_time:
            legacy_kwargs = dict(
                common_kwargs,
                dtime=cfg.llc_dtime,
                randomize_time=True,
                time_jitter_hours=cfg.llc_dtime,
            )
            time_range = range(
                cfg.time_range_start, cfg.time_range_end, cfg.time_range_step
            )
            sub_datasets = [
                llc4320_dataset(mid_timestep=mid_t, **legacy_kwargs)
                for mid_t in time_range
            ]
            self._ds = torch.utils.data.ConcatDataset(sub_datasets)
            self._representative_ds = sub_datasets[0]
        else:
            self._ds = llc4320_dataset(
                mid_timestep=cfg.mid_timestep,
                dtime=cfg.llc_dtime,
                randomize_time=True,
                time_jitter_hours=cfg.llc_dtime,
                **common_kwargs,
            )
            self._representative_ds = self._ds

        self.cfg = cfg

        n_in_fields = len(cfg.infields)
        self._cond_channels = 2 * n_in_fields

        time_sampling_mode = getattr(cfg, "time_sampling_mode", "uniform_stride")
        if time_sampling_mode == "nonuniform_offsets":
            _binfo_dtime = int(getattr(cfg, "nonuniform_minimum_offset_hours", cfg.llc_dtime))
        else:
            _binfo_dtime = cfg.llc_dtime
        self.batch_info = BatchInfo(
            channels=list(cfg.outfields),
            time_step=_binfo_dtime,
            time_unit=TimeUnit.HOUR,
        )

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> dict:
        c = self.cfg
        raw = self._ds[idx]
        time_coords = raw[-1]
        invar, outvar, inmask, outmask = raw[0], raw[1], raw[2], raw[3]

        # target: (T, C, H, W) → (C, T, H*W)
        T, C_out, Hh, Ww = outvar.shape
        target = outvar.permute(1, 0, 2, 3).reshape(C_out, T, Hh * Ww)

        # ── Calendar / time coordinates ───────────────────────────────────────
        second_of_day = time_coords["second_of_day"]  # (T,) UTC seconds within day
        day_of_year = time_coords["day_of_year"]       # (T,) day index
        central_lon = time_coords["central_lon"]

        # Local solar time = UTC seconds + lon * 86400 / 360 (mod 86400)
        local_second = (second_of_day + central_lon * 86400.0 / 360.0) % 86400.0

        # Per-frame time offset from frame 0 in hours.  Using total elapsed
        # seconds (day_of_year * 86400 + second_of_day) handles day-boundary
        # rollovers correctly for any dtime, including variable strides sampled
        # by _RandomTimeLLCWrapper.
        total_seconds = day_of_year.float() * 86400.0 + second_of_day.float()
        offsets_hours = (total_seconds - total_seconds[0]) / 3600.0  # (T,)

        # ── Condition channels ────────────────────────────────────────────────
        cond_parts = []
        all_masks_none = all(m.lower() == "none" for m in c.in_mask_list)
        if not all_masks_none:
            C_in = invar.shape[1]
            obs = invar.permute(1, 0, 2, 3).reshape(C_in, T, Hh * Ww)
            msk = inmask.permute(1, 0, 2, 3).reshape(C_in, T, Hh * Ww)
            cond_parts.extend([obs, msk])

        if c.temporal_offset_channels > 0:
            # Use actual per-sample offsets (not the fixed c.llc_dtime), so
            # the encoding is correct when _RandomTimeLLCWrapper varies dtime.
            time_enc = sinusoidal_time_encoding(offsets_hours, c.temporal_offset_channels)
            cond_parts.append(time_enc.unsqueeze(-1).expand(-1, T, Hh * Ww))

        sample: dict = {
            "target": target,
            "second_of_day": local_second,
            "day_of_year": day_of_year,
            # Continuous frame offsets used by TemporalAttention sinusoidal bias.
            "time_offsets_hours": offsets_hours,
        }

        if cond_parts:
            sample["condition"] = torch.cat(cond_parts, dim=0)

        total_label_dim = c.label_dim + c.span_label_channels
        if total_label_dim > 0:
            labels = torch.zeros(total_label_dim)
            if c.span_label_channels > 0:
                span_hours = float(offsets_hours.max() - offsets_hours.min())
                labels[c.label_dim:] = span_label_encoding(
                    span_hours, c.span_label_channels, c.span_label_max_hours
                )
            sample["class_labels"] = labels

        return sample


@register_dataset("llc4320")
def _build_llc4320(cfg, split: str = "train") -> torch.utils.data.Dataset:
    """Built-in: the llc4320 tiled-zarr dataset (needs ``data_dir``)."""
    return LLC4320Adapter(cfg)


@register_dataset("dummy")
def _build_dummy(cfg, split: str = "train") -> torch.utils.data.Dataset:
    """Built-in: random tensors matching the sample format. Needs no data."""
    return OceanDataset(cfg=cfg, num_samples=2000, split=split)


# ``build_dataset`` lives in ``ocean_diffusion.registry`` and dispatches on
# ``cfg.dataset``; it is re-exported here so existing
# ``from ocean_diffusion.datasets import build_dataset`` imports keep working.
__all__ = [
    "OceanDataset",
    "LLC4320Adapter",
    "build_dataset",
]
