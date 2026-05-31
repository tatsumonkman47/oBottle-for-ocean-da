# SPDX-License-Identifier: Apache-2.0
"""Top-level ensemble loop.

Mirrors ``swot_sda.inference.run_inference`` so downstream plotting /
metrics code consuming the ``xr.Dataset`` schema ports over. The extra
``channel`` axis vs. the SSH-only schema reflects that the ocean model is
joint (SSH + SST).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import xarray as xr
from azula.noise import VESchedule
from torch import Tensor

from ocean_inference.denoiser import EDMPrecondDenoiser
from ocean_inference.observations import ObservationSpec
from ocean_inference.samplers import build_sampler


def run_inference(
    net: torch.nn.Module,
    obs_spec: ObservationSpec,
    *,
    condition: Optional[Tensor] = None,
    class_labels: Optional[Tensor] = None,
    second_of_day: Optional[Tensor] = None,
    day_of_year: Optional[Tensor] = None,
    time_offsets: Optional[Tensor] = None,
    sigma_min: float = 0.0002,
    sigma_max: float = 200.0,
    method: str = "mmps",
    n_members: int = 16,
    n_batch: int = 2,
    steps: int = 256,
    eta: float = 0.0,
    start: float = 1.0,
    stop: float = 0.0,
    mmps_solver: str = "gmres",
    mmps_iterations: int = 1,
    channel_names: Optional[Sequence[str]] = None,
    time_slice: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> xr.Dataset:
    """Run posterior sampling and package the result as an ``xr.Dataset``.

    Args:
        net: EMA-weighted EDMPrecond network (from ``load_checkpoint``).
        obs_spec: Observation bundle from :func:`build_osse_observation`.
        condition, class_labels, second_of_day, day_of_year, time_offsets:
            Per-tile conditioning tensors. Pass everything that was set in
            the training pipeline — typically taken directly from
            ``LLC4320Adapter[idx]`` with ``target`` stripped out.
        sigma_min, sigma_max: VE noise schedule bounds — must match the
            checkpoint's training range (``cfg.sigma_min``, ``cfg.sigma_max``).
        method: Guidance method (``"mmps"`` for v1).
        n_members, n_batch: Total posterior members and members per GPU
            batch. Tune ``n_batch`` against available memory.
        steps, eta, start, stop: Sampler hyperparameters (see
            :func:`build_sampler`).
        mmps_solver, mmps_iterations: MMPS inner-linear-solver settings.
        channel_names: Human-readable channel labels for the ``channel``
            coordinate (e.g. ``["SSH", "SST"]``). Defaults to ``["ch0", ..]``.
        time_slice: Optional global timestep indices, length T. When set,
            attached as an auxiliary ``time_i`` coord — used by the vendored
            SST seasonal denormalizer.
        seed: Optional PRNG seed for the initial-noise draw (torch-global).
        verbose: Print a summary before sampling starts.

    Returns:
        ``xr.Dataset`` with ``x_sample_members``, ``x_true``, ``x_masked``,
        ``mask_in``, ``x_noise`` on coords ``(sample, channel, time, x, y)``.
    """
    if n_batch <= 0 or n_members <= 0:
        raise ValueError(f"n_members and n_batch must be positive; got {n_members}, {n_batch}")

    device = next(net.parameters()).device
    dtype = torch.float32

    truth = obs_spec.truth
    mask = obs_spec.mask
    C, T, HW = truth.shape
    H, W = obs_spec.H, obs_spec.W
    assert HW == H * W, f"obs_spec truth layout {truth.shape} inconsistent with H*W={H*W}"

    # Build the schedule + bridge once; re-used for every batch of members.
    schedule = VESchedule(sigma_min=sigma_min, sigma_max=sigma_max)
    denoiser = EDMPrecondDenoiser(
        net,
        schedule,
        condition=condition,
        class_labels=class_labels,
        second_of_day=second_of_day,
        day_of_year=day_of_year,
        time_offsets=time_offsets,
    ).to(device)

    # Reconstruct A from the frozen mask on the obs_spec. Kept local so the
    # sampler closure can't accidentally capture a stale mask.
    mask_flat = mask.to(device)

    def A(x: Tensor) -> Tensor:
        return x[..., mask_flat]

    # Move obs tensors to device for MMPS. The factory is cheap but we
    # rebuild it per-batch so MMPS state doesn't leak across batches.
    obs_on_device = ObservationSpec(
        y=obs_spec.y.to(device),
        mask=mask_flat,
        cov_y=obs_spec.cov_y.to(device),
        truth=obs_spec.truth.to(device),
        noise=obs_spec.noise.to(device),
        H=H,
        W=W,
    )

    if verbose:
        print("─" * 60)
        print(f"run_inference: method={method}, n_members={n_members}, n_batch={n_batch}")
        print(f"  C={C}, T={T}, H={H}, W={W} | N_obs={int(mask_flat.sum())}")
        print(f"  sigma range: [{sigma_min}, {sigma_max}] | steps={steps}, eta={eta}")
        if method == "mmps":
            print(f"  mmps: solver={mmps_solver}, iterations={mmps_iterations}")
        print("─" * 60)

    if seed is not None:
        torch.manual_seed(int(seed))

    sigma_data = float(getattr(net, "sigma_data", 1.0))

    collected: list[Tensor] = []
    remaining = n_members
    while remaining > 0:
        B = min(n_batch, remaining)
        sampler = build_sampler(
            method=method,
            denoiser=denoiser,
            obs=obs_on_device,
            A=A,
            steps=steps,
            eta=eta,
            start=start,
            stop=stop,
            silent=not verbose,
            mmps_solver=mmps_solver,
            mmps_iterations=mmps_iterations,
        )
        # VE init: x_T ~ N(0, σ_max² + sigma_data²). Passing var=sigma_data**2
        # gives the sampler's Gaussian-marginal initialization.
        x_T = sampler.init(
            shape=(B, C, T, H * W),
            mean=0.0,
            var=sigma_data**2,
            dtype=dtype,
            device=device,
        )
        x_0 = sampler(x_T)
        collected.append(x_0.detach().cpu())
        remaining -= B

    samples = torch.cat(collected, dim=0)  # (n_members, C, T, H*W)
    samples = samples.reshape(n_members, C, T, H, W)

    truth_hw = obs_on_device.truth.reshape(C, T, H, W).cpu()
    mask_hw = mask_flat.reshape(C, T, H, W).cpu()
    noise_hw = obs_on_device.noise.reshape(C, T, H, W).cpu()
    # x_masked: truth + noise, zeroed outside the mask. Matches swot_sda.
    x_masked = (truth_hw + noise_hw) * mask_hw.to(truth_hw.dtype)

    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(C)]
    if len(channel_names) != C:
        raise ValueError(
            f"channel_names length {len(channel_names)} != C={C}"
        )

    coords = {
        "sample": np.arange(n_members),
        "channel": list(channel_names),
        "time": np.arange(T),
        "x": np.arange(H),
        "y": np.arange(W),
    }
    ds = xr.Dataset(
        {
            "x_sample_members": (["sample", "channel", "time", "x", "y"], samples.numpy()),
            "x_true":           (["channel", "time", "x", "y"], truth_hw.numpy()),
            "x_masked":         (["channel", "time", "x", "y"], x_masked.numpy()),
            "mask_in":          (["channel", "time", "x", "y"], mask_hw.numpy()),
            "x_noise":          (["channel", "time", "x", "y"], noise_hw.numpy()),
        },
        coords=coords,
    )

    if time_slice is not None and len(time_slice) == T:
        ds = ds.assign_coords(time_i=("time", np.asarray(time_slice)))

    return ds
