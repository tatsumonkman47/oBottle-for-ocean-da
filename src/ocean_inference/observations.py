# SPDX-License-Identifier: Apache-2.0
"""OSSE observation builder.

For v1 inference the observation operator ``A`` is a boolean-mask selector
on the network's native ``(C, T, H*W)`` layout, so we flatten the spatial
dimensions before building the operator and keep the mask in that layout
throughout. The ``(H, W)`` view only matters for plotting and final
``xr.Dataset`` packaging.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class ObservationSpec:
    """Bundle of everything downstream inference needs about an OSSE draw.

    Attributes:
        y: Observed values pulled through the operator, shape ``(N_obs,)``.
        mask: Boolean mask in flat layout, shape ``(C, T, H*W)``. ``True``
            where an observation is available.
        cov_y: Diagonal of the observation noise covariance, shape
            ``(N_obs,)``. In normalized units (matches network inputs).
        truth: The held-out ground-truth tile in flat layout, shape
            ``(C, T, H*W)``. Kept for downstream xr.Dataset packaging.
        noise: Synthetic noise that was added to the truth before masking,
            shape ``(C, T, H*W)``. Zero outside the mask.
        H: Spatial height. Kept so downstream code can unflatten.
        W: Spatial width.
    """

    y: Tensor
    mask: Tensor
    cov_y: Tensor
    truth: Tensor
    noise: Tensor
    H: int
    W: int


def _as_tensor(x, dtype=None, device=None) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype, device=device) if (dtype or device) else x
    return torch.as_tensor(x, dtype=dtype, device=device)


def _resolve_sigma_y(sigma_y, C: int, device, dtype) -> Tensor:
    """Broadcast ``sigma_y`` to shape ``(C,)`` in normalized units."""
    sy = _as_tensor(sigma_y, dtype=dtype, device=device)
    if sy.ndim == 0:
        sy = sy.expand(C)
    if sy.shape != (C,):
        raise ValueError(
            f"sigma_y must be a scalar or length-{C} vector; got shape {tuple(sy.shape)}"
        )
    return sy


def build_osse_observation(
    truth: Tensor,
    mask: Tensor,
    sigma_y,
    seed: Optional[int] = None,
) -> tuple[ObservationSpec, Callable[[Tensor], Tensor]]:
    """Construct an OSSE observation from a held-out truth tile.

    Args:
        truth: Ground-truth tile in normalized units, shape ``(C, T, H, W)``.
        mask: Boolean observation mask, shape ``(C, T, H, W)``. Supports
            per-channel masks (e.g. a SWOT swath for SSH and a cloud mask
            for SST); the operator treats them independently.
        sigma_y: Observation noise standard deviation per channel, in
            normalized units. Either a scalar (broadcast to all channels)
            or a length-``C`` vector.
        seed: Optional PRNG seed for the synthetic noise draw.

    Returns:
        ``(spec, A)`` where ``spec`` is an :class:`ObservationSpec` and
        ``A`` is the forward operator ``A(x)`` that boolean-masks along the
        last 3 dims of ``x``. Accepts ``(C, T, H*W)`` or batched
        ``(B, C, T, H*W)``; the latter returns ``(B, N_obs)``.
    """
    if truth.ndim != 4 or mask.ndim != 4:
        raise ValueError(
            f"truth and mask must be (C, T, H, W); got {truth.shape} and {mask.shape}"
        )
    if truth.shape != mask.shape:
        raise ValueError(
            f"truth {truth.shape} and mask {mask.shape} must have identical shapes"
        )

    C, T, H, W = truth.shape
    device = truth.device
    dtype = truth.dtype

    truth_flat = truth.reshape(C, T, H * W)
    mask_flat = mask.reshape(C, T, H * W).to(torch.bool)

    sy = _resolve_sigma_y(sigma_y, C, device=device, dtype=dtype)

    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise_cpu = torch.randn(truth_flat.shape, generator=gen, dtype=dtype)
        noise_full = noise_cpu.to(device) * sy[:, None, None]
    else:
        noise_full = torch.randn(truth_flat.shape, dtype=dtype, device=device) * sy[:, None, None]

    # Zero the noise outside the mask so ``x_masked`` and ``x_noise`` in the
    # xr.Dataset schema remain comparable across runs (they aren't used by
    # the sampler itself — it consumes ``y`` and ``mask`` directly).
    noise_full = noise_full * mask_flat.to(dtype)

    obs_full = truth_flat + noise_full
    y = obs_full[mask_flat]

    sy_full = sy[:, None, None].expand_as(truth_flat)
    cov_y = (sy_full[mask_flat]) ** 2

    def A(x: Tensor) -> Tensor:
        """Boolean-mask selector. Broadcasts along leading batch dim."""
        return x[..., mask_flat]

    spec = ObservationSpec(
        y=y,
        mask=mask_flat,
        cov_y=cov_y,
        truth=truth_flat,
        noise=noise_full,
        H=H,
        W=W,
    )
    return spec, A


def build_random_mask(
    C: int,
    T: int,
    H: int,
    W: int,
    coverage: float,
    *,
    seed: Optional[int] = None,
    device=None,
) -> Tensor:
    """Simple Bernoulli mask with the given observation coverage.

    Useful for smoke tests and sanity checks. For realistic OSSE runs build
    the SWOT swath / cloud mask in the script layer.
    """
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1]; got {coverage}")
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    u = torch.rand((C, T, H, W), generator=gen)
    mask = u < coverage
    if device is not None:
        mask = mask.to(device)
    return mask
