# SPDX-License-Identifier: Apache-2.0
"""Bridge from ``EDMPrecond(SongUNet)`` to ``azula.denoise.Denoiser``.

Wrapping the trained network as an azula ``Denoiser`` is all that's needed
to unlock the whole azula toolbox (MMPS, DPS, RePaint, DDIM/Heun/Euler
samplers, ...). The bridge freezes the per-tile conditioning once at
construction and broadcasts it to the current batch inside ``forward``.
"""

from __future__ import annotations

from typing import Optional

import torch
from azula.denoise import Denoiser, DiracPosterior
from azula.noise import Schedule
from torch import Tensor


class EDMPrecondDenoiser(Denoiser):
    """Wrap an ``EDMPrecond`` network as an azula ``Denoiser``.

    The trained ocean model is ``EDMPrecond(SongUNet)`` and its forward is
    differentiable end-to-end through ``c_skip * x + c_out * model(...)``, so
    guidance modules like ``MMPSDenoiser`` that differentiate ``x_hat`` wrt
    ``x_t`` drop in unchanged.

    Args:
        net: An ``EDMPrecond`` network returned by
            :func:`ocean_inference.checkpoint.load_checkpoint`. Must have
            ``use_fp16 == False`` for clean MMPS gradients.
        schedule: Noise schedule used by downstream samplers. Must match the
            training noise range; for ocean-examples this is
            ``VESchedule(sigma_min=0.0002, sigma_max=200.0)``.
        condition: Per-tile spatial conditioning, shape ``(C_cond, T, H*W)``,
            or ``None`` if the trained model has no spatial conditioning.
        class_labels: Per-tile label vector, shape ``(label_dim,)``, or
            ``None``. ``EDMPrecond`` substitutes zeros when ``label_dim > 0``
            and ``None`` is passed, which is the normal path for
            ``label_dim == 0`` checkpoints.
        second_of_day: ``(T,)`` local-solar seconds, or ``None``.
        day_of_year: ``(T,)`` day-of-year index, or ``None``.
        time_offsets: ``(T,)`` offset-from-frame-0 in hours, or ``None``.

    Notes:
        The caller is responsible for placing every conditioning tensor on
        the network's device before constructing the bridge — ``.to(device)``
        on the denoiser does not move plain-attribute tensors.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        schedule: Schedule,
        *,
        condition: Optional[Tensor] = None,
        class_labels: Optional[Tensor] = None,
        second_of_day: Optional[Tensor] = None,
        day_of_year: Optional[Tensor] = None,
        time_offsets: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.net = net
        # Schedule is a plain object (not nn.Module); mirror GaussianDenoiser.
        self.schedule = schedule
        self._condition = condition
        self._class_labels = class_labels
        self._second_of_day = second_of_day
        self._day_of_year = day_of_year
        self._time_offsets = time_offsets

    def _broadcast_cond(self, B: int) -> dict:
        """Expand each conditioning tensor along a leading batch dim of size ``B``."""

        def _bcast(x: Optional[Tensor]) -> Optional[Tensor]:
            if x is None:
                return None
            return x.unsqueeze(0).expand(B, *x.shape)

        return dict(
            condition=_bcast(self._condition),
            class_labels=_bcast(self._class_labels),
            second_of_day=_bcast(self._second_of_day),
            day_of_year=_bcast(self._day_of_year),
            time_offsets=_bcast(self._time_offsets),
        )

    def forward(self, x_t: Tensor, t: Tensor, **kwargs) -> DiracPosterior:
        _, sigma_t = self.schedule(t)
        B = x_t.shape[0]
        # EDMPrecond.forward reshapes sigma to (-1, 1, 1, 1). Pass a 1-D (B,)
        # tensor so the broadcast is explicit at the call site.
        sigma = sigma_t.reshape(-1).expand(B).to(x_t.device).to(x_t.dtype)
        cond = self._broadcast_cond(B)
        # Drop None-valued kwargs so EDMPrecond / SongUNet see the same
        # signature shape as at training time.
        cond = {k: v for k, v in cond.items() if v is not None}
        out = self.net(x_t, sigma, force_fp32=True, **cond)
        return DiracPosterior(mean=out.out)
