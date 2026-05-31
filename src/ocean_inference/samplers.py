# SPDX-License-Identifier: Apache-2.0
"""Guided-sampler factory.

v1 only wires MMPS → DDIM; other methods (rozet/VPSDE, DPS, RePaint) are
left as stubs that raise ``NotImplementedError``. When we want to add a
cross-check against the Rozet path, swap in ``_vendor.reference_sda`` and
wire it through this factory rather than forking a parallel script.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from azula.guidance.mmps import MMPSDenoiser
from azula.sample import DDIMSampler, Sampler

from ocean_inference.denoiser import EDMPrecondDenoiser
from ocean_inference.observations import ObservationSpec


def build_sampler(
    method: str,
    denoiser: EDMPrecondDenoiser,
    obs: ObservationSpec,
    A: Callable,
    *,
    steps: int = 256,
    eta: float = 0.0,
    start: float = 1.0,
    stop: float = 0.0,
    silent: bool = False,
    mmps_solver: str = "gmres",
    mmps_iterations: int = 1,
    **_: Any,
) -> Sampler:
    """Wrap ``denoiser`` in a guidance module and return a configured sampler.

    Args:
        method: Guidance method. Only ``"mmps"`` is supported in v1.
        denoiser: The unconditional denoiser bridge.
        obs: Observation bundle from :func:`build_osse_observation`.
        A: The forward operator closed over the mask in ``obs``.
        steps: Sampler discretization steps.
        eta: DDIM stochasticity (0 → deterministic DDIM = Euler).
        start, stop: Integration bounds in the schedule's ``t ∈ [0, 1]``.
            Defaults match the full VE sweep ``σ_max → σ_min``; lower
            ``start`` slightly (e.g. 0.95) if the high-σ tail produces
            artifacts — see the schedule-risk note in OCEAN_INFERENCE_PLAN.md.
        silent: Suppress the tqdm progress bar.
        mmps_solver: ``"cg"`` or ``"gmres"``. MMPS solves a small linear
            system per step; gmres is the azula default.
        mmps_iterations: Number of solver iterations per step. ``1`` matches
            the MMPS paper's defaults and is the cheapest starting point.

    Returns:
        A configured :class:`azula.sample.Sampler` instance. Call it with an
        initial noisy tensor to run the reverse process.
    """
    if method == "mmps":
        guided = MMPSDenoiser(
            denoiser,
            y=obs.y,
            A=A,
            cov_y=obs.cov_y,
            solver=mmps_solver,
            iterations=mmps_iterations,
        )
        return DDIMSampler(
            guided,
            eta=eta,
            start=start,
            stop=stop,
            steps=steps,
            silent=silent,
        )

    if method in {"rozet", "dps", "repaint"}:
        raise NotImplementedError(
            f"method={method!r} is deferred to v2. For v1, use method='mmps'. "
            "See OCEAN_INFERENCE_PLAN.md for the wiring sketch."
        )

    raise ValueError(
        f"Unknown method={method!r}; expected one of "
        "{'mmps', 'rozet', 'dps', 'repaint'}."
    )
