# SPDX-License-Identifier: Apache-2.0
"""Score-based data assimilation on ocean-examples checkpoints via azula.

Public surface:
    load_checkpoint      — torch.load → EDMPrecond + OmegaConf cfg
    EDMPrecondDenoiser   — azula.Denoiser bridge wrapping EDMPrecond
    ObservationSpec      — OSSE observation bundle (y, mask, cov, truth, noise)
    build_osse_observation
    build_sampler        — MMPS/DDIM (other methods deferred to v2)
    run_inference        — ensemble loop → xr.Dataset
"""

from ocean_inference.checkpoint import load_checkpoint
from ocean_inference.denoiser import EDMPrecondDenoiser
from ocean_inference.observations import ObservationSpec, build_osse_observation
from ocean_inference.samplers import build_sampler
from ocean_inference.inference import run_inference

__all__ = [
    "load_checkpoint",
    "EDMPrecondDenoiser",
    "ObservationSpec",
    "build_osse_observation",
    "build_sampler",
    "run_inference",
]
