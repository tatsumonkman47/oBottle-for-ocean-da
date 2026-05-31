# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loading for ocean-examples EDM models.

Reuses ``ocean_diffusion.build_model`` so inference matches training
architecture exactly — do not re-derive the SongUNet kwargs here.
"""

from __future__ import annotations

import os
import sys

import torch
from omegaconf import DictConfig, OmegaConf


def _ensure_ocean_diffusion_on_path() -> None:
    """Ensure ``ocean_diffusion`` is importable.

    ``ocean_diffusion`` is installed alongside ``ocean_inference`` by
    ``pip install -e .``.  As a fallback for running from a source checkout
    without installing, prepend the repo's ``src/`` (the parent of this
    package directory) so ``from ocean_diffusion import ...`` resolves.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    repo_src = os.path.abspath(os.path.join(here, ".."))
    if repo_src not in sys.path and os.path.isdir(
        os.path.join(repo_src, "ocean_diffusion")
    ):
        sys.path.insert(0, repo_src)


def load_checkpoint(
    path: str,
    device: torch.device | str = "cuda",
) -> tuple[torch.nn.Module, DictConfig]:
    """Load an ocean-examples checkpoint into an EMA-weighted, frozen EDMPrecond.

    Args:
        path: Path to ``checkpoint_*.pt`` (dict with ``config`` and
            ``ema_state_dict``).
        device: Device to load the network onto.

    Returns:
        (net, cfg) where ``net`` is the EMA-weighted ``EDMPrecond`` in eval
        mode with grads disabled on its parameters, and ``cfg`` is the
        training-time OmegaConf config recovered from the checkpoint.
    """
    _ensure_ocean_diffusion_on_path()
    # Imported lazily so load_checkpoint's module-level import stays cheap
    # and does not fail at collection time if ocean_diffusion isn't wired up.
    from ocean_diffusion import build_model  # type: ignore[import-not-found]

    device = torch.device(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)

    saved_cfg = ckpt.get("config")
    if saved_cfg is None:
        raise ValueError(
            f"Checkpoint {path!r} is missing a 'config' key; cannot rebuild model."
        )
    cfg: DictConfig = OmegaConf.create(saved_cfg)

    net = build_model(cfg, device)
    net.load_state_dict(ckpt["ema_state_dict"])
    net.eval()
    net.requires_grad_(False)
    # MMPS needs clean fp32 gradients through EDMPrecond.
    net.use_fp16 = False

    return net, cfg
