# SPDX-License-Identifier: Apache-2.0
"""Ocean-field normalizers aligned with training-time conventions.

Inference samples are already normalized when they arrive via
``LLC4320Adapter``, so the primary use of this module is **denormalizing**
posterior draws when building the output ``xr.Dataset``. It also exposes
the normalizers for callers that need to normalize external truth tiles
(not produced by ``LLC4320Adapter``).

Parity with training is critical: the training-time
``std_seasonal_mean_sst_norm`` (see ``cbottle.ocean_datasets.claude_data_loaders``)
uses exactly the climatology / std / extra_mean_tuning combination exposed
by :class:`SeasonalSSTNormalizer` here. ``tests/test_normalizers_parity.py``
checks this holds on a synthetic tile — if it ever drifts, fix it before
shipping any science result that uses this module.
"""

from __future__ import annotations

import os
from typing import Optional

from ocean_inference._vendor.transforms import (
    SSHNormalizer,
    SeasonalSSTNormalizer,
)

__all__ = [
    "SSHNormalizer",
    "SeasonalSSTNormalizer",
    "resolve_climatology_path",
    "make_ocean_normalizers",
]


_CANDIDATE_CLIMATOLOGY_PATHS = (
    "/home/tm3076/projects/NYU_SWOT_project/Inpainting_Pytorch_gen/SWOT-inpainting-DL/data/SST_NP_daily_climatology.nc",
    "/home.ufs/tm3076/swot_SUM03/SWOT_project/SWOT-inpainting-DL/data/SST_NP_daily_climatology.nc",
    "/scratch/tm3076/project/SWOT-inpainting-DL/data/SST_NP_daily_climatology.nc",
)


def resolve_climatology_path(path: Optional[str] = None) -> str:
    """Return the first existing SST daily climatology path.

    Matches the set of candidate paths in
    ``cbottle.ocean_datasets.claude_data_loaders.llc4320_dataset.__init__``
    so inference uses the same climatology the checkpoint was trained on.
    """
    if path is not None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Climatology path does not exist: {path!r}")
        return path
    for candidate in _CANDIDATE_CLIMATOLOGY_PATHS:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not auto-detect the SST daily climatology. Pass "
        "``climatology_path`` explicitly."
    )


def make_ocean_normalizers(
    standards: dict,
    climatology_path: Optional[str] = None,
) -> dict:
    """Build the SSH and SST normalizers from a training-time standards dict.

    Args:
        standards: Mirrors ``cfg.llc_standards`` from the training config —
            expects keys ``std_ssh``, ``mean_ssh``, ``std_sst``,
            ``extra_mean_tuning``.
        climatology_path: Optional override for the SST daily climatology;
            auto-detected when ``None``.

    Returns:
        Dict with keys ``"ssh"`` and ``"sst"``. The SSH normalizer is a
        plain scalar standardizer; the SST normalizer removes the daily
        climatology before standardizing (seasonal standardization).
    """
    ssh = SSHNormalizer(
        std=float(standards["std_ssh"]),
        mean=float(standards.get("mean_ssh", 0.0)),
    )
    sst = SeasonalSSTNormalizer(
        climatology_path=resolve_climatology_path(climatology_path),
        std=float(standards["std_sst"]),
        extra_mean_tuning=float(standards.get("extra_mean_tuning", 0.0)),
    )
    return {"ssh": ssh, "sst": sst}
