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
by :class:`SeasonalSSTNormalizer` here. Both sides now resolve the climatology
through :func:`cbottle.ocean_datasets.paths.resolve_climatology_path`, so they
cannot silently diverge on which file they read. If you change the normalizer
maths on either side, change it on both before shipping any science result.
"""

from __future__ import annotations

from typing import Optional

from cbottle.ocean_datasets.paths import resolve_climatology_path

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

# ``resolve_climatology_path`` is re-exported from
# ``cbottle.ocean_datasets.paths`` — the same resolver the training loader uses,
# so inference reads the climatology the checkpoint was trained against. It
# defaults to the copy packaged with ``cbottle``; override with the
# ``climatology_path`` argument or the ``OBOTTLE_CLIMATOLOGY`` env var.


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
