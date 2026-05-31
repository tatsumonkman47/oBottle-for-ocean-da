# SPDX-License-Identifier: Apache-2.0
"""Resample 1D nadir-altimetry SLA observations onto a local 4-km AEQD tile.

Copernicus per-mission "consolidated" SLA NetCDFs are 1D along-track records:
``time`` is the single dim, with ``latitude(time)``, ``longitude(time)``,
``sla_filtered(time)``, plus ``track(time)`` and ``cycle(time)`` integers
that together identify a satellite pass.

This module is the nadir analogue of :mod:`ocean_inference.swot_resampling`,
mirroring its per-pass / stacked-along-time output convention. The heavy
lifting (AEQD area construction, kd-tree resample, output coord wrapping) is
delegated to :func:`ocean_inference.resampling.resample_to_local_grid` via
its 1D-scattered-points input mode.

Workflow per mission file:

1. Apply the optional time-window via ``ds.sel(time=slice(...))`` — uses
   the time index, so it's O(log n) instead of an O(n) boolean mask. The
   bottleneck for nadir is the next step, not this one.
2. Crop spatially with a 1D bool mask + ``isel`` (vs ``.where(drop=True)``,
   which materializes a NaN-padded copy of every data var at the full
   input size — the original `nadir_ssh_patchify` repo's CLAUDE.md notes
   this caused 32 GB OOMs).
3. Group the cropped subset by ``(track, cycle)`` to enumerate the passes
   that touch the tile. Per-pass scalar time = mean of along-track time
   over the pass.
4. For each pass: rename ``time → points`` (so ``resample_to_local_grid``
   doesn't mistake the points dim for a leading time-iteration dim), drop
   the now-stale ``points`` index coord, and resample the 1D SLA values
   onto the AEQD grid with ``mask_invalid_source=True`` (nadir SLA carries
   NaNs where QC flagged the point and one swath def per pass; cross-pass
   kd-tree caching wouldn't help anyway since each pass has different
   geometry).

Origin: trimmed-down adaptation of
``NYU_SWOT_project/Tatsu_Project/nadir_ssh_patchify/`` (which itself was
extracted from ``download_copernicus_SSH_scripts/``). The original used
``interp_utils.grid_everything`` (ENU + ``binned_statistic_2d``); this
version uses pyresample's AEQD + kd-tree path so the output is
byte-for-byte aligned with :func:`resample_to_local_grid` /
:func:`resample_swot_cycle_to_local_grid` output for llc4320 SST/SSH and
SWOT at the same ``(center_lat, center_lon)``.
"""

from __future__ import annotations

import os
from glob import glob

import numpy as np
import xarray as xr

from .resampling import resample_to_local_grid


def _outer_bbox_deg(
    center_lat: float, center_lon: float, n_pixels: int, resolution_m: float,
    bbox_margin_deg: float,
) -> tuple[float, float, float, float]:
    """Lat/lon bbox in the source's [-180, 180] convention; matches the
    analytic bbox in ``resample_to_local_grid`` so the wrapper-side crop
    and the inner crop agree on point membership.

    Returned as (lat_min, lat_max, lon_min, lon_max). ``center_lon`` is
    interpreted in the same way ``resample_to_local_grid`` does (input is
    in [-180, 180] form here; the caller normalizes to data convention
    when comparing against the source longitudes).
    """
    L_m = n_pixels * resolution_m
    cos_lat = max(np.cos(np.deg2rad(center_lat)), 1e-3)
    dlat = L_m / 111_320.0 / 2.0 + bbox_margin_deg
    dlon = L_m / (111_320.0 * cos_lat) / 2.0 + bbox_margin_deg
    return (
        center_lat - dlat, center_lat + dlat,
        center_lon - dlon, center_lon + dlon,
    )


def resample_nadir_passes_to_local_grid(
    data_path: str | list[str],
    center_lat: float,
    center_lon: float,
    n_pixels: int = 256,
    resolution_m: float = 4000.0,
    varname: str = "sla_filtered",
    time_start=None,
    time_end=None,
    radius_of_influence_m: float = 8000.0,
    sigma_m: float = 4000.0,
    neighbours: int = 4,
    bbox_margin_deg: float = 2.0,
) -> xr.Dataset:
    """Resample every nadir pass that crosses the AEQD tile in a time window.

    Parameters
    ----------
    data_path
        Either a directory containing per-mission consolidated ``.nc``
        files (each with 1D ``time``, ``latitude``, ``longitude``,
        ``sla_filtered``, ``track``, ``cycle``, scalar ``platform``), or
        an explicit list of such file paths. Files lacking a ``time`` dim
        are skipped.
    center_lat, center_lon
        Tile centre, degrees. ``center_lon`` may be in either
        ``[-180, 180]`` or ``[0, 360]`` form; longitudes are normalized
        to match the data convention internally.
    n_pixels, resolution_m
        Target AEQD tile size. Defaults give a 256×256 4-km tile that
        matches the llc4320 training tiles.
    varname
        Nadir variable to grid. Default ``"sla_filtered"`` — the
        QC-cleaned along-track SLA in the consolidated files.
    time_start, time_end
        Optional ISO strings or ``datetime``-like; restricts each
        mission to ``ds.sel(time=slice(time_start, time_end))`` before
        any other work. Either or both may be ``None`` (full record).
    radius_of_influence_m, sigma_m, neighbours
        Forwarded to ``resample_to_local_grid``. Defaults are tuned for
        nadir's ~7 km along-track spacing onto a 4 km target — wider
        kernel than llc4320 4-km (the llc4320 default is 8000 / 2500 / 8)
        and far wider than SWOT's ~2-km native (3000 / 1500 / 32). The
        target pixels off the satellite track stay NaN, since the
        ~7-km-spaced track only covers a thin strip per pass.
    bbox_margin_deg
        Extra padding (deg) added to the analytic bbox used for the
        wrapper-side crop. Same default as ``resample_to_local_grid``;
        keeps the two crops in agreement so no bbox-edge points are
        missed by the inner resampler's bbox check.

    Returns
    -------
    xr.Dataset
        One data variable ``varname`` of dims ``("time", "y", "x")``,
        sorted ascending by per-pass time. Coords: ``y``/``x`` in metres
        (East/North relative to centre), 2D ``latitude``/``longitude``
        from the AEQD area, and per-pass ``track`` / ``cycle`` /
        ``platform`` / ``coverage_frac`` along ``time``.

    Raises
    ------
    ValueError
        If no input files contain any in-bbox / in-window points, or if
        every candidate pass produces an empty tile after resampling.
    """
    if isinstance(data_path, str):
        if os.path.isdir(data_path):
            nc_files = sorted(glob(os.path.join(data_path, "*.nc")))
        else:
            nc_files = [data_path]
    else:
        nc_files = list(data_path)
    if not nc_files:
        raise ValueError(f"No input .nc files found at {data_path!r}.")

    lat_min, lat_max, lon_min_180, lon_max_180 = _outer_bbox_deg(
        center_lat, center_lon, n_pixels, resolution_m, bbox_margin_deg,
    )

    per_pass: list[dict] = []
    for nc_path in nc_files:
        ds = xr.open_dataset(nc_path)
        try:
            if "time" not in ds.dims:
                continue

            if time_start is not None or time_end is not None:
                ds = ds.sel(time=slice(time_start, time_end))
            if ds.sizes["time"] == 0:
                continue

            # Spatial 1D mask + isel. Detect lon convention per file (the
            # consolidated files appear to use [-180, 180] in practice but
            # nothing forces it; check defensively).
            lon = np.asarray(ds["longitude"].values)
            lat = np.asarray(ds["latitude"].values)
            if lon.size == 0:
                continue
            data_uses_0_360 = float(lon.max()) > 180.0
            if data_uses_0_360:
                lon_min = lon_min_180 % 360.0
                lon_max = lon_max_180 % 360.0
            else:
                lon_min = ((lon_min_180 + 180.0) % 360.0) - 180.0
                lon_max = ((lon_max_180 + 180.0) % 360.0) - 180.0

            mask = (
                (lat >= lat_min) & (lat <= lat_max)
                & (lon >= lon_min) & (lon <= lon_max)
            )
            if not mask.any():
                continue
            ds_sub = ds.isel(time=np.flatnonzero(mask))

            # Group by (track, cycle) to enumerate per-pass slices in the
            # tile. (track, cycle) uniquely identifies a pass; for nadir
            # over a ~1000 km tile each pass is a few seconds long, so the
            # number of unique pairs in a multi-year file is small.
            tracks = np.asarray(ds_sub["track"].values)
            cycles = np.asarray(ds_sub["cycle"].values)
            keys = np.stack([tracks, cycles], axis=1)
            unique_keys = np.unique(keys, axis=0)

            platform_val = (
                ds["platform"].values.item()
                if "platform" in ds.coords or "platform" in ds.data_vars
                else os.path.basename(nc_path).split("_")[0]
            )

            for track_id, cycle_id in unique_keys:
                pass_mask = (tracks == track_id) & (cycles == cycle_id)
                ds_pass = ds_sub.isel(time=np.flatnonzero(pass_mask))

                t_i8 = ds_pass["time"].values.astype("datetime64[ns]").view("i8")
                tile_time = np.int64(t_i8.mean()).astype("datetime64[ns]")

                # Rename time → points so resample_to_local_grid sees a
                # plain "scattered points" 1D field, not a leading time
                # axis. Drop the (now-renamed) index coord; otherwise
                # xarray would carry a length-N coord into the (y, x)
                # output, which is invalid.
                field = (
                    ds_pass[varname]
                    .rename({"time": "points"})
                    .drop_vars(["points"], errors="ignore")
                )

                try:
                    tile = resample_to_local_grid(
                        field,
                        center_lat=center_lat,
                        center_lon=center_lon,
                        n_pixels=n_pixels,
                        resolution_m=resolution_m,
                        radius_of_influence_m=radius_of_influence_m,
                        sigma_m=sigma_m,
                        neighbours=neighbours,
                        bbox_margin_deg=bbox_margin_deg,
                        mask_invalid_source=True,
                    )
                except ValueError as e:
                    if "No source points within bbox" in str(e):
                        continue
                    raise

                if not np.isfinite(tile.values).any():
                    continue

                per_pass.append({
                    "track": int(track_id),
                    "cycle": int(cycle_id),
                    "platform": str(platform_val),
                    "time": tile_time,
                    "tile": tile,
                    "coverage_frac": float(np.isfinite(tile.values).mean()),
                })
        finally:
            ds.close()

    if not per_pass:
        raise ValueError(
            f"No nadir passes produced data inside tile centre "
            f"({center_lat:.3f}, {center_lon:.3f}) "
            f"for any of {len(nc_files)} input file(s)."
        )

    per_pass.sort(key=lambda r: r["time"])
    grid = np.stack([r["tile"].values for r in per_pass], axis=0)
    times = np.array([r["time"] for r in per_pass], dtype="datetime64[ns]")
    track_arr = np.array([r["track"] for r in per_pass], dtype=np.int32)
    cycle_arr = np.array([r["cycle"] for r in per_pass], dtype=np.int32)
    platform_arr = np.array([r["platform"] for r in per_pass])
    coverage_arr = np.array(
        [r["coverage_frac"] for r in per_pass], dtype=np.float32
    )

    template = per_pass[0]["tile"]
    attrs = dict(template.attrs)
    attrs.update(
        n_passes=int(len(per_pass)),
        source_variable=varname,
        n_input_files=int(len(nc_files)),
    )
    return xr.Dataset(
        data_vars={
            varname: (("time", "y", "x"), grid.astype(np.float32)),
        },
        coords={
            "time": times,
            "y": template["y"],
            "x": template["x"],
            "latitude": (("y", "x"), template["latitude"].values),
            "longitude": (("y", "x"), template["longitude"].values),
            "track": ("time", track_arr),
            "cycle": ("time", cycle_arr),
            "platform": ("time", platform_arr),
            "coverage_frac": ("time", coverage_arr),
        },
        attrs=attrs,
    )
