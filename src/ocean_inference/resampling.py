# SPDX-License-Identifier: Apache-2.0
"""Resample llc4320 curvilinear-grid fields onto a local 4-km AEQD tile.

The llc4320 ocean fields used by this project live on an MITgcm curvilinear
grid with 2D ``XC``/``YC`` cell-center coords and dims ``(time, j, i)`` (or
``(j, i)`` for a single snapshot). Downstream diffusion models are trained on
square, locally-projected patches. This module provides a single helper that
mirrors the calling convention of ``grid_everything`` in
``NYU_SWOT_project/SWOT-data-analysis/src/interp_utils.py`` (ENU tangent-plane
mean-binning), but uses ``pyresample`` with an Azimuthal-Equidistant target
area and Gaussian-weighted kd-tree resampling.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from pyresample import create_area_def, kd_tree
from pyresample.geometry import SwathDefinition


def resample_to_local_grid(
    field: xr.DataArray,
    center_lat: float,
    center_lon: float,
    n_pixels: int = 256,
    resolution_m: float = 4000.0,
    radius_of_influence_m: float = 8000.0,
    sigma_m: float = 2500.0,
    neighbours: int = 8,
    fill_value: float | None = np.nan,
    bbox_margin_deg: float = 2.0,
    mask_invalid_source: bool = False,
) -> xr.DataArray:
    """Resample a llc4320 ``(j, i)`` or ``(time, j, i)`` field onto a local
    AEQD grid centered on ``(center_lat, center_lon)``.

    Parameters
    ----------
    field
        DataArray with either two trailing spatial dims (optionally preceded
        by ``time``) or one trailing "scattered points" dim. Spatial coords
        may be named ``XC``/``YC`` (llc4320 native) or
        ``longitude``/``latitude`` (also accepts ``lon``/``lat``). Three
        coord layouts are supported:

        * 2D curvilinear (e.g. llc4320, SWOT): both coords are 2D with the
          same dims; ``field.dims[-2:]`` matches.
        * 1D regular grid (e.g. observational L3/L4 SST): coords are 1D on
          two distinct dims; ``field.dims[-2:]`` is ``(lat_dim, lon_dim)``.
        * 1D scattered (e.g. nadir altimetry along-track): both coords are
          1D and share the *same* dim; ``field.dims[-1]`` matches that dim.
          Time iteration is not supported in this mode — pass one
          "frame" (one per-pass slice) at a time.

        Source longitude in either ``[-180, 180]`` (negative West) or
        ``[0, 360]`` convention is auto-detected. ``center_lon`` is
        interpreted as ``[-180, 180]``-style if it lies in that range,
        otherwise as ``[0, 360]``-style. Tiles that would cross the
        antimeridian (lon ~ ±180) are not currently supported.
    center_lat, center_lon
        Center of the target tile, in degrees. ``center_lon`` follows the
        ``XC`` convention (negative West).
    n_pixels
        Side length of the (square) target grid in pixels.
    resolution_m
        Pixel size of the target grid, in meters.
    radius_of_influence_m
        Max search radius (m) for the kd-tree resampler. Source points
        farther than this from a target pixel are ignored.
    sigma_m
        Standard deviation (m) of the Gaussian weight.
    neighbours
        Max number of source points contributing to each target pixel.
    fill_value
        Value assigned to target pixels with no source neighbour inside
        ``radius_of_influence_m``. Defaults to NaN to preserve land masks.
    bbox_margin_deg
        Extra padding (deg) around the analytic bounding box used to crop the
        source grid before building the SwathDefinition.
    mask_invalid_source
        If True, drop source pixels with non-finite values before resampling
        and use ``pyresample.kd_tree.resample_gauss`` (which handles NaN
        source values correctly) instead of the default cached-kd-tree
        ``get_sample_from_neighbour_info`` path. Required when the source
        has NaN values *inside* the target bbox (e.g., SWOT nadir gap and
        outer-edge pixels) — the default custom-weight path propagates
        NaNs through the weighted sum and would produce all-NaN output.
        Disables cross-frame kd-tree caching, so the per-frame cost is
        higher; intended for sparse single-frame sources, not dense
        ``(time, j, i)`` inputs whose NaN mask is constant across frames.

    Returns
    -------
    xr.DataArray
        Dims ``("y", "x")`` (or ``("time", "y", "x")``). Carries ``x`` and
        ``y`` 1D coords in meters (East, North relative to the center),
        2D ``latitude`` and ``longitude`` coords from the AEQD area, and
        the source ``time`` coord if present. ``attrs`` includes
        ``proj4_string``, ``center_lat``, ``center_lon``, ``resolution_m``,
        plus the source attrs.
    """
    lon_name = next((n for n in ("XC", "longitude", "lon") if n in field.coords), None)
    lat_name = next((n for n in ("YC", "latitude", "lat") if n in field.coords), None)
    if lon_name is None or lat_name is None:
        raise ValueError(
            "field must carry longitude/latitude coords named one of "
            "('XC','longitude','lon') / ('YC','latitude','lat'); "
            f"got coords {list(field.coords)}"
        )

    lon_coord = field[lon_name]
    lat_coord = field[lat_name]
    scattered = False
    if lon_coord.ndim == 2 and lat_coord.ndim == 2:
        if lon_coord.dims != lat_coord.dims:
            raise ValueError(
                f"2D lon/lat coords must share dims; got "
                f"lon dims={lon_coord.dims}, lat dims={lat_coord.dims}"
            )
        spatial_dims = lon_coord.dims  # (j-like, i-like)
    elif lon_coord.ndim == 1 and lat_coord.ndim == 1:
        if lon_coord.dims == lat_coord.dims:
            # Scattered points: lon and lat are co-located along a single
            # dim (e.g. nadir altimetry along-track).
            scattered = True
            spatial_dims = (lon_coord.dims[0],)
        else:
            # Regular lat-lon grid: dim order is (lat, lon) when wrapped to 2D.
            spatial_dims = (lat_coord.dims[0], lon_coord.dims[0])
    else:
        raise ValueError(
            f"lon/lat coords must both be 1D or both 2D; got "
            f"lon.ndim={lon_coord.ndim}, lat.ndim={lat_coord.ndim}"
        )
    if scattered:
        if field.dims[-1] != spatial_dims[0]:
            raise ValueError(
                f"scattered-points field must have lon/lat dim "
                f"{spatial_dims[0]!r} as its last dim; got {field.dims}"
            )
        if field.ndim > 1:
            raise ValueError(
                f"scattered-points field must be 1D (one pass at a time); "
                f"got dims {field.dims}. Iterate frames in the caller."
            )
    elif field.dims[-2:] != spatial_dims:
        raise ValueError(
            f"field's last two dims must match lon/lat coord dims "
            f"{spatial_dims}; got {field.dims}"
        )

    L_m = n_pixels * resolution_m

    # Detect source longitude convention and normalize center_lon to match,
    # so the bbox comparison stays a single 1D inequality. PROJ/AEQD itself
    # is happy with either convention but we shift cropped swath lons back
    # to [-180, 180] below for clarity.
    data_lon_max = float(np.asarray(lon_coord).max())
    data_uses_0_360 = data_lon_max > 180.0
    if data_uses_0_360:
        center_lon_data = center_lon % 360.0
    else:
        center_lon_data = ((center_lon + 180.0) % 360.0) - 180.0

    # 1) Analytic bbox on the source grid (so we do not pull the full ~20M
    #    points through SwathDefinition / kd-tree).
    cos_lat = max(np.cos(np.deg2rad(center_lat)), 1e-3)
    dlat = L_m / 111_320.0 / 2.0 + bbox_margin_deg
    dlon = L_m / (111_320.0 * cos_lat) / 2.0 + bbox_margin_deg
    lat_min, lat_max = center_lat - dlat, center_lat + dlat
    lon_min, lon_max = center_lon_data - dlon, center_lon_data + dlon
    # Antimeridian guard: if the bbox runs off either end of the data's lon
    # range, we'd need to crop two slices and stitch. Punt for now.
    lon_range_min = 0.0 if data_uses_0_360 else -180.0
    lon_range_max = 360.0 if data_uses_0_360 else 180.0
    if lon_min < lon_range_min or lon_max > lon_range_max:
        raise ValueError(
            f"Requested tile crosses the antimeridian in the source's lon "
            f"convention (bbox lon=[{lon_min:.2f},{lon_max:.2f}], data range "
            f"[{lon_range_min},{lon_range_max}]). Antimeridian crossings are "
            "not yet supported."
        )

    if scattered:
        # 1D scattered points (e.g. nadir along-track): co-located lon/lat,
        # so a single point-wise mask + isel of the shared dim is exact
        # (no 2D-bbox over-approximation).
        lon_vals_1d = np.asarray(lon_coord)
        lat_vals_1d = np.asarray(lat_coord)
        pt_mask = (
            (lon_vals_1d >= lon_min) & (lon_vals_1d <= lon_max)
            & (lat_vals_1d >= lat_min) & (lat_vals_1d <= lat_max)
        )
        if not pt_mask.any():
            raise ValueError(
                f"No source points within bbox lat=[{lat_min:.2f},{lat_max:.2f}] "
                f"lon=[{lon_min:.2f},{lon_max:.2f}] around "
                f"(center_lat={center_lat}, center_lon={center_lon})."
            )
        pt_idx = np.flatnonzero(pt_mask)
    elif lon_coord.ndim == 1:
        lon_vals_1d = np.asarray(lon_coord)
        lat_vals_1d = np.asarray(lat_coord)
        i_idx = np.where((lon_vals_1d >= lon_min) & (lon_vals_1d <= lon_max))[0]
        j_idx = np.where((lat_vals_1d >= lat_min) & (lat_vals_1d <= lat_max))[0]
        if i_idx.size == 0 or j_idx.size == 0:
            raise ValueError(
                f"No source points within bbox lat=[{lat_min:.2f},{lat_max:.2f}] "
                f"lon=[{lon_min:.2f},{lon_max:.2f}] around "
                f"(center_lat={center_lat}, center_lon={center_lon})."
            )
        j_slice = slice(int(j_idx.min()), int(j_idx.max()) + 1)
        i_slice = slice(int(i_idx.min()), int(i_idx.max()) + 1)
    else:
        bbox_mask = (
            (lon_coord >= lon_min)
            & (lon_coord <= lon_max)
            & (lat_coord >= lat_min)
            & (lat_coord <= lat_max)
        )
        bbox_mask = np.asarray(bbox_mask)  # forces compute if dask-backed
        if not bbox_mask.any():
            raise ValueError(
                f"No source points within bbox lat=[{lat_min:.2f},{lat_max:.2f}] "
                f"lon=[{lon_min:.2f},{lon_max:.2f}] around "
                f"(center_lat={center_lat}, center_lon={center_lon}). "
                "Check the center is inside the source domain."
            )
        js, is_ = np.where(bbox_mask)
        j_slice = slice(int(js.min()), int(js.max()) + 1)
        i_slice = slice(int(is_.min()), int(is_.max()) + 1)

    if scattered:
        (pts_dim,) = spatial_dims
        field_sub = field.isel({pts_dim: pt_idx})
        lon_sub = field_sub[lon_name]
        lat_sub = field_sub[lat_name]
        XC_sub = np.asarray(lon_sub)
        YC_sub = np.asarray(lat_sub)
    else:
        j_dim, i_dim = spatial_dims
        field_sub = field.isel({j_dim: j_slice, i_dim: i_slice})
        lon_sub = field_sub[lon_name]
        lat_sub = field_sub[lat_name]
        if lon_sub.ndim == 1:
            # Broadcast 1D coords to 2D over (j_dim, i_dim) for the swath.
            lon_2d, lat_2d = np.meshgrid(np.asarray(lon_sub), np.asarray(lat_sub))
            XC_sub = lon_2d
            YC_sub = lat_2d
        else:
            XC_sub = np.asarray(lon_sub)
            YC_sub = np.asarray(lat_sub)
    if data_uses_0_360:
        # Shift back to [-180, 180] for the AEQD swath input.
        XC_sub = np.where(XC_sub > 180.0, XC_sub - 360.0, XC_sub)

    # 2) SwathDefinition for source, AreaDefinition for target.
    swath_def = SwathDefinition(lons=XC_sub, lats=YC_sub)
    area_def = create_area_def(
        area_id="local_aeqd",
        projection={
            "proj": "aeqd",
            "lat_0": center_lat,
            "lon_0": center_lon,
            "x_0": 0,
            "y_0": 0,
            "ellps": "WGS84",
            "units": "m",
        },
        shape=(n_pixels, n_pixels),  # (height, width) = (y, x)
        area_extent=(-L_m / 2, -L_m / 2, L_m / 2, L_m / 2),
        units="m",
    )

    if mask_invalid_source:
        # Per-frame: drop NaN-value source pixels, then resample_gauss
        # (which masks invalid source internally rather than propagating
        # NaNs through the weighted sum). No cross-frame caching.
        def _resample_one(values_2d: np.ndarray) -> np.ndarray:
            finite = np.isfinite(values_2d)
            if not finite.any():
                return np.full(area_def.shape, fill_value, dtype=np.float32)
            sd = SwathDefinition(lons=XC_sub[finite], lats=YC_sub[finite])
            return kd_tree.resample_gauss(
                sd,
                values_2d[finite],
                area_def,
                radius_of_influence=radius_of_influence_m,
                sigmas=sigma_m,
                neighbours=neighbours,
                fill_value=fill_value,
                nprocs=1,
            )
    else:
        # Build the kd-tree neighbour info once and reuse it across all time
        # frames — for an N-frame source this is ~N× cheaper than calling
        # ``resample_gauss`` per frame, since geometry doesn't change with
        # time. The "custom" path does NOT mask NaN source values; if your
        # source has NaN inside the target bbox, pass
        # ``mask_invalid_source=True``.
        valid_in, valid_out, idx_arr, dist_arr = kd_tree.get_neighbour_info(
            source_geo_def=swath_def,
            target_geo_def=area_def,
            radius_of_influence=radius_of_influence_m,
            neighbours=neighbours,
        )

        def _gauss_weight(r):
            return np.exp(-(r * r) / (2.0 * sigma_m * sigma_m))

        def _resample_one(values_2d: np.ndarray) -> np.ndarray:
            return kd_tree.get_sample_from_neighbour_info(
                "custom",
                area_def.shape,
                values_2d,
                valid_in,
                valid_out,
                idx_arr,
                distance_array=dist_arr,
                weight_funcs=_gauss_weight,
                fill_value=fill_value,
            )

    # In the scattered case, the only dim IS the points dim — even if it
    # happens to be named "time" (e.g. nadir consolidated files). Skip the
    # frame loop entirely; output is always (y, x).
    has_time = (not scattered) and ("time" in field_sub.dims)
    if has_time:
        T = field_sub.sizes["time"]
        out = np.empty((T, n_pixels, n_pixels), dtype=np.float32)
        for t in range(T):
            out[t] = _resample_one(np.asarray(field_sub.isel(time=t)))
    else:
        out = _resample_one(np.asarray(field_sub))

    # 3) Wrap as xarray. pyresample's AreaDefinition is row-major with row 0
    #    at the top (north); flip so that y increases northward to match the
    #    plan's convention and the natural xarray plotting order.
    half = L_m / 2 - resolution_m / 2
    x_coord = np.linspace(-half, half, n_pixels)
    y_coord = np.linspace(-half, half, n_pixels)
    lons2d, lats2d = area_def.get_lonlats()  # shape (n_pixels, n_pixels), row 0 = north
    lons2d = np.asarray(lons2d)[::-1, :]
    lats2d = np.asarray(lats2d)[::-1, :]
    if has_time:
        out = out[:, ::-1, :]
        dims = ("time", "y", "x")
        coords = {
            "time": field_sub["time"],
            "y": y_coord,
            "x": x_coord,
            "latitude": (("y", "x"), lats2d),
            "longitude": (("y", "x"), lons2d),
        }
    else:
        out = out[::-1, :]
        dims = ("y", "x")
        coords = {
            "y": y_coord,
            "x": x_coord,
            "latitude": (("y", "x"), lats2d),
            "longitude": (("y", "x"), lons2d),
        }
        if not scattered and "time" in field_sub.coords:
            coords["time"] = field_sub["time"]

    attrs = dict(field.attrs)
    attrs.update(
        proj4_string=area_def.proj_str,
        center_lat=float(center_lat),
        center_lon=float(center_lon),
        resolution_m=float(resolution_m),
    )

    return xr.DataArray(out, dims=dims, coords=coords, name=field.name, attrs=attrs)
