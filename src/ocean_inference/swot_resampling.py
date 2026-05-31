# SPDX-License-Identifier: Apache-2.0
"""Resample SWOT L3 SSH per-swath data onto a local 4-km AEQD tile.

SWOT L3 LR SSH Expert files store one curvilinear swath per pass with 2D
``latitude``/``longitude`` coords over dims ``(num_lines, num_pixels)``.
That shape already matches the curvilinear branch of
:func:`ocean_inference.resampling.resample_to_local_grid`, so this module
is a thin driver:

1. Pre-filter passes whose orbit-swath polygon intersects the tile's
   lat/lon bbox (single shapefile read; no ``.nc`` I/O).
2. For each candidate pass: open the ``.nc``, read the centerline
   latitude column to find the contiguous ``num_lines`` slice that
   covers the tile (each SWOT pass is half an orbit, so centerline lat
   is monotonic), crop the dataset to that slice, then drop the
   along-track ``time`` coord (otherwise xarray refuses to attach a
   length-``num_lines`` coord to a ``(y, x)`` output) and call
   ``resample_to_local_grid``. Per-pass scalar time = mean of the
   along-track ``time`` over the row crop.
3. Stack surviving per-pass tiles along a leading ``time`` dim and return
   a single ``xr.Dataset``.

The orbit shapefiles live at
``/projects/rps/kss3/shaferlab/tatsu/NYU_SWOT_project/orbit_data/sph_{science,calval}_swath.zip``
on this system; they're also bundled with NASA's SWOT-OpenToolkit. Each
record has an ``ID_PASS`` column that joins to the ``.nc`` filenames
(``SWOT_L3_LR_SSH_Expert_{cycle:03d}_{pass:03d}_*.nc``).
"""

from __future__ import annotations

import os
import re
from glob import glob

import numpy as np
import xarray as xr

from .resampling import resample_to_local_grid


# Filename: SWOT_L3_LR_SSH_Expert_<cycle>_<pass>_<t0>_<t1>_v<ver>.nc
_FILENAME_RE = re.compile(r"SWOT_L3_LR_SSH_Expert_(\d{3})_(\d{3})_.*\.nc$")


def _parse_swot_filename(path: str) -> tuple[int, int] | None:
    m = _FILENAME_RE.search(os.path.basename(path))
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def _to_180(lon: float) -> float:
    """Wrap any longitude into [-180, 180)."""
    return ((lon + 180.0) % 360.0) - 180.0


def _tile_bbox_polygon(center_lon: float, center_lat: float, half_deg: float):
    """Build a (Multi)Polygon for the tile lat/lon bbox in -180..180.

    Mirrors ``examples/build_tile_pass_lookup.py::tile_bbox_polygon`` in
    the patchify_datasets repo — seam-crossing tiles return a
    ``MultiPolygon`` so a downstream ``gdf.intersects`` works without
    special-casing.
    """
    import shapely.geometry as geometry

    lon0 = _to_180(center_lon)
    lat_lo, lat_hi = center_lat - half_deg, center_lat + half_deg
    west, east = lon0 - half_deg, lon0 + half_deg

    if west >= -180.0 and east <= 180.0:
        return geometry.box(west, lat_lo, east, lat_hi)
    if west < -180.0:
        return geometry.MultiPolygon([
            geometry.box(west + 360.0, lat_lo, 180.0, lat_hi),
            geometry.box(-180.0, lat_lo, east, lat_hi),
        ])
    return geometry.MultiPolygon([
        geometry.box(west, lat_lo, 180.0, lat_hi),
        geometry.box(-180.0, lat_lo, east - 360.0, lat_hi),
    ])


def find_overlapping_pass_ids(
    center_lat: float,
    center_lon: float,
    orbit_shapefile: str,
    half_deg: float,
) -> list[int]:
    """Pass IDs whose orbit-swath polygon intersects the tile bbox.

    Single read of ``orbit_shapefile`` (a SWOT science or cal/val swath
    shapefile zip with an ``ID_PASS`` column). No ``.nc`` files are
    touched. Returns a sorted list of unique pass IDs.
    """
    import geopandas as gpd

    gdf = gpd.read_file(orbit_shapefile)
    invalid = ~gdf.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
    bbox = _tile_bbox_polygon(center_lon, center_lat, half_deg)
    hits = gdf[gdf.intersects(bbox)]
    return sorted({int(p) for p in hits["ID_PASS"].values})


def resample_swot_cycle_to_local_grid(
    swot_root: str,
    cycle: int,
    center_lat: float,
    center_lon: float,
    orbit_shapefile: str,
    n_pixels: int = 256,
    resolution_m: float = 4000.0,
    varname: str = "ssha_unfiltered",
    radius_of_influence_m: float = 3000.0,
    sigma_m: float = 1500.0,
    neighbours: int = 32,
    bbox_margin_deg: float = 0.5,
) -> xr.Dataset:
    """Resample every SWOT pass in ``cycle`` that crosses the AEQD tile.

    Parameters
    ----------
    swot_root
        Directory containing ``cycle_NNN/`` subdirectories of
        ``SWOT_L3_LR_SSH_Expert_*.nc`` files.
    cycle
        Cycle number (e.g. ``8`` for ``cycle_008``).
    center_lat, center_lon
        Tile centre, degrees. ``center_lon`` may be in either
        ``[-180, 180]`` or ``[0, 360]``.
    orbit_shapefile
        Path to the SWOT science or cal/val swath shapefile zip
        (e.g. ``orbit_data/sph_science_swath.zip``). Used to pre-filter
        candidate passes without opening any ``.nc`` files.
    n_pixels, resolution_m
        Target AEQD tile size; defaults give a 256×256 4-km tile that
        matches the llc4320 training tiles.
    varname
        SWOT variable to extract. Default ``"ssha_unfiltered"`` — the
        QC-cleaned product that includes nadir-altimeter pixels and
        both KaRIn sub-swaths.
    radius_of_influence_m, sigma_m, neighbours
        Forwarded to ``resample_to_local_grid``. Defaults are tuned for
        SWOT's ~2 km native spacing onto a 4 km target (tighter than the
        llc4320 4 km → 4 km defaults of 8000 / 2500 / 8).
    bbox_margin_deg
        Padding (deg) added to the lat/lon bbox used for the shapefile
        pre-filter. Generous (~0.5 deg) to ensure no grazing pass is
        dropped before the actual ``.nc``-side bbox check inside
        ``resample_to_local_grid``.

    Returns
    -------
    xr.Dataset
        One data variable ``varname`` of dims ``("time", "y", "x")``,
        sorted ascending by per-pass time. Coords: ``y``/``x`` in metres
        (East/North relative to centre), 2D ``latitude``/``longitude``
        from the AEQD area, and per-pass ``pass_id``/``coverage_frac``
        along ``time``. ``cycle_id`` is a scalar coord on the dataset.

    Raises
    ------
    ValueError
        If no orbit polygon intersects the tile bbox, if the cycle dir
        has no ``.nc`` files matching those pass IDs, or if every
        candidate pass turns out to have no data inside the tile.
    """
    # 1) Lat/lon half-width of the AEQD tile for the shapefile pre-filter.
    L_m = n_pixels * resolution_m
    cos_lat = max(np.cos(np.deg2rad(center_lat)), 1e-3)
    dlat = L_m / 111_320.0 / 2.0
    dlon = L_m / (111_320.0 * cos_lat) / 2.0
    half_deg = max(dlat, dlon) + bbox_margin_deg

    pass_ids = find_overlapping_pass_ids(
        center_lat, center_lon, orbit_shapefile, half_deg
    )
    if not pass_ids:
        raise ValueError(
            f"No SWOT passes from {orbit_shapefile} overlap tile centre "
            f"({center_lat:.3f}, {center_lon:.3f}) at half-width "
            f"{half_deg:.3f} deg."
        )

    # 2) Match those pass IDs to .nc paths in the requested cycle.
    cycle_dir = os.path.join(swot_root, f"cycle_{cycle:03d}")
    if not os.path.isdir(cycle_dir):
        raise FileNotFoundError(f"Cycle directory not found: {cycle_dir}")
    wanted = set(pass_ids)
    nc_files: list[tuple[int, str]] = []
    for path in sorted(glob(os.path.join(cycle_dir, "*.nc"))):
        ids = _parse_swot_filename(path)
        if ids is None:
            continue
        cid, pid = ids
        if cid == cycle and pid in wanted:
            nc_files.append((pid, path))
    if not nc_files:
        raise ValueError(
            f"None of the {len(pass_ids)} candidate pass IDs are present as "
            f".nc files in {cycle_dir}."
        )

    # 3) Resample each pass. The orbit polygon overlapping the tile bbox
    #    doesn't guarantee the actual .nc has data there (masked rows,
    #    quality flags) — catch the resampler's bbox-miss ValueError and
    #    drop those passes silently.
    # Cross-track latitude span of one SWOT swath (~120 km wide) is at
    # most ~0.55 deg at the equator and shrinks at higher latitudes. Add
    # half a degree of slop on top so the centerline row-crop never
    # accidentally drops rows that the resampler's bbox check would have
    # used.
    row_lat_buffer = half_deg + 1.0

    per_pass: list[dict] = []
    for pass_id, nc_path in nc_files:
        with xr.open_dataset(nc_path) as ds:
            # Read just the centerline latitude column. SWOT passes are
            # half-orbits, so centerline lat is monotonic in num_lines and
            # the rows we want form a single contiguous slice.
            n_pix = ds.sizes["num_pixels"]
            lat_center = ds["latitude"].isel(num_pixels=n_pix // 2).values
            rows = np.where(np.abs(lat_center - center_lat) <= row_lat_buffer)[0]
            if rows.size == 0:
                continue
            row_lo, row_hi = int(rows[0]), int(rows[-1]) + 1
            ds_sub = ds.isel(num_lines=slice(row_lo, row_hi))

            # Per-pass scalar time = mean of along-track time over the
            # cropped rows.
            t1d = ds_sub["time"].values
            tile_time = (
                t1d.astype("datetime64[ns]")
                .view("i8")
                .mean()
                .astype("datetime64[ns]")
            )

            # Strip the time coord — it has dim `num_lines`, which won't
            # exist on the resampled (y, x) output and would trip xarray's
            # coord-dim validation.
            field = ds_sub[varname].drop_vars(["time"], errors="ignore")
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
                    # SWOT has NaN at the nadir gap and outer-edge pixels,
                    # so we need the NaN-aware resample_gauss path —
                    # otherwise NaNs propagate through the weighted sum
                    # and most target pixels come out NaN.
                    mask_invalid_source=True,
                )
            except ValueError as e:
                if "No source points within bbox" in str(e):
                    continue
                raise

            if not np.isfinite(tile.values).any():
                continue

            per_pass.append({
                "pass_id": int(pass_id),
                "time": tile_time,
                "tile": tile,
                "coverage_frac": float(np.isfinite(tile.values).mean()),
            })

    if not per_pass:
        raise ValueError(
            f"All {len(nc_files)} candidate passes produced empty tiles "
            f"after resampling — orbit polygons grazed the bbox but the "
            f"actual .nc data did not cover it."
        )

    # 4) Stack along time.
    per_pass.sort(key=lambda r: r["time"])
    grid = np.stack([r["tile"].values for r in per_pass], axis=0)
    times = np.array([r["time"] for r in per_pass], dtype="datetime64[ns]")
    pass_id_arr = np.array([r["pass_id"] for r in per_pass], dtype=np.int32)
    coverage_arr = np.array(
        [r["coverage_frac"] for r in per_pass], dtype=np.float32
    )

    template = per_pass[0]["tile"]
    attrs = dict(template.attrs)
    attrs.update(
        cycle_id=int(cycle),
        n_passes=int(len(per_pass)),
        source_variable=varname,
        orbit_shapefile=os.path.basename(orbit_shapefile),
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
            "pass_id": ("time", pass_id_arr),
            "coverage_frac": ("time", coverage_arr),
            "cycle_id": int(cycle),
        },
        attrs=attrs,
    )
