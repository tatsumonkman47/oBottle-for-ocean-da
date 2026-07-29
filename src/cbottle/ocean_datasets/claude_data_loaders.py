# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
from torch.utils.data import Dataset
import numpy as np
import xarray as xr
import threading
import fsspec
from functools import lru_cache
import time
import glob

from cbottle.ocean_datasets.paths import resolve_climatology_path

# `interp_utils` is only needed inside _get_swot_mask() when regrid_SWOT=True;
# it is imported lazily there so this module can be used without the sibling
# SWOT-data-analysis repo on sys.path.

_thread_local = threading.local()

class llc4320_dataset(Dataset):
    def __init__(self, data_dir, mid_timestep, N_t, patch_coords,
                 infields, outfields,
                 in_mask_list, out_mask_list,
                 in_transform_list, out_transform_list,
                 standards=None, N=128, L_x=512e3, L_y=512e3,
                 squeeze=False, return_metadata=False,
                 return_masks=False, time_loading=False,
                 regrid_SWOT=False, cloud_rho=0.7,
                 squeeze_single_channel=True,
                 # New optimization parameters
                 preload_cloud_masks=True, cloud_cache_size=1000,
                 dtime = 1, # Time discretization, if you are using fullt
                 zarr_cache_size=256*1024**2,
                 randomize_time=False,  # If True, jitter mid_timestep per sample
                 time_jitter_hours=12,  # Half-width of jitter window (±hours)
                 total_time_steps=9030,  # Total length of the time dimension
                 climatology_path=None):  # SST climatology; None = packaged copy

        self.data_dir = data_dir
        self.mid_timestep = mid_timestep
        self.N_t = N_t
        self.patch_coords = patch_coords
        self.infields = infields
        self.outfields = outfields
        self.in_mask_list = in_mask_list
        self.out_mask_list = out_mask_list
        self.in_transform_list = in_transform_list
        self.out_transform_list = out_transform_list
        self.N = N; self.L_x = L_x; self.L_y = L_y
        self.squeeze = squeeze
        self.return_meta_data = return_metadata
        self.return_masks = return_masks
        self.time_loading = time_loading
        self.regrid_SWOT = regrid_SWOT
        self.cloud_rho = cloud_rho
        self.dtime = dtime
        # Optional explicit time indices (set by _NonUniformTimeLLCWrapper).
        # When not None, overrides the mid_t ± dtime arithmetic in _load_fields
        # and _load_time_coords — both fetch exactly these time steps.
        self.time_indices = None
        self.randomize_time = randomize_time
        self.time_jitter_hours = time_jitter_hours
        self.total_time_steps = total_time_steps
        
        # Optimization parameters
        self.preload_cloud_masks = preload_cloud_masks
        self.cloud_cache_size = cloud_cache_size
        self.zarr_cache_size = zarr_cache_size

        # Load SST climatology for seasonal normalization.  Defaults to the
        # copy shipped inside this package, so no site configuration is needed;
        # pass climatology_path (or set OBOTTLE_CLIMATOLOGY) to override.
        self.SST_mean_climatology = xr.open_dataset(
            resolve_climatology_path(climatology_path)
        )

        if standards is None:
            standards = {"mean_ssh":0., "std_ssh":1., "mean_sst":0., "std_sst":1., "extra_mean_tuning":0.,}
        
        # Pre-compile transforms to avoid repeated function creation
        self.transforms = self._create_transforms(standards)

        # Pre-compute random selections for cloud masks to avoid repeated computation
        if self.preload_cloud_masks:
            self._precompute_cloud_selections()

    def _create_transforms(self, standards):
        """Pre-create transform functions to avoid repeated lambda creation"""
        def make_standardize(mean=None, std=1.0):
            if mean is not None:
                def fn(x, **kwargs):
                    arr = x.values if isinstance(x, xr.DataArray) else x
                    return torch.from_numpy(((arr - mean) / std).astype(np.float32))
            else:
                def fn(x, **kwargs):
                    arr = x.values if isinstance(x, xr.DataArray) else x
                    return torch.from_numpy((arr / std).astype(np.float32))
            return fn
        def make_std_samplewise(std=1.0):
            def fn(x, **kwargs):
                arr = x.values if isinstance(x, xr.DataArray) else x
                mean_val = arr.mean()
                return torch.from_numpy(((arr - mean_val) / std).astype(np.float32))
            return fn
        def make_seasonal_standardize(std=5.0,extra_mean_tuning=0):
            """Create seasonal standardization function that uses daily climatological mean"""
            def fn(x, mid_t=None):
                arr = x.values if isinstance(x, xr.DataArray) else x
                if self.time_indices is not None:
                    # Non-uniform path: time_indices are absolute hourly steps.
                    clim_lookup = (np.asarray(self.time_indices) // 24).astype(int)
                else:
                    # Use per-sample mid_t if provided, else fall back to dataset default
                    _mid_t = mid_t if mid_t is not None else self.mid_timestep
                    time_start = _mid_t - self.dtime*(self.N_t//2)
                    time_end = _mid_t + self.dtime*(self.N_t//2 + self.N_t%2)
                    time_indices = np.arange(time_start, time_end, self.dtime)
                    if self.dtime > 1:
                        clim_lookup = time_indices // 24
                    else:
                        clim_lookup = time_indices
                # Extract climatological means for the corresponding daily indices
                # Handle potential out-of-bounds indices by wrapping or clamping
                climatology_length = len(self.SST_mean_climatology.SST)
                clipped_indices = np.clip(clim_lookup, 0, climatology_length - 1)
                # Get climatological means for this time window
                clim_means = self.SST_mean_climatology.SST.isel(time=clipped_indices).values  
                # Subtract climatological mean from each time step
                # arr shape is typically (time, y, x), clim_means shape is (time,)
                if len(arr.shape) == 3:  # (time, y, x)
                    # Broadcast climatological means to match spatial dimensions
                    clim_means_broadcast = clim_means[:, np.newaxis, np.newaxis]
                    normalized_arr = (arr - clim_means_broadcast - extra_mean_tuning) / std
                elif len(arr.shape) == 2:  # (y, x) - single time step
                    # Use single climatological value
                    clim_mean = clim_means[self.N_t//2] if len(clim_means) > self.N_t//2 else clim_means[0]
                    normalized_arr = (arr - clim_mean - extra_mean_tuning) / std
                else:
                    # Fallback: use mean of climatological values
                    clim_mean = clim_means.mean()
                    normalized_arr = (arr - clim_mean - extra_mean_tuning) / std
                return torch.from_numpy(normalized_arr.astype(np.float32))
            return fn
        return {
            "std_ssh_norm": make_standardize(std=standards["std_ssh"]),
            "std_sst_norm": make_standardize(std=standards["std_sst"]),
            "std_mean_ssh_norm": make_std_samplewise(std=standards["std_ssh"]),
            "std_mean_sst_norm": make_std_samplewise(std=standards["std_sst"]),
            "std_global_mean_ssh_norm": make_standardize(mean=standards["mean_ssh"], std=standards["std_ssh"]),
            "std_global_mean_sst_norm": make_standardize(mean=standards["mean_sst"], std=standards["std_sst"]),
            "std_seasonal_mean_sst_norm": make_seasonal_standardize(std=standards["std_sst"],extra_mean_tuning=standards["extra_mean_tuning"]),
            "no_transform": lambda x, **kwargs: torch.from_numpy(x.values.astype(np.float32)) if isinstance(x, xr.DataArray) else torch.from_numpy(x.astype(np.float32))
        }

    def _precompute_cloud_selections(self):
        """Pre-compute cloud mask selections to avoid repeated catalog queries"""
        # This will be populated in _init_worker_local
        self.cloud_selections_cache = None

    def __len__(self):
        return self.patch_coords.shape[0]
    
    def __getitem__(self, idx):
        pid = str(int(self.patch_coords[idx, 2])).zfill(3)
        coords = self.patch_coords[idx]

        # ── Per-sample temporal jitter ──
        # Randomize mid_timestep within ±time_jitter_hours, clamped to valid bounds
        if self.randomize_time:
            half_window = self.dtime * (self.N_t // 2)
            lo = half_window
            hi = self.total_time_steps - half_window - 1
            jitter = np.random.randint(-self.time_jitter_hours, self.time_jitter_hours + 1)
            mid_t = int(np.clip(self.mid_timestep + jitter, lo, hi))
        else:
            mid_t = self.mid_timestep

        meta = {"patch_ID": pid, "patch_coords": coords, "mid_timestep": mid_t}
        if not getattr(_thread_local, 'initialized', False):
            self._init_worker_local()
        invar, inmask = self._load_fields(pid, self.infields, self.in_transform_list, self.in_mask_list, mid_t=mid_t)
        if self.outfields:
            outvar, outmask = self._load_fields(pid, self.outfields, self.out_transform_list, self.out_mask_list, mid_t=mid_t)
        else:
            outvar = torch.zeros((self.N_t, 1, self.N, self.N), dtype=torch.float32)
            outmask = torch.zeros_like(outvar)

        # ── Extract calendar info from the first field's time coordinate ──
        ref_field = self.outfields[0] if self.outfields else self.infields[0]
        time_coords = self._load_time_coords(pid, ref_field, mid_t=mid_t)

        if self.squeeze:
            invar, outvar = invar.squeeze(), outvar.squeeze()
            inmask, outmask = inmask.squeeze(), outmask.squeeze()
        result = [invar, outvar]
        if self.return_masks:
            result.extend([inmask, outmask])
        if self.return_meta_data:
            result.append(meta)
        # Always append calendar time_coords dict as the last element
        result.append(time_coords)
        if len(result) == 1 and self.squeeze_single_channel:
            return result[0]
        return tuple(result)

    def _load_time_coords(self, pid, reference_field, mid_t=None):
        """Extract second_of_day and day_of_year from the zarr time coordinate.

        Returns:
            dict with:
                second_of_day: (N_t,) float32 tensor — seconds elapsed since midnight
                day_of_year:   (N_t,) float32 tensor — 0-indexed day within the year
                central_lon:   scalar float32 tensor — mean longitude of the tile
        """
        if mid_t is None:
            mid_t = self.mid_timestep

        if "fullt" in reference_field:
            path = f"{self.data_dir}/{reference_field}/{pid}.zarr"
            d = self._get_cached_zarr_dataset(path, threading.get_ident())
            if self.time_indices is not None:
                times = self._pick_times_via_slice(d.time, self.time_indices).values
            else:
                time_slice = slice(
                    mid_t - self.dtime * (self.N_t // 2),
                    mid_t + self.dtime * (self.N_t // 2 + self.N_t % 2),
                    self.dtime,
                )
                times = d.time.isel(time=time_slice).values  # datetime64[ns]
        else:
            path = f"{self.data_dir}/{reference_field}_allpatches.zarr"
            ds = self._get_cached_zarr_dataset(path, threading.get_ident())
            d = ds.loc[{"patch": int(pid)}]
            if self.time_indices is not None:
                d = self._pick_times_via_slice(d, self.time_indices)
            else:
                d = d.isel(time=slice(
                    mid_t - self.N_t // 2,
                    mid_t + self.N_t // 2 + self.N_t % 2,
                ))
            times = d.time.values  # datetime64[ns]

        # ── Convert datetime64[ns] to second_of_day and day_of_year ──
        times_ns = times.astype("datetime64[ns]").astype(np.int64)

        # second_of_day: nanoseconds elapsed since midnight, converted to seconds
        ns_per_day = np.int64(86_400_000_000_000)
        second_of_day = (times_ns % ns_per_day) / 1e9

        # day_of_year (0-indexed): days elapsed since Jan 1 of the same year
        years = times.astype("datetime64[Y]")
        day_of_year = (times - years).astype("timedelta64[D]").astype(np.float64)

        # ── Central longitude of this tile ──
        # Read the longitude coordinate from the zarr tile and take the mean
        # to get a single representative longitude for the CalendarEmbedding.
        try:
            if "fullt" in reference_field:
                lon_vals = d.longitude.values if hasattr(d, "longitude") else d.lon.values
            else:
                lon_vals = d.longitude.values if hasattr(d, "longitude") else d.lon.values
            central_lon = float(np.nanmean(lon_vals))
        except Exception:
            central_lon = 0.0  # fallback if no lon coordinate

        return {
            "second_of_day": torch.from_numpy(second_of_day.astype(np.float32)),
            "day_of_year": torch.from_numpy(day_of_year.astype(np.float32)),
            "central_lon": torch.tensor(central_lon, dtype=torch.float32),
        }

    def _init_worker_local(self):
        """Initialize per-worker resources with optimizations"""
        # Use larger cache for better performance
        fs = fsspec.filesystem("file", default_fill_cache=True, 
                              block_size=self.zarr_cache_size)
        _thread_local.fs = fs
        # Lazy load SWOT swaths or numpy mask catalog
        if self.regrid_SWOT:
            _thread_local.swot_ds = [
                xr.open_zarr(f"{self.data_dir}/SWOT_swaths_488/hawaii_c488_p015.zarr", consolidated=False),
                xr.open_zarr(f"{self.data_dir}/SWOT_swaths_488/hawaii_c488_p028.zarr", consolidated=False)
            ]
        else:
            
            _thread_local.swot_npy = np.load(
                f"{self.data_dir}/swot_npy_mask_4km.npy", mmap_mode="r") * 1
            _thread_local.swot_science_npy = [np.load(science_mask) 
                                              for science_mask in sorted(glob.glob(f"{self.data_dir}/example_science_phase/SWOT*.npy"))
                                             ]
            _thread_local.swot_science_cycle_npy = [np.load(science_mask) 
                                              for science_mask in sorted(glob.glob(f"{self.data_dir}/example_science_phase/cycle_SWOT*.npy"))
                                             ]
        # Load and process cloud catalog once — open directly from path
        _thread_local.cloud_catalog = xr.open_zarr(
            f"{self.data_dir}/catalog.zarr", consolidated=False).compute()
        _thread_local.cloud_catalog_rho = _thread_local.cloud_catalog.where(
            _thread_local.cloud_catalog.rho >= self.cloud_rho, drop=True)
        # Pre-create cloud mask paths (string paths, not fsspec mappers)
        cloud_mapper_dir = f"{self.data_dir}/HRS_SST_tiles/agg_cloud_masks_zarr/"
        path_dict = {}
        unique_patch_ids = np.unique(_thread_local.cloud_catalog_rho.patch_id.values)
        for patch_id in unique_patch_ids:
            pid2 = str(int(patch_id)).zfill(3)
            path_dict[pid2] = f"{cloud_mapper_dir}/{pid2}.zarr"
        _thread_local.cloud_mask_mapper = path_dict
        # Pre-compute cloud selections for faster sampling
        if self.preload_cloud_masks:
            self._precompute_cloud_mask_selections()
        # Cache for zarr datasets to avoid repeated opening
        _thread_local.zarr_cache = {}
        _thread_local.initialized = True

    def _precompute_cloud_mask_selections(self):
        """Pre-compute random selections for cloud masks"""
        cc = _thread_local.cloud_catalog_rho
        n_samples = min(self.cloud_cache_size, len(cc.i_time))
        # Pre-sample indices
        indices = np.random.choice(len(cc.i_time), size=n_samples, replace=False)
        _thread_local.cloud_selections = []
        for idx in indices:
            samp = cc.isel(i_time=idx)
            pid2 = str(int(samp.patch_id.values)).zfill(3)
            patch_timestep = int(samp.patch_timestep.values)
            _thread_local.cloud_selections.append((pid2, patch_timestep))

    @staticmethod
    def _pick_times_via_slice(arr, time_indices):
        # Slice-then-gather replacement for ``arr.isel(time=list(time_indices))``.
        # On a zarr-backed xarray, vectorized isel issues one read per touched
        # chunk; a contiguous ``slice`` is what xarray/zarr actually optimize.
        # ``.load()`` forces the slice to materialize before the in-memory
        # gather so dask can't fold the fancy index back onto the original.
        ti = np.asarray(time_indices)
        lo, hi = int(ti.min()), int(ti.max()) + 1
        return arr.isel(time=slice(lo, hi)).load().isel(time=(ti - lo).tolist())

    @lru_cache(maxsize=128)
    def _get_cached_zarr_dataset(self, path, thread_id):
        """Cache zarr datasets per thread to avoid repeated opens"""
        if not hasattr(_thread_local, 'zarr_cache'):
            _thread_local.zarr_cache = {}
        cache_key = path
        if cache_key not in _thread_local.zarr_cache:
            # Open directly from path (no fsspec mapper) with consolidated=False
            # to avoid zarr v3 incompatibility with v2 consolidated metadata
            _thread_local.zarr_cache[cache_key] = xr.open_zarr(
                path, consolidated=False, chunks={}
            )
        return _thread_local.zarr_cache[cache_key]

    def _load_fields(self, pid, fields, tkeys, mask_keys, mid_t=None):
        """Optimized field loading with caching"""
        if mid_t is None:
            mid_t = self.mid_timestep
        vars, masks = [], []
        for fld, tk, mask_key in zip(fields, tkeys, mask_keys):
            # Use cached zarr opening
            if "fullt" in fld:
                path = f"{self.data_dir}/{fld}/{pid}.zarr"
                d = self._get_cached_zarr_dataset(path, threading.get_ident())
                if self.time_indices is not None:
                    d = self._pick_times_via_slice(d, self.time_indices)
                else:
                    time_slice = slice(mid_t - self.dtime*(self.N_t//2),
                                          mid_t + self.dtime*(self.N_t//2 + self.N_t%2),
                                          self.dtime)
                    d = d.isel(time=time_slice)
            else:
                path = f"{self.data_dir}/{fld}_allpatches.zarr"
                ds = self._get_cached_zarr_dataset(path, threading.get_ident())
                d = ds.loc[{"patch": int(pid)}]
                if self.time_indices is not None:
                    d = self._pick_times_via_slice(d, self.time_indices)
                else:
                    d = d.isel(time=slice(mid_t - self.N_t//2,
                                          mid_t + self.N_t//2 + self.N_t%2))
            if isinstance(d, xr.Dataset):
                d = next(iter(d.data_vars.values()))
            # Apply transform — pass mid_t so seasonal transforms use the
            # correct (possibly jittered) time window for climatology lookup.
            ten = self.transforms[tk](d, mid_t=mid_t)
            mask = self._mask_dispatch(mask_key, pid, ten.shape)
            vars.append(ten * mask)
            masks.append(mask)
        return torch.stack(vars, 1), torch.stack(masks, 1)

    def _mask_dispatch(self, mask_key, pid, shape):
        if (mask_key is None) or ("None" in mask_key):
            return torch.ones(shape, dtype=torch.float32)
        if "null_field" in mask_key.lower():
            return torch.zeros(shape, dtype=torch.float32)
        elif "swot" in mask_key.lower():
            sampling = "all"
            version = "random"
            if "calval" in mask_key.lower():
                version = "calval"
            if "science" in mask_key.lower():
                version = "science"
            if "cycle" in mask_key.lower():
                version = "cycle"
            if "central" in mask_key.lower():
                sampling = "central"
            if "random" in mask_key.lower():
                sampling = "random"
            if "nadir" in mask_key.lower():
                result = (self._get_swot_mask(pid, version, sampling) + 
                         self._get_nadir_mask(pid)) > 0
            else:
                result = self._get_swot_mask(pid, version, sampling)
        elif "nadir" in mask_key.lower():
            result = self._get_nadir_mask(pid)
        elif "cloud_rho" in mask_key.lower():
            result = self._get_cloud_rho_mask_optimized()
        else:
            raise ValueError(f"Unknown mask type: {mask_key}")
            
        if self.time_loading:
            print(f"[Timer] Mask '{mask_key}' generated")
        return result

    def _get_cloud_rho_mask_optimized(self):
        """Heavily optimized cloud mask generation"""
        if hasattr(_thread_local, 'cloud_selections') and _thread_local.cloud_selections:
            # Use pre-computed selections
            masks = []
            # Random choice from list of tuples - sample indices first
            selection_indices = np.random.choice(len(_thread_local.cloud_selections), size=self.N_t, replace=True)
            selections = [_thread_local.cloud_selections[i] for i in selection_indices]
            # Batch process masks
            current_pid = None
            current_ds = None
            for pid2, patch_timestep in selections:
                # Only reload dataset if patch changes
                if current_pid != pid2:
                    cloud_path = _thread_local.cloud_mask_mapper[pid2]
                    current_ds = xr.open_zarr(cloud_path, consolidated=False)
                    current_pid = pid2
                # Direct numpy operation for speed
                sst_data = current_ds.sst_filtered_q5.isel(time=patch_timestep).values
                mask = ~np.isnan(sst_data)
                masks.append(torch.from_numpy(mask.astype(np.float32)))
            return torch.stack(masks)
        else:
            # Fallback to original method but optimized
            return self._get_cloud_rho_mask_fallback()

    def _get_cloud_rho_mask_fallback(self):
        """Fallback method with some optimizations"""
        cc = _thread_local.cloud_catalog_rho
        masks = []
        # Pre-generate all random indices
        random_indices = np.random.randint(0, len(cc.i_time), size=self.N_t)
        for idx in random_indices:
            samp = cc.isel(i_time=idx)
            pid2 = str(int(samp.patch_id.values)).zfill(3)
            cloud_path = _thread_local.cloud_mask_mapper[pid2]
            d = xr.open_zarr(cloud_path, consolidated=False)
            m = ~np.isnan(d.sst_filtered_q5.isel(time=int(samp.patch_timestep)).values)
            masks.append(torch.from_numpy(m.astype(np.float32)))
        return torch.stack(masks)

    def _get_swot_mask(self, pid, version, sampling):
        """Optimized SWOT mask generation"""
        if self.regrid_SWOT:
            try:
                import interp_utils  # lazy — only needed for SWOT regridding
            except ImportError as e:
                raise ImportError(
                    "regrid_SWOT=True needs `interp_utils`, which lives in the "
                    "separate NYU SWOT-data-analysis repo and is not a "
                    "dependency of this project. Either put that repo on "
                    "PYTHONPATH, or set regrid_SWOT=False to use the "
                    "pre-computed SWOT masks under data_dir instead."
                ) from e
            sw_corner, ne_corner = [-154.5, 35.3], [-147.5, 42.3]
            lat_max, lat_min, l_step, lon_i = 9000, 2000, 4, np.random.randint(5)
            lon = np.random.uniform(sw_corner[0], ne_corner[0])
            lat = np.random.uniform(sw_corner[1], ne_corner[1])
            ds = np.random.choice(_thread_local.swot_ds)
            m0 = interp_utils.grid_everything(
                _thread_local.swot_ds[0].ssha, lat=lat, lon=lon,
                n=self.N, L_x=self.L_x, L_y=self.L_y).values
            m1 = interp_utils.grid_everything(
                _thread_local.swot_ds[1].ssha, lat=lat, lon=lon,
                n=self.N, L_x=self.L_x, L_y=self.L_y).values
            m01 = np.stack([m0, m1])
        elif version == "cycle":
            # The science phase generally consists of 5-7 12-hrly passes moving East-West
            # pick one at random here for sampling / training
            m_science = _thread_local.swot_science_cycle_npy[np.random.randint(len(_thread_local.swot_science_cycle_npy))]
            mask = np.zeros([self.N_t] + list(m_science.shape)[-2:])
            center_mask, center_science, = len(mask)//2, len(m_science)//2
            if len(mask) >= len(m_science): 
                # Science fits within mask time length
                mask_0 = center_mask - (len(m_science)//2)
                mask_1 = mask_0 + len(m_science)
                mask[mask_0:mask_1] += (m_science > 0)
            else:  
                # The science phase time series is larger than the mask length,
                # Trim the science phase mask to fit the ssh mask
                m_science_0 = center_science - (len(mask) //2)
                m_science_1 = m_science_0 + len(mask)
                mask += (m_science[m_science_0:m_science_1] > 0)
            return torch.from_numpy(mask)
        elif version == "science":
            # The science phase generally consists of 5-7 12-hrly passes moving East-West
            # pick one at random here for sampling / training
            m_science = _thread_local.swot_science_npy[np.random.randint(len(_thread_local.swot_science_npy))]
            mask = np.zeros([self.N_t] + list(m_science.shape)[-2:])
            center_mask, center_science, = len(mask)//2, len(m_science)//2
            if len(mask) >= len(m_science): 
                # Science fits within mask time length
                mask_0 = center_mask - (len(m_science)//2)
                mask_1 = mask_0 + len(m_science)
                mask[mask_0:mask_1] += (m_science > 0)
            else:  
                # The science phase time series is larger than the mask length,
                # Trim the science phase mask to fit the ssh mask
                m_science_0 = center_science - (len(mask) //2)
                m_science_1 = m_science_0 + len(mask)
                mask += (m_science[m_science_0:m_science_1] > 0)
            return torch.from_numpy(mask)
        else:
            i_rand = np.random.randint(64, 225-64)
            j_rand = np.random.randint(128, 800-64)
            m01 = _thread_local.swot_npy[:, j_rand-64:j_rand+64, i_rand-64:i_rand+64]
        if np.random.randint(2) < 1:
            m01 = m01[::-1, ...]
        if sampling == "central":
            mask = np.zeros([self.N_t] + list(m01.shape)[-2:], dtype=np.float32)
            mask[self.N_t//2, :, :] = m01[0]
        elif sampling == "all":
            if self.N_t > 1:
                mask_broadcast = np.broadcast_to(m01, (self.N_t//2 + self.N_t%2, 2, 128, 128))
                mask = mask_broadcast.reshape(self.N_t + self.N_t%2, 128, 128)[:self.N_t]
            else:
                mask = m01[np.random.randint(1)]
                mask = mask.astype(np.float32)
        return torch.from_numpy(mask)

    def _get_nadir_mask(self, patch_ID, version="random", sample_time="1D"):
        """Optimized nadir mask generation"""
        try:
            rand_index = np.random.randint(422)
            path = f"{self.data_dir}/copernicus_nadir_SSH_daily/{rand_index:03}.zarr"
            da = self._get_cached_zarr_dataset(path, threading.get_ident())
            random_tile = da.sla_filtered
        except Exception as e:
            fallback_path = f"{self.data_dir}/copernicus_nadir_SSH_daily/002.zarr"
            da = self._get_cached_zarr_dataset(fallback_path, threading.get_ident())
            if self.time_loading:
                print(f"BAD MAPPER {rand_index} Exception: {e}")
            random_tile = da.sla_filtered
        # Temporal downsampling + slicing
        time_len = len(random_tile.time)
        mid = np.random.randint(self.N_t // 2, time_len - self.N_t // 2)
        sliced = random_tile.isel(time=slice(mid - self.N_t//2, mid + self.N_t//2 + self.N_t%2))        
        # Optimized mask computation
        mask_values = np.where(sliced.values > 0, 1.0, 0.0).astype(np.float32)
        return torch.from_numpy(mask_values)


