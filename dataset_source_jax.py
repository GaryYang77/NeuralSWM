# -*- coding: utf-8 -*-

import json
import logging
import os
import re
import shutil
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from utils.era5_window import (
    Era5FieldSource,
    Era5WindowPrefetcher,
    era5_time_chunk,
    era5_window_bounds,
    load_era5_window,
)

# Silence non-critical backend warnings from xarray/cfgrib during dataset reads.
warnings.filterwarnings("ignore")

# netCDF4/HDF5 access is process-global and can fail under concurrent reads/writes
# across threads, even when files differ. Serialize runtime NC I/O in streaming paths.
NETCDF_IO_LOCK = threading.RLock()
logger = logging.getLogger(__name__)


def _to_float32_array(value):
    return np.asarray(value, dtype=np.float32)


def _to_bool_array(value):
    return np.asarray(value, dtype=bool)


def _convert_longitude_values(values, target_is_360):
    if target_is_360:
        return np.mod(values, 360.0)
    return ((values + 180.0) % 360.0) - 180.0


def _convert_dataset_longitude(dataset, target_is_360):
    lon_key = 'lon' if 'lon' in dataset.coords else 'longitude' if 'longitude' in dataset.coords else None
    if lon_key is None:
        raise KeyError("Dataset missing longitude coordinate")
    new_lon = _convert_longitude_values(dataset[lon_key].values, target_is_360)
    return dataset.assign_coords({lon_key: new_lon}).sortby(lon_key)


def _validate_spatial_bounds(lon_bounds, lat_bounds):
    lon = None
    if lon_bounds is not None:
        lon = tuple(float(value) for value in lon_bounds)
        if len(lon) != 2 or not np.all(np.isfinite(lon)):
            raise ValueError("--lon requires two finite values")
        if lon[0] >= lon[1]:
            raise ValueError(
                "Longitude bounds must be a continuous increasing interval; "
                "regions crossing the +/-180-degree seam are not supported"
            )
        canonical_lon = _convert_longitude_values(np.asarray(lon), target_is_360=False)
        if canonical_lon[0] >= canonical_lon[1]:
            raise ValueError("Longitude bounds crossing the +/-180-degree seam are not supported")

    lat = None
    if lat_bounds is not None:
        lat = tuple(float(value) for value in lat_bounds)
        if len(lat) != 2 or not np.all(np.isfinite(lat)):
            raise ValueError("--lat requires two finite values")
        lat = (min(lat), max(lat))
        if lat[0] == lat[1]:
            raise ValueError("Latitude bounds must span a non-zero interval")
    return lon, lat


def _apply_spatial_bounds(lon_min, lon_max, lat_min, lat_max, lon_bounds, lat_bounds, target_is_360):
    if lon_bounds is None and lat_bounds is None:
        return lon_min, lon_max, lat_min, lat_max

    req_lon_min, req_lon_max = lon_min, lon_max
    if lon_bounds is not None:
        requested_lon = _convert_longitude_values(np.asarray(lon_bounds), target_is_360)
        if requested_lon[0] >= requested_lon[1]:
            raise ValueError(
                "Requested longitude interval crosses the dataset longitude seam; "
                "seam-crossing regions are not supported"
            )
        req_lon_min, req_lon_max = requested_lon
    req_lat_min, req_lat_max = lat_bounds if lat_bounds is not None else (lat_min, lat_max)
    tolerance = 1e-6
    if (
        req_lon_min < lon_min - tolerance
        or req_lon_max > lon_max + tolerance
        or req_lat_min < lat_min - tolerance
        or req_lat_max > lat_max + tolerance
    ):
        raise ValueError(
            "Requested lon/lat region is not fully covered by the shared spectrum/forcing grid: "
            f"requested lon=[{req_lon_min}, {req_lon_max}], lat=[{req_lat_min}, {req_lat_max}]; "
            f"available lon=[{lon_min}, {lon_max}], lat=[{lat_min}, {lat_max}]"
        )
    return float(req_lon_min), float(req_lon_max), float(req_lat_min), float(req_lat_max)


def _prepare_altimetry_dataset(dataset, target_is_360):
    rename_map = {}
    if 'longitude' in dataset.coords:
        rename_map['longitude'] = 'lon'
    if 'latitude' in dataset.coords:
        rename_map['latitude'] = 'lat'
    if rename_map:
        dataset = dataset.rename(rename_map)
    required_coords = {'time', 'lon', 'lat'}
    if 'swh' not in dataset or not required_coords.issubset(dataset.coords):
        raise ValueError("Altimetry NetCDF must contain swh(time, latitude, longitude)")
    dataset = _convert_dataset_longitude(dataset, target_is_360)
    return dataset.sortby('lat')


def _validate_altimetry_coverage(path, time_index, target_is_360):
    with xr.open_dataset(path) as opened:
        dataset = _prepare_altimetry_dataset(opened, target_is_360)
        alt_times = pd.DatetimeIndex(dataset['time'].values)
        if alt_times.empty:
            raise ValueError(f"Altimetry NetCDF has no timestamps: {path}")
        requested_start = pd.Timestamp(time_index[0])
        requested_end = pd.Timestamp(time_index[-1])
        if requested_start < alt_times.min() or requested_end > alt_times.max():
            raise ValueError(
                "Altimetry NetCDF does not cover the requested source window: "
                f"requested=[{requested_start}, {requested_end}], "
                f"available=[{alt_times.min()}, {alt_times.max()}]"
            )


def _load_altimetry_targets(dataset, timestamps, spec_lon, spec_lat):
    values = (
        dataset['swh']
        .sel(time=pd.DatetimeIndex(timestamps))
        .reindex(lon=np.asarray(spec_lon), lat=np.asarray(spec_lat))
        .transpose('time', 'lon', 'lat')
        .values
    )
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if valid.shape[1] > 0:
        valid[:, 0, :] = False
        valid[:, -1, :] = False
    if valid.shape[2] > 0:
        valid[:, :, 0] = False
        valid[:, :, -1] = False
    return values, valid


E2E_PRECACHE_FORMAT_VERSION = 1


def _canonical_path(path):
    return os.path.abspath(os.path.expanduser(str(path)))


def _sanitize_cache_tag(value):
    text = str(value).strip()
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text.lower() or "unknown"


def _timestamp_tag(timestamp):
    return pd.Timestamp(timestamp).strftime("%Y%m%d%H")


def _hourly_cache_filename(timestamp):
    return f"cache_{pd.Timestamp(timestamp).strftime('%Y_%m_%d_%H')}.npz"


def _infer_region_tag(spectrum_dir):
    path = Path(str(spectrum_dir)).resolve()
    name = path.name
    if name.startswith("wave_spectrum_nc_") and path.parent.name:
        name = path.parent.name
    return _sanitize_cache_tag(name)


def _infer_nc_source_tag(path, kind):
    stem = Path(str(path)).stem
    if "era5" in stem.lower():
        return f"ERA5{kind}"
    return _sanitize_cache_tag(stem)


def make_e2e_pre_cache_name(spectrum_dir, wave_nc, wind_nc, start_date, end_date):
    region_tag = _infer_region_tag(spectrum_dir)
    wave_tag = _infer_nc_source_tag(wave_nc, "wave")
    wind_tag = _infer_nc_source_tag(wind_nc, "wind")
    return f"{region_tag}_{wave_tag}_{wind_tag}_{_timestamp_tag(start_date)}-{_timestamp_tag(end_date)}"


def resolve_e2e_pre_cache_root(pre_cache_root=None):
    if pre_cache_root:
        return _canonical_path(pre_cache_root)
    return _canonical_path(Path(__file__).resolve().parent.parent / "e2e_cache")


def resolve_e2e_pre_cache_dir(
    *,
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    pre_cache_root=None,
    pre_cache_name=None,
):
    root = resolve_e2e_pre_cache_root(pre_cache_root)
    name = pre_cache_name or make_e2e_pre_cache_name(spectrum_dir, wave_nc, wind_nc, start_date, end_date)
    return os.path.join(root, name)


def find_e2e_pre_cache_dir(
    *,
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    pre_cache_root=None,
    rescale_forcings=False,
    norm_stats_path=None,
    require_start_coverage=True,
):
    root = resolve_e2e_pre_cache_root(pre_cache_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"E2E pre-cache root does not exist: {root}")
    requested_start = pd.Timestamp(start_date)
    requested_end = pd.Timestamp(end_date)
    actual_sources = _build_e2e_source_manifest(
        spectrum_dir,
        wave_nc,
        wind_nc,
        norm_stats_path=norm_stats_path if rescale_forcings else None,
    )
    candidates = []
    for name in sorted(os.listdir(root)):
        cache_dir = os.path.join(root, name)
        manifest_path = os.path.join(cache_dir, "manifest.json")
        if not os.path.isdir(cache_dir) or not os.path.exists(manifest_path):
            continue
        try:
            manifest = _read_json(manifest_path)
            if manifest.get("format_version") != E2E_PRECACHE_FORMAT_VERSION:
                continue
            if manifest.get("status") != "complete":
                continue
            if manifest.get("sources") != actual_sources:
                continue
            if bool(manifest.get("preprocessing", {}).get("rescale_forcings")) != bool(rescale_forcings):
                continue
            coverage = manifest.get("coverage", {})
            cache_start = pd.Timestamp(coverage.get("start"))
            cache_end = pd.Timestamp(coverage.get("end"))
            if requested_end > cache_end:
                continue
            if require_start_coverage and requested_start < cache_start:
                continue
            if require_start_coverage:
                candidates.append((int(coverage.get("time_count", 0)), str(cache_start), cache_dir))
            else:
                candidates.append((str(cache_start), int(coverage.get("time_count", 0)), cache_dir))
        except Exception:
            continue
    if not candidates:
        raise FileNotFoundError(
            "No compatible E2E pre-cache found under "
            f"{root} for requested coverage [{requested_start}, {requested_end}]"
        )
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][2]


def _file_fingerprint(path):
    full = _canonical_path(path)
    stat = os.stat(full)
    return {
        "path": full,
        "size": int(stat.st_size),
        "mtime": float(stat.st_mtime),
    }


def _spectrum_dir_fingerprint(path):
    full = _canonical_path(path)
    file_count = 0
    total_size = 0
    latest_mtime = 0.0
    for root, _dirs, files in os.walk(full):
        for name in files:
            if not name.endswith((".nc", ".grib")):
                continue
            file_count += 1
            file_path = os.path.join(root, name)
            stat = os.stat(file_path)
            total_size += int(stat.st_size)
            latest_mtime = max(latest_mtime, float(stat.st_mtime))
    return {
        "path": full,
        "file_count": int(file_count),
        "total_size": int(total_size),
        "latest_mtime": float(latest_mtime),
    }


def _build_e2e_source_manifest(spectrum_dir, wave_nc, wind_nc, norm_stats_path=None):
    sources = {
        "spectrum_dir": _spectrum_dir_fingerprint(spectrum_dir),
        "wave_nc": _file_fingerprint(wave_nc),
        "wind_nc": _file_fingerprint(wind_nc),
    }
    if norm_stats_path:
        sources["norm_stats_path"] = _file_fingerprint(norm_stats_path)
    else:
        sources["norm_stats_path"] = None
    return sources


def _source_fingerprints_match(expected, actual):
    return expected == actual


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _static_array_equal(left, right):
    return np.array_equal(np.asarray(left), np.asarray(right))


def _max_abs_diff(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape:
        return float("inf")
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


class WaveSequenceDataset:
    def __init__(self, 
                 spectrum_root_dir,
                 wave_nc_path,
                 wind_nc_path,
                 indices,
                 time_index,
                 lead_time=1,
                 rescale_forcings=False,
                 norm_stats_path=None,
                 sparse_mask_path=None,
                 lon=None,
                 lat=None,
                 altimetry_nc_path=None):
        
        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.wave_nc_path = wave_nc_path
        self.wind_nc_path = wind_nc_path
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.norm_stats_path = norm_stats_path
        self.sparse_mask_path = sparse_mask_path
        self.lon_bounds, self.lat_bounds = _validate_spatial_bounds(lon, lat)
        self.altimetry_nc_path = altimetry_nc_path

        self._initialize_runtime_state()

    def _initialize_runtime_state(self):
        self.ds_wave = None
        self.ds_wind = None
        self.sparse_mask_ds = None
        self.ds_altimetry = None

        # Build a spectrum file index that supports both GRIB and hourly NC layouts.
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Load optional forcing normalization metadata.
        self.norm_factors = None
        if self.rescale_forcings and self.norm_stats_path:
            with open(self.norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)
            print(f"Dataset: Loaded norm stats from {self.norm_stats_path}")

        # Pre-compute spatial overlap and selection slices once per dataset instance.
        self._align_spatial_grids()
        if self.altimetry_nc_path:
            _validate_altimetry_coverage(
                self.altimetry_nc_path,
                self.time_index,
                self._forcing_target_is_360,
            )

    def __getstate__(self):
        state = dict(self.__dict__)
        state['ds_wave'] = None
        state['ds_wind'] = None
        state['sparse_mask_ds'] = None
        state['ds_altimetry'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.ds_wave = None
        self.ds_wind = None
        self.sparse_mask_ds = None
        self.ds_altimetry = None
        if 'spec_mode' not in state or 's_lon_slice' not in state:
            self._initialize_runtime_state()

    def _detect_and_build_spec_map(self):
        """Detect the spectrum storage layout and build a lightweight file index."""
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))

        # Direct year directory: wave_spectrum_nc_YYYY
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]

        # Year directory that already contains day folders.
        try:
            day_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                day_path = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(day_path)):
                    return 'nc', {}, [root]
        except Exception:
            pass

        # Parent directory containing multiple wave_spectrum_nc_YYYY folders.
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)

        # Fall back to the monthly GRIB directory structure.
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3])
                            m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        """Compute the shared spatial window and slices for spectra and forcings."""
        print("Dataset: Aligning spatial grids (ERA5 Raw vs GRIB)...")

        with xr.open_dataset(self.wave_nc_path) as ds_wave, xr.open_dataset(self.wind_nc_path) as ds_wind:
            # ERA5 wave grid is the 0.5-degree reference grid.
            raw_lat = ds_wave['latitude'].values
            raw_lon = ds_wave['longitude'].values
            wind_lon = ds_wind['longitude'].values
            wind_lat = ds_wind['latitude'].values
        
        # Probe a single spectrum file to recover the spectral grid.
        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords: ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords: ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            # NC: 找到任意一个小时文件取 lon/lat
            sample_file = None
            # 遍历年度目录，找第一天目录下的第一个 nc
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = [d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))]
                day_dirs.sort()
                for d in day_dirs:
                    files = [f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')]
                    files.sort()
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file, decode_timedelta=False) as ds_spec:
                if 'longitude' in ds_spec.coords: ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords: ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))

        # Persist spectrum coords for downstream use
        self.spec_lon_full = s_lon
        self.spec_lat_full = s_lat

        # Match longitude conventions before computing the spatial overlap.
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        self._convert_forcing_longitudes = forc_is_360 != target_is_360
        self._forcing_target_is_360 = target_is_360
        
        if self._convert_forcing_longitudes:
            print(f"  - Logic Mismatch detected: Spec(>180? {target_is_360}) vs Forcing(>180? {forc_is_360})")
            print("  - Converting Forcings Longitude to match Spectrum...")

            raw_lon = _convert_longitude_values(raw_lon, target_is_360)
            wind_lon = _convert_longitude_values(wind_lon, target_is_360)
            print("  - Conversion complete.")
        else:
            print("  - Longitude conventions match.")

        # Compute the spatial overlap on the wave grid.
        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))

        lon_min, lon_max, lat_min, lat_max = _apply_spatial_bounds(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            self.lon_bounds,
            self.lat_bounds,
            target_is_360,
        )

        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        print(f"  - Overlap: Lon [{lon_min}, {lon_max}], Lat [{lat_min}, {lat_max}]")

        # Cache aligned coordinates for downstream model setup.
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.spec_lon_aligned = self.spec_lon_full[(self.spec_lon_full >= lon_min) & (self.spec_lon_full <= lon_max)]
        self.spec_lat_aligned = self.spec_lat_full[(self.spec_lat_full >= lat_min) & (self.spec_lat_full <= lat_max)]
        if self.spec_lon_aligned.size == 0:
            self.spec_lon_aligned = self.spec_lon_full
        if self.spec_lat_aligned.size == 0:
            self.spec_lat_aligned = self.spec_lat_full
        # Expose aligned coords for downstream (e.g., training env setup)
        self.spec_lon = self.spec_lon_aligned
        self.spec_lat = self.spec_lat_aligned

        # Build selection slices for spectra, wave forcings, and wind forcings.
        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)

        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        
        # Wind uses the 0.25-degree grid, so we keep a dedicated slice.
        self.u_lon_slice = self._make_slice(wind_lon, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(wind_lat, lat_min, lat_max)

    def _ensure_runtime_state(self):
        if self.ds_wave is None:
            self.ds_wave = xr.open_dataset(self.wave_nc_path)
            if getattr(self, '_convert_forcing_longitudes', False):
                self.ds_wave = _convert_dataset_longitude(self.ds_wave, self._forcing_target_is_360)
        if self.ds_wind is None:
            self.ds_wind = xr.open_dataset(self.wind_nc_path)
            if getattr(self, '_convert_forcing_longitudes', False):
                self.ds_wind = _convert_dataset_longitude(self.ds_wind, self._forcing_target_is_360)
        if self.sparse_mask_path and self.sparse_mask_ds is None:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)
            print(f"Dataset: Using sparse mask from {self.sparse_mask_path}")
        if self.altimetry_nc_path and self.ds_altimetry is None:
            opened = xr.open_dataset(self.altimetry_nc_path)
            self.ds_altimetry = _prepare_altimetry_dataset(opened, self._forcing_target_is_360)

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]: # Descending
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        """根据时间戳返回谱数据文件路径（支持 GRIB 与 NC）。"""
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            # NC 结构：<nc_year_root>/<yyyymmdd>/wave_spectrum_{YYYY_MM_DD}_{HH}.nc
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        """从 nc 年度根目录列表中选出对应年份的根目录，或回退第一个。"""
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors: return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    def __getitem__(self, idx):
        self._ensure_runtime_state()
        global_idx = self.indices[idx]
        
        # Load the input spectrum and future target spectra for this sample.
        spec_frames = []
        for i in range(self.lead_time + 1):
            ts = self.time_index[global_idx + i]
            path = self._get_spec_path(ts)
            frame_val = None
            
            if path and os.path.exists(path):
                try:
                    if self.spec_mode == 'grib':
                        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                            if 'longitude' in ds.coords: ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords: ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            slice_data = ds_crop.sel(time=ts, method='nearest')
                            frame_val = 10 ** slice_data['d2fd'].values
                    else:
                        with xr.open_dataset(path, decode_timedelta=False) as ds:
                            if 'longitude' in ds.coords: ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords: ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            # 单小时 nc 文件不含 time 维，直接取值
                            frame_val = 10 ** ds_crop['d2fd'].values
                except:
                    pass
            
            if frame_val is None:
                raise RuntimeError(f"Missing spectrum data for {ts}")
            spec_frames.append(frame_val)
            
        spec_seq = np.stack(spec_frames, axis=0) # [T, Lat, Lon, D, F]
        spec_seq = spec_seq.transpose(0,4,3,1,2)
        
        spec_input = spec_seq[0]
        spec_label = spec_seq[1:]

        # Read ERA5 forcings and reproduce the legacy preprocessing pipeline.
        start_time = self.time_index[global_idx]
        end_time = self.time_index[global_idx + self.lead_time - 1]
        
        time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'
        wave_subset = self.ds_wave['wmb'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.w_lon_slice,
            latitude=self.w_lat_slice
        )
        bathy_raw = wave_subset.values 
        
        wind_subset_u = self.ds_wind['u10'].sel(
            **{time_var: slice(start_time, end_time)}, 
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice
        )
        wind_subset_v = self.ds_wind['v10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice
        )
        u_raw = wind_subset_u.values
        v_raw = wind_subset_v.values
        
        # Match the legacy forcing pipeline: downsample wind to the wave grid.
        u_down = u_raw[:, ::2, ::2]
        v_down = v_raw[:, ::2, ::2]
        
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]
        
        bathy_trans = bathy_raw.transpose(0, 2, 1)
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)
        
        mask_wmb = np.isnan(bathy_trans)
        mask_wind = np.isnan(u_trans)
        mask_invalid = (mask_wmb | mask_wind)
        
        bathy_final = bathy_trans.copy()
        u_final = u_trans.copy()
        v_final = v_trans.copy()
        
        bathy_final[mask_invalid] = 0
        u_final[mask_invalid] = 0
        v_final[mask_invalid] = 0
        
        mask_out = (~mask_invalid).astype(bool)
        mask_out_static = mask_out[0]
        
        # Align forcings to the spectrum grid when slicing yields off-by-one sizes.
        if bathy_final.shape[1:] != spec_input.shape[0:2]:
            import scipy.ndimage
            target_shape = spec_input.shape[0:2]
            
            def resize_t(arr):
                zoom = (1, target_shape[0]/arr.shape[1], target_shape[1]/arr.shape[2])
                return scipy.ndimage.zoom(arr, zoom, order=0)
            
            bathy_final = resize_t(bathy_final)
            u_final = resize_t(u_final)
            v_final = resize_t(v_final)
            
            zoom_mask = (target_shape[0]/mask_out_static.shape[0], target_shape[1]/mask_out_static.shape[1])
            mask_out_static = scipy.ndimage.zoom(mask_out_static.astype(float), zoom_mask, order=0).astype(bool)

        # Normalize winds only when requested by the caller.
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')
            
        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)
        
        spec_input = np.expand_dims(spec_input, axis=0)
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1)
        
        if self.sparse_mask_ds:
            s_mask = mask_final.copy() 
        else:
            s_mask = mask_final.copy()
            
        # Return label timestamps alongside the arrays for downstream logging.
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        result = (
            _to_float32_array(spec_input),
            _to_float32_array(forcings),
            _to_float32_array(bathy_final),
            _to_float32_array(spec_label),
            _to_bool_array(mask_final),
            _to_bool_array(s_mask),
            time_strs
        )
        if self.ds_altimetry is not None:
            altimetry_swh, altimetry_mask = _load_altimetry_targets(
                self.ds_altimetry,
                ts_slice,
                self.spec_lon,
                self.spec_lat,
            )
            result += (_to_float32_array(altimetry_swh), _to_bool_array(altimetry_mask))
        return result

    def __len__(self):
        return len(self.indices)

    def close(self):
        if getattr(self, 'ds_altimetry', None) is not None:
            self.ds_altimetry.close()
            self.ds_altimetry = None
        if getattr(self, 'sparse_mask_ds', None) is not None:
            self.sparse_mask_ds.close()
            self.sparse_mask_ds = None
        if getattr(self, 'ds_wave', None) is not None:
            self.ds_wave.close()
            self.ds_wave = None
        if getattr(self, 'ds_wind', None) is not None:
            self.ds_wind.close()
            self.ds_wind = None

    def clone_for_worker(self, worker_id=0):
        clone = type(self).__new__(type(self))
        clone.__dict__.update(self.__getstate__())
        clone.ds_wave = None
        clone.ds_wind = None
        clone.sparse_mask_ds = None
        clone.ds_altimetry = None
        return clone

    def max_process_workers(self):
        return None


class WaveInferDataset:
    def __init__(
        self,
        spectrum_root_dir,
        wave_nc_path,
        wind_nc_path,
        indices,
        time_index,
        lead_time=1,
        rescale_forcings=False,
        norm_stats_path=None,
        sparse_mask_path=None,
        lon=None,
        lat=None,
        altimetry_nc_path=None,
    ):
        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.wave_nc_path = wave_nc_path
        self.wind_nc_path = wind_nc_path
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.norm_stats_path = norm_stats_path
        self.sparse_mask_path = sparse_mask_path
        self.lon_bounds, self.lat_bounds = _validate_spatial_bounds(lon, lat)
        self.altimetry_nc_path = altimetry_nc_path

        self._initialize_runtime_state()

    def _initialize_runtime_state(self):
        self.ds_wave = None
        self.ds_wind = None
        self.sparse_mask_ds = None
        self.ds_altimetry = None

        # Build a spectrum file index that supports both GRIB and hourly NC layouts.
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Load optional forcing normalization metadata.
        self.norm_factors = None
        if self.rescale_forcings and self.norm_stats_path:
            with open(self.norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)

        # Pre-compute spatial overlap and selection slices once per dataset instance.
        self._align_spatial_grids()
        if self.altimetry_nc_path:
            _validate_altimetry_coverage(
                self.altimetry_nc_path,
                self.time_index,
                self._forcing_target_is_360,
            )

    def __getstate__(self):
        state = dict(self.__dict__)
        state['ds_wave'] = None
        state['ds_wind'] = None
        state['sparse_mask_ds'] = None
        state['ds_altimetry'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.ds_wave = None
        self.ds_wind = None
        self.sparse_mask_ds = None
        self.ds_altimetry = None
        if 'spec_mode' not in state or 's_lon_slice' not in state:
            self._initialize_runtime_state()

    def _detect_and_build_spec_map(self):
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))
        # Direct NC year dir
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]
        # Year dir with day folders
        try:
            day_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                p = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(p)):
                    return 'nc', {}, [root]
        except Exception:
            pass
        # Upper dir containing year dirs
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)
        # Fallback to GRIB monthly dir map (or direct monthly dir with .grib files)
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3]); m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        with xr.open_dataset(self.wave_nc_path) as ds_wave, xr.open_dataset(self.wind_nc_path) as ds_wind:
            raw_lat = ds_wave['latitude'].values
            raw_lon = ds_wave['longitude'].values
            wind_lon = ds_wind['longitude'].values
            wind_lat = ds_wind['latitude'].values

        # Probe one sample to get spectrum lon/lat
        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            sample_file = None
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = [d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))]
                day_dirs.sort()
                for d in day_dirs:
                    files = [f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')]
                    files.sort()
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file, decode_timedelta=False) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        # Keep the current demo layout unchanged; only inspect the conventions.
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        self._convert_forcing_longitudes = forc_is_360 != target_is_360
        self._forcing_target_is_360 = target_is_360

        if self._convert_forcing_longitudes:
            raw_lon = _convert_longitude_values(raw_lon, target_is_360)
            wind_lon = _convert_longitude_values(wind_lon, target_is_360)

        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))
        lon_min, lon_max, lat_min, lat_max = _apply_spatial_bounds(
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            self.lon_bounds,
            self.lat_bounds,
            target_is_360,
        )
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        self.spec_lon = s_lon[(s_lon >= lon_min) & (s_lon <= lon_max)]
        self.spec_lat = s_lat[(s_lat >= lat_min) & (s_lat <= lat_max)]

        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        self.u_lon_slice = self._make_slice(wind_lon, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(wind_lat, lat_min, lat_max)

    def _ensure_runtime_state(self):
        if self.ds_wave is None:
            self.ds_wave = xr.open_dataset(self.wave_nc_path)
            if getattr(self, '_convert_forcing_longitudes', False):
                self.ds_wave = _convert_dataset_longitude(self.ds_wave, self._forcing_target_is_360)
        if self.ds_wind is None:
            self.ds_wind = xr.open_dataset(self.wind_nc_path)
            if getattr(self, '_convert_forcing_longitudes', False):
                self.ds_wind = _convert_dataset_longitude(self.ds_wind, self._forcing_target_is_360)
        if self.sparse_mask_path and self.sparse_mask_ds is None:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)
        if self.altimetry_nc_path and self.ds_altimetry is None:
            opened = xr.open_dataset(self.altimetry_nc_path)
            self.ds_altimetry = _prepare_altimetry_dataset(opened, self._forcing_target_is_360)

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]:
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors:
            return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    def __getitem__(self, idx):
        self._ensure_runtime_state()
        global_idx = self.indices[idx]

        # Load the input spectrum and future target spectra for this sample.
        spec_frames = []
        for i in range(self.lead_time + 1):
            ts = self.time_index[global_idx + i]
            path = self._get_spec_path(ts)
            frame_val = None
            if path and os.path.exists(path):
                try:
                    if self.spec_mode == 'grib':
                        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                            if 'longitude' in ds.coords:
                                ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords:
                                ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            slice_data = ds_crop.sel(time=ts, method='nearest')
                            frame_val = 10 ** slice_data['d2fd'].values
                    else:
                        with xr.open_dataset(path, decode_timedelta=False) as ds:
                            if 'longitude' in ds.coords:
                                ds = ds.rename({'longitude': 'lon'})
                            if 'latitude' in ds.coords:
                                ds = ds.rename({'latitude': 'lat'})
                            ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                            frame_val = 10 ** ds_crop['d2fd'].values
                except:
                    pass
            if frame_val is None:
                raise RuntimeError(f"Missing spectrum data for {ts}")
            spec_frames.append(frame_val)

        spec_seq = np.stack(spec_frames, axis=0)
        spec_seq = spec_seq.transpose(0, 4, 3, 1, 2)  # [T, Lon, Lat, D, F]
        spec_input = spec_seq[0]
        spec_label = spec_seq[1:]

        # Read ERA5 forcings and reproduce the legacy preprocessing pipeline.
        start_time = self.time_index[global_idx]
        end_time = self.time_index[global_idx + self.lead_time - 1]
        time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'
        wave_subset = self.ds_wave['wmb'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.w_lon_slice,
            latitude=self.w_lat_slice,
        )
        bathy_raw = wave_subset.values
        wind_subset_u = self.ds_wind['u10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
        )
        wind_subset_v = self.ds_wind['v10'].sel(
            **{time_var: slice(start_time, end_time)},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
        )
        u_raw = wind_subset_u.values
        v_raw = wind_subset_v.values

        # Match the legacy forcing pipeline: downsample wind to the wave grid.
        u_down = u_raw[:, ::2, ::2]
        v_down = v_raw[:, ::2, ::2]
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]
        bathy_trans = bathy_raw.transpose(0, 2, 1)
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)

        mask_wmb = np.isnan(bathy_trans)
        mask_wind = np.isnan(u_trans)
        mask_invalid = (mask_wmb | mask_wind)
        bathy_final = bathy_trans.copy()
        u_final = u_trans.copy()
        v_final = v_trans.copy()
        bathy_final[mask_invalid] = 0
        u_final[mask_invalid] = 0
        v_final[mask_invalid] = 0
        mask_out = (~mask_invalid).astype(bool)
        mask_out_static = mask_out[0]

        # Align forcings to the spectrum grid when slicing yields off-by-one sizes.
        if bathy_final.shape[1:] != spec_input.shape[0:2]:
            import scipy.ndimage
            target_shape = spec_input.shape[0:2]
            def resize_t(arr):
                zoom = (1, target_shape[0]/arr.shape[1], target_shape[1]/arr.shape[2])
                return scipy.ndimage.zoom(arr, zoom, order=0)
            bathy_final = resize_t(bathy_final)
            u_final = resize_t(u_final)
            v_final = resize_t(v_final)
            zoom_mask = (target_shape[0]/mask_out_static.shape[0], target_shape[1]/mask_out_static.shape[1])
            mask_out_static = scipy.ndimage.zoom(mask_out_static.astype(float), zoom_mask, order=0).astype(bool)

        # Normalize winds only when requested by the caller.
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)  # [T, Lon, Lat, 3]

        spec_input = np.expand_dims(spec_input, axis=0)  # [1, Lon, Lat, D, F]
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1)  # [1, Lon, Lat, 1]

        if self.sparse_mask_ds:
            s_mask = mask_final.copy()
        else:
            s_mask = mask_final.copy()

        # Return label timestamps alongside the arrays for downstream logging.
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        result = (
            _to_float32_array(np.nan_to_num(spec_input)),
            _to_float32_array(forcings[0:self.lead_time]),
            _to_float32_array(bathy_final),
            _to_float32_array(np.nan_to_num(spec_label)),
            _to_bool_array(mask_final),
            _to_bool_array(s_mask),
            time_strs,
        )
        if self.ds_altimetry is not None:
            altimetry_swh, altimetry_mask = _load_altimetry_targets(
                self.ds_altimetry,
                ts_slice,
                self.spec_lon,
                self.spec_lat,
            )
            result += (_to_float32_array(altimetry_swh), _to_bool_array(altimetry_mask))
        return result

    def __len__(self):
        return len(self.indices)

    def close(self):
        if getattr(self, 'ds_altimetry', None) is not None:
            self.ds_altimetry.close()
            self.ds_altimetry = None
        if getattr(self, 'sparse_mask_ds', None) is not None:
            self.sparse_mask_ds.close()
            self.sparse_mask_ds = None
        if getattr(self, 'ds_wave', None) is not None:
            self.ds_wave.close()
            self.ds_wave = None
        if getattr(self, 'ds_wind', None) is not None:
            self.ds_wind.close()
            self.ds_wind = None

    def clone_for_worker(self, worker_id=0):
        clone = type(self).__new__(type(self))
        clone.__dict__.update(self.__getstate__())
        clone.ds_wave = None
        clone.ds_wind = None
        clone.sparse_mask_ds = None
        clone.ds_altimetry = None
        return clone

    def max_process_workers(self):
        return None


class MultiRegionWaveSequenceDataset:
    """Wrap multiple regions and expose a unified, shuffled view.

    Allows heterogeneous lon/lat grids; callers must handle per-region shells.
    """

    def __init__(
        self,
        spectrum_root_dirs: dict,
        wave_nc_path: str,
        wind_nc_path: str,
        indices,
        time_index,
        lead_time: int = 1,
        rescale_forcings: bool = False,
        norm_stats_path: str | None = None,
        sparse_mask_path: str | None = None,
        region_order: list[str] | None = None,
    ) -> None:
        super().__init__()
        if not spectrum_root_dirs:
            raise ValueError("spectrum_root_dirs must be a non-empty dict: region -> path")

        self.spectrum_root_dirs = dict(spectrum_root_dirs)
        self.wave_nc_path = wave_nc_path
        self.wind_nc_path = wind_nc_path
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.norm_stats_path = norm_stats_path
        self.sparse_mask_path = sparse_mask_path
        self.region_order = list(region_order) if region_order else None

        self._initialize_runtime_state()

    def _initialize_runtime_state(self):
        self.datasets = {}
        self.region_lon_map = {}
        self.region_lat_map = {}
        self.samples = []

        self.region_names = list(self.region_order) if self.region_order else sorted(self.spectrum_root_dirs.keys())
        self.region_to_idx = {name: i for i, name in enumerate(self.region_names)}

        for name in self.region_names:
            if name not in self.spectrum_root_dirs:
                raise ValueError(f"Region '{name}' missing in spectrum_root_dirs")
            ds = WaveSequenceDataset(
                spectrum_root_dir=self.spectrum_root_dirs[name],
                wave_nc_path=self.wave_nc_path,
                wind_nc_path=self.wind_nc_path,
                indices=self.indices,
                time_index=self.time_index,
                lead_time=self.lead_time,
                rescale_forcings=self.rescale_forcings,
                norm_stats_path=self.norm_stats_path,
                sparse_mask_path=self.sparse_mask_path,
            )
            self.datasets[name] = ds
            self.region_lon_map[name] = np.asarray(ds.spec_lon)
            self.region_lat_map[name] = np.asarray(ds.spec_lat)

        # Flatten region-local pairs into a single index space for batching.
        for name in self.region_names:
            region_len = len(self.datasets[name])
            self.samples.extend([(name, i) for i in range(region_len)])

        # Keep the first-region coordinates for call sites that expect a single grid.
        first_region = self.region_names[0]
        self.spec_lon = self.region_lon_map[first_region]
        self.spec_lat = self.region_lat_map[first_region]

    def __getstate__(self):
        return {
            'spectrum_root_dirs': self.spectrum_root_dirs,
            'wave_nc_path': self.wave_nc_path,
            'wind_nc_path': self.wind_nc_path,
            'indices': self.indices,
            'time_index': self.time_index,
            'lead_time': self.lead_time,
            'rescale_forcings': self.rescale_forcings,
            'norm_stats_path': self.norm_stats_path,
            'sparse_mask_path': self.sparse_mask_path,
            'region_order': self.region_order,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._initialize_runtime_state()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        region_name, local_idx = self.samples[idx]
        ds = self.datasets[region_name]
        sample = ds[local_idx]
        region_id = self.region_to_idx[region_name]
        return (
            sample[0],  # spec_input
            sample[1],  # forcings
            sample[2],  # bathy
            sample[3],  # spec_label
            sample[4],  # mask
            sample[5],  # sparse_mask
            region_id,
            sample[6],  # time_strs
        )

    def close(self):
        for ds in self.datasets.values():
            ds.close()

    def clone_for_worker(self, worker_id=0):
        clone = type(self).__new__(type(self))
        clone.__dict__.update(self.__getstate__())
        clone.datasets = {}
        clone.region_lon_map = {}
        clone.region_lat_map = {}
        clone.samples = []
        return clone

    def max_process_workers(self):
        return None


class StepWiseDataProvider:
    """Provide step-wise source data for E2E streaming inference."""

    def __init__(
        self,
        spectrum_root_dir: str,
        wave_nc_path: str,
        wind_nc_path: str,
        rescale_forcings: bool = False,
        norm_stats_path: str | None = None,
        spectrum_read_workers: int = 0,
        era5_read_block_size: int = 1,
        era5_prefetch: bool = False,
        era5_prefetch_end=None,
    ):
        if era5_read_block_size < 1:
            raise ValueError("era5_read_block_size must be positive")
        self.spectrum_root_dir = spectrum_root_dir
        self.rescale_forcings = rescale_forcings
        self._era5_read_block_size = era5_read_block_size
        self._era5_blocks: dict[str, tuple[int, np.ndarray]] = {}

        # Lazy-open ERA5 sources
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)

        # Build spectrum dir map (auto-detect GRIB / NC)
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Normalization
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)

        # Spatial alignment (sets self.spec_lon, self.spec_lat, slices, etc.)
        self._align_spatial_grids()

        # Determine ERA5 time coordinate name once
        self._time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'
        self._spectrum_reader = None
        if spectrum_read_workers < 0:
            raise ValueError("spectrum_read_workers must be nonnegative")
        if spectrum_read_workers:
            if self.spec_mode != 'nc':
                raise ValueError("Chunked spectrum reading requires NetCDF spectrum files")
            from utils.spectrum_reader import ChunkedSpectrumReader
            self._spectrum_reader = ChunkedSpectrumReader(spectrum_read_workers)
        self._era5_prefetcher = None
        if era5_prefetch and era5_read_block_size > 1:
            wave_spatial = {"longitude": self.w_lon_slice, "latitude": self.w_lat_slice}
            wind_spatial = {"longitude": self.u_lon_slice, "latitude": self.u_lat_slice}
            sources = (
                (Era5FieldSource(wave_nc_path, "wmb", wave_spatial), self.ds_wave["wmb"]),
                (Era5FieldSource(wind_nc_path, "u10", wind_spatial, 2), self.ds_wind["u10"]),
                (Era5FieldSource(wind_nc_path, "v10", wind_spatial, 2), self.ds_wind["v10"]),
            )
            self._era5_prefetcher = Era5WindowPrefetcher(
                sources, self._time_var, era5_read_block_size, era5_prefetch_end,
            )

    # ------------------------------------------------------------------
    # 以下私有方法直接复用 WaveInferDataset 中的同名逻辑
    # ------------------------------------------------------------------

    def _detect_and_build_spec_map(self):
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]
        try:
            day_dirs = [d for d in os.listdir(root)
                        if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                p = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(p)):
                    return 'nc', {}, [root]
        except Exception:
            pass
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                for f in grib_files:
                    parts = f.split('_')
                    if len(parts) >= 5:
                        try:
                            y = int(parts[3]); m = int(parts[4])
                            key = f"{y}-{m:02d}"
                            dir_map[key] = r
                            found_grib_dir = True
                        except Exception:
                            continue
                if found_grib_dir:
                    break
            for d in dirs:
                if d.startswith('wave_spectrum_') and not d.startswith('wave_spectrum_nc_'):
                    try:
                        ps = d.split('_')
                        y = int(ps[-2]); m = int(ps[-1])
                        key = f"{y}-{m:02d}"
                        dir_map[key] = os.path.join(r, d)
                        found_grib_dir = True
                    except Exception:
                        continue
            if found_grib_dir:
                break
        return 'grib', dir_map, []

    def _align_spatial_grids(self):
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values

        if self.spec_mode == 'grib':
            sample_file = None
            for key in sorted(self.grib_dir_map.keys()):
                files = [f for f in os.listdir(self.grib_dir_map[key]) if f.endswith('.grib')]
                if files:
                    sample_file = os.path.join(self.grib_dir_map[key], files[0])
                    break
            if not sample_file:
                raise FileNotFoundError("No GRIB files found.")
            with xr.open_dataset(sample_file, engine='cfgrib',
                                 backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))
        else:
            sample_file = None
            for ydir in sorted(self.nc_year_dirs):
                day_dirs = sorted([d for d in os.listdir(ydir) if os.path.isdir(os.path.join(ydir, d))])
                for d in day_dirs:
                    files = sorted([f for f in os.listdir(os.path.join(ydir, d)) if f.endswith('.nc')])
                    if files:
                        sample_file = os.path.join(ydir, d, files[0])
                        break
                if sample_file:
                    break
            if not sample_file:
                raise FileNotFoundError("No NC spectrum files found.")
            with xr.open_dataset(sample_file, decode_timedelta=False) as ds_spec:
                if 'longitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'longitude': 'lon'})
                if 'latitude' in ds_spec.coords:
                    ds_spec = ds_spec.rename({'latitude': 'lat'})
                s_lon = ds_spec['lon'].values
                s_lat = ds_spec['lat'].values
                self.target_spec_shape = (len(s_lon), len(s_lat))

        self.spec_lon = s_lon
        self.spec_lat = s_lat

        # Longitude convention check
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        # (Convention conversion masked — see WaveInferDataset)

        # Intersection
        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        # Slices
        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)

    def _make_slice(self, coords, vmin, vmax):
        if coords.size >= 2 and coords[1] < coords[0]:
            return slice(vmax, vmin)
        return slice(vmin, vmax)

    def _get_spec_path(self, timestamp):
        if self.spec_mode == 'grib':
            key = timestamp.strftime('%Y-%m')
            if key not in self.grib_dir_map:
                return None
            day_str = str(timestamp.day)
            filename = f"era5_wave_spectra_{timestamp.year}_{timestamp.month:02d}_{day_str}.grib"
            return os.path.join(self.grib_dir_map[key], filename)
        else:
            year_dir = self._get_nc_year_root(timestamp.year)
            day_dir = os.path.join(year_dir, timestamp.strftime('%Y%m%d'))
            filename = f"wave_spectrum_{timestamp.strftime('%Y_%m_%d')}_{timestamp.strftime('%H')}.nc"
            path = os.path.join(day_dir, filename)
            return path if os.path.exists(path) else None

    def _get_nc_year_root(self, year):
        if not self.nc_year_dirs:
            return self.spectrum_root_dir
        if len(self.nc_year_dirs) == 1:
            return self.nc_year_dirs[0]
        target = f"wave_spectrum_nc_{year}"
        for ydir in self.nc_year_dirs:
            if os.path.basename(os.path.normpath(ydir)) == target:
                return ydir
        return self.nc_year_dirs[0]

    def _normalize_var(self, data, var_name):
        if not self.norm_factors:
            return data
        stats = self.norm_factors[var_name]
        return (data - stats['norm_mean']) / (stats['norm_std'] + 1e-6)

    # ------------------------------------------------------------------
    # 读取单帧谱
    # ------------------------------------------------------------------

    def _read_single_spectrum(self, timestamp) -> np.ndarray:
        """读取单个时间戳的谱文件，返回 [W, H, D, F] numpy array。

        逻辑与 WaveInferDataset.__getitem__ 中读取单帧完全一致。
        """
        path = self._get_spec_path(timestamp)
        if path is None or not os.path.exists(path):
            raise FileNotFoundError(f"Spectrum file not found for {timestamp}: {path}")

        frame_val = None
        try:
            if self._spectrum_reader is not None:
                with NETCDF_IO_LOCK:
                    with xr.open_dataset(path, decode_timedelta=False) as ds:
                        dimensions = ds['d2fd'].dims
                        shape = ds['d2fd'].shape
                        chunks = ds['d2fd'].encoding.get('chunksizes')
                        if 'longitude' in ds.coords:
                            ds = ds.rename({'longitude': 'lon'})
                        if 'latitude' in ds.coords:
                            ds = ds.rename({'latitude': 'lat'})
                        if len(dimensions) != 4 or ds['d2fd'].dims[-2:] != ('lat', 'lon'):
                            raise ValueError("Chunked spectra require [direction, frequency, lat, lon] dimensions")
                        lat_index = ds.get_index('lat').slice_indexer(
                            self.s_lat_slice.start, self.s_lat_slice.stop
                        )
                        lon_index = ds.get_index('lon').slice_indexer(
                            self.s_lon_slice.start, self.s_lon_slice.stop
                        )
                return self._spectrum_reader.read(
                    path, dimensions, shape, chunks,
                    (slice(None), slice(None), lat_index, lon_index),
                )
            if self.spec_mode == 'grib':
                with xr.open_dataset(path, engine='cfgrib',
                                     backend_kwargs={'filter_by_keys': {'stepType': 'instant'}}) as ds:
                    if 'longitude' in ds.coords:
                        ds = ds.rename({'longitude': 'lon'})
                    if 'latitude' in ds.coords:
                        ds = ds.rename({'latitude': 'lat'})
                    ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                    slice_data = ds_crop.sel(time=timestamp, method='nearest')
                    frame_val = 10 ** slice_data['d2fd'].values
            else:
                with NETCDF_IO_LOCK:
                    with xr.open_dataset(path, decode_timedelta=False) as ds:
                        if 'longitude' in ds.coords:
                            ds = ds.rename({'longitude': 'lon'})
                        if 'latitude' in ds.coords:
                            ds = ds.rename({'latitude': 'lat'})
                        ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                        frame_val = 10 ** ds_crop['d2fd'].values
        except Exception as exc:
            source_kind = 'GRIB' if self.spec_mode == 'grib' else 'NC'
            raise RuntimeError(f"Failed to read spectrum {source_kind} file {path} for {timestamp}") from exc

        if frame_val is None:
            raise RuntimeError(f"Spectrum data is empty for {timestamp}: {path}")
        # frame_val shape from GRIB/NC: [F, D, Lat, Lon] or similar
        # Transpose to [Lon, Lat, D, F] — same as WaveInferDataset
        # spec_seq transpose: (0,4,3,1,2) on [T,...] → here single frame without T dim
        # Original stacking gives [F, D, Lat, Lon], transpose(0,4,3,1,2) on [1,F,D,Lat,Lon]
        # → [1, Lon, Lat, D, F][0] → [Lon, Lat, D, F]
        frame_arr = np.array(frame_val)
        # Add a fake T dim, apply same transpose, then remove T
        frame_arr = frame_arr[np.newaxis]          # [1, F, D, Lat, Lon]
        frame_arr = frame_arr.transpose(0, 4, 3, 1, 2)  # [1, Lon, Lat, D, F]
        return frame_arr[0]                         # [Lon, Lat, D, F]

    # ------------------------------------------------------------------
    # 读取单步强迫场 + mask
    # ------------------------------------------------------------------

    def _read_era5_field(self, field, timestamp, lon_slice, lat_slice, stride=1):
        """Read one field under NETCDF_IO_LOCK, retaining one time block per variable."""
        spatial = {"longitude": lon_slice, "latitude": lat_slice}
        step = {self._time_var: timestamp, **spatial}
        time_chunk = era5_time_chunk(field, self._time_var)
        block_size = min(self._era5_read_block_size, time_chunk)
        if block_size == 1:
            return field.sel(step).values[::stride, ::stride]

        position = field.get_index(self._time_var).get_loc(timestamp)
        if not isinstance(position, (int, np.integer)):
            return field.sel(step).values[::stride, ::stride]

        cached = self._era5_blocks.get(field.name)
        if cached is not None:
            start, values = cached
            if start <= position < start + len(values):
                return values[position - start]

        bounds = era5_window_bounds(position, time_chunk, block_size)
        try:
            values = load_era5_window(field, self._time_var, bounds, spatial, stride)
        except RuntimeError as exc:
            if "NetCDF: HDF error" not in str(exc):
                raise
            logger.warning("ERA5 block read failed for %s at %s, retrying a single time step: %s", field.name, timestamp, exc)
            return field.sel(step).values[::stride, ::stride]
        start, _ = bounds
        self._era5_blocks[field.name] = (start, values)
        return values[position - start]

    def _read_era5_step_from_disk(self, source, field, timestamp):
        with NETCDF_IO_LOCK:
            return field.sel({self._time_var: timestamp, **source.spatial}).values[::source.stride, ::source.stride]

    def _read_single_step_forcings(self, timestamp):
        """读取单个时间步的 ERA5 强迫场（bathymetry + wind），返回字典。

        Returns
        -------
        dict with keys:
            forcings : np.ndarray [W, H, 3]
            bathy    : np.ndarray [W, H]
            mask     : np.ndarray [W, H]  (bool, True=ocean)
        """
        ts = pd.Timestamp(timestamp)

        if self._era5_prefetcher is not None:
            bathy_raw, u_down, v_down = self._era5_prefetcher.read_step(ts, self._read_era5_step_from_disk)
        else:
            with NETCDF_IO_LOCK:
                bathy_raw = self._read_era5_field(self.ds_wave['wmb'], ts, self.w_lon_slice, self.w_lat_slice)
                # Downsample wind 0.25→0.5 deg.
                u_down = self._read_era5_field(self.ds_wind['u10'], ts, self.u_lon_slice, self.u_lat_slice, stride=2)
                v_down = self._read_era5_field(self.ds_wind['v10'], ts, self.u_lon_slice, self.u_lat_slice, stride=2)

        lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:lat_dim, :lon_dim]
        v_down = v_down[:lat_dim, :lon_dim]

        # Transpose [Lat, Lon] → [Lon, Lat]
        bathy_trans = bathy_raw.T
        u_trans = u_down.T
        v_trans = v_down.T

        # Mask & NaN fill
        mask_invalid = np.isnan(bathy_trans) | np.isnan(u_trans)
        bathy_final = bathy_trans.copy(); bathy_final[mask_invalid] = 0
        u_final = u_trans.copy();         u_final[mask_invalid] = 0
        v_final = v_trans.copy();         v_final[mask_invalid] = 0
        mask_out = (~mask_invalid).astype(bool)  # True = ocean

        # Resize to spectrum grid if shapes differ
        if bathy_final.shape != self.target_spec_shape:
            import scipy.ndimage
            tw, th = self.target_spec_shape
            zoom_f = (tw / bathy_final.shape[0], th / bathy_final.shape[1])
            bathy_final = scipy.ndimage.zoom(bathy_final, zoom_f, order=0)
            u_final = scipy.ndimage.zoom(u_final, zoom_f, order=0)
            v_final = scipy.ndimage.zoom(v_final, zoom_f, order=0)
            mask_out = scipy.ndimage.zoom(mask_out.astype(float), zoom_f, order=0).astype(bool)

        # Optional wind normalization
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)  # [W, H, 3]
        return {
            'forcings': forcings,
            'bathy': bathy_final,
            'mask': mask_out,
        }

    # ==================================================================
    # Public API
    # ==================================================================

    def load_initial_spectrum(self, timestamp) -> np.ndarray:
        """从谱文件读取初始场。

        Parameters
        ----------
        timestamp : datetime-like
            初始时间戳（必须能在谱目录中找到对应文件）。

        Returns
        -------
        np.ndarray  shape [1, W, H, D, F]  (float32, CPU)
        """
        ts = pd.Timestamp(timestamp)
        spec = self._read_single_spectrum(ts)              # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)
        return np.expand_dims(_to_float32_array(spec), axis=0)  # [1, W, H, D, F]

    def load_step_data(self, timestamp) -> dict:
        """为单个推理时间步加载全部所需数据。

        Parameters
        ----------
        timestamp : datetime-like
            当前推理步对应的目标时间点。

        Returns
        -------
        dict with keys:
            spec_label : np.ndarray [1, 1, W, H, D, F]   (用于边界条件 & label 对比)
            forcings   : np.ndarray [1, 1, W, H, 3]
            bathy      : np.ndarray [1, 1, W, H]
            mask       : np.ndarray [1, 1, W, H, 1]       (bool)
        """
        ts = pd.Timestamp(timestamp)
        timing_enabled = os.environ.get("NEURALSWM_E2E_PRE_TIMING") == "1"
        t0 = time.perf_counter() if timing_enabled else None

        # 1. 读取该时间点的 spectrum（作为 boundary / label）
        spec = self._read_single_spectrum(ts)       # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)
        t1 = time.perf_counter() if timing_enabled else None

        # 2. 读取 ERA5 强迫场
        era5 = self._read_single_step_forcings(ts)  # dict
        t2 = time.perf_counter() if timing_enabled else None

        # 3. 组装为带 batch=1, time=1 维度的 Tensor
        spec_label = np.expand_dims(np.expand_dims(_to_float32_array(spec), axis=0), axis=0)  # [1,1,W,H,D,F]
        forcings = np.expand_dims(np.expand_dims(_to_float32_array(era5['forcings']), axis=0), axis=0)  # [1,1,W,H,3]
        bathy = np.expand_dims(np.expand_dims(_to_float32_array(era5['bathy']), axis=0), axis=0)        # [1,1,W,H]
        mask = np.expand_dims(np.expand_dims(_to_bool_array(era5['mask']), axis=0), axis=0)
        mask = np.expand_dims(mask, axis=-1)  # [1,1,W,H,1]
        if timing_enabled:
            t3 = time.perf_counter()
            print(
                "[E2E_PRE_TIMING] "
                f"ts={ts} spectrum={t1 - t0:.3f}s era5={t2 - t1:.3f}s pack={t3 - t2:.3f}s total={t3 - t0:.3f}s",
                flush=True,
            )

        return {
            'spec_label': spec_label,
            'forcings': forcings,
            'bathy': bathy,
            'mask': mask,
        }

    def close(self) -> None:
        if self._spectrum_reader is not None:
            self._spectrum_reader.close()
        if self._era5_prefetcher is not None:
            self._era5_prefetcher.close()
        with NETCDF_IO_LOCK:
            self._era5_blocks.clear()
            if self.ds_wave is not None:
                self.ds_wave.close()
                self.ds_wave = None
            if self.ds_wind is not None:
                self.ds_wind.close()
                self.ds_wind = None


class CachedStepWiseDataProvider:
    """Step-wise E2E provider backed by hourly uncompressed NPZ cache files."""

    def __init__(
        self,
        cache_dir,
        *,
        spectrum_root_dir=None,
        wave_nc_path=None,
        wind_nc_path=None,
        start_date=None,
        end_date=None,
        rescale_forcings=False,
        norm_stats_path=None,
        validate_sources=True,
    ):
        self.cache_dir = _canonical_path(cache_dir)
        self.hourly_dir = os.path.join(self.cache_dir, "hourly")
        self.manifest_path = os.path.join(self.cache_dir, "manifest.json")
        self.coords_path = os.path.join(self.cache_dir, "coords.npz")
        if not os.path.exists(self.manifest_path):
            raise FileNotFoundError(f"Missing E2E pre-cache manifest: {self.manifest_path}")
        self.manifest = _read_json(self.manifest_path)
        if self.manifest.get("format_version") != E2E_PRECACHE_FORMAT_VERSION:
            raise RuntimeError(
                "Unsupported E2E pre-cache format_version "
                f"{self.manifest.get('format_version')}; expected {E2E_PRECACHE_FORMAT_VERSION}"
            )
        if self.manifest.get("status") != "complete":
            raise RuntimeError(f"E2E pre-cache is not complete: {self.cache_dir}")
        if not os.path.isdir(self.hourly_dir):
            raise FileNotFoundError(f"Missing E2E pre-cache hourly directory: {self.hourly_dir}")

        if validate_sources and spectrum_root_dir and wave_nc_path and wind_nc_path:
            actual_sources = _build_e2e_source_manifest(
                spectrum_root_dir,
                wave_nc_path,
                wind_nc_path,
                norm_stats_path=norm_stats_path if rescale_forcings else None,
            )
            expected_sources = self.manifest.get("sources")
            if not _source_fingerprints_match(expected_sources, actual_sources):
                raise RuntimeError(
                    "E2E pre-cache source fingerprint mismatch. "
                    "Rebuild the cache for the requested spectrum/wave/wind sources."
                )
            if bool(self.manifest.get("preprocessing", {}).get("rescale_forcings")) != bool(rescale_forcings):
                raise RuntimeError("E2E pre-cache rescale_forcings setting does not match the request")

        if os.path.exists(self.coords_path):
            with np.load(self.coords_path, allow_pickle=False) as coords:
                self.spec_lon = np.asarray(coords["lon"], dtype=np.float32)
                self.spec_lat = np.asarray(coords["lat"], dtype=np.float32)
        else:
            grid = self.manifest.get("grid", {})
            self.spec_lon = np.asarray(grid.get("lon", []), dtype=np.float32)
            self.spec_lat = np.asarray(grid.get("lat", []), dtype=np.float32)

        grid = self.manifest.get("grid", {})
        self.target_spec_shape = tuple(grid.get("shape", [len(self.spec_lon), len(self.spec_lat)]))
        arrays = self.manifest.get("arrays", {})
        self.bathy_mode = arrays.get("bathy_mode", "static")
        self.mask_mode = arrays.get("mask_mode", "static")
        self.static_bathy = None
        self.static_mask = None
        if self.bathy_mode == "static":
            self.static_bathy = np.load(os.path.join(self.cache_dir, "static_bathy.npy"), allow_pickle=False)
        if self.mask_mode == "static":
            self.static_mask = np.load(os.path.join(self.cache_dir, "static_mask.npy"), allow_pickle=False)

        if start_date is not None and end_date is not None:
            self.validate_time_range(start_date, end_date)

    def validate_time_range(self, start_date, end_date):
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        coverage = self.manifest.get("coverage", {})
        cache_start = pd.Timestamp(coverage.get("start"))
        cache_end = pd.Timestamp(coverage.get("end"))
        if start_ts < cache_start or end_ts > cache_end:
            raise RuntimeError(
                "E2E pre-cache coverage mismatch: "
                f"requested [{start_ts}, {end_ts}] but cache covers [{cache_start}, {cache_end}]"
            )
        for ts in pd.date_range(start=start_ts, end=end_ts, freq="h"):
            path = self._hourly_path(ts)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing hourly E2E pre-cache file for {ts}: {path}")

    def _hourly_path(self, timestamp):
        return os.path.join(self.hourly_dir, _hourly_cache_filename(timestamp))

    def _read_hourly(self, timestamp):
        path = self._hourly_path(timestamp)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing hourly E2E pre-cache file for {timestamp}: {path}")
        with np.load(path, allow_pickle=False) as data:
            result = {
                "spectrum": np.asarray(data["spectrum"], dtype=np.float32),
                "forcing": np.asarray(data["forcing"], dtype=np.float32),
            }
            if "bathy" in data:
                result["bathy"] = np.asarray(data["bathy"], dtype=np.float32)
            if "mask" in data:
                result["mask"] = np.asarray(data["mask"], dtype=bool)
        return result

    def load_initial_spectrum(self, timestamp) -> np.ndarray:
        hourly = self._read_hourly(pd.Timestamp(timestamp))
        spec = np.nan_to_num(hourly["spectrum"], nan=0.0)
        return np.expand_dims(_to_float32_array(spec), axis=0)

    def load_step_data(self, timestamp) -> dict:
        hourly = self._read_hourly(pd.Timestamp(timestamp))
        spec = np.nan_to_num(hourly["spectrum"], nan=0.0)
        forcing = hourly["forcing"]
        if self.bathy_mode == "static":
            bathy = self.static_bathy
        else:
            bathy = hourly["bathy"]
        if self.mask_mode == "static":
            mask = self.static_mask
        else:
            mask = hourly["mask"]

        spec_label = np.expand_dims(np.expand_dims(_to_float32_array(spec), axis=0), axis=0)
        forcings = np.expand_dims(np.expand_dims(_to_float32_array(forcing), axis=0), axis=0)
        bathy = np.expand_dims(np.expand_dims(_to_float32_array(bathy), axis=0), axis=0)
        mask = np.expand_dims(np.expand_dims(_to_bool_array(mask), axis=0), axis=0)
        mask = np.expand_dims(mask, axis=-1)
        return {
            "spec_label": spec_label,
            "forcings": forcings,
            "bathy": bathy,
            "mask": mask,
        }

    def close(self) -> None:
        self.static_bathy = None
        self.static_mask = None


class E2EPrecacheBuilder:
    """Build a source-data E2E hourly NPZ cache from StepWiseDataProvider."""

    def __init__(
        self,
        *,
        spectrum_dir,
        wave_nc,
        wind_nc,
        start_date,
        end_date,
        pre_cache_root=None,
        pre_cache_name=None,
        force=False,
        rescale_forcings=False,
        norm_stats_path=None,
        validate_samples=3,
    ):
        self.spectrum_dir = spectrum_dir
        self.wave_nc = wave_nc
        self.wind_nc = wind_nc
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.pre_cache_root = resolve_e2e_pre_cache_root(pre_cache_root)
        self.pre_cache_name = pre_cache_name or make_e2e_pre_cache_name(
            spectrum_dir, wave_nc, wind_nc, self.start_date, self.end_date
        )
        self.cache_dir = os.path.join(self.pre_cache_root, self.pre_cache_name)
        self.force = bool(force)
        self.rescale_forcings = bool(rescale_forcings)
        self.norm_stats_path = norm_stats_path
        self.validate_samples = int(validate_samples)

    def build(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date must be >= start_date")
        if os.path.exists(self.cache_dir):
            if not self.force:
                raise FileExistsError(f"E2E pre-cache already exists: {self.cache_dir}")
            shutil.rmtree(self.cache_dir)

        os.makedirs(self.pre_cache_root, exist_ok=True)
        tmp_dir = self.cache_dir + ".building"
        if os.path.exists(tmp_dir):
            if not self.force:
                raise FileExistsError(f"Stale E2E pre-cache build directory exists: {tmp_dir}")
            shutil.rmtree(tmp_dir)
        hourly_dir = os.path.join(tmp_dir, "hourly")
        os.makedirs(hourly_dir, exist_ok=False)

        provider = StepWiseDataProvider(
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
        )
        times = pd.date_range(start=self.start_date, end=self.end_date, freq="h")
        first_bathy = None
        first_mask = None
        bathy_static = True
        mask_static = True

        try:
            for idx, ts in enumerate(tqdm(times, desc="Building E2E pre-cache", unit="hour")):
                step_data = provider.load_step_data(ts)
                spectrum = _to_float32_array(step_data["spec_label"][0, 0])
                forcing = _to_float32_array(step_data["forcings"][0, 0])
                bathy = _to_float32_array(step_data["bathy"][0, 0])
                mask = _to_bool_array(step_data["mask"][0, 0, :, :, 0])

                if idx == 0:
                    first_bathy = np.array(bathy, copy=True)
                    first_mask = np.array(mask, copy=True)
                else:
                    bathy_static = bathy_static and _static_array_equal(first_bathy, bathy)
                    mask_static = mask_static and _static_array_equal(first_mask, mask)

                self._write_hourly_npz(
                    os.path.join(hourly_dir, _hourly_cache_filename(ts)),
                    spectrum=spectrum,
                    forcing=forcing,
                )

            if bathy_static:
                np.save(os.path.join(tmp_dir, "static_bathy.npy"), first_bathy)
            if mask_static:
                np.save(os.path.join(tmp_dir, "static_mask.npy"), first_mask)

            if not bathy_static or not mask_static:
                for ts in tqdm(times, desc="Rewriting time-varying E2E fields", unit="hour"):
                    step_data = provider.load_step_data(ts)
                    spectrum = _to_float32_array(step_data["spec_label"][0, 0])
                    forcing = _to_float32_array(step_data["forcings"][0, 0])
                    bathy = _to_float32_array(step_data["bathy"][0, 0])
                    mask = _to_bool_array(step_data["mask"][0, 0, :, :, 0])
                    kwargs = {"spectrum": spectrum, "forcing": forcing}
                    if not bathy_static:
                        kwargs["bathy"] = bathy
                    if not mask_static:
                        kwargs["mask"] = mask
                    self._write_hourly_npz(os.path.join(hourly_dir, _hourly_cache_filename(ts)), **kwargs)

            np.savez(
                os.path.join(tmp_dir, "coords.npz"),
                lon=np.asarray(provider.spec_lon, dtype=np.float32),
                lat=np.asarray(provider.spec_lat, dtype=np.float32),
            )
            manifest = self._make_manifest(provider, times, bathy_static, mask_static)
            _write_json(os.path.join(tmp_dir, "manifest.json"), manifest)
        finally:
            provider.close()

        if self.validate_samples > 0:
            self.validate_cache(tmp_dir)

        os.rename(tmp_dir, self.cache_dir)
        return self.cache_dir

    def _write_hourly_npz(self, path, **arrays):
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as file:
            np.savez(file, **arrays)
        os.replace(tmp_path, path)

    def _make_manifest(self, provider, times, bathy_static, mask_static):
        return {
            "format_version": E2E_PRECACHE_FORMAT_VERSION,
            "status": "complete",
            "cache_name": self.pre_cache_name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "coverage": {
                "start": str(self.start_date),
                "end": str(self.end_date),
                "freq": "h",
                "time_count": int(len(times)),
            },
            "sources": _build_e2e_source_manifest(
                self.spectrum_dir,
                self.wave_nc,
                self.wind_nc,
                norm_stats_path=self.norm_stats_path if self.rescale_forcings else None,
            ),
            "preprocessing": {
                "rescale_forcings": bool(self.rescale_forcings),
                "norm_stats_path": _canonical_path(self.norm_stats_path) if self.norm_stats_path else None,
            },
            "grid": {
                "lon": np.asarray(provider.spec_lon, dtype=float).tolist(),
                "lat": np.asarray(provider.spec_lat, dtype=float).tolist(),
                "shape": [int(provider.target_spec_shape[0]), int(provider.target_spec_shape[1])],
            },
            "arrays": {
                "hourly_dir": "hourly",
                "hourly_pattern": "cache_YYYY_MM_DD_HH.npz",
                "spectrum_key": "spectrum",
                "forcing_key": "forcing",
                "bathy_mode": "static" if bathy_static else "time_varying",
                "mask_mode": "static" if mask_static else "time_varying",
            },
        }

    def _sample_times(self):
        times = list(pd.date_range(start=self.start_date, end=self.end_date, freq="h"))
        if self.validate_samples <= 0 or not times:
            return []
        if len(times) <= self.validate_samples:
            return times
        positions = np.linspace(0, len(times) - 1, num=self.validate_samples, dtype=int)
        return [times[int(pos)] for pos in positions]

    def validate_cache(self, cache_dir=None):
        cache_dir = cache_dir or self.cache_dir
        raw = StepWiseDataProvider(
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
        )
        cached = CachedStepWiseDataProvider(
            cache_dir,
            spectrum_root_dir=self.spectrum_dir,
            wave_nc_path=self.wave_nc,
            wind_nc_path=self.wind_nc,
            rescale_forcings=self.rescale_forcings,
            norm_stats_path=self.norm_stats_path,
        )
        try:
            for ts in self._sample_times():
                raw_step = raw.load_step_data(ts)
                cached_step = cached.load_step_data(ts)
                for key in ("spec_label", "forcings", "bathy"):
                    if raw_step[key].shape != cached_step[key].shape:
                        raise RuntimeError(f"Cache validation failed for {ts}: {key} shape mismatch")
                    if raw_step[key].dtype != cached_step[key].dtype:
                        raise RuntimeError(f"Cache validation failed for {ts}: {key} dtype mismatch")
                    if _max_abs_diff(raw_step[key], cached_step[key]) != 0.0:
                        raise RuntimeError(f"Cache validation failed for {ts}: {key} values differ")
                if raw_step["mask"].shape != cached_step["mask"].shape:
                    raise RuntimeError(f"Cache validation failed for {ts}: mask shape mismatch")
                if not np.array_equal(raw_step["mask"], cached_step["mask"]):
                    raise RuntimeError(f"Cache validation failed for {ts}: mask values differ")
        finally:
            raw.close()
            cached.close()
