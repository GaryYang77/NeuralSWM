import os
import sys
import argparse
from datetime import datetime
import numpy as np
import xarray as xr
import pandas as pd
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert monthly GRIB wave spectra to daily/hourly NetCDF files"
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help=(
            "Source root that contains monthly GRIB folders, e.g., .../wave_spectrum_grib_2022, "
            "or a directory with month subfolders named wave_spectrum_YYYY_MM, or a directory that directly contains .grib files."
        ),
    )
    parser.add_argument(
        "--year",
        type=int,
        required=True,
        help="Year to process (e.g., 2022)",
    )
    parser.add_argument(
        "--month",
        type=int,
        help="Optional month to process (1-12). If omitted, process all months present.",
    )
    parser.add_argument(
        "--target-root",
        required=True,
        help=(
            "Target root to write daily/hourly NetCDF files. "
            "Use a year-specific folder such as .../wave_spectrum_nc_2022. "
            "Output structure: <target-root>/{yyyymmdd}/wave_spectrum_{YYYY_MM_DD}_{HH}.nc"
        ),
    )
    parser.add_argument(
        "--engine",
        default="cfgrib",
        choices=["cfgrib"],
        help="Engine to read GRIB files (cfgrib)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NetCDF files if present",
    )
    return parser.parse_args()


def find_month_dirs(source_root, year, month=None):
    """Locate month directories under source_root.
    Accepts structures like:
      - <source_root>/wave_spectrum_YYYY_MM
      - or <source_root> directly containing .grib files
    Returns: list of directories to scan for .grib files.
    """
    month_dirs = []
    if not os.path.isdir(source_root):
        return month_dirs

    subdirs = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]
    for name in subdirs:
        if not name.startswith("wave_spectrum_"):
            continue
        parts = name.split("_")
        if len(parts) >= 3:
            try:
                y = int(parts[-2])
                m = int(parts[-1])
            except Exception:
                continue
            if y == year and (month is None or m == month):
                month_dirs.append(os.path.join(source_root, name))

    # If no month subfolders found, but source_root has .grib files, use source_root
    if not month_dirs:
        try:
            grib_files = [f for f in os.listdir(source_root) if f.endswith('.grib')]
            if grib_files:
                month_dirs.append(source_root)
        except Exception:
            pass

    month_dirs.sort()
    return month_dirs


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def normalize_variable_names(ds):
    # Ensure lon/lat coordinate names are consistent
    if "longitude" in ds.coords:
        ds = ds.rename({"longitude": "lon"})
    if "latitude" in ds.coords:
        ds = ds.rename({"latitude": "lat"})

    # Try to ensure main data variable is named 'd2fd' to match loader expectations
    data_var = None
    for v in ds.data_vars:
        vl = v.lower()
        if vl in ("d2fd", "2dfd", "2d_wave_spectra_single_msl"):
            data_var = v
            break
    if data_var is None:
        # Fall back to first data var
        data_var = list(ds.data_vars.keys())[0]

    if data_var != "d2fd":
        ds = ds.rename({data_var: "d2fd"})

    return ds


def write_hour_nc(ds_hour, out_path, overwrite=False):
    if (not overwrite) and os.path.exists(out_path):
        return
    # Use simple lossless compression
    encoding = {}
    for v in ds_hour.data_vars:
        encoding[v] = {"zlib": True, "complevel": 4}
    for c in ds_hour.coords:
        if c in ("time", "reftime"):
            encoding[c] = {"zlib": False}
    ds_hour.to_netcdf(out_path, format="NETCDF4", encoding=encoding)


def convert_month_file(grib_file, target_daily_root, overwrite=False):
    # Open once; cfgrib creates an index file alongside for speed
    ds = xr.open_dataset(
        grib_file,
        engine="cfgrib",
        backend_kwargs={"filter_by_keys": {"stepType": "instant"}},
    )
    ds = normalize_variable_names(ds)

    # Expect a time coordinate with hourly steps
    if "time" not in ds.coords:
        raise ValueError(f"No 'time' coord found in {grib_file}")

    # Convert CF time to pandas Timestamps
    ds_decoded = xr.decode_cf(ds)
    # Robustly get a pandas DatetimeIndex
    idx = ds_decoded.indexes.get("time", None)
    if idx is None:
        # Fall back to coordinate values
        times = pd.to_datetime(ds_decoded["time"].values)
    else:
        # If it's already a DatetimeIndex, use it directly; otherwise convert
        if isinstance(idx, pd.DatetimeIndex):
            times = idx
        else:
            times = pd.to_datetime(idx)

    # Determine date (yyyymmdd) for foldering using each timestamp's date
    for i in tqdm(range(times.size), desc=f"  Hours in {os.path.basename(grib_file)}", unit="hour"):
        ts = times[i]
        day_str = ts.strftime("%Y%m%d")
        hour_str = ts.strftime("%H")
        day_dir = os.path.join(target_daily_root, day_str)
        ensure_dir(day_dir)

        # Select single hour slice, preserve all coords/dims
        # Use the original (non-decoded) ds to avoid unintended dtype conversions
        ds_hour = ds.isel(time=i)

        # Standardize a minimal set of attributes to keep compatibility
        ds_hour = ds_hour.assign_attrs({
            "Conventions": ds.attrs.get("Conventions", "CF-1.6"),
            "source": "Converted from GRIB via xarray/cfgrib",
        })

        out_name = f"wave_spectrum_{ts.strftime('%Y_%m_%d')}_{hour_str}.nc"
        out_path = os.path.join(day_dir, out_name)
        write_hour_nc(ds_hour, out_path, overwrite=overwrite)


def run_conversion(source_root, year, target_root, month=None, overwrite=False):
    # target_root is expected to be the year folder, e.g., .../wave_spectrum_nc_2022
    target_year_root = target_root
    ensure_dir(target_year_root)

    month_dirs = find_month_dirs(source_root, year, month)
    if not month_dirs:
        print("No monthly GRIB directories found for given year/month.")
        sys.exit(1)

    for mdir in month_dirs:
        print(f"Processing month directory: {mdir}")
        files = [f for f in os.listdir(mdir) if f.endswith('.grib')]
        # If scanning a mixed directory, filter by year/month
        if month is not None:
            files = [f for f in files if f"_{year}_{month:02d}_" in f]
        else:
            files = [f for f in files if f"_{year}_" in f]
        files.sort()
        for fname in tqdm(files, desc="Monthly GRIB files", unit="file"):
            grib_path = os.path.join(mdir, fname)
            convert_month_file(grib_path, target_year_root, overwrite=overwrite)


if __name__ == "__main__":
    # 仅需设置输入/月度GRIB上级目录与输出/年度NC目录
    SOURCE_ROOT = "./data_window/SouthChinaSea/wave_spectrum_grib_2022"  # 包含各月 wave_spectrum_YYYY_MM 的目录，或直接包含 .grib 的目录
    YEAR = 2022                                      # 年份
    MONTH = 1                                        # 可选：月份（1-12）；设为 None 处理整年
    TARGET_ROOT = "./data_window/SouthChinaSea/wave_spectrum_nc_2022"   # 直接指定年度 NC 输出目录
    OVERWRITE = True                                  # 是否覆盖已存在的 nc 文件

    run_conversion(
        source_root=SOURCE_ROOT,
        year=YEAR,
        target_root=TARGET_ROOT,
        month=MONTH,
        overwrite=OVERWRITE,
    )
