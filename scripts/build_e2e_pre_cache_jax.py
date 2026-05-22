# -*- coding: utf-8 -*-
"""Build an hourly NPZ pre-cache for JAX E2E inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_source_jax import E2EPrecacheBuilder, make_e2e_pre_cache_name, resolve_e2e_pre_cache_dir


def _parse_args():
    parser = argparse.ArgumentParser(description="Build E2E hourly NPZ pre-cache for JAX inference")
    parser.add_argument("--spectrum-dir", type=str, default="../WaveDataProcess/data/SouthChinaSea/wave_spectrum_nc_2023")
    parser.add_argument("--wave-nc", type=str, default="../WaveDataProcess/data/ERA5_2023_wave_global.nc")
    parser.add_argument("--wind-nc", type=str, default="../WaveDataProcess/data/ERA5_2023_wind_global.nc")
    parser.add_argument("--start-date", type=str, default='2023-01-01 00:00:00')
    parser.add_argument("--end-date", type=str, default='2023-01-03 23:00:00')
    parser.add_argument(
        "--pre-cache-path",
        type=str,
        default=None,
        help="Exact output cache directory. If omitted, a readable default path is generated under ../e2e_cache.",
    )
    parser.add_argument("--force", default=False, action="store_true", help="Overwrite an existing cache directory")
    parser.add_argument("--validate-samples", default=3, type=int, help="Number of raw-vs-cache samples to validate")
    parser.add_argument("--no-validate-cache", default=False, action="store_true", help="Skip raw-vs-cache validation after build")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.pre_cache_path:
        cache_dir = Path(args.pre_cache_path).resolve()
        cache_name = cache_dir.name
        pre_cache_root = str(cache_dir.parent)
    else:
        cache_name = make_e2e_pre_cache_name(
            args.spectrum_dir,
            args.wave_nc,
            args.wind_nc,
            args.start_date,
            args.end_date,
        )
        cache_dir = Path(
            resolve_e2e_pre_cache_dir(
                spectrum_dir=args.spectrum_dir,
                wave_nc=args.wave_nc,
                wind_nc=args.wind_nc,
                start_date=args.start_date,
                end_date=args.end_date,
                pre_cache_name=cache_name,
            )
        )
        pre_cache_root = str(cache_dir.parent)
    print(f"E2E pre-cache name: {cache_name}")
    print(f"E2E pre-cache dir : {cache_dir}")

    builder = E2EPrecacheBuilder(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        start_date=args.start_date,
        end_date=args.end_date,
        pre_cache_root=pre_cache_root,
        pre_cache_name=cache_name,
        force=args.force,
        validate_samples=0 if args.no_validate_cache else args.validate_samples,
    )
    built_dir = builder.build()
    print(f"E2E pre-cache built: {built_dir}")


if __name__ == "__main__":
    main()
