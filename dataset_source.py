import os
import json
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset
import warnings

# 忽略非关键警告
warnings.filterwarnings("ignore")

class WaveSequenceDataset(Dataset):
    def __init__(self, 
                 spectrum_root_dir,       # 谱数据根目录（可为 GRIB 月度结构或 NC 日/小时结构）
                 wave_nc_path,            # 原始 ERA5 Wave NC (0.5deg)
                 wind_nc_path,            # 原始 ERA5 Wind NC (0.25deg)
                 indices,                 # 时间索引
                 time_index,              # Pandas 时间轴
                 lead_time=1,
                 rescale_forcings=False,
                 norm_stats_path=None,
                 sparse_mask_path=None):
        
        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path

        # 1. 打开原始 ERA5 文件 (Lazy Loading)
        # 对应 process_source_data: wave_ds = nc.Dataset(wave_ncdata), wind_ds = ...
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)
        
        # 2. 建立谱目录索引（自动识别 GRIB 或 NC 结构）
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # 3. 加载归一化统计 (可选)
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)
            print(f"Dataset: Loaded norm stats from {norm_stats_path}")

        # 4. === 核心：计算空间对齐与切片 ===
        # 这里的逻辑必须处理 0.25度 vs 0.5度 的差异
        self._align_spatial_grids()

        # 5. Sparse Mask
        self.sparse_mask_ds = None
        if self.sparse_mask_path:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)
            print(f"Dataset: Using sparse mask from {self.sparse_mask_path}")

    def _detect_and_build_spec_map(self):
        """检测谱数据结构并构建索引。
        返回 (spec_mode, grib_dir_map, nc_year_dirs)
        spec_mode: 'grib' 或 'nc'
        grib_dir_map: YYYY-MM -> 路径（仅 grib）
        nc_year_dirs: 可用年度根目录列表（可为当前传入的年度目录或其下级年度目录）
        """
        root = self.spectrum_root_dir
        base = os.path.basename(os.path.normpath(root))

        # 1) 直接传入年度目录: wave_spectrum_nc_YYYY
        if base.startswith('wave_spectrum_nc_'):
            return 'nc', {}, [root]

        # 2) 传入的是包含天目录(yyyymmdd)的年度目录
        try:
            day_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and len(d) == 8 and d.isdigit()]
            for d in day_dirs:
                day_path = os.path.join(root, d)
                if any(fn.endswith('.nc') for fn in os.listdir(day_path)):
                    return 'nc', {}, [root]
        except Exception:
            pass

        # 3) 传入的是更上层目录，内部包含多个年度目录 wave_spectrum_nc_YYYY
        nc_year_dirs = []
        try:
            for name in os.listdir(root):
                if name.startswith('wave_spectrum_nc_') and os.path.isdir(os.path.join(root, name)):
                    nc_year_dirs.append(os.path.join(root, name))
        except Exception:
            pass
        if nc_year_dirs:
            return 'nc', {}, sorted(nc_year_dirs)

        # 4) 回退为 GRIB 月度目录结构（包含 wave_spectrum_YYYY_MM 子目录），或直接是月目录（含 .grib 文件）
        dir_map = {}
        found_grib_dir = False
        for r, dirs, files in os.walk(root):
            # 如果当前目录直接有 .grib 文件，则把其作为该月的目录
            grib_files = [f for f in files if f.endswith('.grib')]
            if grib_files:
                # 从文件名提取年月 era5_wave_spectra_YYYY_MM_DD.grib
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
        """
        计算 GRIB(谱) 与 ERA5(Wave 0.5deg) 的交集，并推导 Wind(0.25deg) 的切片。
        """
        print("Dataset: Aligning spatial grids (ERA5 Raw vs GRIB)...")

        # --- A. 获取 ERA5 Wave 的坐标 (0.5度基准) ---
        # 对应 ERA5_2022_wave_global.nc
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values
        
        # --- B. 获取 Spectrum 的坐标（GRIB 或 NC） ---
        # 读取一个样本文件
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

        # --- C. 【补全的逻辑】经度约定检查与转换 ---
        # 逻辑完全复刻 merge_ForcingsAndSpectra.py
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        
        if forc_is_360 != target_is_360:
            print(f"  - Logic Mismatch detected: Spec(>180? {target_is_360}) vs Forcing(>180? {forc_is_360})")
            print("  - Converting Forcings Longitude to match Spectrum...")
            
            def convert_and_sort(ds):
                lon_key = 'lon' if 'lon' in ds.coords else 'longitude' if 'longitude' in ds.coords else None
                if lon_key is None:
                    raise KeyError("Dataset missing longitude coordinate")
                if target_is_360:
                    new_lon = np.mod(ds[lon_key], 360.0)
                else:
                    new_lon = ((ds[lon_key] + 180.0) % 360.0) - 180.0
                return ds.assign_coords({lon_key: new_lon}).sortby(lon_key)

            # 对 Wave 和 Wind 同时应用转换
            self.ds_wave = convert_and_sort(self.ds_wave)
            self.ds_wind = convert_and_sort(self.ds_wind)
            
            # 更新 raw_lon 用于后续计算
            lon_key_wave = 'lon' if 'lon' in self.ds_wave.coords else 'longitude'
            raw_lon = self.ds_wave[lon_key_wave].values
            print("  - Conversion complete.")
        else:
            print("  - Longitude conventions match.")

        # --- D. 计算交集 (基于 Wave 0.5度) ---
        lon_min = max(np.nanmin(raw_lon), np.nanmin(s_lon))
        lon_max = min(np.nanmax(raw_lon), np.nanmax(s_lon))
        lat_min = max(np.nanmin(raw_lat), np.nanmin(s_lat))
        lat_max = min(np.nanmax(raw_lat), np.nanmax(s_lat))

        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("Spatial grids do not overlap!")

        print(f"  - Overlap: Lon [{lon_min}, {lon_max}], Lat [{lat_min}, {lat_max}]")

        # Cache intersection bounds and aligned spectrum coordinates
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

        # --- D. 生成切片 ---
        
        # 1. 针对 Spectrum GRIB
        self.s_lon_slice = self._make_slice(s_lon, lon_min, lon_max)
        self.s_lat_slice = self._make_slice(s_lat, lat_min, lat_max)

        # 2. 针对 ERA5 Wave (0.5度)
        self.w_lon_slice = self._make_slice(raw_lon, lon_min, lon_max)
        self.w_lat_slice = self._make_slice(raw_lat, lat_min, lat_max)
        
        # 3. 针对 ERA5 Wind (0.25度) - 关键步骤
        # Wind 的分辨率是 Wave 的2倍。
        # 我们利用 xarray 的 .sel(slice) 这里的数值选择特性，直接传数值范围即可！
        # xarray 会自动找到对应的 0.25度网格的索引范围。
        # 只要我们传入相同的 lat_min/max, lon_min/max，xarray 会选出大约 2倍数量的点。
        self.u_lon_slice = self._make_slice(self.ds_wind['longitude'].values, lon_min, lon_max)
        self.u_lat_slice = self._make_slice(self.ds_wind['latitude'].values, lat_min, lat_max)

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
        global_idx = self.indices[idx]
        
        # =======================================================
        # Part 1: 读取 Spectrum (GRIB)
        # =======================================================
        spec_frames = []
        for i in range(self.lead_time + 1):
            ts = self.time_index[global_idx + i]
            path = self._get_spec_path(ts)
            
            # 默认填充 (防止文件缺失)
            # 假设 shape 是 (Lat, Lon, Dir, Freq)，稍后转置
            # 这里的 shape 最好在 init 里存一下，这里简化处理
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
        # Transpose: [T, Lat, Lon, D, F] -> [T, Lon, Lat, D, F]
        spec_seq = spec_seq.transpose(0,4,3,1,2)
        
        spec_input = spec_seq[0]    # [Lon, Lat, D, F]
        spec_label = spec_seq[1:]   # [Lead, Lon, Lat, D, F]

        # =======================================================
        # Part 2: 读取原始 ERA5 并复刻 process_source_data.py
        # =======================================================
        start_time = self.time_index[global_idx]
        end_time = self.time_index[global_idx + self.lead_time - 1]
        
        # A. 读取 Wave (0.5deg) -> Bathy
        # 对应 process_source_data: wmb = wave_ds.variables['wmb'][:]
        time_var = 'time' if 'time' in self.ds_wave.coords else 'valid_time'
        
        # A. 读取 Wave (0.5deg) -> Bathy
        # 使用动态的 time_var (也就是 'time')
        wave_subset = self.ds_wave['wmb'].sel(
            **{time_var: slice(start_time, end_time)}, # 动态参数解包
            longitude=self.w_lon_slice,
            latitude=self.w_lat_slice
        )
        bathy_raw = wave_subset.values 
        
        # B. 读取 Wind (0.25deg)
        # 风场文件大概率也是 'time'，这里同样使用 time_var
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
        u_raw = wind_subset_u.values # [Time, Lat, Lon] (0.25deg)
        v_raw = wind_subset_v.values
        
        # === 复刻 process_source_data.py 的核心逻辑 ===
        
        # 1. 下采样 (Downsample)
        # "self.u_wind = self.u_wind[:, 0::2, 0::2]"
        # 注意：这里我们是在切片后的数据上操作。
        # 由于我们通过 .sel 切出的范围是基于地理坐标的，
        # 如果切片起始点对齐，那么 0::2 就是正确的。
        # 维度通常是 [Time, Lat, Lon]
        u_down = u_raw[:, ::2, ::2]
        v_down = v_raw[:, ::2, ::2]
        
        # 2. 检查维度一致性 (由于切片边界可能导致 shape 差 1)
        # 强行对齐到 bathy 的形状
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]
        
        # 3. 转置 (Transpose)
        # process_source_data: .transpose(0, 2, 1) -> (Time, Lon, Lat)
        # 目前是 (Time, Lat, Lon)，所以执行转置
        bathy_trans = bathy_raw.transpose(0, 2, 1) # [Time, Lon, Lat]
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)
        
        # 4. 生成 Mask & 填充 NaN
        # "mask_wmb = np.isnan(self.bathymetry)"
        # "mask_wind = np.isnan(self.u_wind)"
        # "self.mask = (mask_wmb | mask_wind)"
        mask_wmb = np.isnan(bathy_trans)
        mask_wind = np.isnan(u_trans)
        mask_invalid = (mask_wmb | mask_wind) # 1 = Invalid/Land
        
        # "self.bathymetry[self.mask] = 0"
        bathy_final = bathy_trans.copy()
        u_final = u_trans.copy()
        v_final = v_trans.copy()
        
        bathy_final[mask_invalid] = 0
        u_final[mask_invalid] = 0
        v_final[mask_invalid] = 0
        
        # 准备输出 Mask (Model 需要 1=Ocean, 0=Land)
        # mask_invalid: 1=Land
        mask_out = (~mask_invalid).astype(bool) # 1=Ocean
        mask_out_static = mask_out[0] # [Lon, Lat]
        
        # =======================================================
        # Part 3: 空间对齐检查 (Resize if necessary)
        # =======================================================
        # 检查 Spectrum [Lon, Lat] 和 Forcing [Lon, Lat] 是否完全一致
        if bathy_final.shape[1:] != spec_input.shape[0:2]:
            # 如果不一致（通常因为 Spectrum 和 ERA5 网格中心微小偏移导致切片 size 差一点）
            # 执行最近邻插值
            import scipy.ndimage
            target_shape = spec_input.shape[0:2] # (Lon, Lat)
            
            def resize_t(arr):
                zoom = (1, target_shape[0]/arr.shape[1], target_shape[1]/arr.shape[2])
                return scipy.ndimage.zoom(arr, zoom, order=0)
            
            bathy_final = resize_t(bathy_final)
            u_final = resize_t(u_final)
            v_final = resize_t(v_final)
            
            # Mask Resize
            zoom_mask = (target_shape[0]/mask_out_static.shape[0], target_shape[1]/mask_out_static.shape[1])
            mask_out_static = scipy.ndimage.zoom(mask_out_static.astype(float), zoom_mask, order=0).astype(bool)

        # =======================================================
        # Part 4: 归一化与输出
        # =======================================================
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')
            # bathy 通常保持物理量
            
        forcings = np.stack([bathy_final, u_final, v_final], axis=-1) # [T, Lon, Lat, 3]
        
        # Expand dims
        spec_input = np.expand_dims(spec_input, axis=0) # [1, Lon, Lat, D, F]
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1) # [1, Lon, Lat, 1]
        
        # Sparse Mask
        if self.sparse_mask_ds:
            # 需要对齐读取 sparse mask，这里简略
            s_mask = mask_final.copy() 
        else:
            s_mask = mask_final.copy()
            
        # =======================================================
        # Part 5: 获取时间戳 (Time Info) - 新增部分
        # =======================================================
        # 我们返回 t1 到 t_lead 的时间 (对应 spec_label)
        # 范围: [global_idx + 1, global_idx + lead_time + 1)
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        # 转为字符串格式
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        return (
            torch.from_numpy(spec_input).float(),
            torch.from_numpy(forcings).float(),
            torch.from_numpy(bathy_final).float(),
            torch.from_numpy(spec_label).float(),
            torch.from_numpy(mask_final).bool(),
            torch.from_numpy(s_mask).bool(),
            time_strs
        )

    def __len__(self):
        return len(self.indices)


class WaveInferDataset(Dataset):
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
    ):
        super().__init__()
        self.spectrum_root_dir = spectrum_root_dir
        self.indices = indices
        self.time_index = time_index
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path

        # Lazy load ERA5 sources
        self.ds_wave = xr.open_dataset(wave_nc_path)
        self.ds_wind = xr.open_dataset(wind_nc_path)

        # Build spectrum dir map (auto-detect GRIB or NC)
        self.spec_mode, self.grib_dir_map, self.nc_year_dirs = self._detect_and_build_spec_map()

        # Normalization
        self.norm_factors = None
        if self.rescale_forcings and norm_stats_path:
            with open(norm_stats_path, 'r') as f:
                self.norm_factors = json.load(f)

        # Align grids
        self._align_spatial_grids()

        # Sparse mask optional
        self.sparse_mask_ds = None
        if self.sparse_mask_path:
            self.sparse_mask_ds = xr.open_dataset(self.sparse_mask_path)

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
        raw_lat = self.ds_wave['latitude'].values
        raw_lon = self.ds_wave['longitude'].values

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
        # Expose for ds_info
        self.spec_lon = s_lon
        self.spec_lat = s_lat

        # Longitude convention reconciliation (0–360 vs -180–180)
        spec_lon_vals = s_lon
        forc_lon_vals = raw_lon
        target_is_360 = np.nanmax(spec_lon_vals) > 180.0
        forc_is_360 = np.nanmax(forc_lon_vals) > 180.0
        # Following Operator is masked as we found that the order of lon are the same actually.
        # if forc_is_360 != target_is_360:
        #     def convert_and_sort(ds):
        #         if target_is_360:
        #             new_lon = np.mod(ds['longitude'], 360.0)
        #         else:
        #             new_lon = ((ds['longitude'] + 180.0) % 360.0) - 180.0
        #         return ds.assign_coords(longitude=new_lon).sortby('longitude')
        #     self.ds_wave = convert_and_sort(self.ds_wave)
        #     self.ds_wind = convert_and_sort(self.ds_wind)
        #     raw_lon = self.ds_wave['longitude'].values

        # Intersections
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

    def __getitem__(self, idx):
        global_idx = self.indices[idx]

        # Spectrum sequence from GRIB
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

        # ERA5 forcings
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

        # Downsample wind to 0.5 deg grid and align
        u_down = u_raw[:, ::2, ::2]
        v_down = v_raw[:, ::2, ::2]
        t_dim, lat_dim, lon_dim = bathy_raw.shape
        u_down = u_down[:, :lat_dim, :lon_dim]
        v_down = v_down[:, :lat_dim, :lon_dim]
        bathy_trans = bathy_raw.transpose(0, 2, 1)
        u_trans = u_down.transpose(0, 2, 1)
        v_trans = v_down.transpose(0, 2, 1)

        # Mask invalid and fill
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

        # Resize to spectrum grid if needed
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

        # Normalize winds optionally
        if self.rescale_forcings:
            u_final = self._normalize_var(u_final, 'u_wind')
            v_final = self._normalize_var(v_final, 'v_wind')

        forcings = np.stack([bathy_final, u_final, v_final], axis=-1)  # [T, Lon, Lat, 3]

        # Expand dims for inference compatibility
        spec_input = np.expand_dims(spec_input, axis=0)  # [1, Lon, Lat, D, F]
        mask_final = np.expand_dims(mask_out_static, axis=0)
        mask_final = np.expand_dims(mask_final, axis=-1)  # [1, Lon, Lat, 1]

        # Sparse mask placeholder
        if self.sparse_mask_ds:
            s_mask = mask_final.copy()
        else:
            s_mask = mask_final.copy()

        # Time strings for t1..tL
        ts_slice = self.time_index[global_idx + 1 : global_idx + self.lead_time + 1]
        time_strs = [t.strftime('%Y-%m-%d %H:%M:%S') for t in ts_slice]

        return (
            torch.from_numpy(np.nan_to_num(spec_input)).float(),
            torch.from_numpy(forcings[0:self.lead_time]).float(),
            torch.from_numpy(bathy_final).float(),
            torch.from_numpy(np.nan_to_num(spec_label)).float(),
            torch.from_numpy(mask_final).bool(),
            torch.from_numpy(s_mask).bool(),
            time_strs,
        )

    def __len__(self):
        return len(self.indices)


class MultiRegionWaveSequenceDataset(Dataset):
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

        self.region_names = list(region_order) if region_order else sorted(spectrum_root_dirs.keys())
        self.region_to_idx = {name: i for i, name in enumerate(self.region_names)}

        self.datasets: dict[str, WaveSequenceDataset] = {}
        self.region_lon_map: dict[str, np.ndarray] = {}
        self.region_lat_map: dict[str, np.ndarray] = {}
        for name in self.region_names:
            if name not in spectrum_root_dirs:
                raise ValueError(f"Region '{name}' missing in spectrum_root_dirs")
            ds = WaveSequenceDataset(
                spectrum_root_dir=spectrum_root_dirs[name],
                wave_nc_path=wave_nc_path,
                wind_nc_path=wind_nc_path,
                indices=indices,
                time_index=time_index,
                lead_time=lead_time,
                rescale_forcings=rescale_forcings,
                norm_stats_path=norm_stats_path,
                sparse_mask_path=sparse_mask_path,
            )
            self.datasets[name] = ds
            self.region_lon_map[name] = np.asarray(ds.spec_lon)
            self.region_lat_map[name] = np.asarray(ds.spec_lat)

        # Flatten (region, local_idx) pairs for a unified sampler
        self.samples: list[tuple[str, int]] = []
        for name in self.region_names:
            region_len = len(self.datasets[name])
            self.samples.extend([(name, i) for i in range(region_len)])

        # Expose first-region coords for backward compatibility
        first_region = self.region_names[0]
        self.spec_lon = self.region_lon_map[first_region]
        self.spec_lat = self.region_lat_map[first_region]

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


# ===========================================================================
# StepWiseDataProvider — 逐时间步数据供给器（用于 E2E 流式推理）
# ===========================================================================

class StepWiseDataProvider:
    """为 E2E 逐时间步推理提供单步数据。

    复用 WaveInferDataset 中已验证的空间对齐、谱文件读取和 ERA5 强迫场
    处理逻辑，但不继承 torch Dataset——仅暴露两个高层方法：
      * load_initial_spectrum(timestamp) → Tensor [1, W, H, D, F]
      * load_step_data(timestamp)        → dict  (forcings / bathy / spec_label / mask)

    Parameters
    ----------
    spectrum_root_dir : str
        谱数据根目录（GRIB 月度结构 或 NC 日/小时结构）。
    wave_nc_path : str
        ERA5 Wave NC (0.5 deg) 路径。
    wind_nc_path : str
        ERA5 Wind NC (0.25 deg) 路径。
    rescale_forcings : bool
        是否对风场做归一化。
    norm_stats_path : str | None
        归一化统计文件路径。
    """

    def __init__(
        self,
        spectrum_root_dir: str,
        wave_nc_path: str,
        wind_nc_path: str,
        rescale_forcings: bool = False,
        norm_stats_path: str | None = None,
    ):
        self.spectrum_root_dir = spectrum_root_dir
        self.rescale_forcings = rescale_forcings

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
        frame_val = None
        if path and os.path.exists(path):
            try:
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
                    with xr.open_dataset(path, decode_timedelta=False) as ds:
                        if 'longitude' in ds.coords:
                            ds = ds.rename({'longitude': 'lon'})
                        if 'latitude' in ds.coords:
                            ds = ds.rename({'latitude': 'lat'})
                        ds_crop = ds.sel(lon=self.s_lon_slice, lat=self.s_lat_slice)
                        frame_val = 10 ** ds_crop['d2fd'].values
            except Exception:
                pass
        if frame_val is None:
            raise RuntimeError(f"Missing spectrum data for {timestamp}")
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

        # Wave (0.5 deg) — bathymetry
        wave_subset = self.ds_wave['wmb'].sel(
            **{self._time_var: ts},
            longitude=self.w_lon_slice,
            latitude=self.w_lat_slice,
            # method='nearest',
        )
        bathy_raw = wave_subset.values  # [Lat, Lon]

        # Wind (0.25 deg)
        u_raw = self.ds_wind['u10'].sel(
            **{self._time_var: ts},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
            # method='nearest',
        ).values  # [Lat, Lon]
        v_raw = self.ds_wind['v10'].sel(
            **{self._time_var: ts},
            longitude=self.u_lon_slice,
            latitude=self.u_lat_slice,
            # method='nearest',
        ).values

        # Downsample wind 0.25→0.5 deg
        u_down = u_raw[::2, ::2]
        v_down = v_raw[::2, ::2]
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

    def load_initial_spectrum(self, timestamp) -> torch.Tensor:
        """从谱文件读取初始场。

        Parameters
        ----------
        timestamp : datetime-like
            初始时间戳（必须能在谱目录中找到对应文件）。

        Returns
        -------
        torch.Tensor  shape [1, W, H, D, F]  (float32, CPU)
        """
        ts = pd.Timestamp(timestamp)
        spec = self._read_single_spectrum(ts)              # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)
        return torch.from_numpy(spec).float().unsqueeze(0)  # [1, W, H, D, F]

    def load_step_data(self, timestamp) -> dict:
        """为单个推理时间步加载全部所需数据。

        Parameters
        ----------
        timestamp : datetime-like
            当前推理步对应的目标时间点。

        Returns
        -------
        dict with keys:
            spec_label : torch.Tensor [1, 1, W, H, D, F]   (用于边界条件 & label 对比)
            forcings   : torch.Tensor [1, 1, W, H, 3]
            bathy      : torch.Tensor [1, 1, W, H]
            mask       : torch.Tensor [1, 1, W, H, 1]       (bool)
        """
        ts = pd.Timestamp(timestamp)

        # 1. 读取该时间点的 spectrum（作为 boundary / label）
        spec = self._read_single_spectrum(ts)       # [W, H, D, F]
        spec = np.nan_to_num(spec, nan=0.0)

        # 2. 读取 ERA5 强迫场
        era5 = self._read_single_step_forcings(ts)  # dict

        # 3. 组装为带 batch=1, time=1 维度的 Tensor
        spec_label = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0)  # [1,1,W,H,D,F]
        forcings = torch.from_numpy(era5['forcings']).float().unsqueeze(0).unsqueeze(0)  # [1,1,W,H,3]
        bathy = torch.from_numpy(era5['bathy']).float().unsqueeze(0).unsqueeze(0)        # [1,1,W,H]
        mask = torch.from_numpy(era5['mask']).bool()
        mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # [1,1,W,H,1]

        return {
            'spec_label': spec_label,
            'forcings': forcings,
            'bathy': bathy,
            'mask': mask,
        }