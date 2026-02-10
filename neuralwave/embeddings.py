from abc import ABC, abstractmethod
import gin
import torch
from torch import nn
from typing import Dict, Optional

import waden_hpc.wavetypings as wavetypings
from waden_hpc.flux_calculation import get_stencils


class BaseFeatureGenerator(nn.Module, ABC):
    """
    特征工程模块
    """
    def __init__(self, spec_shape: tuple, scale_factor: float = 1.0):
        super().__init__()
        self.spec_D, self.spec_F = spec_shape
        # 这里使用 register_buffer 来保存一个非参数的张量
        # 这样它会被 .to(device) 移动，并被 state_dict 保存
        initial_embedding = torch.randn(1, 1, self.spec_D, self.spec_F)
        self.register_buffer('embedding', initial_embedding)
        # 如果你想让它可学习，就用 nn.Parameter
        # self.embedding = nn.Parameter(initial_embedding)
        self.scale_factor = scale_factor

    @abstractmethod
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        """
        生成特征工程。
        """
        raise NotImplementedError
    
@gin.register
class ConstEmbeddings(BaseFeatureGenerator):
    """使用常数作为输入特征"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        constembeddings = 1
        """
        self.scale_factor = scale_factor
    
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        weights = torch.ones((num_spatial_points, 1, self.spec_D, self.spec_F), device=self.embedding.device)

        # print(f"ConstEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights

@gin.register
class BaseWindEmbeddings(BaseFeatureGenerator):
    """直接用风速作为输入特征"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        basewindembeddings = wind_u & wind_v
        """
        self.scale_factor = scale_factor
    
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        weights_u = wind_u.repeat(1,1,1,self.spec_D,self.spec_F).view(num_spatial_points, 1, self.spec_D, self.spec_F)
        weights_v = wind_v.repeat(1,1,1,self.spec_D,self.spec_F).view(num_spatial_points, 1, self.spec_D, self.spec_F)
        weights = torch.cat([weights_u, weights_v], dim=1)  # [b, 2, d, f]

        # print(f"BaseWindEmbeddings of wind_u: weights.mean(): {weights[:, 0].mean().item()}, weights.std(): {weights[:, 0].std().item()}")
        # print(f"BaseWindEmbeddings of wind_v: weights.mean(): {weights[:, 1].mean().item()}, weights.std(): {weights[:, 1].std().item()}")

        return weights

@gin.register
class BaseBathyEmbeddings(BaseFeatureGenerator):
    """直接用水深作为输入特征"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 100.0):
        super().__init__(spec_shape)
        """
        basebathyembeddings = bathymetry
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        bathy = environdata.get('bathymetry').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        weights = bathy.repeat(1,1,1,self.spec_D,self.spec_F).view(num_spatial_points, 1, self.spec_D, self.spec_F)  # [b, 1, d, f]

        weights = weights / self.scale_factor  # make sure the scale of features are similar
        # print(f"BaseBathyEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights

@gin.register
class WindEmbeddings(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 20.0):
        super().__init__(spec_shape)
        """
        windembeddings = (wind_u * sin(theta) + wind_v * cos(theta)) * Cg
        风场在各个方向上的投影 - 群速度
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        U_proj = wind_u * torch.sin(theta_rad) + wind_v * torch.cos(theta_rad)
        weights = U_proj * metadata.get('Cg')

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"WindEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)

# new version of WindEmbeddings, make sure backward compatibility
@gin.register
class NewWindEmbeddings(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 0.5):
        super().__init__(spec_shape)
        """
        windembeddings = (wind_u * sin(theta) + wind_v * cos(theta)) * Cg
        风场在各个方向上的投影 - 群速度
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        U_proj = wind_u * torch.sin(theta_rad) + wind_v * torch.cos(theta_rad)
        weights = U_proj / metadata.get('Cg')   # 区别于之前的版本在于这里改为除以群速度，确保风速对高频波的影响更大

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"WindEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)


@gin.register
class SdnEmbeddings(BaseFeatureGenerator):
    """基于水深等环境数据生成破碎和耗散的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 20.0):
        super().__init__(spec_shape)
        """
        sdnembeddings = (DdDx * sin(theta) + DdDy * cos(theta)) * DFreq * spectra_points
        地形梯度沿着方向的作用量 - 频率密度 - 频谱自身能量密度
        """
        # self.mapper = nn.Linear(1, self.spec_D * self.spec_F)
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('bathymetry')
        # depth.shape: [2, 37, 45, 1, 1]
        depth_3d = depth.squeeze(-1).squeeze(-1)
        depthx_3d = nn.functional.pad(depth_3d.permute(0, 2, 1), (1,1), mode='circular').permute(0, 2, 1)
        # For depthy, pad dim=2 (W)
        depthy_3d = nn.functional.pad(depth_3d, (1,1), mode='replicate')
        depthx = depthx_3d.unsqueeze(-1).unsqueeze(-1)
        depthy = depthy_3d.unsqueeze(-1).unsqueeze(-1)
        DdDx = 0.5 * ((depthx[:, 2:, ...] - depthx[:, 1:-1, ...]) + (depthx[:, 1:-1, ...] - depthx[:, :-2, ...])) / metadata['Dlon']
        DdDy = 0.5 * ((depthy[:, :, 2:, ...] - depthy[:, :, 1:-1, ...]) + (depthy[:, :, 1:-1, ...] - depthy[:, :, :-2, ...])) / metadata['Dlat']
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系

        # 处理方式与wind类似，目的是得到地形在各个方向上的梯度作用
        bathy_proj = DdDx * torch.sin(theta_rad) + DdDy * torch.cos(theta_rad)
        bathy_proj = bathy_proj * metadata.get('DFreq')[None,None,None,None,:]  # 考虑频率分辨率的影响(谱密度信息)

        # 将bathymetry映射到与频率和方向相同的维度
        weights = bathy_proj.reshape(num_spatial_points, 1, self.spec_D, self.spec_F) * spectra_points  # 乘以频谱以体现其对频谱的影响

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"SdnEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights

@gin.register
class SdnEmbeddings2(BaseFeatureGenerator):
    """基于水深等环境数据生成破碎和耗散的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 20.0):
        super().__init__(spec_shape)
        """
        sdnembeddings = (DdDx * sin(theta) + DdDy * cos(theta)) * DFreq * spectra_points
        地形梯度沿着方向的作用量 - 频率密度 - 频谱自身能量密度
        """
        # self.mapper = nn.Linear(1, self.spec_D * self.spec_F)
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('bathymetry')
        # depth.shape: [2, 37, 45, 1, 1]
        depth_3d = depth.squeeze(-1).squeeze(-1)
        depthx_3d = nn.functional.pad(depth_3d.permute(0, 2, 1), (1,1), mode='circular').permute(0, 2, 1)
        # For depthy, pad dim=2 (W)
        depthy_3d = nn.functional.pad(depth_3d, (1,1), mode='replicate')
        depthx = depthx_3d.unsqueeze(-1).unsqueeze(-1)
        depthy = depthy_3d.unsqueeze(-1).unsqueeze(-1)
        DdDx = 0.5 * ((depthx[:, 2:, ...] - depthx[:, 1:-1, ...]) + (depthx[:, 1:-1, ...] - depthx[:, :-2, ...])) / metadata['Dlon']
        DdDy = 0.5 * ((depthy[:, :, 2:, ...] - depthy[:, :, 1:-1, ...]) + (depthy[:, :, 1:-1, ...] - depthy[:, :, :-2, ...])) / metadata['Dlat']
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系

        # 处理方式与wind类似，目的是得到地形在各个方向上的梯度作用
        bathy_proj = DdDx * torch.sin(theta_rad) + DdDy * torch.cos(theta_rad)
        bathy_proj = bathy_proj * metadata.get('DFreq')[None,None,None,None,:]  # 考虑频率分辨率的影响(谱密度信息)

        # 将bathymetry映射到与频率和方向相同的维度
        # 与之前版本不同，这里不乘以频谱值 (避免spectra迭代造成的数值不稳定)
        weights = bathy_proj.reshape(num_spatial_points, 1, self.spec_D, self.spec_F)

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"SdnEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights

@gin.register
class WwInterEmbeddings(BaseFeatureGenerator):
    """生成波浪间相互作用的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        wwinterembeddings = (wavenum + freq)
        因为四波相互作用的发生标准是k1 + k2 = k3 + k4, w1 + w2 = w3 + w4
        所以直接相加，也可以使得embedding1 + embedding2 = embedding3 + embedding4
        满足四波相互作用的基本条件
        """
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        wave_num = metadata.get('wavenum').repeat(1,1,1,self.spec_D,1)  # [b, h, w, d, f]
        wave_freq = metadata.get('freq').expand_as(wave_num)  # [b, h, w, d, f]
        weights = wave_num + wave_freq

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"WwInterEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)
    
@gin.register
class NeighborLandEmbeddings(BaseFeatureGenerator):
    """基于邻近陆地距离生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        1. 首先, 基于land_mask计算临近格点的neighbor_land_point的个数。
        2. 这个类先实现这个吧, 如果想结合水深, 那么再往下继承实现。
        """
        self.scale_factor = scale_factor
    
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('depth')
        land_mask = depth.unsqueeze(-1).unsqueeze(-1) > 0   # True for Sea, False for Land
        lm_im1, lm_i, lm_ip1 = get_stencils(land_mask.float(), 1, pad_left=1, pad_right=1, mode='replicate')
        # neighbor_land_mask_x = ((lm_i == 0) | (lm_im1 == 0) | (lm_ip1 == 0)).bool()
        neighbor_land_mask_x = ((lm_i == 0).float() + (lm_im1 == 0).float() + (lm_ip1 == 0).float())
        lm_im1, lm_i, lm_ip1 = get_stencils(land_mask.float(), 2, pad_left=1, pad_right=1, mode='replicate')
        # neighbor_land_mask_y = ((lm_i == 0) | (lm_im1 == 0) | (lm_ip1 == 0)).bool()
        neighbor_land_mask_y = ((lm_i == 0).float() + (lm_im1 == 0).float() + (lm_ip1 == 0).float())
        neighbor_land_mask = neighbor_land_mask_x + neighbor_land_mask_y
        neighbor_land_mask[~land_mask] = -1  # Land points set to -1
        weights = neighbor_land_mask.repeat(1,1,1,self.spec_D,self.spec_F)

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"NeighborLandEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)
    
@gin.register
class WindEmbeddings_Vec(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        windembeddings = (wind_u * sin(theta) + wind_v * cos(theta))
        风场在各个方向上的投影 (24维)
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        U_proj = wind_u * torch.sin(theta_rad) + wind_v * torch.cos(theta_rad)
        
        weights = U_proj / self.scale_factor
        # print(f"WindEmbeddings: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.reshape(num_spatial_points, 1, self.spec_D, 1)

@gin.register
class SdnEmbeddings_Vec(BaseFeatureGenerator):
    """基于水深等环境数据生成破碎和耗散的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 10000.0):
        super().__init__(spec_shape)
        """
        sdnembeddings = (DdDx * sin(theta) + DdDy * cos(theta))
        地形梯度沿着方向的作用量 - 频率密度 - 频谱自身能量密度
        """ 
        # self.mapper = nn.Linear(1, self.spec_D * self.spec_F)
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('bathymetry')
        # depth.shape: [2, 37, 45, 1, 1]
        depth_3d = depth.squeeze(-1).squeeze(-1)
        depthx_3d = nn.functional.pad(depth_3d.permute(0, 2, 1), (1,1), mode='circular').permute(0, 2, 1)
        # For depthy, pad dim=2 (W)
        depthy_3d = nn.functional.pad(depth_3d, (1,1), mode='replicate')
        depthx = depthx_3d.unsqueeze(-1).unsqueeze(-1)
        depthy = depthy_3d.unsqueeze(-1).unsqueeze(-1)
        DdDx = 0.5 * ((depthx[:, 2:, ...] - depthx[:, 1:-1, ...]) + (depthx[:, 1:-1, ...] - depthx[:, :-2, ...])) / metadata['Dlon']
        DdDy = 0.5 * ((depthy[:, :, 2:, ...] - depthy[:, :, 1:-1, ...]) + (depthy[:, :, 1:-1, ...] - depthy[:, :, :-2, ...])) / metadata['Dlat']
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系

        bathy_proj = DdDx * torch.sin(theta_rad) + DdDy * torch.cos(theta_rad)

        weights = bathy_proj / self.scale_factor  # 简单实现rescale
        # print(f"SdnEmbeddings_Vec: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.reshape(num_spatial_points, 1, self.spec_D, 1)

@gin.register
class WindEmbeddings_Vec2(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 1.0):
        super().__init__(spec_shape)
        """
        windembeddings = wind_u, wind_v
        风场在各个方向上的投影 (24维)
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1)  # [b, h, w, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1)  # [b, h, w, 1]
        U_proj = torch.stack([wind_u, wind_v], dim=-1).unsqueeze(-1)  # [b, h, w, 1, 2, 1]
        
        weights = U_proj / self.scale_factor
        # print(f"WindEmbeddings_Vec2: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.reshape(num_spatial_points, 1, 2, 1)
    
@gin.register
class SdnEmbeddings_Vec2(BaseFeatureGenerator):
    """基于水深等环境数据生成破碎和耗散的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 500.0):
        super().__init__(spec_shape)
        """
        sdnembeddings = depth
        地形梯度沿着方向的作用量 - 频率密度 - 频谱自身能量密度
        """ 
        # self.mapper = nn.Linear(1, self.spec_D * self.spec_F)
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('bathymetry')
        # depth.shape: [2, 37, 45, 1, 1]

        weights = depth / self.scale_factor  # 简单实现rescale
        # print(f"SdnEmbeddings_Vec2: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.reshape(num_spatial_points, 1, 1, 1)

@gin.register
class WindEmbeddings_noCg(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 20.0):
        super().__init__(spec_shape)
        """
        windembeddings = (wind_u * sin(theta) + wind_v * cos(theta)) * Cg
        风场在各个方向上的投影 - 群速度
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        U_proj = wind_u * torch.sin(theta_rad) + wind_v * torch.cos(theta_rad)
        weights = U_proj * torch.ones_like(metadata.get('Cg'))

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"WindEmbeddings_noCg: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)

@gin.register
class SdnEmbeddings_OnlyDepth(BaseFeatureGenerator):
    """基于水深等环境数据生成破碎和耗散的特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 10000.0):
        super().__init__(spec_shape)
        """
        sdnembeddings = (DdDx * sin(theta) + DdDy * cos(theta)) * DFreq * spectra_points
        地形梯度沿着方向的作用量 - 频率密度 - 频谱自身能量密度
        """
        # self.mapper = nn.Linear(1, self.spec_D * self.spec_F)
        self.scale_factor = scale_factor
        
    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        depth = environdata.get('bathymetry')
        # depth.shape: [2, 37, 45, 1, 1]
        bathy_proj = depth.squeeze(-1).squeeze(-1).repeat(1,1,1,self.spec_D,self.spec_F) # [b, h, w, d, f]

        # 将bathymetry映射到与频率和方向相同的维度
        # 与之前版本不同，这里不乘以频谱值 (避免spectra迭代造成的数值不稳定)
        weights = bathy_proj.reshape(num_spatial_points, 1, self.spec_D, self.spec_F)

        weights = weights / self.scale_factor  # 简单实现rescale
        # print(f"SdnEmbeddings_OnlyDepth: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights
    
@gin.register
class WindEmbeddings_noCg_Square(BaseFeatureGenerator):
    """基于风场数据 (u, v) 生成特征图。"""
    def __init__(self, spec_shape: tuple = (24, 30), scale_factor: float = 10.0):
        super().__init__(spec_shape)
        """
        windembeddings = (wind_u * sin(theta) + wind_v * cos(theta)) * Cg
        风场在各个方向上的投影 - 群速度
        """
        self.scale_factor = scale_factor

    def forward(
        self, 
        spectra_points: wavetypings.StationSpectra,
        environdata: wavetypings.EnvironmentDataDict, 
        metadata: Optional[wavetypings.MetadataDict] = None,
        num_spatial_points: int = None
    ) -> torch.Tensor:
        theta_reg = metadata.get('theta') * 180.0 / torch.pi  # 转为角度
        theta_rad = ((180 - theta_reg) % 360) * torch.pi / 180.0  # 转为弧度并调整参考系
        wind_u = environdata.get('wind_u').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        wind_v = environdata.get('wind_v').unsqueeze(-1).unsqueeze(-1)  # [b, h, w, 1, 1]
        U_proj = wind_u * torch.sin(theta_rad) + wind_v * torch.cos(theta_rad)
        weights = U_proj * torch.ones_like(metadata.get('Cg')) * U_proj.abs()

        weights = weights / self.scale_factor  # 简单实现rescale
        print(f"WindEmbeddings_noCg_square: weights.mean(): {weights.mean().item()}, weights.std(): {weights.std().item()}")

        return weights.view(num_spatial_points, 1, self.spec_D, self.spec_F)