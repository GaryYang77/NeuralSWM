# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""
import torch
from typing import Dict, Optional, Union, List
from torch import nn
from tqdm import tqdm
import gin

from waden_hpc import wavetypings
from waden_hpc import flux_calculation
from neuralwave import mappers
from neuralwave import transforms
from neuralwave import embeddings
from networks import UNet, MLP

@gin.register
class BaseParameterization(nn.Module):
    """
    Base class for wave parameterizations.
    This class serves as a no-op parameterization, passing the input spectra through unchanged.
    """
    
    def __init__(self):
        super().__init__()

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        Apply the parameterization to the input wave spectra.

        Args:
            spectra: Input wave spectra [B, H, W, D, F]
            environdata: Optional environdata (e.g., wind, bathymetry)
            mask: Optional mask to apply to the spectra

        Returns:
            spectra: Pa1rameterized wave spectra [B, H, W, D, F]
        """
        return torch.zeros_like(spectra)  # No-op by default

    def compute_input_norm(self, train_loader, model, device):
        """Default placeholder for parameterization-specific input norm computation."""
        return NotImplemented

@gin.register
class MLPParameterization(BaseParameterization):
    """
    Use a simple MLP to learn source/sink terms from environmental data.
    """
    
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Dict[str, embeddings.BaseFeatureGenerator]] = gin.REQUIRED,
        mlp_input_dim: int = gin.REQUIRED,
        **kwargs
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.feature_generators = nn.ModuleDict(feature_generators) if feature_generators is not None else nn.ModuleDict()
        self.mlp_input_dim = mlp_input_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 720)
        )

    def compute_input_norm(self, train_loader, model, device):
        if not hasattr(self, "mlp_input_dim"):
            return NotImplemented

        min_ = torch.full((self.mlp_input_dim,), float("inf"), device=device, dtype=torch.float64)
        max_ = torch.full((self.mlp_input_dim,), -float("inf"), device=device, dtype=torch.float64)

        with torch.no_grad():
            for batch in tqdm(train_loader, desc="Computing input norm"):
                spec_ini, forcings, bathy, spec_label, mask, sparse_mask, _ = batch
                spec_ini = spec_ini.squeeze(1).to(device)
                bathy_step0 = bathy[:, 0].squeeze(-1).to(device)
                forc_step0 = forcings[:, 0].to(device)
                mask_in = mask.squeeze(-1).squeeze(1).to(device)
                spec_ini[torch.isnan(spec_ini)] = 0.0

                environ = {
                    "depth": bathy_step0,
                    "bathymetry": forc_step0[:, :, :, 0],
                    "wind_u": forc_step0[:, :, :, 1],
                    "wind_v": forc_step0[:, :, :, 2],
                }

                freq = model.metadata.get("freq", None)
                depth = environ.get("depth").unsqueeze(-1).unsqueeze(-1)
                wavenum = model.wavenum_solver(freq=freq, depth=depth, metadata=model.metadata)
                group_velocity = model.group_velocity_calculator(freq=freq, wavenum=wavenum, depth=depth)
                metadata = model.metadata.copy()
                metadata.update({"wavenum": wavenum, "Cg": group_velocity})

                feats = self.build_combined_features(spec_ini, environ, metadata, mask_in)
                if feats.shape[1] != self.mlp_input_dim:
                    raise ValueError(
                        f"归一化维度不匹配: 预期 {self.mlp_input_dim}, 实际 {feats.shape[1]}"
                    )

                feats = feats.reshape(-1, self.mlp_input_dim).double()
                batch_min = feats.min(dim=0).values
                batch_max = feats.max(dim=0).values
                min_ = torch.minimum(min_, batch_min)
                max_ = torch.maximum(max_, batch_max)

        global_max = torch.max(max_)
        global_max_safe = torch.clamp(global_max, min=1e-8)
        scale = torch.abs(max_ - min_)
        scale = torch.where(scale == 0, torch.full_like(scale, global_max_safe), scale)

        return scale.float()
    
    def _apply_input_norm(
        self,
        combined_features: torch.Tensor,
        input_norm: Optional[Dict[str, torch.Tensor]],
        expected_dim: int,
    ) -> torch.Tensor:
        if input_norm is None:
            return combined_features
        scale = input_norm.get("scale") if isinstance(input_norm, dict) else None
        if scale is None:
            raise ValueError("input_norm 需要包含 scale")
        if scale.numel() != expected_dim:
            raise ValueError(
                f"归一化维度不匹配: 预期 {expected_dim}, 实际 scale {scale.numel()}"
            )
        scale_safe = torch.where(scale == 0, torch.ones_like(scale), scale)
        return combined_features / scale_safe

    def build_combined_features(
        self,
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None,
    ) -> torch.Tensor:

        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        spectra_mapped = self.spectra_mapper(spectra_masked, environdata)
        b, h, w, d, f = spectra_mapped.shape

        if len(self.feature_generators) > 0:
            num_spatial_points = b * h * w
            spectra_points = spectra_mapped.reshape(num_spatial_points, 1, d, f)

            # Flatten each channel to tolerate mismatched trailing dims (e.g., D x F vs D x 1).
            flattened_channels: List[torch.Tensor] = [spectra_points.reshape(num_spatial_points, -1)]

            for key, generator in self.feature_generators.items():
                feature_map = generator(spectra_points, environdata, metadata, num_spatial_points)
                flattened_channels.append(feature_map.reshape(num_spatial_points, -1))

            combined_features = torch.cat(flattened_channels, dim=1)
        else:
            wind_u = environdata.get('wind_u')
            wind_v = environdata.get('wind_v')
            bathy = environdata.get('bathymetry')

            spectra_flat = spectra_mapped.view(b * h * w, d * f)
            env_features_flat = torch.stack([
                wind_u.reshape(b * h * w),
                wind_v.reshape(b * h * w),
                bathy.reshape(b * h * w)
            ], dim=-1)

            combined_features = torch.cat([env_features_flat, spectra_flat * 0.01], dim=-1)

        if combined_features.shape[1] != self.mlp_input_dim:
            raise ValueError(f"MLP 输入维度不匹配: 预期 {self.mlp_input_dim}, 实际 {combined_features.shape[1]}")
        return combined_features

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        b, h, w, d, f = spectra.shape

        combined_features = self.build_combined_features(spectra, environdata, metadata, mask)

        input_norm = None if environdata is None else environdata.get("input_norm")
        combined_features = self._apply_input_norm(combined_features, input_norm, self.mlp_input_dim)

        stot_flat = self.mlp(combined_features)  # [B*H*W, Features]
        
        # 6. Reshape 回原始谱形状
        stot = stot_flat.view(b, h, w, d, f)
        
        # 7. 使用 DeTransform 再次应用掩码，确保陆地点的输出为0
        # 这一步至关重要，可以清除 MLP 在陆地点上可能产生的非零输出
        stot_final = self.spectra_detransform(stot, mask=mask)
        
        return stot_final * 0.001

@gin.register
class GlobalMLPParameterization(MLPParameterization):
    """
    Inherits from MLPParameterization but adds intra-batch blocking for memory efficiency (For Global Simulations).
    """
    
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Dict[str, embeddings.BaseFeatureGenerator]] = gin.REQUIRED,
        mlp_input_dim: int = gin.REQUIRED,
        num_intra_batch_block: Optional[int] = None,
        **kwargs
    ):
        super().__init__(
            spectra_entransform,
            spectra_detransform,
            spectra_mapper,
            spatial_mapper,
            feature_generators,
            mlp_input_dim,
        )

        self.num_intra_batch_block = num_intra_batch_block


    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        b, h, w, d, f = spectra.shape

        combined_features = self.build_combined_features(spectra, environdata, metadata, mask)

        input_norm = None if environdata is None else environdata.get("input_norm")
        combined_features = self._apply_input_norm(combined_features, input_norm, self.mlp_input_dim)

        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            stot_flat = self.mlp(combined_features)  # [B*H*W, Features]
        else:
            n_points = combined_features.shape[0]
            blocks = int(self.num_intra_batch_block)
            block_size = (n_points + blocks - 1) // blocks
            outputs = []
            for start in range(0, n_points, block_size):
                end = min(start + block_size, n_points)
                outputs.append(self.mlp(combined_features[start:end]))
            stot_flat = torch.cat(outputs, dim=0)
        
        # 6. Reshape 回原始谱形状
        stot = stot_flat.view(b, h, w, d, f)
        
        # 7. 使用 DeTransform 再次应用掩码，确保陆地点的输出为0
        # 这一步至关重要，可以清除 MLP 在陆地点上可能产生的非零输出
        stot_final = self.spectra_detransform(stot, mask=mask)
        
        return stot_final

@gin.register
class SamplingMLPParameterization(MLPParameterization):
    """
    Use a simple MLP to learn source/sink terms from sampling environmental data.
    """
    
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Dict[str, embeddings.BaseFeatureGenerator]] = gin.REQUIRED,
        mlp_input_dim: int = gin.REQUIRED,
        sample_ratio: Optional[float] = gin.REQUIRED,   # 新增：有效海洋点采样比例
        min_samples: Optional[int] = gin.REQUIRED,     # 新增：每批次最少采样点
        num_intra_batch_block: Optional[int] = None,   # 对未采样点分块前向，减激活
        **kwargs
    ):
        super().__init__(
            spectra_entransform,
            spectra_detransform,
            spectra_mapper,
            spatial_mapper,
            feature_generators,
            mlp_input_dim,
        )
        self.sample_ratio = sample_ratio if sample_ratio is not None else 0.2
        self.min_samples = min_samples if min_samples is not None else 1
        self.num_intra_batch_block = num_intra_batch_block

    def _run_mlp_blocked(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            return self.mlp(inputs)
        n_points = inputs.shape[0]
        blocks = int(self.num_intra_batch_block)
        block_size = (n_points + blocks - 1) // blocks
        outputs = []
        for start in range(0, n_points, block_size):
            end = min(start + block_size, n_points)
            outputs.append(self.mlp(inputs[start:end]))
        return torch.cat(outputs, dim=0)

    def forward(
            self,
            spectra: wavetypings.FieldSpectra,
            environdata: Optional[wavetypings.EnvironmentDataDict] = None,
            metadata: Optional[wavetypings.MetadataDict] = None,
            mask: Optional[wavetypings.ValidMask] = None,
        ) -> wavetypings.StotSpectra:
            spectra_masked = self.spectra_entransform(spectra, mask=mask)
            spectra_mapped = self.spectra_mapper(spectra_masked, environdata)
            b, h, w, d, f = spectra_mapped.shape

            combined_features = self.build_combined_features(spectra, environdata, metadata, mask)

            input_norm = None if environdata is None else environdata.get("input_norm")
            combined_features = self._apply_input_norm(combined_features, input_norm, self.mlp_input_dim)

            # 有效海洋点索引
            mask_flat = mask.view(-1)         # [B*H*W]
            valid_idx = torch.nonzero(mask_flat, as_tuple=False).squeeze(1)
            n_valid = valid_idx.numel()
            if n_valid == 0:
                stot = torch.zeros((b, h, w, d, f), device=spectra.device, dtype=spectra.dtype)
                stot_final = self.spectra_detransform(stot, mask=mask)
                return stot_final * 0.001
            n_sample = max(int(n_valid * self.sample_ratio), self.min_samples)
            n_sample = min(n_sample, n_valid)

            # 采样子集（有梯度）
            sample_idx = valid_idx[torch.randperm(n_valid, device=mask_flat.device)[:n_sample]]
            stot_sample = self.mlp(combined_features[sample_idx])  # 有梯度

            # 未采样的海洋点（无梯度，避免图膨胀）
            with torch.no_grad():
                rest_mask = torch.ones(n_valid, device=mask_flat.device, dtype=torch.bool)
                rest_mask[:n_sample] = False
                rest_idx = valid_idx[rest_mask]
                stot_rest = None
                if rest_idx.numel() > 0:
                    stot_rest = self._run_mlp_blocked(combined_features[rest_idx])

            # 汇总回全场
            stot_full = torch.zeros((b * h * w, d * f), device=combined_features.device, dtype=combined_features.dtype)
            stot_full[sample_idx] = stot_sample
            if rest_idx.numel() > 0:
                stot_full[rest_idx] = stot_rest
            stot = stot_full.view(b, h, w, d, f)

            stot_final = self.spectra_detransform(stot, mask=mask)
            return stot_final * 0.001

@gin.register
class CNNFusionParameterization(nn.Module):
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Dict[str, embeddings.BaseFeatureGenerator]] = gin.REQUIRED,
        env_feature_dim: int = gin.REQUIRED,
        embedding_dim: int = gin.REQUIRED,
        spec_shape: tuple = (24, 30),  # (D, F)
        **kwargs
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.feature_generators = nn.ModuleDict(feature_generators) if feature_generators is not None else nn.ModuleDict()

        self.spec_D, self.spec_F = spec_shape
        self.n_spec_features = self.spec_D * self.spec_F

        self.env_encoder = nn.Sequential(
            nn.Linear(env_feature_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

        self.spectra_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.LayerNorm([16, self.spec_D, self.spec_F]),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.LayerNorm([32, self.spec_D, self.spec_F]),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, embedding_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, self.n_spec_features)
        )

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        Apply CNN-based parameterization using a compiler-friendly, full-tensor workflow.
        """
        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        wind_u = environdata.get('wind_u')
        wind_v = environdata.get('wind_v')
        bathy = environdata.get('bathymetry')
        
        b, h, w, d, f = spectra_masked.shape
        num_spatial_points = b * h * w
        
        # [B, H, W, D, F] -> [B*H*W, 1, D, F]
        spectra_image = spectra_masked.reshape(num_spatial_points, 1, d, f)
        spectra_mapped = self.spectra_mapper(spectra_masked, environdata)
        # Shape: [B*H*W, 1, D, F] -> [B*H*W, embedding_dim]
        spectra_embedding = self.spectra_encoder(spectra_image)
        
        if len(self.feature_generators) > 0:
            num_spatial_points = b * h * w
            # [B, H, W, D, F] -> [B*H*W, 1, D, F]
            spectra_points = spectra_mapped.reshape(num_spatial_points, 1, d, f)
            input_channels = []
            
            for key, generator in self.feature_generators.items():
                feature_map = generator(spectra_points, environdata, metadata, num_spatial_points)
                input_channels.append(feature_map)
            
            # 在通道维度(dim=1)上拼接所有特征
            # 形状变为 [B*H*W, 1 + N_features*D*F] -> [B*H*W, Features]
            env_features_flat = torch.cat(input_channels, dim=1).reshape(num_spatial_points, -1)
        else:
            # [B, H, W] -> [B*H*W, 3]
            env_features_flat = torch.stack([
                wind_u.reshape(num_spatial_points),
                wind_v.reshape(num_spatial_points),
                bathy.reshape(num_spatial_points)
            ], dim=-1)
        
        # Shape: [B*H*W, 3] -> [B*H*W, embedding_dim]
        env_embedding = self.env_encoder(env_features_flat)

        # Shape: [B*H*W, embedding_dim * 2]
        combined_embedding = torch.cat([spectra_embedding, env_embedding], dim=-1)
        
        # Shape: [B*H*W, embedding_dim * 2] -> [B*H*W, D*F]
        stot_flat = self.decoder(combined_embedding)
        
        # Shape: [B*H*W, D*F] -> [B, H, W, D, F]
        stot = stot_flat.reshape(b, h, w, d, f)
        
        stot_final = self.spectra_detransform(stot, mask=mask)
        
        return stot_final

# TODO: 这里可以做很多超参实验，比如UNet的深度或者宽度，或者不同的特征组合
@gin.register
class UNetParameterization(nn.Module):
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Dict[str, embeddings.BaseFeatureGenerator] = gin.REQUIRED,
        unet: UNet = gin.REQUIRED,
        spec_shape: tuple = (24, 30)  # (D, F)
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.spec_D, self.spec_F = spec_shape
        
        # 使用 nn.ModuleDict 来确保PyTorch能正确追踪这些模块
        self.feature_generators = nn.ModuleDict(feature_generators)
        
        # 使用gin配置的UNet而不是自己创建
        self.unet = unet

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        使用U-Net和动态特征工程进行参数化。
        """
        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        
        b, h, w, d, f = spectra_masked.shape
        num_spatial_points = b * h * w
        
        # [B, H, W, D, F] -> [B*H*W, 1, D, F]
        spectra_points = spectra_masked.reshape(num_spatial_points, 1, d, f)
        
        # 准备一个列表来收集所有的输入通道
        input_channels = [spectra_points]  # 首先是频谱通道
        
        # 遍历字典中的每个特征生成器
        for key, generator in self.feature_generators.items():
            # 调用生成器，传入所需的环境数据
            feature_map = generator(spectra_points, environdata, metadata, num_spatial_points)
            input_channels.append(feature_map)
        
        # 在通道维度(dim=1)上拼接所有特征
        # 形状变为 [B*H*W, 1 + N_features, D, F]
        unet_input = torch.cat(input_channels, dim=1)
        
        # 将拼接后的张量送入U-Net
        # U-Net输出形状为 [B*H*W, 1, D, F]
        stot_image = self.unet(unet_input)
        
        # [B*H*W, 1, D, F] -> [B, H, W, D, F]
        stot = stot_image.reshape(b, h, w, d, f)
        
        stot_final = self.spectra_detransform(stot, mask=mask)
        
        return stot_final * 0.001

@gin.register
class WaveWaveInteractionParameterization(nn.Module):
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Dict[str, embeddings.BaseFeatureGenerator] = gin.REQUIRED,
        base_channels: int = 32,
        spec_shape: tuple = (24, 30)  # (D, F)
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.spec_D, self.spec_F = spec_shape
        
        # 使用 nn.ModuleDict 来确保PyTorch能正确追踪这些模块
        self.feature_generators = nn.ModuleDict(feature_generators)
        
        # 计算U-Net的输入通道数：1（原始频谱）+ N（特征数量）
        num_feature_channels = len(self.feature_generators)
        in_channels = 1 + num_feature_channels
        
        # U-Net的输出是单通道的频谱图
        out_channels = 1
        
        # 实例化U-Net
        self.unet = UNet(
            in_channels=in_channels, 
            out_channels=out_channels, 
            base_channels=base_channels
        )
    
    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        使用U-Net和动态特征工程进行参数化。
        """
        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        
        b, h, w, d, f = spectra_masked.shape
        num_spatial_points = b * h * w
        
        # [B, H, W, D, F] -> [B*H*W, 1, D, F]
        spectra_points = spectra_masked.reshape(num_spatial_points, 1, d, f)
        
        # 准备一个列表来收集所有的输入通道
        input_channels = [spectra_points]  # 首先是频谱通道
        
        # 遍历字典中的每个特征生成器
        for key, generator in self.feature_generators.items():
            # 调用生成器，传入所需的环境数据
            feature_map = generator(spectra_points, environdata, metadata, num_spatial_points)
            input_channels.append(feature_map)
        
        # 在通道维度(dim=1)上拼接所有特征
        # 形状变为 [B*H*W, 1 + N_features, D, F]
        unet_input = torch.cat(input_channels, dim=1)
        
        # 将拼接后的张量送入U-Net
        # U-Net输出形状为 [B*H*W, 1, D, F]
        stot_image = self.unet(unet_input)
        
        # [B*H*W, 1, D, F] -> [B, H, W, D, F]
        stot = stot_image.reshape(b, h, w, d, f)
        
        stot_final = self.spectra_detransform(stot, mask=mask)
        
        return stot_final

@gin.register
class SplitParameterization(nn.Module):
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        stot_generators: Dict[str, Dict[str, nn.Module]] = gin.REQUIRED,
        spec_shape: tuple = (24, 30),  # (D, F)
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.spec_D, self.spec_F = spec_shape
        
        # 使用 nn.ModuleDict 来确保PyTorch能正确追踪这些模块
        self.feature_generators = nn.ModuleDict()
        self.networks = nn.ModuleDict()
        
        # 从配置中直接获取embedding和对应的网络
        for stot_name, components in stot_generators.items():
            self.feature_generators[stot_name] = components['embedding']
            self.networks[stot_name] = components['network']

        self.thflux_calculator = flux_calculation.ThetaFlux()
        self.kflux_calculator = flux_calculation.WavenumberFlux()
    
    def apply_kflux_prog(
        self,
        spectra: wavetypings.FieldSpectra,
        stot_wwi: torch.Tensor,
        metadata: Optional[wavetypings.MetadataDict] = None,
    ) -> torch.Tensor:
        # kflx_minus, kflx_plus = self.kflux_calculator.calculate_flux(
        #     spectra, stot_wwi, Dgrid=metadata.get('DFreq'), target_dim=4, dt=metadata.get('dt_stot')
        # )
        kflx_minus, kflx_plus = self.kflux_calculator.calculate_flux(
            spectra, stot_wwi, wavenum=metadata.get('wavenum'), target_dim=4, dt=metadata.get('dt_stot'), khf=7.0
        )
        kstot_pro = kflx_minus - kflx_plus
        return kstot_pro

    def apply_thflux_prog(
        self,
        spectra: wavetypings.FieldSpectra,
        stot_wwi: torch.Tensor,
        metadata: Optional[wavetypings.MetadataDict] = None,
    ) -> torch.Tensor:
        thflx_minus, thflx_plus = self.thflux_calculator.calculate_flux(
            spectra, stot_wwi, Dgrid=metadata.get('DTH'), target_dim=3, dt=metadata.get('dt_stot')
        )
        thstot_pro = (thflx_minus - thflx_plus) / metadata.get('DTH')
        return thstot_pro

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        使用多个U-Net和动态特征工程进行参数化。
        """
        spectra = self.spectra_entransform(spectra, mask=mask)
        
        b, h, w, d, f = spectra.shape
        num_spatial_points = b * h * w
        
        # [B, H, W, D, F] -> [B*H*W, 1, D, F]
        spectra_points = spectra.reshape(num_spatial_points, 1, d, f)
        
        stot_list = []
        for feature_name, stot_net in self.networks.items():
            feature_map = self.feature_generators[feature_name](spectra_points, environdata, metadata, num_spatial_points)
            feature_input = torch.cat([spectra_points, feature_map], dim=1)
            stot_image = stot_net(feature_input)
            if feature_name == 'wwinter':
                kstot_image = self.apply_kflux_prog(spectra, stot_image[:, 0:1].reshape(b, h, w, d, f), metadata)
                stot_list.append(kstot_image)   # [1, B, H, W, D, F]
                thstot_image = self.apply_thflux_prog(spectra, stot_image[:, 1:2].reshape(b, h, w, d, f), metadata)
                stot_list.append(thstot_image)   # [1, B, H, W, D, F]
            else:
                stot_image = stot_image.reshape(b, h, w, d, f)
                stot_list.append(stot_image)   # [B, H, W, D, F]

        # 将所有U-Net的输出相加(这个策略也可以调整)
        stot_image_sum = torch.stack(stot_list, dim=0).sum(dim=0)   # TODO：20251013--目前发现直接相加会导致输出爆炸

        stot_final = self.spectra_detransform(stot_image_sum, mask=mask)

        return stot_final

@gin.register
class ImproveSplitParameterization(SplitParameterization):
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED,
        stot_generators: Dict[str, Dict[str, nn.Module]] = gin.REQUIRED,
        spec_shape: tuple = (24, 30),  # (D, F)
    ):
        super().__init__(
            spectra_entransform,
            spectra_detransform,
            spectra_mapper,
            spatial_mapper,
            stot_generators,
            spec_shape
        )

        self.kflux_calculator = flux_calculation.WavenumberFlux2()
    
    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: Optional[wavetypings.EnvironmentDataDict] = None,
        metadata: Optional[wavetypings.MetadataDict] = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.StotSpectra:
        """
        使用多个U-Net和动态特征工程进行参数化。
        """
        spectra = self.spectra_entransform(spectra, mask=mask)
        
        b, h, w, d, f = spectra.shape
        num_spatial_points = b * h * w
        
        # [B, H, W, D, F] -> [B*H*W, 1, D, F]
        spectra_points = spectra.reshape(num_spatial_points, 1, d, f)
        
        stot_list = []
        for feature_name, stot_net in self.networks.items():
            if feature_name == 'wwinter':
                feature_map_1 = self.feature_generators[feature_name](spectra_points, environdata, metadata, num_spatial_points)
                # 相比原版多了一个sdn特征生成器, 在WW这里希望能够加入地形的显性影响（思路来自k通量的计算公式）
                # 2025.10.30: 相比原版抛开了spectra的输入，因为这里stot_image扮演的是Cg的角色，而Cg是一个与环境相关的变量，与频谱无关
                # 2025.10.30: 之前容易跑崩，推测很大的问题就在与spectra的输入，导致大spectra -> 大Cg -> 大stot，形成正反馈，最终数值爆炸
                # 2025.10.31: 已验证确实不会跑崩，但是sparse=0.1的效果不如预期。谱内传播好像不太准确，当前还在测试（scale和add spcetra）。
                feature_map_2 = self.feature_generators['sdn'](spectra_points, environdata, metadata, num_spatial_points) 
                feature_input = torch.cat([feature_map_1, feature_map_2], dim=1)
                stot_image = stot_net(feature_input)
                kstot_image = self.apply_kflux_prog(spectra, stot_image[:, 0:1].reshape(b, h, w, d, f), metadata)
                stot_list.append(kstot_image)   # [1, B, H, W, D, F]
                thstot_image = self.apply_thflux_prog(spectra, stot_image[:, 1:2].reshape(b, h, w, d, f), metadata)
                stot_list.append(thstot_image)   # [1, B, H, W, D, F]
            else:
                feature_map = self.feature_generators[feature_name](spectra_points, environdata, metadata, num_spatial_points)
                feature_input = torch.cat([spectra_points, feature_map], dim=1)
                stot_image = stot_net(feature_input)
                stot_image = stot_image.reshape(b, h, w, d, f)
                stot_list.append(stot_image)   # [B, H, W, D, F]

        stot_image_sum = torch.stack(stot_list, dim=0).sum(dim=0)
        stot_final = self.spectra_detransform(stot_image_sum, mask=mask)

        return stot_final