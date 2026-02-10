import gin
import torch
from torch import nn
from typing import List, Optional

from .unet_custom import UNet
from .mlp_custom import MLP


@gin.configurable
class WindFeatMLPUNet(nn.Module):
    """Learn a spectral feature from raw wind (u, v) via MLP, then fuse with UNet.

    Args:
        input_dim: number of wind-related scalar inputs (default 2 for u, v).
        spec_shape: spectral grid (D, F).
        mlp_hidden: hidden width for the wind MLP.
        mlp_depth: number of hidden layers for the wind MLP.
        mlp_use_layernorm: whether to apply LayerNorm in the wind MLP.
        unet_in_channels: total channels fed into UNet (spectra + uv_mlp + extra features).
        unet_base_channels: base width of UNet encoder.
        unet_depth: UNet encoder depth.
        unet_bilinear: whether to use bilinear upsampling (lighter than transposed conv).
    """

    def __init__(
        self,
        input_dim: int = 2,
        spec_shape: tuple = (24, 30),
        mlp_hidden: int = 192,
        mlp_depth: int = 2,
        mlp_use_layernorm: bool = True,
        unet_in_channels: int = 4,
        unet_base_channels: int = 28,
        unet_depth: int = 4,
        unet_bilinear: bool = True,
    ) -> None:
        super().__init__()
        self.spec_D, self.spec_F = spec_shape
        self.input_dim = input_dim
        self.unet_in_channels = unet_in_channels

        self.uv_mlp = MLP(
            in_channels=input_dim,
            out_channels=self.spec_D * self.spec_F,
            depth=mlp_depth,
            hidden_dim=mlp_hidden,
            use_layernorm=mlp_use_layernorm,
        )

        self.unet = UNet(
            in_channels=unet_in_channels,
            out_channels=1,
            base_channels=unet_base_channels,
            depth=unet_depth,
            bilinear=unet_bilinear,
        )

    def forward(
        self,
        spectra_points: torch.Tensor,
        uv_inputs: torch.Tensor,
        extra_channels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run wind MLP -> reshape -> concat -> UNet.

        Args:
            spectra_points: [N, 1, D, F] spectral input per spatial point.
            uv_inputs: [N, input_dim] raw wind scalars (e.g., u, v).
            extra_channels: optional tensor shaped [N, C, D, F].

        Returns:
            Tensor shaped [N, 1, D, F].
        """
        if uv_inputs.shape[-1] != self.input_dim:
            raise ValueError(f"Expected uv_inputs last dim {self.input_dim}, got {uv_inputs.shape[-1]}")

        num_points = uv_inputs.shape[0]
        uv_features_flat = self.uv_mlp(uv_inputs)  # [N, D*F]
        uv_feature_map = uv_features_flat.view(num_points, 1, self.spec_D, self.spec_F)

        channels = [spectra_points, uv_feature_map]
        if extra_channels is not None:
            unet_input = torch.cat([*channels, extra_channels], dim=1)
        else:
            unet_input = torch.cat(channels, dim=1)

        if unet_input.shape[1] != self.unet_in_channels:
            raise ValueError(
                f"UNet in_channels mismatch: configured {self.unet_in_channels}, got {unet_input.shape[1]}"
            )

        return self.unet(unet_input)
