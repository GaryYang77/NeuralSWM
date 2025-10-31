import gin
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Optional


@gin.configurable
class MLP(nn.Module):
    """
    Configurable MLP.
    - depth: number of hidden layers (0 means no hidden layer; direct Linear input->output)
    - hidden_dim: width for each hidden layer
    - use_layernorm: whether to apply LayerNorm after each hidden Linear
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int = 2,
        hidden_dim: int = 256,
        use_layernorm: bool = True,
    ):
        super().__init__()
        assert depth >= 0, "depth must be >= 0"
        self.in_channels = in_channels
        self.out_channels = out_channels

        layers: list[nn.Module] = []

        if depth == 0:
            # Direct linear mapping
            layers.append(nn.Linear(in_channels, out_channels))
        else:
            # First hidden layer
            layers.append(nn.Linear(in_channels, hidden_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU(inplace=True))

            # Middle hidden layers (depth-1 times total hidden layers)
            for _ in range(depth - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_layernorm:
                    layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.ReLU(inplace=True))

            # Output head
            layers.append(nn.Linear(hidden_dim, out_channels))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Support (N, D) and (..., D) with D == in_channels
        if x.shape[-1] != self.in_channels:
            raise ValueError(f"Expected last dim == {self.in_channels}, got {x.shape[-1]}")
        orig_shape = x.shape[:-1]
        x = x.reshape(-1, self.in_channels)
        y = self.mlp(x)
        return y.reshape(*orig_shape, self.out_channels)


if __name__ == "__main__":
    # Small tests similar to unet_custom.py style
    torch.manual_seed(0)

    tests = [
        {"in_channels": 720, "out_channels": 720, "depth": 2, "hidden_dim": 128},
        {"in_channels": 32, "out_channels": 5, "depth": 1, "hidden_dim": 128},
        {"in_channels": 64, "out_channels": 2, "depth": 3, "hidden_dim": 256},
    ]

    all_passed = True

    for i, cfg in enumerate(tests, 1):
        try:
            print(f"\nTest {i}: {cfg}")
            model = MLP(**cfg)

            # 2D input
            x2d = torch.randn(4, cfg["in_channels"])
            y2d = model(x2d)
            print(f"  2D in: {x2d.shape} -> out: {y2d.shape}")
            assert y2d.shape == (4, cfg["out_channels"])

            # ND input where last dim matches in_channels
            xnd = torch.randn(2, 3, cfg["in_channels"])
            ynd = model(xnd)
            print(f"  ND in: {xnd.shape} -> out: {ynd.shape}")
            assert ynd.shape == (2, 3, cfg["out_channels"])

            print("  ✓ Passed")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            all_passed = False

    if all_passed:
        print("\n🎉 All MLP tests passed.")
    else:
        print("\n⚠️ Some MLP tests failed.")