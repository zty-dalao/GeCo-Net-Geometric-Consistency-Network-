"""Quaternion structured MLP for per-voxel multi-view weights.

The module implements the requested path:

    772 real -> quaternion 1x1 conv 772->256
                    -> quaternion activation
                    -> quaternion 1x1 conv 256->256
                    -> real 1x1 conv 256->1 (view logit)

The 772 input is [feature, cross-view mean, cross-view variance, geometry]
for one voxel and one view.  The 256-dimensional transformed feature is
weighted across views and returned as [C, N], matching the original
``adafusor`` interface.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from submodel.quaternion_encoder import HamiltonConv2d, QuaternionReLU


class QuaternionWeightFusor(nn.Module):
    """Quaternion-structured replacement for the adaptive fusion weight MLP.

    Args:
        feature_channels: Per-view feature width, normally 256.
        geometry_channels: Geometry width; current design requires 4 channels
            [u, v, sin(theta), cos(theta)].
        activation: ``relu`` uses componentwise quaternion ReLU.
    """

    def __init__(
        self,
        feature_channels: int = 256,
        geometry_channels: int = 4,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if feature_channels != 256:
            raise ValueError(
                "QuaternionWeightFusor currently follows the requested 772->256 design "
                "and therefore requires feature_channels=256."
            )
        if geometry_channels != 4:
            raise ValueError(
                "QuaternionWeightFusor currently requires geometry_channels=4 "
                "([u, v, sin(theta), cos(theta)])."
            )

        self.feature_channels = feature_channels
        self.geometry_channels = geometry_channels
        input_channels = feature_channels * 3 + geometry_channels  # 772

        if activation.lower() not in {"relu", "gelu"}:
            raise ValueError("activation must be 'relu' or 'gelu'")
        self.qact1 = (
            QuaternionReLU(inplace=False)
            if activation.lower() == "relu"
            else nn.GELU()
        )
        self.qact2 = (
            QuaternionReLU(inplace=False)
            if activation.lower() == "relu"
            else nn.GELU()
        )

        # 772 real = 193 quaternions -> 256 real = 64 quaternions.
        self.qconv1 = HamiltonConv2d(
            input_channels, feature_channels, kernel_size=1, padding=0, bias=True
        )
        self.qconv2 = HamiltonConv2d(
            feature_channels, feature_channels, kernel_size=1, padding=0, bias=True
        )
        self.weight_head = nn.Conv2d(feature_channels, 1, kernel_size=1, bias=True)

    def forward(self, latent: Tensor, geometry: Tensor) -> Tensor:
        """
        Args:
            latent: [V, C, N] per-view voxel features.
            geometry: [V, 4, N] normalized u/v and sin/cos angle channels.

        Returns:
            [C, N] fused voxel feature.
        """
        if latent.ndim != 3 or geometry.ndim != 3:
            raise ValueError("latent must be [V,C,N] and geometry must be [V,4,N]")
        views, channels, points = latent.shape
        if channels != self.feature_channels:
            raise ValueError(f"expected latent channels={self.feature_channels}, got {channels}")
        if geometry.shape != (views, self.geometry_channels, points):
            raise ValueError(
                "geometry must match [V,4,N], got "
                f"{tuple(geometry.shape)} for latent {tuple(latent.shape)}"
            )

        mean = latent.mean(dim=0, keepdim=True).expand_as(latent)
        variance = latent.var(dim=0, correction=0, keepdim=True).expand_as(latent)
        mlp_input = torch.cat((latent, mean, variance, geometry), dim=1)

        # Conv2d with H=N and W=1 is a pointwise 1x1 MLP over every view/point.
        x = mlp_input.unsqueeze(-1)  # [V, 772, N, 1]
        transformed = self.qact1(self.qconv1(x))
        transformed = self.qact2(self.qconv2(transformed))  # [V, 256, N, 1]
        logits = self.weight_head(transformed).squeeze(1).squeeze(-1)  # [V, N]
        weights = F.softmax(logits, dim=0).unsqueeze(1).unsqueeze(-1)

        fused = (transformed * weights).sum(dim=0).squeeze(-1)  # [256, N]
        return fused


__all__ = ["QuaternionWeightFusor"]
