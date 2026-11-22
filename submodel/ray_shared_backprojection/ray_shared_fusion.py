"""Fast ray-shared multi-view fusion.

This module is compatible with the current point-query pipeline while enforcing
one learned weight per detector ray.  Points that quantize to the same detector
coordinate share the same weight.  ``ray_fdk`` adds a fixed cone-beam geometry
factor and ``ray_depth`` adds a small, low-capacity depth correction.

Inputs:
    latent:   [V, C, N]
    geometry: [V, 4, N] for ray_shared/ray_fdk, or [V, 5, N] for ray_depth.

The implementation groups points inside the current chunk.  A fully ray-driven
Siddon/DDA scatter implementation can later reuse the same weight definition,
but this version avoids changing the existing decoder and point chunking code.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RaySharedFusion(nn.Module):
    """Aggregate features with one weight per detector ray.

    Args:
        feature_channels: Real feature channels, normally 256.
        geometry_channels: 4 or 5. The fifth channel is normalized depth.
        mode: ``ray_shared``, ``ray_fdk`` or ``ray_depth``.
        ray_bins: Quantization resolution for normalized detector coordinates.
        hidden_channels: Width of the per-ray weight head.
        depth_lambda: Maximum amplitude of the depth correction.
        fdk_sod: Kept as a scale hook; normalized FDK factor is used when the
            physical detector spacing is not available in the model path.
    """

    def __init__(
        self,
        feature_channels: int = 256,
        geometry_channels: int = 4,
        mode: str = "ray_shared",
        ray_bins: int = 4096,
        hidden_channels: int = 32,
        depth_lambda: float = 0.1,
        fdk_sod: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in {"ray_shared", "ray_fdk", "ray_depth"}:
            raise ValueError(f"Unknown ray fusion mode: {mode}")
        if feature_channels <= 0 or geometry_channels < 4:
            raise ValueError("feature_channels must be positive and geometry_channels >= 4")
        if mode == "ray_depth" and geometry_channels < 5:
            raise ValueError("ray_depth requires a fifth normalized-depth geometry channel")

        self.feature_channels = int(feature_channels)
        self.geometry_channels = int(geometry_channels)
        self.mode = mode
        self.ray_bins = int(ray_bins)
        self.depth_lambda = float(depth_lambda)
        self.fdk_sod = float(fdk_sod)

        # One small head is evaluated once per unique ray, not once per voxel.
        self.ray_weight_head = nn.Sequential(
            nn.Linear(feature_channels + geometry_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

        # A single learnable slope is intentionally used for the depth residual
        # to keep its degrees of freedom much lower than per-voxel attention.
        self.depth_slope = nn.Parameter(torch.tensor(0.0))

    def _ray_groups(self, geometry: Tensor) -> Tensor:
        """Create integer ray IDs from normalized detector coordinates."""
        # geometry[0:2] are the same [-1, 1] coordinates used by grid_sample.
        uv = geometry[:, :2].clamp(-1.0, 1.0)
        bins = self.ray_bins
        u_bin = torch.round((uv[:, 0] + 1.0) * 0.5 * bins).to(torch.int64)
        v_bin = torch.round((uv[:, 1] + 1.0) * 0.5 * bins).to(torch.int64)
        return u_bin * (bins + 1) + v_bin

    @staticmethod
    def _scatter_mean(values: Tensor, inverse: Tensor, groups: int) -> Tensor:
        """Mean-reduce [N, C] values into [groups, C] without Python loops."""
        output = values.new_zeros((groups, values.shape[-1]))
        output.scatter_add_(0, inverse[:, None].expand(-1, values.shape[-1]), values)
        counts = values.new_zeros((groups, 1))
        counts.scatter_add_(0, inverse[:, None], values.new_ones((values.shape[0], 1)))
        return output / counts.clamp_min(1.0)

    def _fdk_factor(self, geometry: Tensor) -> Tensor:
        """Return a normalized cone-beam geometry factor per point.

        The exact physical FDK factor depends on the dataset's SOD/SDD and
        detector spacing.  The current pose tensor does not expose those
        calibration values to the model, so this uses a dimensionless factor
        from normalized detector coordinates.  ``fdk_sod`` is retained as a
        configurable scale hook for future calibrated integration.
        """
        u, v = geometry[:, 0], geometry[:, 1]
        radius2 = (0.5 * u) ** 2 + (0.5 * v) ** 2
        return self.fdk_sod / torch.sqrt(self.fdk_sod ** 2 + radius2)

    def forward(self, latent: Tensor, geometry: Tensor) -> Tensor:
        if latent.ndim != 3 or geometry.ndim != 3:
            raise ValueError("Expected latent [V,C,N] and geometry [V,G,N]")
        views, channels, points = latent.shape
        if channels != self.feature_channels:
            raise ValueError(f"Expected {self.feature_channels} feature channels, got {channels}")
        if geometry.shape[0] != views or geometry.shape[2] != points:
            raise ValueError("latent and geometry must share V and N dimensions")
        if geometry.shape[1] != self.geometry_channels:
            raise ValueError(f"Expected {self.geometry_channels} geometry channels, got {geometry.shape[1]}")

        ray_ids = self._ray_groups(geometry)
        weights = latent.new_empty((views, points))

        # The loop is over views only. Each view computes its head on unique
        # detector rays and broadcasts the result to all points on each ray.
        for view in range(views):
            ids, inverse = torch.unique(ray_ids[view], sorted=True, return_inverse=True)
            groups = ids.numel()
            view_feat = latent[view].transpose(0, 1)       # [N, C]
            view_geom = geometry[view].transpose(0, 1)     # [N, G]
            ray_feat = self._scatter_mean(view_feat, inverse, groups)
            ray_geom = self._scatter_mean(view_geom, inverse, groups)
            logits = self.ray_weight_head(torch.cat((ray_feat, ray_geom), dim=-1)).squeeze(-1)
            ray_weight = torch.nn.functional.softplus(logits) + 1e-4
            weights[view] = ray_weight[inverse]

        # ``ray_depth`` is the third ablation: ray sharing + FDK factor +
        # a small depth residual.  Keeping the FDK term here makes the
        # implementation match the experiment definition in README.md.
        if self.mode in {"ray_fdk", "ray_depth"}:
            weights = weights * self._fdk_factor(geometry)
        if self.mode == "ray_depth":
            depth = geometry[:, 4].clamp(0.0, 1.0)
            correction = 1.0 + self.depth_lambda * torch.tanh(
                self.depth_slope * (depth - 0.5)
            )
            weights = weights * correction

        fused = (latent * weights.unsqueeze(1)).sum(dim=0)
        fused = fused / weights.sum(dim=0, keepdim=True).clamp_min(1e-6)
        return fused


__all__ = ["RaySharedFusion"]
