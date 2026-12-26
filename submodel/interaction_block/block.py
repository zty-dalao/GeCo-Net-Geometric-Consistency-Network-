"""Residual plug-in for an existing single-case XYZ center volume."""
import torch
from torch import nn

from .core import InteractionCore, view_shifts


def branch_norm(norm):
    if norm == 'none':
        return nn.Identity()
    elif norm == 'group':
        return nn.GroupNorm(8, 256)
    elif norm == 'batch':
        return nn.BatchNorm3d(256)
    else:
        raise ValueError('norm must be none, group or batch')


class InteractionBlock(InteractionCore):
    def __init__(self, *, message_channels=256, ray_channels=256, ray_side=64,
                 direction_mode='graph', norm='none', init_scale=1e-3, chunk_size=8192):
        super().__init__(message_channels=message_channels, ray_channels=ray_channels,
                         ray_side=ray_side, direction_mode=direction_mode)
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        self.chunk_size = chunk_size
        self.norm = branch_norm(norm)
        self.scale = nn.Parameter(torch.full((1, 256, 1, 1, 1), float(init_scale)))

    def forward(self, center_feature, directional_features, geometry):
        """V [1,256,X,Y,Z], Y [views,N,256], E [views,N,8] -> updated V."""
        v, y, e = center_feature, directional_features, geometry
        if v.ndim != 5 or v.shape[:2] != (1, 256):
            raise ValueError('expected center [1,256,X,Y,Z]')
        n = v.numel() // 256
        if (not n or y.ndim != 3 or not y.size(0) or y.shape[1:] != (n, 256)
                or e.shape != (y.size(0), n, 8)):
            raise ValueError('expected Y [views,N,256], E [views,N,8], N=X*Y*Z')
        # sin(theta), cos(theta) are constant within each view.
        order = torch.atan2(e[:, 0, 2].float(), e[:, 0, 3].float()).argsort()
        observations = [(obs[order], geo[order].float()) for obs, geo in
                        zip(y.split(self.chunk_size, 1), e.split(self.chunk_size, 1))]
        return update_center(self, v, observations, self.norm, self.scale)


def update_center(core, v, observations, norm, scale):
    """Apply a site-specific residual using pre-sorted observation chunks."""
    sizes = [y.size(1) for y, _ in observations]
    centers = v.flatten(2)[0].T.split(sizes)
    shifts = view_shifts(observations[0][0].size(0))
    delta = torch.cat(core.increments(observations, centers, shifts))
    delta = norm(delta.T.reshape_as(v))
    valid = torch.cat([(e[..., :2].abs() <= 1).all(-1).any(0) for _, e in observations])
    delta = delta.masked_fill(~valid.reshape(1, 1, *v.shape[2:]), 0)
    return v + scale.to(v.dtype) * delta.to(v.dtype)
