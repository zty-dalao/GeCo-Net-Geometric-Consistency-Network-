"""View-conditioned feature extraction followed by voxel-wise soft fusion."""

import torch
from torch import nn


class GlobalGeometryFusion(nn.Module):
    modes = ('gg_channel', 'gg_film', 'gg_dynamic')

    def __init__(self, channels, mode, rank=32, keep_views=False):
        super().__init__()
        if mode not in self.modes:
            raise ValueError(mode)
        self.mode = mode
        size = {'gg_channel': channels, 'gg_film': 2 * channels,
                'gg_dynamic': rank}[mode]
        self.global_mlp = nn.Sequential(
            nn.Linear(channels, 128), nn.SiLU(), nn.Linear(128, size))
        if mode == 'gg_dynamic':
            self.reduce = nn.Conv1d(channels, rank, 1, bias=False)
            self.expand = nn.Conv1d(rank, channels, 1, bias=False)
        if mode != 'gg_channel':
            nn.init.zeros_(self.global_mlp[-1].weight)
            nn.init.zeros_(self.global_mlp[-1].bias)

        self.geo = nn.Sequential(nn.Conv1d(5, 32, 1), nn.SiLU(), nn.Conv1d(32, 32, 1))
        self.joint = nn.Sequential(nn.Conv1d(channels + 32, 64, 1), nn.SiLU())
        self.gate = nn.Conv1d(64, channels, 1)
        self.score = None if keep_views else nn.Conv1d(64, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def encode_context(self, maps):
        # Pool detector axes only. Keep views separate, reuse across point chunks.
        pooled = torch.cat([m.mean(dim=(-2, -1)) for m in maps], dim=1)
        return self.global_mlp(pooled).unsqueeze(-1)

    def modulate(self, x, context):
        if self.mode == 'gg_channel':
            return x * context.sigmoid()
        if self.mode == 'gg_film':
            gamma, beta = context.chunk(2, dim=1)
            return x * (1 + gamma) + beta
        return x + self.expand(self.reduce(x) * context)

    def forward(self, latent, geometry, context):
        # latent [V,C,N], geometry [V,5,N] = u,v,sin,cos,depth
        x = self.modulate(latent, context)
        joint = self.joint(torch.cat((x, self.geo(geometry)), dim=1))
        features = x * (1 + self.gate(joint).tanh())
        valid = (geometry[:, :2].abs() <= 1).all(dim=1, keepdim=True)
        if self.score is None:
            return features.masked_fill(~valid, 0)
        logits = self.score(joint).float().masked_fill(~valid, -1e9)
        # A finite sentinel keeps all-invalid softmax finite; zero those views.
        weights = logits.softmax(dim=0).masked_fill(~valid, 0)
        return (features * weights.to(features.dtype)).sum(dim=0)
