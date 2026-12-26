"""Two shared directional updates, two independent spatial blocks, 4x recovery."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from submodel.interaction_block.core import InteractionCore, run, splat, view_shifts


def shuffle3d(x):
    b, _, nx, ny, nz = x.shape
    return (x.reshape(b, 2, 2, 2, nx, ny, nz)
            .permute(0, 4, 1, 5, 2, 6, 3).reshape(b, 1, nx*2, ny*2, nz*2))


class InteractionDecoder(InteractionCore):
    def __init__(self, conf):
        blocks = int(conf.get('interaction_blocks', 2))
        super().__init__(message_channels=int(conf.get('message_channels', 256)),
                         ray_channels=int(conf.get('ray_channels', 256)),
                         ray_side=int(conf.get('ray_side', 64)),
                         direction_mode=conf.get('direction_mode', 'graph'),
                         predict_from_center=blocks > 1)
        self.scale = conf.scale
        width = int(conf.get('spatial_hidden_channels', 128))
        if self.scale != 4 or conf.inplanes != 256 or min(blocks, width) < 1:
            raise ValueError('interaction requires scale=4, inplanes=256 and positive blocks/width')
        bn = nn.BatchNorm3d if conf.get('block_bn', True) else nn.Identity
        groups = math.gcd(8, width)
        self.spatial = nn.ModuleList(nn.Sequential(
            nn.Conv3d(256, width, 1), nn.GroupNorm(groups, width), nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1), nn.GroupNorm(groups, width), nn.SiLU(),
            nn.Conv3d(width, 256, 1), nn.Dropout3d(conf.get('dropout', 0.0))
        ) for _ in range(blocks))
        self.block_norms = nn.ModuleList(bn(256) for _ in range(blocks))
        self.recovery_norm = bn(128)
        self.recover = nn.Sequential(
            nn.Conv3d(256, 128, 1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True),
            nn.Conv3d(128, 128, 3, padding=1, groups=16), nn.SiLU(),
            nn.Conv3d(128, 8, 3, padding=1))

    def forward(self, encoder, selector, context, xyz, chunk, dropout, volume_dropout):
        shape = xyz.shape[:3]
        sources = encoder.poses[:, :3].float()
        order = torch.atan2(sources[:, 1], sources[:, 0]).argsort()
        shifts = view_shifts(len(order))

        def select(points, context):
            with torch.autocast(device_type=xyz.device.type, enabled=False):
                latent, geometry = encoder.queryfeature(points, return_geometry=True,
                                                        include_depth=True)
                d = F.normalize(points.float()[None] - sources[:, None], dim=-1)
                geom = torch.cat((geometry.transpose(1, 2).float(), d), -1)
            obs = dropout(latent if selector is None else selector(latent, geometry, context))
            return obs.transpose(1, 2)[order], geom[order]

        # One global ray plane per stage, never a separate plane per point chunk.
        observations = [run(select, p, context) for p in xyz.reshape(-1, 3).split(chunk)]
        centers = [None] * len(observations)
        for block, norm in zip(self.spatial, self.block_norms):
            deltas = self.increments(observations, centers, shifts)
            updates = [delta if c is None else c + delta for c, delta in zip(centers, deltas)]
            del deltas
            volume = torch.cat(updates).T.reshape(1, 256, *shape)
            # Keep stateful normalization out of checkpoint recomputation.
            volume = norm(volume + run(block, volume))
            centers = volume.flatten(2)[0].T.split(chunk)
        high = self.recovery_norm(run(self.recover[:-1], volume_dropout(volume)))
        return shuffle3d(self.recover[-1](high))
