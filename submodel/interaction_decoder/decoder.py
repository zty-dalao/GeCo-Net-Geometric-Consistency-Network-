"""Two shared directional updates, two independent spatial blocks, 4x recovery."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def run(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def shuffle3d(x):
    b, _, nx, ny, nz = x.shape
    return (x.reshape(b, 2, 2, 2, nx, ny, nz)
            .permute(0, 4, 1, 5, 2, 6, 3).reshape(b, 1, nx*2, ny*2, nz*2))


def splat(messages, uv, valid, side):
    """Bilinear scatter, with occupancy in the last channel. Accumulate in float32."""
    pixels = (uv.clamp(-1, 1) + 1) * ((side - 1) / 2)
    x, y = pixels.unbind(-1)
    data = torch.cat((messages.float(), valid[..., None].float()), -1)
    plane = data.new_zeros(data.size(0), side * side, data.size(-1))
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = x.floor() + dx, y.floor() + dy
            weight = (1 - (x - ix).abs()) * (1 - (y - iy).abs()) * valid
            index = (iy.clamp_max(side-1) * side + ix.clamp_max(side-1)).long()
            plane.scatter_add_(1, index[..., None].expand_as(data), data * weight[..., None])
    return plane.transpose(1, 2).reshape(data.size(0), -1, side, side)


class InteractionDecoder(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.scale = conf.scale
        self.side = int(conf.get('ray_side', 64))
        if self.scale != 4 or conf.inplanes != 256 or self.side < 2:
            raise ValueError('interaction requires scale=4, inplanes=256, ray_side>=2')
        self.message_channels = int(conf.get('message_channels', 256))
        self.ray_channels = int(conf.get('ray_channels', 256))
        self.direction_mode = conf.get('direction_mode', 'graph')
        blocks = int(conf.get('interaction_blocks', 2))
        width = int(conf.get('spatial_hidden_channels', 128))
        bn = nn.BatchNorm3d if conf.get('block_bn', True) else nn.Identity
        groups = math.gcd(8, width)
        m, r = self.message_channels, self.ray_channels
        if min(m, r, blocks, width) < 1 or self.direction_mode not in ('graph', 'attention', 'none'):
            raise ValueError('invalid interaction widths, block count or direction mode')
        self.angle = nn.Sequential(nn.Linear(8, m), nn.SiLU(), nn.Linear(m, 2*m))
        if blocks > 1:
            self.project = nn.Linear(256, m, bias=False)
            self.predict = nn.Linear(m, 256, bias=False)
        self.down = nn.Linear(256, m)
        if self.direction_mode != 'none':
            self.neighbor = nn.Linear(m, m, bias=False)
            self.edge = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 1))
        if self.direction_mode == 'attention':
            self.direction_qk = nn.Linear(m, 2*m, bias=False)
        self.write = nn.Linear(2*m, r)
        self.plane = nn.Sequential(nn.Conv2d(r, r, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(r, r, 1))
        self.read = nn.Linear(r, m)
        self.key = nn.Linear(m, m)
        self.query = nn.Linear(256, m)
        self.up = nn.Linear(m, 256, bias=False)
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

    def mix(self, h, direction, valid, shifts):
        if self.direction_mode == 'none':
            return h
        value = self.neighbor(h)
        if self.direction_mode == 'attention':
            # Each point in the chunk has its own [V,V] attention matrix.
            q, k = self.direction_qk(h.transpose(0, 1)).chunk(2, -1)
            d = direction.transpose(0, 1)
            with torch.autocast(device_type=h.device.type, enabled=False):
                dot = d.float() @ d.float().transpose(1, 2)
                logits = (q.float() @ k.float().transpose(1, 2)) / math.sqrt(self.message_channels)
            bias = self.edge(torch.stack((dot, dot.abs()), -1)).squeeze(-1)
            mask = valid.T[:, None, :]
            weights = (logits + bias.float()).masked_fill(~mask, -1e9).softmax(-1) * mask
            return h + (weights.to(value.dtype) @ value.transpose(0, 1)).transpose(0, 1)
        return self.graph(h, direction, valid, shifts, value)

    def exchange(self, obs, geom, center, shifts):
        valid = (geom[..., :2].abs() <= 1).all(-1)
        direction = geom[..., 5:]
        gamma, beta = self.angle(geom).chunk(2, -1)
        if center is None:
            residual = obs
            state = torch.zeros_like(beta)
        else:
            state = self.project(center)[None] * (1 + gamma) + beta
            residual = obs - self.predict(state)
        h = self.down(residual) + beta
        h = self.mix(h, direction, valid, shifts)
        msg = self.write(torch.cat((h, state), -1))
        return h, splat(msg, geom[..., :2], valid, self.side)

    def graph(self, h, direction, valid, shifts, value):
        # Ring edges in source-angle order, weighted by actual voxel ray angles.
        total, mass = 0, 0
        for offset in shifts:
            dot = (direction * direction.roll(offset, 0)).sum(-1, keepdim=True)
            w = self.edge(torch.cat((dot, dot.abs()), -1)).sigmoid()
            w = w * valid.roll(offset, 0)[..., None]
            total = total + w * value.roll(offset, 0)
            mass = mass + w
        if shifts:
            h = h + total / mass.clamp_min(1e-5)
        return h

    def absorb(self, h, geom, center, plane):
        uv = geom[..., :2]
        valid = (uv.abs() <= 1).all(-1, keepdim=True)
        back = F.grid_sample(plane.float(), uv[:, None], align_corners=True)
        h = h + self.read(back.squeeze(2).transpose(1, 2))
        if center is None:
            center = h.new_zeros(h.size(1), 256)
        logits = (self.query(center)[None] * self.key(h)).sum(-1, keepdim=True) / self.message_channels**0.5
        alpha = logits.float().masked_fill(~valid, -1e9).softmax(0) * valid
        return center + self.up((alpha.to(h.dtype) * h).sum(0))

    def forward(self, encoder, selector, context, xyz, chunk, dropout, volume_dropout):
        shape = xyz.shape[:3]
        sources = encoder.poses[:, :3].float()
        order = torch.atan2(sources[:, 1], sources[:, 0]).argsort()
        views = len(order)
        shifts = sorted({1 % views, views-1, views//2, round(views/4)} - {0})
        if views == 5:
            shifts = [1, 2, 3, 4]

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
            mixed, plane = [], 0
            for (obs, geom), center in zip(observations, centers):
                h, part = run(self.exchange, obs, geom, center, shifts)
                mixed.append(h)
                plane = plane + part
            plane = plane[:, :-1] / plane[:, -1:].clamp_min(1e-6)
            plane = plane + self.plane(plane).float()
            updates = [run(self.absorb, h, geom, center, plane)
                       for h, (_, geom), center in zip(mixed, observations, centers)]
            volume = torch.cat(updates).T.reshape(1, 256, *shape)
            # Keep stateful normalization out of checkpoint recomputation.
            volume = norm(volume + run(block, volume))
            centers = volume.flatten(2)[0].T.split(chunk)
        high = self.recovery_norm(run(self.recover[:-1], volume_dropout(volume)))
        return shuffle3d(self.recover[-1](high))
