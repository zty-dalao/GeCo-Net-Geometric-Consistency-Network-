"""Common directional and ray message passing, with no spatial decoder."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def run(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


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


def view_shifts(views):
    if views == 5:
        return [1, 2, 3, 4]
    return sorted({1 % views, views-1, views//2, round(views/4)} - {0})


class InteractionCore(nn.Module):
    def __init__(self, *, message_channels, ray_channels, ray_side, direction_mode,
                 predict_from_center=True):
        super().__init__()
        self.side = ray_side
        self.message_channels = message_channels
        self.ray_channels = ray_channels
        self.direction_mode = direction_mode
        m, r = message_channels, ray_channels
        if min(m, r) < 1 or ray_side < 2 or direction_mode not in ('graph', 'attention', 'none'):
            raise ValueError('invalid interaction widths, ray side or direction mode')
        self.angle = nn.Sequential(nn.Linear(8, m), nn.SiLU(), nn.Linear(m, 2*m))
        if predict_from_center:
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
        return self.up((alpha.to(h.dtype) * h).sum(0))

    def increments(self, observations, centers, shifts):
        """Write all chunks before reading, including rays crossing chunk boundaries."""
        mixed, plane = [], 0
        for (obs, geom), center in zip(observations, centers):
            h, part = run(self.exchange, obs, geom, center, shifts)
            mixed.append(h)
            plane = plane + part
        plane = plane[:, :-1] / plane[:, -1:].clamp_min(1e-6)
        plane = plane + self.plane(plane).float()
        return [run(self.absorb, h, geom, center, plane)
                   for h, (_, geom), center in zip(mixed, observations, centers)]
