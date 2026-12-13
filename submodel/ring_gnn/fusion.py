"""Geometry-conditioned circular message passing for one queried voxel at a time."""

import torch
from torch import nn
from torch.nn import functional as F


class RingGNNFusion(nn.Module):
    """[V, C, P] plus geometry -> [C, P]; shared parameters for every V."""

    def __init__(self, feature_channels=256, context_channels=128,
                 hidden_channels=64, layers=2):
        super().__init__()
        if feature_channels < 1 or hidden_channels < 1 or layers < 1:
            raise ValueError('feature_channels, hidden_channels and layers must be positive')
        self.feature_channels = feature_channels
        self.hidden_channels = hidden_channels
        self.layers = layers
        # Mean + 2x2 grid retains rough image layout without pixel attention.
        self.context_head = nn.Sequential(
            nn.Linear(context_channels * 5, hidden_channels), nn.GELU())
        self.node = nn.Sequential(nn.Linear(feature_channels + hidden_channels + 5,
                                             hidden_channels), nn.GELU())
        self.message = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden_channels + 5, hidden_channels), nn.GELU(),
                          nn.Linear(hidden_channels, hidden_channels)) for _ in range(layers)])
        self.edge_gate = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden_channels + 5, hidden_channels), nn.GELU(),
                          nn.Linear(hidden_channels, 1)) for _ in range(layers)])
        self.update = nn.ModuleList([
            nn.Sequential(nn.Linear(3 * hidden_channels, hidden_channels), nn.GELU(),
                          nn.Linear(hidden_channels, hidden_channels)) for _ in range(layers)])
        self.view_weight = nn.Linear(hidden_channels, 1)
        self.correction = nn.Linear(hidden_channels, feature_channels)
        # Small nonzero weights keep the initial fusion near view averaging
        # while allowing gradients to reach message layers on the first step.
        nn.init.normal_(self.correction.weight, std=1e-3)
        nn.init.zeros_(self.correction.bias)
        nn.init.normal_(self.view_weight.weight, std=1e-3)
        nn.init.zeros_(self.view_weight.bias)

    def encode_context(self, final_map):
        """Compute one descriptor per projection image, once before point chunks."""
        if final_map.ndim != 4 or final_map.shape[1] * 5 != self.context_head[0].in_features:
            raise ValueError('Unexpected final Encoder feature map channels')
        mean = F.adaptive_avg_pool2d(final_map, 1).flatten(1)
        coarse = F.adaptive_avg_pool2d(final_map, 2).flatten(1)
        return self.context_head(torch.cat((mean, coarse), dim=1))

    def forward(self, latent, geometry, sources, points, context):
        if (latent.ndim != 3 or geometry.shape != (latent.shape[0], 5, latent.shape[2])
                or latent.shape[1] != self.feature_channels
                or sources.shape != (latent.shape[0], 3)
                or points.shape != (latent.shape[2], 3)
                or context.shape != (latent.shape[0], self.hidden_channels)):
            raise ValueError('Expected latent[V,C,P], geometry[V,5,P], sources[V,3], points[P,3]')
        views, _, count = latent.shape
        if views < 2:
            raise ValueError('Ring GNN needs at least two views')
        # The input order is irrelevant; the actual source angles define the ring.
        order = torch.argsort(torch.remainder(torch.atan2(sources[:, 1], sources[:, 0]),
                                                2 * torch.pi))
        latent = latent.index_select(0, order).permute(2, 0, 1)
        geometry = geometry.index_select(0, order).permute(2, 0, 1)
        sources = sources.index_select(0, order)
        context = context.index_select(0, order)
        # Projection geometry is known; do not build a gradient graph for it.
        with torch.no_grad():
            direction = F.normalize(points.float()[:, None, :] - sources.float()[None],
                                    dim=-1)
            theta = torch.atan2(sources[:, 1].float(), sources[:, 0].float())
            direction = direction.to(latent.dtype)
            theta = theta.to(latent.dtype)
        q = self.node(torch.cat((latent, context[None].expand(count, -1, -1),
                                 geometry.to(latent.dtype)), dim=-1))
        for layer in range(self.layers):
            messages = []
            for shift in (-1, 1):
                neighbor = torch.roll(q, shifts=shift, dims=1)
                other_theta = torch.roll(theta, shifts=shift, dims=0)
                other_direction = torch.roll(direction, shifts=shift, dims=1)
                other_depth = torch.roll(geometry[..., 4], shifts=shift, dims=1)
                delta = other_theta - theta
                edge = torch.stack((delta.sin()[None].expand(count, -1),
                                    delta.cos()[None].expand(count, -1),
                                    (direction * other_direction).sum(-1),
                                    geometry[..., 4], other_depth), dim=-1)
                edge_input = torch.cat((q, neighbor, edge), dim=-1)
                messages.append(torch.sigmoid(self.edge_gate[layer](edge_input))
                                * self.message[layer](edge_input))
            # A shared summary gives long rings access to all views in O(V).
            global_summary = q.mean(dim=1, keepdim=True).expand_as(q)
            q = q + self.update[layer](torch.cat((q, messages[0] + messages[1],
                                                  global_summary), dim=-1))
        # Outside-detector queries have no measurement: exclude them from
        # view fusion, including the learned correction. All-invalid -> zero.
        valid = ((geometry[..., 0].abs() <= 1) & (geometry[..., 1].abs() <= 1))
        logits = self.view_weight(q).float().masked_fill(~valid[..., None], -1e9)
        weights = torch.softmax(logits, dim=1) * valid[..., None].float()
        weights = (weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8))\
            .to(latent.dtype)
        return (weights * (latent + self.correction(q))).sum(dim=1).transpose(0, 1)
