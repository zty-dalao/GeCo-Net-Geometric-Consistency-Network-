"""Grid conventions for symmetric, single-level pytorch_wavelets DWT.

Origins refer to filter-support centers, not a frequency-independent group
delay: db4 is not linear phase. Physical detector geometry remains unchanged.
"""
import torch
from torch.nn import functional as F
from models.render import get_pixel00_center


def dwt_axis_origin(input_length, coefficient_length, filter_length):
    """Match afb1d's symmetric pad: total=2*(M-1)-N+L, left=total//2."""
    total = 2 * (coefficient_length - 1) - input_length + filter_length
    if total < 0:
        raise ValueError('Invalid DWT sizes/padding')
    return (filter_length - 1) / 2 - total // 2


def project_detector_pixels(points, poses, detector_hw):
    """World [N,3] -> original detector u/v [V,N], plus validity/depth."""
    height, width = detector_hw
    sources = poses[:, None, :3].float()
    detectors = poses[:, None, 3:6].float()
    uvec, vvec = poses[:, None, 6:9].float(), poses[:, None, 9:12].float()
    direction = points[None].float() - sources
    normals = torch.cross(uvec, vvec, dim=-1)
    denominator = (normals * direction).sum(-1, keepdim=True)
    good = denominator.abs() > 1e-8
    safe = torch.where(good, denominator, torch.ones_like(denominator))
    t = (normals * (detectors - sources)).sum(-1, keepdim=True) / safe
    intersection = sources + t * direction
    pixel00 = get_pixel00_center(detectors, uvec, vvec, height, width)
    offset = intersection - pixel00
    u = (offset * uvec).sum(-1) / uvec.square().sum(-1)
    v = (offset * vvec).sum(-1) / vvec.square().sum(-1)
    valid = (good[..., 0] & (t[..., 0] > 0) & (u >= 0) & (u <= width - 1)
             & (v >= 0) & (v <= height - 1))
    theta = torch.atan2(sources[..., 1], sources[..., 0]).expand_as(u)
    depth = direction.norm(dim=-1) / (detectors - sources).norm(dim=-1).clamp_min(1e-6)
    return u, v, valid, theta, depth.clamp(0, 1)


def sampling_grid(u, v, feature_hw, origin_yx, pitch_yx, stride):
    h, w = feature_hw
    uf = (u-origin_yx[1])/(pitch_yx[1]*stride)
    vf = (v-origin_yx[0])/(pitch_yx[0]*stride)
    gx = 2*uf/(w-1)-1 if w>1 else torch.zeros_like(uf)
    gy = 2*vf/(h-1)-1 if h>1 else torch.zeros_like(vf)
    return torch.stack([gx,gy], dim=-1).unsqueeze(2)


def query_projection_features(latents, poses, xyz, geometry, strides,
                              return_geometry=False, include_depth=False):
    with torch.autocast(device_type=xyz.device.type, enabled=False):
        u,v,valid,theta,depth = project_detector_pixels(xyz, poses, geometry['detector_hw'])
        samples = []
        for latent, stride in zip(latents, strides):
            grid = sampling_grid(u,v,latent.shape[-2:], geometry['origin_yx'],geometry['pitch_yx'],stride)
            samples.append(F.grid_sample(latent,grid.to(latent.dtype),mode='bilinear',
                                         padding_mode='zeros',align_corners=True)[...,0])
        feature = torch.cat(samples,dim=1)*valid[:,None].to(samples[0].dtype)
        if not return_geometry:
            return feature
        h,w = geometry['detector_hw']
        components = [2*u/(w-1)-1,2*v/(h-1)-1,theta.sin(),theta.cos()]
        if include_depth:
            components.append(depth)
        return feature,torch.stack(components,dim=1)


