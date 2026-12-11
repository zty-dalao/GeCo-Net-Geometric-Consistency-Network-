"""Legacy DWT grid helper; shared detector projection is backbone-independent."""
import torch
from submodel.wavelet_preprocess.geometry import dwt_axis_origin, project_detector_pixels


def feature_sample_grid(u, v, feature_hw, origin_yx, cumulative_stride):
    """Compose DWT (step=2) and CNN strides into one grid_sample mapping."""
    height, width = feature_hw
    oy, ox = origin_yx
    uf = (u - ox) / (2 * cumulative_stride)
    vf = (v - oy) / (2 * cumulative_stride)
    gx = 2 * uf / (width - 1) - 1 if width > 1 else torch.zeros_like(uf)
    gy = 2 * vf / (height - 1) - 1 if height > 1 else torch.zeros_like(vf)
    return torch.stack([gx, gy], dim=-1).unsqueeze(2)
