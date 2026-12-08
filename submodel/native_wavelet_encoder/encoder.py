"""512² -> native db4 subbands 259² -> 259/259/259/130/65² maps.

Reuse existing ResNet/QEncoder parameter names. Only layer2's transition
stride changes in the default preset; no crop, resize or extra learned layer.
"""
import torch
from torch.nn import functional as F
from pytorch_wavelets import DWTForward

from submodel.qencoder_variants import QEncoderVariant
from .geometry import dwt_axis_origin, project_detector_pixels, feature_sample_grid


class NativeWaveletEncoder(QEncoderVariant):
    def __init__(self, conf, wavelet_conf):
        super().__init__(conf)
        self.native_config = dict(wavelet_conf)
        get = wavelet_conf.get
        self.wavelet_name = str(get('wavelet', 'db4'))
        self.wavelet_mode = str(get('mode', 'symmetric'))
        level = int(get('level', 1))
        self.stage_strides = tuple(int(x) for x in get('stage_strides', [1, 1, 2, 2]))
        if level != 1 or self.wavelet_mode != 'symmetric':
            raise ValueError('Native encoder currently supports level=1 and mode=symmetric only')
        if self.num_layers != 4 or self.use_first_pool or self.dim_in != 4 or self.block != 'BasicBlock':
            raise ValueError('Native encoder requires 4 BasicBlock stages, dim_in=4, use_first_pool=false')
        if len(self.stage_strides) != 4 or any(s not in (1, 2) for s in self.stage_strides):
            raise ValueError('native stage_strides must contain four entries, each 1 or 2')
        for index, stride in enumerate(self.stage_strides, start=1):
            block = getattr(self.model, f'layer{index}')[0]
            # Modify both paths. For layer2 keep its 16->32 projection shortcut.
            if stride == 2 and block.downsample is None:
                raise ValueError('Cannot add a new stride-2 identity shortcut in this preset')
            block.conv1.stride = (stride, stride)
            block.stride = stride
            if block.downsample is not None:
                block.downsample[0].stride = (stride, stride)
        self.native_dwt = DWTForward(J=level, wave=self.wavelet_name, mode=self.wavelet_mode)
        self.detector_hw = None
        self.native_hw = None
        self.origin_yx = None
        self.feature_strides = [1]
        for stride in self.stage_strides:
            self.feature_strides.append(self.feature_strides[-1] * stride)

    def preprocess_projections(self, image):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 8:
            raise ValueError('Native DWT expects [V,1,H,W], H/W >= 8')
        self.detector_hw = tuple(image.shape[-2:])
        # Preserve fixed filters and a stable coefficient convention under AMP.
        with torch.autocast(device_type=image.device.type, enabled=False):
            low, high = self.native_dwt(image.float())
            bands = torch.cat([low, high[0].flatten(1, 2)], dim=1)
        self.native_hw = tuple(bands.shape[-2:])
        self.origin_yx = (
            dwt_axis_origin(self.detector_hw[0], self.native_hw[0], self.native_dwt.h0_col.numel()),
            dwt_axis_origin(self.detector_hw[1], self.native_hw[1], self.native_dwt.h0_row.numel()),
        )
        return bands

    def forward(self, x, poses):
        if self.detector_hw is None or tuple(x.shape[-2:]) != self.native_hw:
            raise RuntimeError('Call preprocess_projections(raw images) before native encoder.forward')
        super().forward(x, poses)
        self.feature_image_shape = self.image_shape
        # This public field retains physical detector dimensions, never 259².
        self.image_shape = torch.tensor(self.detector_hw[::-1], device=x.device)

    def queryfeature(self, xyz, return_geometry=False, include_depth=False):
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            u, v, valid, theta, depth = project_detector_pixels(xyz, self.poses, self.detector_hw)
            features = []
            for latent, stride in zip(self.latent_list, self.feature_strides):
                grid = feature_sample_grid(u, v, latent.shape[-2:], self.origin_yx, stride)
                sampled = F.grid_sample(latent, grid.to(latent.dtype), mode='bilinear',
                                        padding_mode='zeros', align_corners=True)
                features.append(sampled[..., 0])
            feature = torch.cat(features, dim=1) * valid[:, None].to(features[0].dtype)
            # Geometry/ray bins are defined on the ORIGINAL detector, not padded DWT.
            height, width = self.detector_hw
            geometry = [2 * u / (width - 1) - 1, 2 * v / (height - 1) - 1,
                        theta.sin(), theta.cos()]
            if include_depth:
                geometry.append(depth)
            geometry = torch.stack(geometry, dim=1)
        return (feature, geometry) if return_geometry else feature
