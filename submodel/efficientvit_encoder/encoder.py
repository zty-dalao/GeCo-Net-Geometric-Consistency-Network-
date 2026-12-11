"""B0 + one-level DWT; retain raw detector geometry for feature queries."""
import torch
from torch import nn
from torch.nn import functional as F
from pytorch_wavelets import DWTForward

from .backbone_b0 import efficientvit_backbone_b0
from submodel.native_wavelet_encoder.geometry import dwt_axis_origin, project_detector_pixels

ARCHITECTURES = ('efficientvit_b0_resize', 'efficientvit_b0_native')


class EfficientViTB0Encoder(nn.Module):
    """Raw [V,1,H,W] -> DWT -> B0 -> five maps -> queried [V,256,N].

    Call preprocess_projections(raw_images), forward(bands, poses), then
    queryfeature(points). This is the same API used by trainer.py/evaluate.py.
    The final B0 map is 128 channels; ALL FIVE scales form the 256-D descriptor.
    """
    def __init__(self, conf, wavelet_conf=None):
        super().__init__()
        wavelet_conf = wavelet_conf or {}
        self.arch = conf.get('arch', 'efficientvit_b0_resize')
        if self.arch not in ARCHITECTURES:
            raise ValueError(f'Expected one of {ARCHITECTURES}, got {self.arch}')
        if int(conf.get('dim_in', 4)) != 4 or int(conf.get('latent_size', 256)) != 256:
            raise ValueError('EfficientViT-B0 adapter requires dim_in=4 and latent_size=256')
        if int(conf.get('q_variant', 1)) != 1 or conf.get('qtail_layers', []):
            raise ValueError('B0 does not support ResNet q_variant/qtail replacements')
        level = int(wavelet_conf.get('level', 1))
        mode = str(wavelet_conf.get('mode', 'symmetric'))
        wavelet = str(wavelet_conf.get('wavelet', 'db4'))
        if level != 1 or mode != 'symmetric':
            raise ValueError('B0 grid mapping currently supports level=1, mode=symmetric only')
        dropout = float(conf.get('dropout', 0.) or 0.)
        if not 0 <= dropout < 1:
            raise ValueError('Encoder dropout must be in [0,1)')
        self.backbone = efficientvit_backbone_b0(in_channels=4)
        # 在二维图上补齐 C0 的8个通道，一次计算供所有体素查询复用。
        self.adapt_stem = nn.Conv2d(8, 16, kernel_size=1)
        self.native_dwt = DWTForward(J=level, wave=wavelet, mode=mode)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.feature_channels = (16, 16, 32, 64, 128)
        self.feature_strides = (2, 4, 8, 16, 32)
        self.latent_size = sum(self.feature_channels)
        self.detector_hw = self.band_hw = self.encoder_hw = None
        self.origin_yx = self.pitch_yx = None
        self.latent_list = None
        self.poses = None
        # trainer/evaluate already save and compare this historical metadata key.
        # Include the architecture so resize/native checkpoints cannot be mixed.
        self.native_config = dict(arch=self.arch, backbone='efficientvit_b0', version=1,
                                  wavelet=wavelet, level=level, mode=mode,
                                  sampling='filter_support_centers_v1', stem_adapter='8_to_16')

    def preprocess_projections(self, image):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 8:
            raise ValueError('B0 preprocessing expects [V,1,H,W], H/W >= 8')
        self.detector_hw = tuple(image.shape[-2:])
        # 固定小波滤波和几何约定保持FP32；B0自身由主模型的AMP上下文控制。
        with torch.autocast(device_type=image.device.type, enabled=False):
            low, high = self.native_dwt(image.float())
            bands = torch.cat([low, high[0].flatten(1, 2)], dim=1)
            self.band_hw = tuple(bands.shape[-2:])
            lengths = (self.native_dwt.h0_col.numel(), self.native_dwt.h0_row.numel())
            origins = tuple(dwt_axis_origin(n, m, length)
                            for n, m, length in zip(self.detector_hw, self.band_hw, lengths))
            if self.arch == 'efficientvit_b0_resize':
                bands = F.interpolate(bands, size=self.detector_hw, mode='bilinear', align_corners=False)
                # Compose DWT centers with resize: band=(resized+.5)*M/N-.5.
                self.pitch_yx = tuple(2*m/n for n, m in zip(self.detector_hw, self.band_hw))
                self.origin_yx = tuple(o + m/n - 1 for o, n, m in
                                       zip(origins, self.detector_hw, self.band_hw))
            else:
                self.pitch_yx = (2., 2.)
                self.origin_yx = origins
        self.encoder_hw = tuple(bands.shape[-2:])
        # Prevent accidental queries using feature maps from the previous batch.
        self.latent_list = None
        return bands

    def forward(self, x, poses):
        if self.detector_hw is None or tuple(x.shape[-2:]) != self.encoder_hw:
            raise RuntimeError('Call preprocess_projections(raw_images) before encoder.forward')
        if x.ndim != 4 or x.shape[1] != 4 or poses.shape != (x.shape[0], 12):
            raise ValueError('Expected four input bands [V,4,H,W] and poses [V,12]')
        maps = self.backbone(x)
        self.latent_list = [self.dropout(self.adapt_stem(maps['stage0']))]
        self.latent_list.extend(self.dropout(maps[f'stage{i}']) for i in range(1, 5))
        self.poses = poses
        self.num_view = x.shape[0]
        # Physical geometry always uses the ORIGINAL detector, never a feature map.
        self.image_shape = torch.tensor(self.detector_hw[::-1], device=x.device)

    def sampling_grid(self, u, v, feature_hw, stride):
        """Original detector pixels -> B0 feature lattice -> align_corners grid."""
        h, w = feature_hw
        uf = (u-self.origin_yx[1])/(self.pitch_yx[1]*stride)
        vf = (v-self.origin_yx[0])/(self.pitch_yx[0]*stride)
        gx = 2*uf/(w-1)-1 if w > 1 else torch.zeros_like(uf)
        gy = 2*vf/(h-1)-1 if h > 1 else torch.zeros_like(vf)
        return torch.stack([gx, gy], dim=-1).unsqueeze(2)

    def queryfeature(self, xyz, return_geometry=False, include_depth=False):
        if self.latent_list is None:
            raise RuntimeError('Encode the projections before querying B0 features')
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            u, v, valid, theta, depth = project_detector_pixels(xyz, self.poses, self.detector_hw)
            samples = []
            for latent, stride in zip(self.latent_list, self.feature_strides):
                grid = self.sampling_grid(u, v, latent.shape[-2:], stride)
                sampled = F.grid_sample(latent, grid.to(dtype=latent.dtype), mode='bilinear',
                                        padding_mode='zeros', align_corners=True)
                samples.append(sampled[..., 0])
            feature = torch.cat(samples, dim=1) * valid[:, None].to(samples[0].dtype)
            if not return_geometry:
                return feature
            h, w = self.detector_hw
            components = [2*u/(w-1)-1, 2*v/(h-1)-1, theta.sin(), theta.cos()]
            if include_depth:
                components.append(depth)
            return feature, torch.stack(components, dim=1)
