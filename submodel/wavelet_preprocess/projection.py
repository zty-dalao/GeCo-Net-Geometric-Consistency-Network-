"""Projection preprocessing independent of the selected 2D backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import dwt_axis_origin


class ProjectionPreprocessor(nn.Module):
    """Return (image, pixel-lattice metadata); never perform CNN encoding.

    none: one-channel identity. sample: four DWT bands. QWT: the existing
    quaternion low-frequency adapter. Resizing is a separate option.
    """
    def __init__(self, name='sample', restore_resolution=True, wavelet='db4', level=1, mode='symmetric'):
        super().__init__()
        if name not in ('none', 'sample', 'QWT'):
            raise ValueError('Projection preprocessing must be none, sample, or QWT')
        self.name = name
        self.restore_resolution = bool(restore_resolution)
        self.channels = 1 if name == 'none' else 4
        self.native_dwt = None
        self.qwt = None
        self.config = dict(module=name, restore_resolution=self.restore_resolution if name!='none' else False)
        if name == 'sample':
            if int(level) != 1 or mode != 'symmetric':
                raise ValueError('DWT geometry currently supports level=1, mode=symmetric')
            from pytorch_wavelets import DWTForward
            self.native_dwt = DWTForward(J=1, wave=wavelet, mode=mode)
            self.config.update(wavelet=wavelet, level=1, mode=mode)
        elif name == 'QWT':
            from submodel.QWT.quave_to_real import QUAVEToRealChannels
            self.qwt = QUAVEToRealChannels(device='cpu', restore_resolution=False)
            self.config.update(implementation='existing_qwt_v1')

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 8:
            raise ValueError('Projection preprocessing expects [V,1,H,W], H/W>=8')
        detector_hw = tuple(image.shape[-2:])
        with torch.autocast(device_type=image.device.type, enabled=False):
            image = image.float()
            if self.name == 'none':
                output, origin, pitch = image, (0.,0.), (1.,1.)
            elif self.name == 'sample':
                low, high = self.native_dwt(image)
                output = torch.cat([low, high[0].flatten(1,2)], dim=1)
                lengths = (self.native_dwt.h0_col.numel(), self.native_dwt.h0_row.numel())
                origin = tuple(dwt_axis_origin(n,m,l) for n,m,l in zip(detector_hw, output.shape[-2:], lengths))
                pitch = (2.,2.)
            else:
                output = self.qwt(image).float()
                # Existing QWT: centered filtering + bicubic scale_factor=.5,
                # align_corners=False. Its native output is 256² for 512² input.
                origin, pitch = (.5,.5), (2.,2.)
            if self.name != 'none' and self.restore_resolution:
                native_hw = tuple(output.shape[-2:])
                output = F.interpolate(output, size=detector_hw, mode='bilinear', align_corners=False)
                origin = tuple(o+p*(m/n-1)/2 for o,p,n,m in zip(origin,pitch,detector_hw,native_hw))
                pitch = tuple(p*m/n for p,n,m in zip(pitch,detector_hw,native_hw))
        geometry = dict(detector_hw=detector_hw, image_hw=tuple(output.shape[-2:]),
                        origin_yx=origin, pitch_yx=pitch, channels=self.channels)
        return output, geometry
