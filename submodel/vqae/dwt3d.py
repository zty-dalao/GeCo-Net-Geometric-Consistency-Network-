"""Single-level 3D Daubechies-4 DWT built from three separable F.conv3d stages.

Input  ``[B, 1, D, H, W]``  ->  output ``[B, 8, D/2, H/2, W/2]``.

Channel order is ``4*hz + 2*hy + hx`` with ``h = 0`` for the low-pass branch and
``h = 1`` for the high-pass branch, i.e.::

    0 LLL   1 LLH   2 LHL   3 LHH
    4 HLL   5 HLH   6 HHL   7 HHH

(the letters are ordered z, y, x).

The filters derive from an orthogonal wavelet. The finite-volume replicate
boundary rule below is not a claim of exact orthonormality or perfect inverse
reconstruction. We use this as a frequency-splitting encoder stem, retaining
all eight subbands; there is no inverse DWT in this model.

Boundary handling uses ``replicate`` padding, which is the closest cheap analogue
of pywt's ``symmetric`` mode.  With an 8-tap filter we pad by 7 samples in total
(3 + 4) so the output length is exactly half the input length, e.g. 128 -> 64.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["DWT3D", "db4_filters"]

# The 8-tap Daubechies-4 decomposition filters.  These are the canonical values
# also produced by ``pywt.Wavelet("db4").dec_lo / dec_hi``; they are hard-coded
# so the module works without PyWavelets installed.
_DB4_DEC_LO = [
    -0.010597401784997278,
    0.032883011666982945,
    0.030841381835986965,
    -0.18703481171888114,
    -0.02798376941698385,
    0.6308807679295904,
    0.7148465705525415,
    0.23037781330885523,
]
_DB4_DEC_HI = [
    -0.23037781330885523,
    0.7148465705525415,
    -0.6308807679295904,
    -0.02798376941698385,
    0.18703481171888114,
    0.030841381835986965,
    -0.032883011666982945,
    -0.010597401784997278,
]


def db4_filters(device=None, dtype=torch.float32):
    """Return the (low, high) db4 decomposition filters as 1-D tensors."""
    lo = torch.tensor(_DB4_DEC_LO, dtype=dtype, device=device)
    hi = torch.tensor(_DB4_DEC_HI, dtype=dtype, device=device)
    return lo, hi


class DWT3D(nn.Module):
    """One level of 3D db4 DWT, ``[B,1,D,H,W] -> [B,8,D/2,H/2,W/2]``.

    Args:
        learnable: if True the filters are trainable parameters (still
            initialised to db4).  Default False -- a fixed orthonormal transform,
            which is the point: it cannot be "undone" by the optimiser.
    """

    def __init__(self, learnable: bool = False) -> None:
        super().__init__()
        lo, hi = db4_filters()
        weight = torch.stack([lo, hi], dim=0)          # [2, 8]
        if learnable:
            self.filter = nn.Parameter(weight)
        else:
            self.register_buffer("filter", weight)
        self.kernel_size = weight.shape[1]
        self.pad_left = self.kernel_size // 2 - 1      # 3 for db4
        self.pad_right = self.kernel_size - 1 - self.pad_left  # 4

    def _filter_axis(self, x: Tensor, axis: int) -> Tensor:
        """Filter along one spatial axis, doubling the channel dimension."""
        batch, channels = x.shape[0], x.shape[1]
        lo, hi = self.filter[0], self.filter[1]
        k = self.kernel_size

        # The 3D kernel must be long *along the axis being filtered*:
        #   axis 2 (D) -> (k, 1, 1)   axis 3 (H) -> (1, k, 1)   axis 4 (W) -> (1, 1, k)
        shape_3d = {
            2: (k, 1, 1),   # depth
            3: (1, k, 1),   # height
            4: (1, 1, k),   # width
        }[axis]
        weight = torch.stack([lo, hi], dim=0).reshape(2, 1, *shape_3d)
        weight = weight.repeat(channels, 1, 1, 1, 1)   # [2C, 1, kd, kh, kw]

        # pad only the target axis, then convolve with stride 2 on that axis
        pad = [0, 0, 0, 0, 0, 0]
        slot = {2: (4, 5), 3: (2, 3), 4: (0, 1)}[axis]
        pad[slot[0]] = self.pad_left
        pad[slot[1]] = self.pad_right
        x = F.pad(x, pad, mode="replicate")

        stride = {2: (2, 1, 1), 3: (1, 2, 1), 4: (1, 1, 2)}[axis]
        out = F.conv3d(x, weight, stride=stride, groups=channels)

        # conv emits [c0_lo, c0_hi, c1_lo, ...]; reorder to [..., c_lo, c_hi]
        new_shape = list(out.shape)
        new_shape[1] = channels
        out = out.reshape(batch, channels, 2, *out.shape[2:])
        return out.reshape(new_shape[0], channels * 2, *new_shape[2:])

    def forward(self, volume: Tensor) -> Tensor:
        if volume.ndim != 5:
            raise ValueError(f"DWT3D expects [B,1,D,H,W], got {tuple(volume.shape)}")
        if volume.shape[1] != 1:
            raise ValueError(f"DWT3D expects a single input channel, got {volume.shape[1]}")
        for size in volume.shape[2:]:
            if size % 2 != 0:
                raise ValueError(f"DWT3D needs even spatial sizes, got {tuple(volume.shape[2:])}")
        x = self._filter_axis(volume, 2)
        x = self._filter_axis(x, 3)
        x = self._filter_axis(x, 4)
        return x

    def extra_repr(self) -> str:
        return f"wavelet=db4, kernel={self.kernel_size}, pad=({self.pad_left},{self.pad_right})"
