"""3D encoder for the volume VQ autoencoder: ``128^3 x 1 -> 32^3 x vq_dim``.

Design constraints (see the discussion that produced this module):

* **No skip connections.**  Every bit of information must pass through the
  quantized bottleneck, otherwise the codebook loses its pressure and degenerates
  into decoration.
* **GroupNorm in the encoder.** Avoid dependence on running batch statistics
  when using small batches of heterogeneous random patches.
* **Optional db4 DWT stem.**  A fixed orthonormal 3D wavelet splits the volume
  into 8 subbands at half resolution before any convolution.  This cuts the
  first-stage activation memory by ~8x and gives an explicit frequency
  separation, at the cost of a hand-designed (rather than learned) downsampler.
* **Sample-independent subband scaling.** No per-patch mean/variance removal.
  A continuous intensity branch ends BEFORE quantization, preserving access to
  absolute attenuation without creating an encoder-to-decoder skip.

Both paths end at ``32^3`` so the same SRGAN decoder (scale 4) can be reused:

    with DWT : 128 --dwt--> 64 --down--> 32
    no  DWT  : 128 --down--> 64 --down--> 32
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .dwt3d import DWT3D

__all__ = ["VolumeEncoder3D", "ResBlock3D", "SubbandNorm", "ChannelBlock", "DownBlock"]


def _group_count(channels: int) -> int:
    """Largest divisor of ``channels`` that is <= 8, for GroupNorm."""
    for g in (8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class SubbandNorm(nn.Module):
    """Invertible, sample-independent affine scaling; no patch statistics lost.

    Fixed identity statistics by default. Optional statistics must be estimated
    on training volumes only and are included in the state_dict.
    """

    def __init__(self, num_subbands: int = 8) -> None:
        super().__init__()
        self.register_buffer('mean', torch.zeros(1, num_subbands, 1, 1, 1))
        self.register_buffer('scale', torch.ones(1, num_subbands, 1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.scale.clamp_min(1e-6)


class ResBlock3D(nn.Module):
    """Pre-activation residual block, no downsampling, no channel change."""

    def __init__(self, channels: int, activation: str = "silu") -> None:
        super().__init__()
        groups = _group_count(channels)
        self.act = nn.SiLU(inplace=True) if activation == 'silu' else nn.GELU()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class DownBlock(nn.Module):
    """Stride-2 downsample followed by one residual block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)
        self.norm = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.res = ResBlock3D(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.act(self.norm(self.conv(x)))
        return self.res(x)


class ChannelBlock(nn.Module):
    """Same-resolution channel change followed by one residual block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.res = ResBlock3D(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.act(self.norm(self.conv(x)))
        return self.res(x)


class VolumeEncoder3D(nn.Module):
    """``[B, 1, 128, 128, 128] -> [B, vq_dim, 32, 32, 32]``.

    Args:
        widths: channel counts ``(w0, w1, w2)``.  ``w2`` is the channel count at
            the 32^3 bottleneck, immediately before the projection to ``vq_dim``.
        vq_dim: bottleneck channels = codebook dimension.
        use_dwt: enable the db4 DWT stem.  Set False for the A/B baseline, in
            which case the first conv sees the full-resolution volume and an
            extra stride-2 stage is inserted to still land on 32^3.
        blocks_per_stage: residual blocks at the bottleneck resolution.
    """

    def __init__(
        self,
        widths: Sequence[int] = (16, 32, 64),
        vq_dim: int = 64,
        use_dwt: bool = True,
        blocks_per_stage: int = 2,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if len(widths) != 3:
            raise ValueError(f"widths must have 3 entries, got {widths}")
        w0, w1, w2 = (int(w) for w in widths)
        if min(w0, w1, w2, vq_dim) < 1:
            raise ValueError('encoder widths and vq_dim must be positive')
        self.widths = (w0, w1, w2)
        self.vq_dim = int(vq_dim)
        self.use_dwt = bool(use_dwt)

        if use_dwt:
            self.dwt = DWT3D()
            self.subband_norm = SubbandNorm(8)
            in_ch = 8
        else:
            self.dwt = None
            self.subband_norm = None
            in_ch = 1

        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, w0, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(w0), w0),
            nn.SiLU(inplace=True),
            ResBlock3D(w0, activation),
        )

        # with DWT the stem already runs at 64^3, so one stride-2 lands on 32^3
        # without DWT the stem runs at 128^3 and we need two stride-2 stages
        self.down1 = DownBlock(w0, w1)
        self.down2 = (
            ChannelBlock(w1, w2) if use_dwt else DownBlock(w1, w2)
        )

        self.stage = nn.Sequential(*[ResBlock3D(w2, activation) for _ in range(blocks_per_stage)])
        self.proj = nn.Sequential(
            nn.Conv3d(w2, self.vq_dim, 1, bias=False),
            nn.GroupNorm(_group_count(self.vq_dim), self.vq_dim),
            nn.SiLU(inplace=True),
        )
        # Carry absolute/local attenuation into the quantized bottleneck. The
        # normalized CNN branch alone can be approximately invariant to scaling.
        # This is NOT an encoder-to-decoder bypass: it still goes through VQ.
        self.intensity_proj = nn.Conv3d(1, self.vq_dim, 1)

    def forward(self, volume: Tensor) -> Tensor:
        if volume.ndim != 5 or volume.shape[1] != 1 or any(s % 4 for s in volume.shape[2:]):
            raise ValueError('volume must be [B,1,D,H,W] with spatial sizes divisible by 4')
        if self.use_dwt:
            x = self.subband_norm(self.dwt(volume))   # [B, 8, D/2, H/2, W/2]
        else:
            x = volume
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.stage(x)
        z = self.proj(x)
        intensity = F.adaptive_avg_pool3d(volume, z.shape[2:])
        return z + self.intensity_proj(intensity)
