"""Volume VQ autoencoder: 3D encoder -> codebook -> the project's SRGAN decoder.

The decoder is **the existing** ``models.SRGAN.generator``.  Its ``scale=4`` is
two trilinear upsampling blocks, so feeding it ``[B, 256, 32, 32, 32]`` produces
``[B, 1, 128, 128, 128]`` with no architecture change.  That is the whole point of
landing the bottleneck on 32^3 for a 128^3 patch.

Pass ``use_vq=False`` for a continuous autoencoder comparison. Encoder and
decoder are intentionally asymmetric; their interface dimensions must agree.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from models.SRGAN import generator

from .encoder import VolumeEncoder3D
from .vq import VectorQuantizer

__all__ = ["VQAutoEncoder", "build_decoder"]


class _DecoderConf:
    """Minimal stand-in for a pyhocon ``ConfigTree``.

    ``models.SRGAN.generator`` uses attribute access *and* ``conf.get(key, default)``
    (for the dropout switch), so the shim implements both.
    """

    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)

    def get(self, key, default=None):
        return self.__dict__.get(key, default)


def build_decoder(
    latent_channels: int = 256,
    scale: int = 4,
    inplanes: int = 256,
    res_blk_num: int = 6,
    channel_reduce_factor: int = 4,
    activation: str = "GELU",
    normalization: str = "Batch",
) -> nn.Module:
    """Instantiate the project's SRGAN generator from plain keyword arguments."""
    cfg = _DecoderConf(
        scale=scale,
        inplanes=inplanes,
        res_blk_num=res_blk_num,
        channel_reduce_factor=channel_reduce_factor,
        activation=activation,
        normalization=normalization,
        dropout=0.0,
    )
    decoder = generator(cfg)
    # the generator has no channel adapter, so remember what it expects
    decoder.expected_in_channels = inplanes
    decoder.expected_latent_channels = latent_channels
    return decoder


class VQAutoEncoder(nn.Module):
    """Encoder -> (optional VQ) -> SRGAN decoder.

    Args:
        widths: encoder channel schedule, see :class:`VolumeEncoder3D`.
        vq_dim: codebook dimension (encoder bottleneck channels).
        num_codes: codebook size K.
        use_dwt: db4 DWT stem on/off (A/B switch).
        use_vq: quantisation on/off (continuous AE comparison).
        decoder_inplanes: channel count the SRGAN generator expects (256).
    """

    def __init__(
        self,
        widths: Sequence[int] = (16, 32, 64),
        vq_dim: int = 64,
        num_codes: int = 1024,
        use_dwt: bool = True,
        use_vq: bool = True,
        commitment: float = 0.25,
        decoder_inplanes: int = 256,
        decoder_scale: int = 4,
        decoder_res_blk_num: int = 6,
        reset_interval: int = 500,
        max_reset_fraction: float = 0.01,
        chunk_size: int = 4096,
        restart_grace: int = 100,
    ) -> None:
        super().__init__()
        self.use_vq = bool(use_vq)
        self.vq_dim = int(vq_dim)
        self.decoder_inplanes = int(decoder_inplanes)
        if decoder_scale != 4 or self.decoder_inplanes < 16 or decoder_res_blk_num < 0:
            raise ValueError('VQ-AE requires decoder_scale=4, decoder_inplanes>=16 and nonnegative blocks')

        self.encoder = VolumeEncoder3D(widths=widths, vq_dim=vq_dim, use_dwt=use_dwt)

        self.pre_decoder = nn.Sequential(
            nn.Conv3d(self.vq_dim, self.decoder_inplanes, 1, bias=False),
            nn.GroupNorm(self.decoder_inplanes // 16 if self.decoder_inplanes % 16 == 0 else 1,
                         self.decoder_inplanes),
            nn.SiLU(inplace=True),
        )

        self.vq = (
            VectorQuantizer(
                num_codes=num_codes,
                dim=self.vq_dim,
                commitment=commitment,
                reset_interval=reset_interval,
                max_reset_fraction=max_reset_fraction,
                chunk_size=chunk_size,
                restart_grace=restart_grace,
            )
            if self.use_vq
            else None
        )

        self.decoder = build_decoder(
            latent_channels=self.vq_dim,
            scale=decoder_scale,
            inplanes=self.decoder_inplanes,
            res_blk_num=decoder_res_blk_num,
        )

    def forward(self, volume: Tensor) -> dict[str, Tensor]:
        z = self.encoder(volume)                      # [B, vq_dim, D/4, H/4, W/4]

        out: dict[str, Tensor] = {"z": z}
        if self.vq is not None:
            vq = self.vq(z)
            z = vq.quantized
            out.update(
                vq_loss=vq.loss,
                perplexity=vq.perplexity,
                quant_error=vq.quant_error,
                active_codes=vq.active_codes,
                dead_codes=vq.dead_codes,
                usage=vq.usage,
                indices=vq.indices,
            )

        out['quantized'] = z
        recon = self.decoder(self.pre_decoder(z))
        out["recon"] = recon
        if recon.shape != volume.shape:
            raise ValueError(f'decoder output {recon.shape} differs from input {volume.shape}; use scale=4')
        return out
