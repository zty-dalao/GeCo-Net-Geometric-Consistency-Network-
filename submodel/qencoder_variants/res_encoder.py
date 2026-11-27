"""Controlled QConv variants of the project's projection Encoder.

The implementation deliberately reuses the original ResEncoder data flow and
only changes the stem/stage convolutions.  This keeps ``queryfeature`` and its
geometry projection exactly compatible with the main model.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from models.ResEncoder import BasicBlock, ResEncoder as _RealResEncoder
from submodel.quaternion_encoder import (
    HamiltonConv2d,
    QuaternionBasicBlock,
    QuaternionBatchNorm2d,
)


class WaveletQuaternionInputNorm(nn.Module):
    """Component-wise normalization for the packed [LL,LH,HL,HH] input.

    For the normal four-channel wavelet input this is the inexpensive
    component-wise quaternion BN.  A one-channel fallback keeps the encoder
    usable for non-wavelet debugging inputs.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        if channels > 0 and channels % 4 == 0:
            self.norm = QuaternionBatchNorm2d(channels)
        else:
            self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.norm(x)


class QEncoderVariant(_RealResEncoder):
    """Projection Encoder with five fixed QConv replacement variants.

    ``q_variant`` has the following meaning:

    1. Original all-real Encoder (strict baseline);
    2. QConv stem (``conv1``) only;
    3. QConv stem + all blocks in ``layer1``;
    4. QConv stem + ``layer1`` + ``layer2``;
    5. QConv stem + all residual stages (``layer1``--``layer4``).

    Variants 2--5 use the same optional wavelet input normalization before the
    stem. Variant 1 stays identical to the original Encoder. Thus the ablation
    compares QConv placement, not different input scaling. ``q_blocktype=3``
    means both 3x3 convolutions in a selected
    BasicBlock are Hamilton convolutions.  The residual 1x1 shortcut remains
    real-valued, including the stride-2 transition blocks.
    """

    _VARIANT_STAGES = {
        1: (),             # strict all-real baseline
        2: (),             # QConv stem only
        3: (1,),           # QConv stem + layer1
        4: (1, 2),         # QConv stem + layer1 + layer2
        5: (1, 2, 3, 4),   # QConv stem + all stages
    }

    def __init__(
        self,
        conf: Any,
        q_variant: int | None = None,
        wavelet_input_norm: bool | None = None,
        q_blocktype: int | None = None,
    ) -> None:
        super().__init__(conf)

        if q_variant is None:
            q_variant = int(self._get_optional(conf, "q_variant", 1))
        if wavelet_input_norm is None:
            wavelet_input_norm = bool(self._get_optional(conf, "wavelet_input_norm", True))
        if q_blocktype is None:
            q_blocktype = int(self._get_optional(conf, "q_blocktype", 3))

        self.q_variant = int(q_variant)
        # Keep variant 1 exactly real-valued and free of the new norm layer.
        self.wavelet_input_norm_enabled = bool(wavelet_input_norm) and self.q_variant != 1
        self.q_blocktype = int(q_blocktype)
        if self.q_variant not in self._VARIANT_STAGES:
            raise ValueError("q_variant must be one of 1, 2, 3, 4, 5")
        if self.q_blocktype not in (1, 2, 3):
            raise ValueError("q_blocktype must be 1 (first), 2 (second), or 3 (both)")

        dim_in = int(getattr(self, "dim_in", 4))
        self.wavelet_input_norm = (
            WaveletQuaternionInputNorm(dim_in) if self.wavelet_input_norm_enabled else nn.Identity()
        )

        # Variant 2-5 replace the stem. A packed quaternion requires all
        # input/output channel counts to be divisible by four.
        if self.q_variant >= 2 and (dim_in % 4 != 0 or self.inplanes % 4 != 0):
            raise ValueError(
                "QEncoderVariant requires dim_in and inplanes to be multiples "
                f"of 4, got dim_in={dim_in}, inplanes={self.inplanes}"
            )
        if self.q_variant >= 2:
            old_stem = self.model.conv1
            self.model.conv1 = HamiltonConv2d(
                old_stem.in_channels,
                old_stem.out_channels,
                kernel_size=3,
                stride=old_stem.stride,
                padding=old_stem.padding,
                bias=old_stem.bias is not None,
            )
            self.model.norm1 = QuaternionBatchNorm2d(old_stem.out_channels)

        for stage_index in self._VARIANT_STAGES[self.q_variant]:
            self._replace_stage(stage_index)

    @staticmethod
    def _get_optional(conf: Any, name: str, default: Any) -> Any:
        try:
            return conf.get(name, default)
        except AttributeError:
            return getattr(conf, name, default)

    def _replace_stage(self, stage_index: int) -> None:
        stage = getattr(self.model, f"layer{stage_index}")
        replace_mode = {1: "first", 2: "second", 3: "both"}[self.q_blocktype]
        for block_index, old_block in enumerate(stage):
            if not isinstance(old_block, BasicBlock):
                raise TypeError(
                    "QEncoderVariant currently supports BasicBlock stages only; "
                    f"layer{stage_index}[{block_index}] is {type(old_block).__name__}"
                )
            stage[block_index] = QuaternionBasicBlock(
                inplanes=old_block.conv1.in_channels,
                planes=old_block.conv1.out_channels,
                stride=old_block.stride,
                downsample=old_block.downsample,
                replace=replace_mode,
                activation=str(self.activation).lower(),
                quaternion_shortcut=False,
                norm_layer=type(old_block.norm1),
            )

    def forward(self, x, poses):
        # Normalize all four wavelet channels identically across variants.
        return super().forward(self.wavelet_input_norm(x), poses)


# Name mirrors the original model's constructor while making the variant
# explicit at the call site.
ResEncoder = QEncoderVariant

__all__ = ["QEncoderVariant", "ResEncoder", "WaveletQuaternionInputNorm"]
